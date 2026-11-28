"""
Two-Stage Write-Ahead Episodic Memory Hygiene & Docked Compaction Engine.

Stage A (Hot-Path Hygiene Flush, default locked ON, ~15 ms on CPU, 0 LLM calls):
  - Runs after 30s of silence.
  - Filters Whisper hallucinations and sub-3-word filler.
  - Embeds once via shared `ONNXMiniLM_L6_V2`, deduplicates at cosine >= 0.90
    (intra-batch + archive via `memory_manager.has_near_duplicate()`).
  - Reuses the computed embeddings when upserting `compacted=False` records to NVMe
    ChromaDB and enforces bounded FIFO cap (`max_episodic_records = 500`).

Stage B (Cold-Path Docked Semantic Compaction, opt-in via `enable_llm_summarization=True`):
  - Runs ONLY when explicitly triggered while DOCKED and idle, using `id_slot: 1`
    (`cache_prompt: False`, reasoning OFF, GBNF extractive JSON) with `abort_event`.
  - Runs a deterministic Python hallucination gate rejecting any note that introduces
    numbers or high-risk clinical terms absent from source turns + core profile.
  - Emits fail-closed `MedicalProfileProposal` callbacks for family approval; NEVER
    auto-mutates Tier-1 `core_profile.json` or `med_schedules.json`.
  - Performs crash-safe transactional swap (upsert compacted rows BEFORE deleting raw IDs).
"""

from dataclasses import dataclass
import json
import logging
import re
import threading
from typing import Any, Callable, List, Optional, Sequence, Tuple
import numpy as np

from .llm_voice_pipeline import sanitize_asr_transcript
from .medical_rag import embed_normalized, get_shared_onnx_embedder
from .memory_manager import CompanionMemoryManager

logger = logging.getLogger("MediBot.AI.MemoryCompressor")

COMPACTION_JSON_GRAMMAR = (
    r'root ::= "{\"notes\":[" note_list "],\"profile_proposals\":[" prop_list "]}"' "\n"
    r'note_list ::= "" | string ("," string)*' "\n"
    r'prop_list ::= "" | string ("," string)*' "\n"
    r'string ::= "\"" [^"\\\r\n]{4,180} "\""'
)

_NUMBER_TOKEN_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
_HIGH_RISK_CLINICAL_TERMS = frozenset({
    "overdose", "double", "warfarin", "eliquis", "apixaban", "aspirin", "insulin",
    "metformin", "lisinopril", "allergy", "allergic", "penicillin", "stroke",
    "seizure", "bleeding", "fracture", "anticoagulant", "thinner", "thinners",
})


@dataclass(frozen=True)
class CompressionStats:
    drained: int = 0
    dropped_noise: int = 0
    dropped_duplicates: int = 0
    stored: int = 0
    pruned_old: int = 0
    used_llm: bool = False
    hallucination_rejected: bool = False
    proposals_emitted: int = 0
    aborted: bool = False


@dataclass(frozen=True)
class MedicalProfileProposal:
    proposed_note: str
    source_transcripts: Tuple[str, ...]
    timestamp_epoch: float


def verify_summary_grounded(
    source_texts: Sequence[str],
    candidate_notes: Sequence[str],
    profile_text: str = "",
) -> bool:
    """
    Deterministic hallucination guard for quantized 2B compaction:
    Rejects compacted notes if they invent any numeric value or high-risk clinical
    term not present in the source turns (or pinned Tier-1 profile).
    """
    source_blob = (" ".join(source_texts) + " " + (profile_text or "")).lower()
    source_nums = set(_NUMBER_TOKEN_RE.findall(source_blob))
    source_words = set(re.findall(r"[a-z]+", source_blob))

    for note in candidate_notes:
        low = note.lower()
        note_nums = set(_NUMBER_TOKEN_RE.findall(low))
        if not note_nums.issubset(source_nums):
            return False
        note_words = set(re.findall(r"[a-z]+", low))
        invented_clinical = (note_words & _HIGH_RISK_CLINICAL_TERMS) - source_words
        if invented_clinical:
            return False
    return True


class MemoryCompressor:
    """Two-stage write-ahead episodic hygiene & optional docked Slot-1 compaction engine."""

    def __init__(
        self,
        memory_manager: CompanionMemoryManager,
        dedup_cosine_threshold: float = 0.90,
        max_episodic_records: int = 500,
        min_word_count: int = 3,
        enable_llm_summarization: bool = False,
        llm_engine: Optional[Any] = None,
        on_medical_proposal: Optional[Callable[[MedicalProfileProposal], None]] = None,
    ) -> None:
        self.memory_manager = memory_manager
        self.dedup_cosine_threshold = float(dedup_cosine_threshold)
        self.max_episodic_records = int(max_episodic_records)
        self.min_word_count = int(min_word_count)
        self.enable_llm_summarization = bool(enable_llm_summarization)
        self.llm_engine = llm_engine
        self.on_medical_proposal = on_medical_proposal
        self._onnx_ef = get_shared_onnx_embedder()

    def _clean_and_filter(
        self, raw_turns: Sequence[Tuple[str, str, float]]
    ) -> Tuple[List[Tuple[str, str, float]], int]:
        cleaned: List[Tuple[str, str, float]] = []
        dropped = 0
        for text_val, category, ts in raw_turns:
            sanitized = sanitize_asr_transcript(text_val)
            sanitized = re.sub(r"\s+", " ", sanitized).strip()
            if len(sanitized.split()) < self.min_word_count:
                dropped += 1
                continue
            cleaned.append((sanitized, category, ts))
        return cleaned, dropped

    def _deduplicate_turns(
        self, candidates: Sequence[Tuple[str, str, float]]
    ) -> Tuple[List[Tuple[str, str, float]], Optional[np.ndarray], int]:
        if not candidates:
            return [], None, 0

        texts = [t[0] for t in candidates]
        vecs = embed_normalized(texts, embedder=self._onnx_ef)

        kept: List[Tuple[str, str, float]] = []
        kept_vecs: List[np.ndarray] = []
        dropped_dups = 0

        for item, vec in zip(candidates, vecs):
            if kept_vecs:
                sims = np.asarray(kept_vecs, dtype=np.float32) @ vec
                if float(np.max(sims)) >= self.dedup_cosine_threshold:
                    dropped_dups += 1
                    continue

            if self.memory_manager.has_near_duplicate(vec, self.dedup_cosine_threshold):
                dropped_dups += 1
                continue

            kept.append(item)
            kept_vecs.append(vec)

        emb_mat = np.asarray(kept_vecs, dtype=np.float32) if kept_vecs else None
        return kept, emb_mat, dropped_dups

    def compress_idle_turns(
        self,
        current_time: float,
        abort_event: Optional[threading.Event] = None,
    ) -> CompressionStats:
        """
        Stage A (Write-Ahead Hot-Path Hygiene):
        Drains idle RAM buffer, strips hallucinations/filler, deduplicates via ONNXMiniLM,
        persists surviving turns to ChromaDB (`compacted=False`) reusing embeddings, and
        enforces the bounded FIFO archive cap. Zero LLM calls, zero data loss on preemption.
        """
        if abort_event is not None and abort_event.is_set():
            return CompressionStats(aborted=True)

        drained = self.memory_manager.drain_pending_if_idle(current_time)
        if not drained:
            return CompressionStats()

        cleaned, dropped_noise = self._clean_and_filter(drained)
        deduped, kept_embs, dropped_dups = self._deduplicate_turns(cleaned)

        stored = self.memory_manager.upsert_episodic_records(
            deduped,
            embeddings=kept_embs,
            compacted=False,
            verified=False,
        )
        pruned = self.memory_manager.prune_oldest_episodic_memories(self.max_episodic_records)

        return CompressionStats(
            drained=len(drained),
            dropped_noise=dropped_noise,
            dropped_duplicates=dropped_dups,
            stored=stored,
            pruned_old=pruned,
            used_llm=False,
            aborted=False,
        )

    def compact_persisted_when_docked(
        self,
        abort_event: Optional[threading.Event] = None,
        min_batch_size: int = 6,
    ) -> CompressionStats:
        """
        Stage B (Optional Cold-Path Docked Compaction):
        Compacts already-persisted `compacted=False` ChromaDB rows on `id_slot: 1` using
        GBNF extractive JSON, guards against 2B hallucinations deterministically, emits
        fail-closed `MedicalProfileProposal` alerts for family review, and swaps atomically.
        """
        if not self.enable_llm_summarization or self.llm_engine is None:
            return CompressionStats()
        if abort_event is not None and abort_event.is_set():
            return CompressionStats(aborted=True)

        pending_rows = self.memory_manager.get_uncompacted_records(limit=24)
        if len(pending_rows) < int(min_batch_size):
            return CompressionStats()

        old_ids = [r[0] for r in pending_rows]
        source_texts = [r[1] for r in pending_rows]
        latest_ts = max(r[3] for r in pending_rows)
        has_health = any(r[2] == "health" for r in pending_rows)
        dominant_cat = "health" if has_health else "conversation"

        system_prompt = (
            "Distill the elder's persisted turns into concise, strictly extractive JSON facts. "
            "Merge duplicates and keep only the latest location/status if updated. "
            "Never invent numbers, medications, diagnoses, or names. "
            "Put permanent profile/medication/allergy changes in profile_proposals."
        )
        user_prompt = "\n".join(f"- ({cat}) {txt}" for _, txt, cat, _ in pending_rows)

        try:
            raw_json, aborted = self.llm_engine.stream_slot1_text(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                grammar=COMPACTION_JSON_GRAMMAR,
                max_tokens=180,
                temperature=0.0,
                abort_event=abort_event,
            )
        except Exception as e:
            logger.warning("Docked Slot-1 compaction failed (%s); raw Stage A rows remain safe.", e)
            return CompressionStats()

        if aborted:
            return CompressionStats(aborted=True)

        try:
            parsed = json.loads(raw_json)
            notes = [str(n).strip() for n in parsed.get("notes", []) if len(str(n).strip().split()) >= self.min_word_count]
            proposals = [str(p).strip() for p in parsed.get("profile_proposals", []) if str(p).strip()]
        except Exception:
            self.memory_manager.mark_records_compacted(old_ids)
            return CompressionStats(hallucination_rejected=True)

        profile_text = self.memory_manager.get_pinned_system_profile_block()
        if not notes or not verify_summary_grounded(source_texts, notes, profile_text=profile_text):
            logger.warning("Hallucination gate rejected Slot-1 compaction; preserving verbatim Stage A rows.")
            self.memory_manager.mark_records_compacted(old_ids)
            return CompressionStats(hallucination_rejected=True)

        # Fail-closed family review proposals (never auto-writes Tier-1 core_profile.json)
        emitted = 0
        if self.on_medical_proposal is not None:
            for prop_txt in proposals:
                if verify_summary_grounded(source_texts, [prop_txt], profile_text=profile_text):
                    self.on_medical_proposal(
                        MedicalProfileProposal(
                            proposed_note=prop_txt,
                            source_transcripts=tuple(source_texts),
                            timestamp_epoch=latest_ts,
                        )
                    )
                    emitted += 1

        new_records = [(note, dominant_cat, latest_ts) for note in notes]
        stored = self.memory_manager.replace_compacted_records(old_ids, new_records)
        pruned = self.memory_manager.prune_oldest_episodic_memories(self.max_episodic_records)

        return CompressionStats(
            drained=len(old_ids),
            stored=stored,
            pruned_old=pruned,
            used_llm=True,
            proposals_emitted=emitted,
            aborted=False,
        )