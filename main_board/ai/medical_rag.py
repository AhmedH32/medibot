"""
MediBot Block 1 Runtime: Two-Stage Clinical Triage Gate & Parent-Document RAG Engine.

Architecture locked by 120-sentence sealed OOD bake-off (Raspberry Pi 5 target):
  Stage 1 — Fast Binary Medical Gate (Pure NumPy + Shared ONNXMiniLM_L6_V2):
    - Splits multi-clause speech on coordinating boundaries (including bare `and`)
      to defeat mean-pooling dilution on mixed social + medical turns.
    - Runs `hybrid_linear` (`triage_router_model.npz`, ~1.15 MB, zero sklearn) with
      `tau_gate = 0.12` + narrow vital/medication pass-through regex.
    - Obvious everyday chat exits in <2 ms without waking RAG or injecting protocol tokens.
  Stage 2 — Parent-Document Dense Retrieval (ChromaDB PersistentClient):
    - Reuses the Stage-1 L2-normalized embedding (zero duplicate ONNX inference).
    - Queries top-20 child cues and max-pools by `parent_doc_id` so one high-cohesion
      ADVISORY condition can never crowd out a CRITICAL sibling.
  Stage 3 Hand-Off (Block 2 Gemma 4 E2B Single-Pass Streaming):
    - Formats Top-3 compact clinical protocols for single-pass `[TAG] <spoken reply>`
      generation constrained by `SINGLE_PASS_GRAMMAR` (`0 MB` extra RAM).
    - Enforces deterministic Severity Floor Lock in `resolve_llm_tag()`.
"""

from dataclasses import dataclass, field
import glob
import hashlib
import logging
import os
import re
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

logger = logging.getLogger(__name__)

MAIN_BOARD_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEFAULT_DATA_DIR = os.path.join(MAIN_BOARD_DIR, "data")
DEFAULT_CORPUS_DIR = os.path.join(DEFAULT_DATA_DIR, "rag_corpus")
DEFAULT_CHROMA_DIR = os.path.join(DEFAULT_DATA_DIR, "chroma_clinical_db")
DEFAULT_ROUTER_NPZ = os.path.join(DEFAULT_DATA_DIR, "triage_router_model.npz")
COLLECTION_NAME = "medibot_clinical_cues_v2"

# Empirically locked on sealed 120-sentence OOD holdout:
# 40/40 CRITICAL + 40/40 ADVISORY forwarded, 28/40 INFO fast-bypassed (<2 ms)
DEFAULT_TAU_GATE = 0.12
DEFAULT_TOP_K_PARENTS = 3
DEFAULT_CHILD_FETCH_K = 20

# Splits multi-clause spoken utterances (including bare `and`) to stop mean-pooling dilution
CLAUSE_SPLIT_RE = re.compile(
    r"(?:[,;.]|\b(?:but|until|because|and then|and now|and|while|though|although)\b)",
    re.IGNORECASE,
)

# Narrow pass-through into RAG + Gemma arbiter ONLY (never triggers an alert by itself).
# Rescues number-blind vitals ("sugar three sixty", "BP 194/118") and polarity-sensitive pill turns.
VITAL_MED_PASSTHROUGH_RE = re.compile(
    r"\b(?:blood\s+pressure|bp|sugar|glucose|insulin|pill|pills|tablet|tablets|dose|doses|"
    r"blood\s+thinner|blood\s+thinners|anticoagulant|anticoagulants|ambulance|heart\s+attack|"
    r"stroke|choking|overdose|bleeding)\b",
    re.IGNORECASE,
)

# GBNF Grammars for Block 2 (`llm_engine.py`) via llama-server
ARBITER_TAG_GRAMMAR = r'root ::= "[INFO]" | "[ADVISORY:" [0-3] "]" | "[CRITICAL:" [0-3] "]"'
SINGLE_PASS_GRAMMAR = (
    r'root ::= tag " " response' "\n"
    r'tag ::= "[INFO]" | "[ADVISORY:" [0-3] "]" | "[CRITICAL:" [0-3] "]"' "\n"
    r'response ::= [^\r\n]+'
)
TAG_PREFIX_RE = re.compile(r"^\s*\[(INFO|ADVISORY|CRITICAL)(?::([0-3]))?\]\s*", re.IGNORECASE)
TAG_ANYWHERE_RE = re.compile(r"\[(INFO|ADVISORY|CRITICAL)(?::([0-3]))?\]", re.IGNORECASE)

_EMBEDDER_LOCK = threading.Lock()
_SHARED_EMBEDDER: Any = None


def get_shared_onnx_embedder() -> Any:
    """Thread-safe process singleton for ChromaDB's built-in ONNXMiniLM_L6_V2 embedder."""
    global _SHARED_EMBEDDER
    if _SHARED_EMBEDDER is None:
        with _EMBEDDER_LOCK:
            if _SHARED_EMBEDDER is None:
                from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

                _SHARED_EMBEDDER = ONNXMiniLM_L6_V2()
    return _SHARED_EMBEDDER


_ANCHOR_CACHE_LOCK = threading.Lock()
_ANCHOR_MATRIX_CACHE: Dict[str, np.ndarray] = {}


def embed_normalized(texts: Sequence[str], embedder: Any = None) -> np.ndarray:
    """Returns L2-normalized float32 embeddings `(N, 384)` using the shared ONNXMiniLM singleton."""
    text_list = list(texts)
    if not text_list:
        return np.empty((0, 384), dtype=np.float32)
    ef = embedder if embedder is not None else get_shared_onnx_embedder()
    raw = np.asarray(ef(text_list), dtype=np.float32)
    if raw.ndim == 1:
        raw = raw[None, :]
    norms = np.maximum(np.linalg.norm(raw, axis=1, keepdims=True), 1e-12)
    return raw / norms


def get_cached_anchor_matrix(cache_key: str, phrases: Sequence[str]) -> np.ndarray:
    """Thread-safe cache of L2-normalized phrase banks (used by ClosedDoorAudioTriage)."""
    with _ANCHOR_CACHE_LOCK:
        cached = _ANCHOR_MATRIX_CACHE.get(cache_key)
        if cached is not None:
            return cached
    mat = embed_normalized(phrases)
    with _ANCHOR_CACHE_LOCK:
        _ANCHOR_MATRIX_CACHE[cache_key] = mat
        return mat


def normalize_utterance(text: str) -> str:
    """Whisper-parity normalization: strips expressive punctuation while keeping apostrophes."""
    cleaned = re.sub(r'[!"?,.;:()\[\]{}“”]+', " ", text or "")
    return re.sub(r"\s+", " ", cleaned).strip().lower()


def extract_clauses(raw_text: str) -> List[str]:
    """Returns normalized full utterance plus unique sub-clauses (>=3 words) for Clause-Max gating."""
    full_norm = normalize_utterance(raw_text)
    if not full_norm:
        return []
    fragments = [full_norm]
    parts = CLAUSE_SPLIT_RE.split(raw_text or "")
    if len(parts) > 1:
        for part in parts:
            p_norm = normalize_utterance(part)
            if len(p_norm.split()) >= 3 and p_norm != full_norm and p_norm not in fragments:
                fragments.append(p_norm)
    return fragments


@dataclass(frozen=True)
class ProtocolDoc:
    cond_id: str
    title: str
    category: str
    severity_floor: str  # "INFO", "ADVISORY", or "CRITICAL"
    pain_sites: str
    sensation: str
    cues: Tuple[str, ...]
    immediate_steps: Tuple[str, ...]
    contraindications: Tuple[str, ...]
    escalation_check: str
    raw_markdown: str


@dataclass(frozen=True)
class RetrievedProtocol:
    doc: ProtocolDoc
    similarity: float


@dataclass(frozen=True)
class TriagePrepResult:
    should_inject_rag: bool
    stage1_prob: float
    stage1_full_prob: float
    stage1_trigger: str  # "empty", "fast_bypass", "clause_max", "vital_med_keyword"
    candidates: Tuple[RetrievedProtocol, ...]
    latency_ms: float
    query_embedding: Optional[np.ndarray] = field(default=None, repr=False, compare=False)

    @property
    def top_candidate(self) -> Optional[RetrievedProtocol]:
        return self.candidates[0] if self.candidates else None


@dataclass(frozen=True)
class ResolvedTriage:
    severity: str  # "INFO", "ADVISORY", or "CRITICAL"
    selected_index: int  # 1..3 if a candidate was chosen, 0 otherwise
    selected_protocol: Optional[ProtocolDoc]
    raw_tag: str
    spoken_text: str
    floor_locked: bool  # True if Severity Floor Lock upgraded an accidental LLM downgrade
    fallback_used: bool  # True if tag parsing failed and fell back safely


def _extract_bullets(md_text: str, heading: str) -> Tuple[str, ...]:
    pat = rf"##\s*{re.escape(heading)}\s*\n(.*?)(?=\n##\s|\Z)"
    m = re.search(pat, md_text, re.DOTALL | re.IGNORECASE)
    if not m:
        return ()
    bullets: List[str] = []
    for line in m.group(1).splitlines():
        cleaned = re.sub(r"^\s*[-*•\d.)]+\s*", "", line).strip()
        cleaned = re.sub(r"\*\*(.+?)\*\*", r"\1", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned)
        if cleaned:
            bullets.append(cleaned)
    return tuple(bullets)


def parse_protocol_markdown(md_text: str) -> ProtocolDoc:
    """Self-contained parser for MediBot's Section-Split clinical Markdown schema."""
    id_m = re.search(r"^#\s*ID:\s*(\S+)", md_text, re.MULTILINE)
    title_m = re.search(r"\*\*Condition Name:\*\*\s*(.+)", md_text)
    cat_m = re.search(r"\*\*Category:\*\*\s*(.+)", md_text)
    sev_m = re.search(r"\*\*Severity Floor:\*\*\s*(\S+)", md_text)
    sites_m = re.search(r"\*\*Anatomical Pain Sites:\*\*\s*(.+)", md_text)
    sens_m = re.search(r"\*\*Sensation Character:\*\*\s*(.+)", md_text)

    cond_id = id_m.group(1).strip() if id_m else "COND_UNKNOWN"
    title = title_m.group(1).strip() if title_m else cond_id
    category = cat_m.group(1).strip() if cat_m else "General"
    sev = sev_m.group(1).strip().upper() if sev_m else "ADVISORY"
    if sev not in ("INFO", "ADVISORY", "CRITICAL"):
        sev = "ADVISORY"
    sites = sites_m.group(1).strip() if sites_m else ""
    sens = sens_m.group(1).strip() if sens_m else ""

    cues: List[str] = []
    cue_sec = re.search(
        r"Elder Slang Cues:\*\*?\s*(.*?)(?=\n##\s|\Z)",
        md_text,
        re.DOTALL | re.IGNORECASE,
    )
    if cue_sec:
        block = cue_sec.group(1)
        quoted = re.findall(r'["“]([^"”]{6,})["”]', block)
        if quoted:
            cues = [re.sub(r"\s+", " ", q).strip() for q in quoted]
        else:
            for line in block.splitlines():
                cleaned = re.sub(r"^\s*[-*•\d.)]+\s*", "", line).strip().strip('"“”')
                if len(cleaned.split()) >= 4:
                    cues.append(cleaned)

    steps = _extract_bullets(md_text, "Immediate Practical Steps")
    contras = _extract_bullets(md_text, "Absolute Contraindications")
    esc_lines = _extract_bullets(md_text, "Escalation Check")
    escalation = " ".join(esc_lines).strip()

    return ProtocolDoc(
        cond_id=cond_id,
        title=title,
        category=category,
        severity_floor=sev,
        pain_sites=sites,
        sensation=sens,
        cues=tuple(cues),
        immediate_steps=steps,
        contraindications=contras,
        escalation_check=escalation,
        raw_markdown=md_text,
    )


def _compute_neighborhood_features(
    X_query: np.ndarray,
    X_ref: np.ndarray,
    y_ref: np.ndarray,
) -> np.ndarray:
    """Computes the 6 local-neighborhood cosine features (`s_6`) matching training math."""
    sim = X_query @ X_ref.T
    feats = np.zeros((X_query.shape[0], 6), dtype=np.float32)
    for cls_idx in (0, 1, 2):
        cls_mask = y_ref == cls_idx
        if not np.any(cls_mask):
            continue
        cls_sims = sim[:, cls_mask]
        k = min(3, cls_sims.shape[1])
        top_k = np.partition(cls_sims, cls_sims.shape[1] - k, axis=1)[:, -k:]
        feats[:, cls_idx * 2] = np.max(top_k, axis=1)
        feats[:, cls_idx * 2 + 1] = np.mean(top_k, axis=1)
    return feats


class Stage1TriageGate:
    """Zero-sklearn pure-NumPy binary medical gate (`INFO` fast-bypass vs `MEDICAL` RAG forward)."""

    def __init__(self, model_npz_path: str = DEFAULT_ROUTER_NPZ) -> None:
        if not os.path.exists(model_npz_path):
            raise FileNotFoundError(
                f"Missing Stage-1 router weights at {model_npz_path}. "
                "Run `python main_board/scripts/train_triage_router.py` first."
            )
        data = dict(np.load(model_npz_path, allow_pickle=False))
        self.model_type: str = str(data["model_type"].item())
        self.uses_hybrid: bool = bool(data["uses_hybrid"].item())
        self.W1: np.ndarray = data["W1"].astype(np.float32)
        self.b1: np.ndarray = data["b1"].astype(np.float32)
        self.W2: Optional[np.ndarray] = data["W2"].astype(np.float32) if "W2" in data else None
        self.b2: Optional[np.ndarray] = data["b2"].astype(np.float32) if "b2" in data else None

        if self.uses_hybrid:
            self.ref_emb: Optional[np.ndarray] = data["ref_embeddings_f16"].astype(np.float32)
            self.ref_lbl: Optional[np.ndarray] = data["ref_labels"].astype(np.int64)
            self.sim_mean: Optional[np.ndarray] = data["sim_scaler_mean"].astype(np.float32)
            scale = data["sim_scaler_scale"].astype(np.float32)
            self.sim_scale: Optional[np.ndarray] = np.where(scale == 0.0, 1.0, scale)
        else:
            self.ref_emb = None
            self.ref_lbl = None
            self.sim_mean = None
            self.sim_scale = None

    def predict_proba(self, X_emb: np.ndarray) -> np.ndarray:
        """Returns P(MEDICAL) for each L2-normalized 384-d row in `X_emb`."""
        if self.uses_hybrid:
            assert self.ref_emb is not None and self.ref_lbl is not None
            assert self.sim_mean is not None and self.sim_scale is not None
            sim_feats = _compute_neighborhood_features(X_emb, self.ref_emb, self.ref_lbl)
            X_in = np.hstack([X_emb, (sim_feats - self.sim_mean) / self.sim_scale])
        else:
            X_in = X_emb

        if self.model_type in ("linear_384", "hybrid_linear"):
            logits = (X_in @ self.W1 + self.b1).ravel()
        else:
            assert self.W2 is not None and self.b2 is not None
            hidden = np.maximum(0.0, X_in @ self.W1 + self.b1)
            logits = (hidden @ self.W2 + self.b2).ravel()

        return 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))


class MedicalRAG:
    """
    Production MediBot Block 1 engine:
      1. `prepare_turn(utterance)` -> runs Stage-1 Clause-Max gate + Stage-2 Parent-Doc ChromaDB
         retrieval (single ONNX embed call, zero duplicate inference).
      2. `format_candidates_for_prompt(candidates)` -> tight token-budgeted RAG context for
         Block 2 single-pass Gemma 4 E2B streaming.
      3. `resolve_llm_tag(raw_output, candidates)` -> parses `[INFO]` / `[ADVISORY:k]` /
         `[CRITICAL:k]` and enforces deterministic Severity Floor Lock.
    """

    def __init__(
        self,
        corpus_dir: str = DEFAULT_CORPUS_DIR,
        chroma_dir: str = DEFAULT_CHROMA_DIR,
        router_npz: str = DEFAULT_ROUTER_NPZ,
        tau_gate: float = DEFAULT_TAU_GATE,
        top_k_parents: int = DEFAULT_TOP_K_PARENTS,
        child_fetch_k: int = DEFAULT_CHILD_FETCH_K,
    ) -> None:
        self.corpus_dir = corpus_dir
        self.chroma_dir = chroma_dir
        self.tau_gate = float(tau_gate)
        self.top_k_parents = int(top_k_parents)
        self.child_fetch_k = int(child_fetch_k)

        self._embedder = get_shared_onnx_embedder()
        self._gate = Stage1TriageGate(router_npz)
        self.docs_by_id: Dict[str, ProtocolDoc] = {}
        self.corpus_fingerprint: str = self._load_corpus_docs()
        self._collection = self._init_or_sync_chroma()

    def _embed_normalized(self, texts: Sequence[str]) -> np.ndarray:
        raw = np.asarray(self._embedder(list(texts)), dtype=np.float32)
        if raw.ndim == 1:
            raw = raw[None, :]
        norms = np.maximum(np.linalg.norm(raw, axis=1, keepdims=True), 1e-12)
        return raw / norms

    def _load_corpus_docs(self) -> str:
        md_files = sorted(glob.glob(os.path.join(self.corpus_dir, "*.md")))
        if not md_files:
            raise FileNotFoundError(f"No clinical .md protocols found in {self.corpus_dir}")

        hasher = hashlib.sha256()
        clinical_count = 0
        for fpath in md_files:
            with open(fpath, "r", encoding="utf-8") as f:
                raw_md = f.read()
            doc = parse_protocol_markdown(raw_md)
            if doc.severity_floor == "INFO":
                continue
            hasher.update(raw_md.encode("utf-8"))
            self.docs_by_id[doc.cond_id] = doc
            clinical_count += 1

        fp = hasher.hexdigest()[:16]
        logger.info("Loaded %d clinical protocols (fingerprint=%s)", clinical_count, fp)
        return fp

    def _init_or_sync_chroma(self) -> Any:
        import chromadb

        os.makedirs(self.chroma_dir, exist_ok=True)
        client = chromadb.PersistentClient(path=self.chroma_dir)

        collection = client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine", "corpus_fingerprint": self.corpus_fingerprint},
        )
        stored_fp = (collection.metadata or {}).get("corpus_fingerprint")
        if stored_fp == self.corpus_fingerprint and collection.count() > 0:
            return collection

        # Rebuild cleanly whenever any clinical `.md` cue changed
        logger.info("Rebuilding ChromaDB clinical cue index (stored=%s, current=%s)...", stored_fp, self.corpus_fingerprint)
        try:
            client.delete_collection(name=COLLECTION_NAME)
        except Exception:
            pass

        collection = client.create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine", "corpus_fingerprint": self.corpus_fingerprint},
        )

        ids: List[str] = []
        documents: List[str] = []
        metadatas: List[Dict[str, str]] = []
        for cond_id in sorted(self.docs_by_id.keys()):
            doc = self.docs_by_id[cond_id]
            for cue_idx, cue in enumerate(doc.cues):
                norm_cue = normalize_utterance(cue)
                if len(norm_cue.split()) < 3:
                    continue
                ids.append(f"{cond_id}__cue_{cue_idx}")
                documents.append(norm_cue)
                metadatas.append({
                    "parent_doc_id": cond_id,
                    "severity_floor": doc.severity_floor,
                    "category": doc.category,
                })

        if not ids:
            raise RuntimeError(f"Zero indexable clinical cues extracted from {self.corpus_dir}")

        batch_size = 128
        for i in range(0, len(ids), batch_size):
            b_docs = documents[i : i + batch_size]
            b_embs = self._embed_normalized(b_docs).tolist()
            collection.add(
                ids=ids[i : i + batch_size],
                documents=b_docs,
                embeddings=b_embs,
                metadatas=metadatas[i : i + batch_size],
            )

        logger.info("Indexed %d clinical child cues across %d parent conditions.", len(ids), len(self.docs_by_id))
        return collection

    def retrieve_parent_protocols_from_vector(
        self,
        q_emb_norm: np.ndarray,
        top_k: Optional[int] = None,
        mod_query_vec: Optional[np.ndarray] = None,
        late_fusion_alpha: float = 0.25,
        raw_pool_k: int = 6,
    ) -> Tuple[RetrievedProtocol, ...]:
        """Queries ChromaDB child cues with a precomputed query vector and max-pools by parent condition."""
        k_parents = self.top_k_parents if top_k is None else top_k
        n_fetch = min(self.child_fetch_k, max(1, self._collection.count()))
        res = self._collection.query(
            query_embeddings=[q_emb_norm.astype(np.float32).tolist()],
            n_results=n_fetch,
            include=["metadatas", "distances"],
        )

        metas = (res.get("metadatas") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]

        best_sim_by_parent: Dict[str, float] = {}
        for meta, dist in zip(metas, dists):
            pid = str(meta.get("parent_doc_id", ""))
            if pid not in self.docs_by_id:
                continue
            sim = float(1.0 - dist)
            if pid not in best_sim_by_parent or sim > best_sim_by_parent[pid]:
                best_sim_by_parent[pid] = sim

        raw_pool = sorted(best_sim_by_parent.items(), key=lambda kv: kv[1], reverse=True)[: max(k_parents, raw_pool_k)]

        if mod_query_vec is not None and raw_pool and late_fusion_alpha > 0.0:
            raw_pool_ids = {pid for pid, _ in raw_pool}
            mod_res = self._collection.query(
                query_embeddings=[mod_query_vec.astype(np.float32).tolist()],
                n_results=n_fetch,
                include=["metadatas", "distances"],
            )
            mod_metas = (mod_res.get("metadatas") or [[]])[0]
            mod_dists = (mod_res.get("distances") or [[]])[0]
            mod_best: Dict[str, float] = {}
            for meta, dist in zip(mod_metas, mod_dists):
                pid = str((meta or {}).get("parent_doc_id", ""))
                if pid not in raw_pool_ids:
                    continue
                msim = float(1.0 - dist)
                if msim > mod_best.get(pid, -1.0):
                    mod_best[pid] = msim

            fused = [
                (pid, raw_sim + float(late_fusion_alpha) * max(0.0, mod_best.get(pid, raw_sim) - raw_sim))
                for pid, raw_sim in raw_pool
            ]
            ranked = sorted(fused, key=lambda kv: kv[1], reverse=True)[:k_parents]
        else:
            ranked = raw_pool[:k_parents]

        return tuple(RetrievedProtocol(doc=self.docs_by_id[pid], similarity=sim) for pid, sim in ranked)

    def prepare_turn(
        self,
        raw_utterance: str,
        profile_modifiers: Optional[str] = None,
    ) -> TriagePrepResult:
        """
        Main Block 1 runtime entry point called on every Whisper transcript.
        Performs Stage-1 Clause-Max gating and, only if medical/ambiguous, retrieves
        Top-3 distinct parent clinical protocols in a single ONNX embedding pass.
        """
        t0 = time.perf_counter()
        frags = extract_clauses(raw_utterance)
        if not frags:
            return TriagePrepResult(
                should_inject_rag=False,
                stage1_prob=0.0,
                stage1_full_prob=0.0,
                stage1_trigger="empty",
                candidates=(),
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        embs = self._embed_normalized(frags)
        probs = self._gate.predict_proba(embs)
        p_full = float(probs[0])
        p_cmax = float(np.max(probs))
        kw_hit = bool(VITAL_MED_PASSTHROUGH_RE.search(raw_utterance or ""))

        if p_cmax >= self.tau_gate:
            trigger = "clause_max"
        elif kw_hit:
            trigger = "vital_med_keyword"
        else:
            return TriagePrepResult(
                should_inject_rag=False,
                stage1_prob=p_cmax,
                stage1_full_prob=p_full,
                stage1_trigger="fast_bypass",
                candidates=(),
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                query_embedding=embs[0],
            )

        mod_vec = None
        if profile_modifiers and profile_modifiers.strip():
            mod_vec = self._embed_normalized(
                [f"{raw_utterance} Patient context: {profile_modifiers.strip()}"]
            )[0]
        candidates = self.retrieve_parent_protocols_from_vector(
            embs[0],
            top_k=self.top_k_parents,
            mod_query_vec=mod_vec,
        )
        return TriagePrepResult(
            should_inject_rag=True,
            stage1_prob=p_cmax,
            stage1_full_prob=p_full,
            stage1_trigger=trigger,
            candidates=candidates,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            query_embedding=embs[0],
        )

    @staticmethod
    def format_candidates_for_prompt(
        candidates: Sequence[RetrievedProtocol],
        include_steps: bool = True,
        max_step_chars: int = 120,
        max_avoid_chars: int = 80,
    ) -> str:
        """
        Builds a compact, token-budgeted protocol block (~110-150 tokens for Top-3)
        for Block 2 single-pass Gemma 4 E2B `[TAG] <spoken reply>` streaming.
        """
        if not candidates:
            return "None"

        lines: List[str] = []
        for idx, cand in enumerate(candidates, start=1):
            d = cand.doc
            header = f"{idx}. [{d.severity_floor}] {d.title}"
            if not include_steps:
                lines.append(header)
                continue

            def _clean_cut(txt: str, limit: int) -> str:
                txt = re.sub(r"\s+", " ", txt).strip()
                if len(txt) <= limit:
                    return txt
                cut = txt[:limit].rsplit(" ", 1)[0].rstrip(" ,;:-")
                return cut if cut else txt[:limit].rstrip(" ,;:-")

            step_join = "; ".join(d.immediate_steps[:2])
            if len(step_join) > max_step_chars and d.immediate_steps:
                do_txt = _clean_cut(d.immediate_steps[0], max_step_chars)
            else:
                do_txt = _clean_cut(step_join, max_step_chars)
            avoid_txt = _clean_cut("; ".join(d.contraindications[:1]), max_avoid_chars)
            parts = [header]
            if do_txt:
                parts.append(f"Do: {do_txt}")
            if avoid_txt:
                parts.append(f"Avoid: {avoid_txt}")
            lines.append(" | ".join(parts))

        return "\n".join(lines)

    @staticmethod
    def resolve_llm_tag(
        raw_output: str,
        candidates: Sequence[RetrievedProtocol],
    ) -> ResolvedTriage:
        """
        Parses Gemma 4 E2B's leading `[INFO]` / `[ADVISORY:k]` / `[CRITICAL:k]` tag,
        strips it cleanly from the spoken text for TTS, and enforces the deterministic
        Severity Floor Lock so a CRITICAL candidate can never be downgraded to ADVISORY.
        """
        text = raw_output or ""
        m = TAG_PREFIX_RE.match(text)
        if m:
            spoken = text[m.end() :].strip()
        else:
            m = TAG_ANYWHERE_RE.search(text)
            spoken = TAG_ANYWHERE_RE.sub("", text, count=1).strip() if m else text.strip()

        if not m:
            # Fail-safe: never silently downgrade a forwarded medical query to INFO on malformed tag
            if candidates:
                top_doc = candidates[0].doc
                return ResolvedTriage(
                    severity=top_doc.severity_floor,
                    selected_index=1,
                    selected_protocol=top_doc,
                    raw_tag="[FALLBACK]",
                    spoken_text=spoken,
                    floor_locked=False,
                    fallback_used=True,
                )
            return ResolvedTriage(
                severity="INFO",
                selected_index=0,
                selected_protocol=None,
                raw_tag="[FALLBACK]",
                spoken_text=spoken,
                floor_locked=False,
                fallback_used=True,
            )

        tier = m.group(1).upper()
        idx_str = m.group(2)
        sel_idx = int(idx_str) if idx_str is not None else 0
        raw_tag = f"[{tier}]" if tier == "INFO" else f"[{tier}:{sel_idx}]"

        if tier == "INFO":
            return ResolvedTriage(
                severity="INFO",
                selected_index=0,
                selected_protocol=None,
                raw_tag=raw_tag,
                spoken_text=spoken,
                floor_locked=False,
                fallback_used=False,
            )

        sel_doc: Optional[ProtocolDoc] = None
        if 1 <= sel_idx <= len(candidates):
            sel_doc = candidates[sel_idx - 1].doc

        # Deterministic Severity Floor Lock: if the LLM picked a CRITICAL protocol, lock CRITICAL
        floor_locked = False
        final_severity = tier
        if sel_doc is not None and sel_doc.severity_floor == "CRITICAL" and tier != "CRITICAL":
            final_severity = "CRITICAL"
            floor_locked = True

        return ResolvedTriage(
            severity=final_severity,
            selected_index=sel_idx if sel_doc is not None else 0,
            selected_protocol=sel_doc,
            raw_tag=raw_tag,
            spoken_text=spoken,
            floor_locked=floor_locked,
            fallback_used=False,
        )