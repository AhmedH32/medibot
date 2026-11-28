"""
Subsystem 4 Runtime Voice & RAG Companion Orchestrator (Block 3).

Wires together:
- `WhisperASRClient` + `AudioHalfDuplexController` (echo-gated mic/speaker)
- `MedicalRAG` (Stage-1 Clause-Max gate + Raw-Anchored Late Fusion ChromaDB retrieval)
- `MediBotLLMEngine` (Single-pass GBNF Gemma 4 E2B, Slot-0 KV pinning, early `[TAG]` hook)
- `CompanionMemoryManager` + `MemoryCompressor` (zero double-embedding, write-ahead hygiene)
- Async Producer-Consumer TTS Playback Queue (LLM decodes Clause 2 while Piper plays Clause 1)
- Fail-safe `FALL_LOCK` preemption (never auto-cleared by incoming voice turns; only Master FSM clears)
"""

from dataclasses import dataclass
import logging
import queue
import threading
import time
from typing import Callable, List, Optional
import numpy as np

from .llm_engine import MediBotLLMEngine, TurnResult
from .llm_voice_pipeline import ClosedDoorAudioTriage, DoorTriageState, sanitize_asr_transcript
from .medical_rag import ResolvedTriage, TriagePrepResult
from .memory_compressor import CompressionStats, MemoryCompressor
from .memory_manager import CompanionMemoryManager
from hal.audio import (
    AudioHalfDuplexController,
    PiperTTSClient,
    WhisperASRClient,
    compute_rms_dbfs,
)

logger = logging.getLogger("MediBot.AI.VoiceLoop")


@dataclass(frozen=True)
class VoiceTurnResult:
    transcript: str
    severity: str
    prep: TriagePrepResult
    triage: ResolvedTriage
    spoken_clauses: List[str]
    full_response: str
    preempted: bool
    ttft_tag_ms: float
    ttfa_ms: float
    total_ms: float


class VoiceCompanionLoop:
    def __init__(
        self,
        llm_engine: MediBotLLMEngine,
        memory_manager: CompanionMemoryManager,
        asr_client: Optional[WhisperASRClient] = None,
        tts_client: Optional[PiperTTSClient] = None,
        audio_gate: Optional[AudioHalfDuplexController] = None,
        memory_compressor: Optional[MemoryCompressor] = None,
        on_dialogue_start: Optional[Callable[[], None]] = None,
        on_dialogue_end: Optional[Callable[[], None]] = None,
        on_triage_event: Optional[Callable[[ResolvedTriage, str], None]] = None,
    ) -> None:
        self.llm_engine = llm_engine
        self.rag = llm_engine.rag
        self.memory_manager = memory_manager
        self.asr_client = asr_client or WhisperASRClient()
        self.tts_client = tts_client or PiperTTSClient()
        self.audio_gate = audio_gate or AudioHalfDuplexController()
        self.memory_compressor = memory_compressor or MemoryCompressor(
            memory_manager, llm_engine=llm_engine
        )

        self._on_dialogue_start = on_dialogue_start
        self._on_dialogue_end = on_dialogue_end
        self._on_triage_event = on_triage_event

        self._turn_lock = threading.Lock()
        self._emergency_preempt = threading.Event()

    @property
    def is_emergency_preempted(self) -> bool:
        return self._emergency_preempt.is_set()

    def preempt_for_emergency(self) -> None:
        """
        Called immediately by Subsystem 5 Master FSM on `FALL_LOCK` (or offline vision
        failover) to cancel `llama-server` decode and audio output within milliseconds.
        Stays latched until Master FSM explicitly calls `clear_emergency_preempt()`.
        """
        self._emergency_preempt.set()
        self.llm_engine.abort_active_stream()
        self.tts_client.stop_playback()

    def clear_emergency_preempt(self) -> None:
        """Called ONLY by Master FSM once the fall/emergency incident has cleared."""
        self._emergency_preempt.clear()
        self.tts_client.reset_stop()

    def ensure_kv_prefix_warmed(self) -> bool:
        if self._emergency_preempt.is_set():
            return False
        if not self.memory_manager.needs_kv_cache_rewarm:
            return True
        pinned = self.memory_manager.get_pinned_system_profile_block()
        ok = self.llm_engine.warmup_kv_prefix(pinned)
        if ok:
            self.memory_manager.mark_kv_cache_warmed()
        return ok

    def handle_utterance_text(
        self,
        raw_transcript: str,
        now_ts: Optional[float] = None,
    ) -> Optional[VoiceTurnResult]:
        clean = sanitize_asr_transcript(raw_transcript)
        if not clean or self._emergency_preempt.is_set():
            return None

        ts = time.time() if now_ts is None else float(now_ts)
        t_start = time.perf_counter()

        with self._turn_lock:
            # Re-check after acquiring lock so a queued turn NEVER overrides an active FALL_LOCK
            if self._emergency_preempt.is_set():
                return None

            if self._on_dialogue_start is not None:
                self._on_dialogue_start()

            clause_queue: "queue.Queue[Optional[str]]" = queue.Queue(maxsize=8)
            spoken_clauses: List[str] = []
            ttfa_box: List[float] = []
            triage_fired: List[bool] = [False]

            def _tts_consumer() -> None:
                while True:
                    if self._emergency_preempt.is_set():
                        # Drain any queued clauses so producer cannot stall
                        while True:
                            try:
                                clause_queue.get_nowait()
                            except queue.Empty:
                                break
                        return
                    try:
                        item = clause_queue.get(timeout=0.05)
                    except queue.Empty:
                        continue
                    if item is None:
                        return
                    if self._emergency_preempt.is_set():
                        return
                    if not ttfa_box:
                        ttfa_box.append(round((time.perf_counter() - t_start) * 1000.0, 1))
                    spoken_clauses.append(item)
                    self.tts_client.speak_clause(item)

            def _enqueue_clause(clause: str) -> None:
                while not self._emergency_preempt.is_set():
                    try:
                        clause_queue.put(clause, timeout=0.05)
                        return
                    except queue.Full:
                        continue

            def _on_triage_resolved(resolved: ResolvedTriage) -> None:
                if self._emergency_preempt.is_set() or triage_fired[0]:
                    return
                triage_fired[0] = True
                if resolved.severity in ("ADVISORY", "CRITICAL") and self._on_triage_event is not None:
                    self._on_triage_event(resolved, clean)

            tts_thread = threading.Thread(target=_tts_consumer, name="MediBot-TTS-Consumer", daemon=True)
            turn_res: Optional[TurnResult] = None

            try:
                risk_modifiers = self.memory_manager.get_active_risk_modifiers()
                prep = self.rag.prepare_turn(clean, profile_modifiers=risk_modifiers)

                # Zero double-embedding: reuse Stage-1 query vector for Tier-2 episodic retrieval
                top_memories = self.memory_manager.retrieve_top_episodic_memories(
                    clean, top_k=3, query_embedding=prep.query_embedding
                )
                pinned_profile = self.memory_manager.get_pinned_system_profile_block()

                with self.audio_gate.speaking_context():
                    tts_thread.start()
                    try:
                        turn_res = self.llm_engine.run_turn(
                            raw_utterance=clean,
                            on_triage_resolved=_on_triage_resolved,
                            on_speech_chunk=_enqueue_clause,
                            record_history=False,
                            pinned_profile_block=pinned_profile,
                            top_episodic_memories=top_memories,
                            runtime_digest_note=self.memory_manager.runtime_digest_note,
                            profile_modifiers=risk_modifiers,
                            abort_event=self._emergency_preempt,
                            prep=prep,
                        )
                    finally:
                        # Always signal EOF cleanly to consumer without blocking on preemption
                        while not self._emergency_preempt.is_set():
                            try:
                                clause_queue.put(None, timeout=0.05)
                                break
                            except queue.Full:
                                continue
                        tts_thread.join(timeout=15.0)

                preempted = bool(self._emergency_preempt.is_set() or (turn_res and turn_res.preempted))
                assert turn_res is not None
                severity = turn_res.triage.severity
                mem_category = "health" if severity != "INFO" else "conversation"
                self.memory_manager.record_turn(clean, timestamp=ts, category=mem_category)
                if not preempted:
                    self.memory_manager.mark_kv_cache_warmed()

                total_ms = round((time.perf_counter() - t_start) * 1000.0, 1)
                return VoiceTurnResult(
                    transcript=clean,
                    severity=severity,
                    prep=prep,
                    triage=turn_res.triage,
                    spoken_clauses=spoken_clauses,
                    full_response=" ".join(spoken_clauses),
                    preempted=preempted,
                    ttft_tag_ms=float(turn_res.timings.get("ttft_tag_ms", total_ms)),
                    ttfa_ms=ttfa_box[0] if ttfa_box else total_ms,
                    total_ms=total_ms,
                )
            finally:
                if self._on_dialogue_end is not None:
                    self._on_dialogue_end()

    def handle_audio_utterance(
        self,
        pcm_int16: np.ndarray,
        sample_rate: int = 16000,
        now_ts: Optional[float] = None,
    ) -> Optional[VoiceTurnResult]:
        if self._emergency_preempt.is_set() or not self.audio_gate.should_accept_mic_frame():
            return None
        transcript = self.asr_client.transcribe(pcm_int16, sample_rate=sample_rate)
        if not transcript:
            return None
        return self.handle_utterance_text(transcript, now_ts=now_ts)

    def evaluate_closed_door_audio(
        self,
        pcm_int16: np.ndarray,
        sample_rate: int = 16000,
    ) -> DoorTriageState:
        energy_db = compute_rms_dbfs(pcm_int16)
        transcript = self.asr_client.transcribe(pcm_int16, sample_rate=sample_rate)
        state = ClosedDoorAudioTriage.evaluate_reply(
            transcript,
            audio_energy_db=energy_db,
            llm_engine=self.llm_engine,
        )
        # Rare closed-door call uses cache_prompt=False; mark Slot 0 for idle rewarm
        self.memory_manager.needs_kv_cache_rewarm = True
        return state

    def tick_idle(self, now_ts: Optional[float] = None) -> CompressionStats:
        """Called periodically during patrol/docked idle for Stage A write-ahead hygiene."""
        if self.audio_gate.is_speaking or self._emergency_preempt.is_set():
            return CompressionStats(aborted=True)
        ts = time.time() if now_ts is None else float(now_ts)
        return self.memory_compressor.compress_idle_turns(
            current_time=ts,
            abort_event=self._emergency_preempt,
        )

    def tick_docked_compaction(self, min_batch_size: int = 6) -> CompressionStats:
        """Called ONLY when robot is DOCKED and extended-idle for opt-in Stage B compaction."""
        if self.audio_gate.is_speaking or self._emergency_preempt.is_set():
            return CompressionStats(aborted=True)
        return self.memory_compressor.compact_persisted_when_docked(
            abort_event=self._emergency_preempt,
            min_batch_size=min_batch_size,
        )