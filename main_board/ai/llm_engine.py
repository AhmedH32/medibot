"""
MediBot Block 2 + 3 Runtime: Unified Single-Pass Gemma 4 E2B Streaming & Triage Engine.

Features:
  - Shared static system prompt (+ optional pinned Tier-1 Elder Profile) permanently cached
    in `llama-server` Slot 0 (`id_slot: 0`, `cache_prompt: True`, `enable_thinking: False`).
  - Dynamic per-turn context (`Local time`, `Today's digest`, `Past elder remarks`, and
    Top-3 compact clinical protocols) injected strictly in the user turn (zero KV busting).
  - GBNF grammar-constrained single-pass streaming (`[TAG] <spoken reply>`), banning
    Markdown symbols for clean Piper TTS output.
  - Early `[TAG]` interception (~5-8 tokens) firing `on_triage_resolved()` with Severity
    Floor Lock before sentence 1 completes, followed by `ClauseStreamSplitter` TTS chunks.
  - Thread-safe socket cancellation (`abort_active_stream()`) for immediate `FALL_LOCK`
    preemption, plus injectable HTTP hooks for deterministic offline unit tests.
"""

from collections import deque
from dataclasses import dataclass
from datetime import datetime
import json
import logging
import threading
import time
from typing import Any, Callable, Deque, Dict, Iterator, List, Optional, Sequence, Tuple
import requests

from .llm_voice_pipeline import ClauseStreamSplitter
from .medical_rag import MedicalRAG, ResolvedTriage, TriagePrepResult

logger = logging.getLogger("MediBot.AI.LLMEngine")

DEFAULT_LLAMA_URL = "http://127.0.0.1:8080"

FAST_BYPASS_GRAMMAR = (
    r'root ::= "[INFO] " response' "\n"
    r'response ::= [^\r\n*#]+'
)

VOICE_SINGLE_PASS_GRAMMAR = (
    r'root ::= tag " " response' "\n"
    r'tag ::= "[INFO]" | "[ADVISORY:" [0-3] "]" | "[CRITICAL:" [0-3] "]"' "\n"
    r'response ::= [^\r\n*#]+'
)

WARMUP_GRAMMAR = r'root ::= " "'

CLOSED_DOOR_GRAMMAR = r'root ::= "OK" | "DISTRESS" | "UNCLEAR"'

CLOSED_DOOR_SYSTEM_PROMPT = (
    "You are a geriatric home-care robot checking through a closed bathroom or bedroom door. "
    "Classify the elder's reply into ONE label:\n"
    "- OK : Clear confirmation they are safe, fine, or doing normal routine activity.\n"
    "- DISTRESS : Any sign of pain, fall, slip, weakness, fear, request for help, or negated well-being.\n"
    "- UNCLEAR : Ambiguous reply that neither confirms safety nor reports distress."
)

UNIFIED_SYSTEM_PROMPT = (
    "You are MediBot, a calm, clear voice home-care robot for an 80-year-old elder. "
    "On every turn, output ONE triage tag followed by a single space and 2 to 3 short, plain spoken sentences "
    "(no markdown, no bullet lists, no condition IDs).\n\n"
    "TAG RULES:\n"
    "- [INFO] : Normal everyday chat, safe routine activity, talking about TV/books/other people, "
    "normal vitals (BP under 140/90, blood sugar 70 to 180), or confirming scheduled pills were already taken normally with no symptoms.\n"
    "- [ADVISORY:k] : Mild or non-urgent current symptom, minor cut/burn/bruise/nosebleed, uncertain/missed single pill without overdose symptoms, "
    "or mildly elevated BP (145 to 165 over 90) with no red flags. Set k to best candidate (1-3, or 0 if none fits).\n"
    "- [CRITICAL:k] : Urgent or life-threatening emergency RIGHT NOW: chest pain/pressure/heart attack, ambulance needed, "
    "severe breathing/choking, lip/throat swelling after sting or pill, stroke signs (face/arm/speech/vision), blackout or fall unable to move, "
    "head hit while on blood thinners, heavy bleeding, double/overdose pills with symptoms, severe BP (180/120 or higher with symptoms), "
    "or extreme blood sugar (over 300 with confusion). Treat spoken numbers identically to digits (e.g. 'one ninety-four over one eighteen' = 194/118, 'three sixty' = 360). "
    "If it is clearly CRITICAL and none of the 3 candidates fits, you MUST still output [CRITICAL:0].\n\n"
    "SPEECH RULES:\n"
    "- Speak warmly and directly to the elder in short sentences suitable for text-to-speech.\n"
    "- If [ADVISORY:k] or [CRITICAL:k] matches a candidate, follow its Do and Avoid steps accurately.\n"
    "- On [CRITICAL], give the immediate physical safety step first and reassure them that help is being alerted.\n"
    "- Use ELDER PROFILE details (name, blood thinners, allergies, first-aid kit location, family contact) when relevant.\n"
    "- Treat Past elder remarks as conversational context only, never as confirmed medical facts.\n"
    "- Use the provided Local time when asked the time or day; never invent times, dates, or sensor readings."
)


@dataclass(frozen=True)
class TurnResult:
    utterance: str
    prep: TriagePrepResult
    triage: ResolvedTriage
    spoken_chunks: Tuple[str, ...]
    raw_output: str
    timings: Dict[str, float]
    preempted: bool = False


class MediBotLLMEngine:
    """Block 2 + 3 runtime orchestrator connecting `MedicalRAG` to local `llama-server`."""

    def __init__(
        self,
        rag: Optional[MedicalRAG] = None,
        llama_url: str = DEFAULT_LLAMA_URL,
        max_tokens: int = 130,
        temperature: float = 0.0,
        connect_timeout_s: float = 2.0,
        request_timeout_s: float = 120.0,
        max_history_turns: int = 0,
        min_words_soft_comma: int = 4,
        http_post_fn: Optional[Callable[..., Any]] = None,
        http_get_fn: Optional[Callable[..., Any]] = None,
    ) -> None:
        self.rag = rag if rag is not None else MedicalRAG()
        self.base_url = llama_url.rstrip("/")
        self.chat_url = f"{self.base_url}/v1/chat/completions"
        self.health_url = f"{self.base_url}/health"
        self.max_tokens = int(max_tokens)
        self.temperature = float(temperature)
        self.connect_timeout_s = float(connect_timeout_s)
        self.request_timeout_s = float(request_timeout_s)
        self.max_history_turns = int(max_history_turns)
        self.min_words_soft_comma = int(min_words_soft_comma)

        self._history: Deque[Tuple[str, str]] = deque(maxlen=max(0, self.max_history_turns))
        self._session: Optional[requests.Session] = (
            None if (http_post_fn is not None or http_get_fn is not None) else requests.Session()
        )
        self._http_post = http_post_fn or self._session.post  # type: ignore[union-attr]
        self._http_get = http_get_fn or self._session.get  # type: ignore[union-attr]

        self._active_lock = threading.Lock()
        self._active_abort: Optional[threading.Event] = None
        self._active_response: Optional[Any] = None

    def close(self) -> None:
        self.abort_active_stream()
        if self._session is not None:
            self._session.close()
            self._session = None

    def check_health(self, timeout_s: float = 3.0) -> bool:
        try:
            resp = self._http_get(self.health_url, timeout=(self.connect_timeout_s, timeout_s))
            if int(getattr(resp, "status_code", 500)) != 200:
                return False
            try:
                body = resp.json()
                if isinstance(body, dict) and "status" in body:
                    return body["status"] == "ok"
            except Exception:
                pass
            return True
        except Exception:
            return False

    def reset_history(self) -> None:
        self._history.clear()

    def abort_active_stream(self) -> None:
        """
        Immediately cancels any in-flight generation and closes the underlying HTTP socket
        so `llama-server` stops decoding on the Pi 5 CPU within milliseconds.
        """
        with self._active_lock:
            if self._active_abort is not None:
                self._active_abort.set()
            resp = self._active_response
            self._active_response = None
        if resp is not None:
            try:
                resp.close()
            except Exception:
                pass

    @staticmethod
    def build_system_prompt(pinned_profile_block: Optional[str] = None) -> str:
        if pinned_profile_block and pinned_profile_block.strip():
            return f"{UNIFIED_SYSTEM_PROMPT}\n\nELDER PROFILE:\n{pinned_profile_block.strip()}"
        return UNIFIED_SYSTEM_PROMPT

    def warmup_kv_prefix(self, pinned_profile_block: Optional[str] = None) -> bool:
        """
        Pre-fills Slot 0 KV cache with `[UNIFIED_SYSTEM_PROMPT + Tier-1 Profile]` using a
        1-token grammar-constrained no-op so the next voice turn pays zero system prefill.
        """
        payload: Dict[str, Any] = {
            "model": "gemma",
            "id_slot": 0,
            "messages": [
                {"role": "system", "content": self.build_system_prompt(pinned_profile_block)},
                {"role": "user", "content": "Warmup."},
            ],
            "max_tokens": 1,
            "temperature": 0.0,
            "stream": False,
            "cache_prompt": True,
            "grammar": WARMUP_GRAMMAR,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        try:
            resp = self._http_post(
                self.chat_url,
                json=payload,
                timeout=(self.connect_timeout_s, self.request_timeout_s),
            )
            resp.raise_for_status()
            return True
        except Exception as e:
            logger.warning("Slot-0 KV-cache warmup failed: %s", e)
            return False

    def build_messages(
        self,
        raw_utterance: str,
        prep: TriagePrepResult,
        pinned_profile_block: Optional[str] = None,
        top_episodic_memories: Optional[Sequence[str]] = None,
        runtime_digest_note: Optional[str] = None,
        profile_modifiers: Optional[str] = None,
        now_dt: Optional[datetime] = None,
    ) -> List[Dict[str, str]]:
        messages: List[Dict[str, str]] = [
            {"role": "system", "content": self.build_system_prompt(pinned_profile_block)}
        ]

        for prev_user, prev_assistant in self._history:
            messages.append({"role": "user", "content": f'Elder said: "{prev_user}"'})
            messages.append({"role": "assistant", "content": prev_assistant})

        dt = now_dt if now_dt is not None else datetime.now()
        now_str = dt.strftime("%A %I:%M %p").lstrip("0")
        user_lines: List[str] = [f"Local time: {now_str}"]

        if runtime_digest_note and runtime_digest_note.strip():
            user_lines.append(f"Today's digest: {runtime_digest_note.strip()}")
        if top_episodic_memories:
            joined = " | ".join(m.strip() for m in top_episodic_memories[:3] if m and m.strip())
            if joined:
                user_lines.append(f"Past elder remarks (unverified): {joined}")

        if prep.should_inject_rag and profile_modifiers and profile_modifiers.strip():
            user_lines.append(f"Patient risk factors: {profile_modifiers.strip()}")
        user_lines.append(f'Elder said: "{raw_utterance}"')
        if prep.should_inject_rag and prep.candidates:
            cand_block = self.rag.format_candidates_for_prompt(prep.candidates, include_steps=True)
            user_lines.append(f"Candidates:\n{cand_block}")
        else:
            user_lines.append("Candidates: None")

        messages.append({"role": "user", "content": "\n".join(user_lines)})
        return messages

    def _stream_sse_deltas(
        self,
        payload: Dict[str, Any],
        abort_event: Optional[threading.Event] = None,
    ) -> Iterator[Tuple[Optional[str], Optional[Dict[str, Any]]]]:
        """Yields `(token_delta, final_timings_or_none)` from llama-server SSE stream."""
        local_abort = abort_event if abort_event is not None else threading.Event()
        if local_abort.is_set():
            return

        resp = self._http_post(
            self.chat_url,
            json=payload,
            stream=True,
            timeout=(self.connect_timeout_s, self.request_timeout_s),
        )
        if int(getattr(resp, "status_code", 200)) != 200:
            body_txt = getattr(resp, "text", "")[:240]
            try:
                resp.close()
            except Exception:
                pass
            raise RuntimeError(f"llama-server HTTP {resp.status_code}: {body_txt}")

        with self._active_lock:
            self._active_abort = local_abort
            self._active_response = resp

        try:
            for raw_line in resp.iter_lines(decode_unicode=True):
                if local_abort.is_set():
                    break
                if not raw_line:
                    continue
                line = raw_line.strip()
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    chunk = json.loads(data_str)
                except json.JSONDecodeError:
                    continue

                timings = chunk.get("timings")
                choices = chunk.get("choices") or []
                delta_text = None
                if choices:
                    delta_text = choices[0].get("delta", {}).get("content")
                if delta_text or timings:
                    yield delta_text, timings
        except Exception:
            # Socket closure from `abort_active_stream()` raises on the blocked reader thread
            if local_abort.is_set():
                return
            raise
        finally:
            with self._active_lock:
                if self._active_response is resp:
                    self._active_response = None
                if self._active_abort is local_abort:
                    self._active_abort = None
            try:
                resp.close()
            except Exception:
                pass

    def stream_slot1_text(
        self,
        system_prompt: str,
        user_prompt: str,
        grammar: Optional[str] = None,
        max_tokens: int = 160,
        temperature: float = 0.0,
        abort_event: Optional[threading.Event] = None,
    ) -> Tuple[str, bool]:
        """
        Optional docked background generation strictly isolated to `id_slot: 1`
        (`cache_prompt: False`, reasoning OFF) so Slot 0's live companion prefix is untouched.
        Returns `(full_text, was_aborted)`.
        """
        local_abort = abort_event if abort_event is not None else threading.Event()
        if local_abort.is_set():
            return "", True

        payload: Dict[str, Any] = {
            "model": "gemma",
            "id_slot": 1,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "stream": True,
            "cache_prompt": False,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if grammar:
            payload["grammar"] = grammar

        parts: List[str] = []
        for delta, _ in self._stream_sse_deltas(payload, abort_event=local_abort):
            if local_abort.is_set():
                return "".join(parts), True
            if delta:
                parts.append(delta)
        return "".join(parts).strip(), local_abort.is_set()

    def classify_closed_door(self, clean_transcript: str) -> str:
        """Zero-regex 1-token GBNF classification (`OK` | `DISTRESS` | `UNCLEAR`)."""
        payload: Dict[str, Any] = {
            "model": "gemma",
            "messages": [
                {"role": "system", "content": CLOSED_DOOR_SYSTEM_PROMPT},
                {"role": "user", "content": f'Elder replied: "{clean_transcript}"'},
            ],
            "max_tokens": 4,
            "temperature": 0.0,
            "stream": False,
            "cache_prompt": False,
            "grammar": CLOSED_DOOR_GRAMMAR,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        resp = self._http_post(
            self.chat_url,
            json=payload,
            timeout=(self.connect_timeout_s, 15.0),
        )
        resp.raise_for_status()
        body = resp.json()
        choices = body.get("choices") or []
        if not choices:
            return "UNCLEAR"
        return str(choices[0].get("message", {}).get("content", "UNCLEAR")).strip().upper()

    def run_turn(
        self,
        raw_utterance: str,
        on_triage_resolved: Optional[Callable[[ResolvedTriage], None]] = None,
        on_speech_chunk: Optional[Callable[[str], None]] = None,
        record_history: bool = True,
        pinned_profile_block: Optional[str] = None,
        top_episodic_memories: Optional[Sequence[str]] = None,
        runtime_digest_note: Optional[str] = None,
        profile_modifiers: Optional[str] = None,
        abort_event: Optional[threading.Event] = None,
        prep: Optional[TriagePrepResult] = None,
        now_dt: Optional[datetime] = None,
    ) -> TurnResult:
        """
        Full Block 1 + Block 2 turn execution with early `[TAG]` interception,
        `ClauseStreamSplitter` TTS chunking, and immediate `abort_event` preemption.
        """
        t_start = time.perf_counter()
        local_abort = abort_event if abort_event is not None else threading.Event()

        prep_res = prep if prep is not None else self.rag.prepare_turn(raw_utterance, profile_modifiers=profile_modifiers)
        messages = self.build_messages(
            raw_utterance=raw_utterance,
            prep=prep_res,
            pinned_profile_block=pinned_profile_block,
            top_episodic_memories=top_episodic_memories,
            runtime_digest_note=runtime_digest_note,
            profile_modifiers=profile_modifiers,
            now_dt=now_dt,
        )
        grammar = VOICE_SINGLE_PASS_GRAMMAR if prep_res.should_inject_rag else FAST_BYPASS_GRAMMAR

        payload: Dict[str, Any] = {
            "model": "gemma",
            "id_slot": 0,
            "messages": messages,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "stream": True,
            "cache_prompt": True,
            "grammar": grammar,
            "chat_template_kwargs": {"enable_thinking": False},
            "timings_per_token": False,
        }

        raw_accum: List[str] = []
        tag_buffer = ""
        tag_resolved: Optional[ResolvedTriage] = None
        splitter = ClauseStreamSplitter(min_words_soft_comma=self.min_words_soft_comma)
        emitted_chunks: List[str] = []

        t_tag_ms: Optional[float] = None
        t_first_chunk_ms: Optional[float] = None
        server_timings: Dict[str, Any] = {}

        def _emit_clauses(clauses: List[str]) -> None:
            nonlocal t_first_chunk_ms
            for clean_c in clauses:
                if local_abort.is_set():
                    return
                if t_first_chunk_ms is None:
                    t_first_chunk_ms = (time.perf_counter() - t_start) * 1000.0
                emitted_chunks.append(clean_c)
                if on_speech_chunk is not None:
                    on_speech_chunk(clean_c)

        for delta, timings in self._stream_sse_deltas(payload, abort_event=local_abort):
            if timings:
                server_timings = timings
            if local_abort.is_set():
                break
            if not delta:
                continue

            raw_accum.append(delta)

            if tag_resolved is None:
                tag_buffer += delta
                if "]" in tag_buffer or len(tag_buffer) >= 24:
                    close_pos = tag_buffer.find("]")
                    if close_pos != -1:
                        prefix_part = tag_buffer[: close_pos + 1]
                        remainder = tag_buffer[close_pos + 1 :].lstrip()
                    else:
                        prefix_part = tag_buffer
                        remainder = ""

                    tag_resolved = self.rag.resolve_llm_tag(prefix_part, prep_res.candidates)
                    t_tag_ms = (time.perf_counter() - t_start) * 1000.0
                    if on_triage_resolved is not None and not local_abort.is_set():
                        on_triage_resolved(tag_resolved)
                    if remainder:
                        _emit_clauses(splitter.push(remainder))
                continue

            _emit_clauses(splitter.push(delta))

        preempted = local_abort.is_set()
        full_raw = "".join(raw_accum).strip()

        if tag_resolved is None:
            tag_resolved = self.rag.resolve_llm_tag(full_raw, prep_res.candidates)
            t_tag_ms = (time.perf_counter() - t_start) * 1000.0
            if on_triage_resolved is not None and not preempted:
                on_triage_resolved(tag_resolved)
            if tag_resolved.spoken_text and not preempted:
                _emit_clauses(splitter.push(tag_resolved.spoken_text))

        if not preempted:
            _emit_clauses(splitter.flush())

        full_spoken = " ".join(emitted_chunks).strip()
        final_triage = ResolvedTriage(
            severity=tag_resolved.severity,
            selected_index=tag_resolved.selected_index,
            selected_protocol=tag_resolved.selected_protocol,
            raw_tag=tag_resolved.raw_tag,
            spoken_text=full_spoken,
            floor_locked=tag_resolved.floor_locked,
            fallback_used=tag_resolved.fallback_used,
        )

        if record_history and not preempted and self.max_history_turns > 0 and full_spoken:
            self._history.append((raw_utterance, f"{final_triage.raw_tag} {full_spoken}"))

        total_ms = (time.perf_counter() - t_start) * 1000.0
        timings_out = {
            "rag_ms": round(prep_res.latency_ms, 2),
            "ttft_tag_ms": round(t_tag_ms or total_ms, 1),
            "ttfa_chunk1_ms": round(t_first_chunk_ms or total_ms, 1),
            "total_ms": round(total_ms, 1),
            "cache_n": float(server_timings.get("cache_n", 0)),
            "prompt_n": float(server_timings.get("prompt_n", 0)),
            "predicted_n": float(server_timings.get("predicted_n", 0)),
        }

        return TurnResult(
            utterance=raw_utterance,
            prep=prep_res,
            triage=final_triage,
            spoken_chunks=tuple(emitted_chunks),
            raw_output=full_raw,
            timings=timings_out,
            preempted=preempted,
        )