"""
MediBot Block 2 Runtime: Unified Single-Pass Gemma 4 E2B Streaming & Triage Engine.

Connects Block 1 (`MedicalRAG`) to local `llama-server` (`-np 1`, `--reasoning off`) using:
  - One shared static system prompt across both INFO fast-bypass and RAG-forwarded turns
    so Slot 0 keeps the system prompt permanently pinned in KV cache (zero re-prefill).
  - GBNF grammar-constrained single-pass streaming (`[TAG] <spoken reply>`), banning
    Markdown symbols (`*`, `#`, newlines) for clean Piper TTS synthesis.
  - Early `[TAG]` interception (~5-8 tokens) firing `on_triage_resolved()` immediately
    (with deterministic Severity Floor Lock) before sentence 1 completes.
  - Sentence-boundary chunking (`on_speech_chunk()`) so Piper TTS begins speaking
    sentence 1 while Gemma 4 E2B decodes sentence 2.
"""

from collections import deque
from dataclasses import dataclass
from datetime import datetime
import json
import logging
import re
import time
from typing import Any, Callable, Deque, Dict, Iterator, List, Optional, Tuple
import requests

from main_board.ai.medical_rag import (
    MedicalRAG,
    ResolvedTriage,
    SINGLE_PASS_GRAMMAR,
    TriagePrepResult,
)

logger = logging.getLogger(__name__)

DEFAULT_LLAMA_URL = "http://127.0.0.1:8080"

# Locked grammar for Stage-1 fast-bypass turns (reuses the exact same cached system prompt)
FAST_BYPASS_GRAMMAR = (
    r'root ::= "[INFO] " response' "\n"
    r'response ::= [^\r\n*#]+'
)

# Single-pass RAG grammar banning Markdown/newlines for clean voice synthesis
VOICE_SINGLE_PASS_GRAMMAR = (
    r'root ::= tag " " response' "\n"
    r'tag ::= "[INFO]" | "[ADVISORY:" [0-3] "]" | "[CRITICAL:" [0-3] "]"' "\n"
    r'response ::= [^\r\n*#]+'
)

# Shared static system prompt (pinned in llama-server Slot 0 KV cache across all turns)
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
    "- Use the provided Local time when asked the time or day; never invent times, dates, or sensor readings."
)

# Sentence-boundary split (avoids splitting common abbreviations like "Dr." or decimals like "98.6")
SENTENCE_END_RE = re.compile(r"(?<!\bDr)(?<!\bMr)(?<!\bMrs)(?<!\bMs)(?<=[.!?])\s+")


@dataclass(frozen=True)
class TurnResult:
    utterance: str
    prep: TriagePrepResult
    triage: ResolvedTriage
    spoken_chunks: Tuple[str, ...]
    raw_output: str
    timings: Dict[str, float]


class MediBotLLMEngine:
    """Block 2 runtime orchestrator connecting `MedicalRAG` to local `llama-server`."""

    def __init__(
        self,
        rag: Optional[MedicalRAG] = None,
        llama_url: str = DEFAULT_LLAMA_URL,
        max_tokens: int = 130,
        temperature: float = 0.0,
        request_timeout_s: float = 120.0,
        max_history_turns: int = 0,
    ) -> None:
        self.rag = rag if rag is not None else MedicalRAG()
        self.base_url = llama_url.rstrip("/")
        self.chat_url = f"{self.base_url}/v1/chat/completions"
        self.health_url = f"{self.base_url}/health"
        self.max_tokens = int(max_tokens)
        self.temperature = float(temperature)
        self.request_timeout_s = float(request_timeout_s)
        self.max_history_turns = int(max_history_turns)
        self._history: Deque[Tuple[str, str]] = deque(maxlen=max(0, self.max_history_turns))
        self._session = requests.Session()

    def check_health(self, timeout_s: float = 5.0) -> bool:
        resp = self._session.get(self.health_url, timeout=timeout_s)
        resp.raise_for_status()
        return resp.json().get("status") == "ok"

    def reset_history(self) -> None:
        self._history.clear()

    def build_messages(self, raw_utterance: str, prep: TriagePrepResult) -> List[Dict[str, str]]:
        messages: List[Dict[str, str]] = [{"role": "system", "content": UNIFIED_SYSTEM_PROMPT}]

        # Optional short rolling history (keeps only clean spoken turns, never stale RAG blocks)
        for prev_user, prev_assistant in self._history:
            messages.append({"role": "user", "content": f'Elder said: "{prev_user}"'})
            messages.append({"role": "assistant", "content": prev_assistant})

        now_str = datetime.now().strftime("%A %I:%M %p").lstrip("0")
        if prep.should_inject_rag and prep.candidates:
            cand_block = self.rag.format_candidates_for_prompt(prep.candidates, include_steps=True)
            user_content = f'Local time: {now_str}\nElder said: "{raw_utterance}"\nCandidates:\n{cand_block}'
        else:
            user_content = f'Local time: {now_str}\nElder said: "{raw_utterance}"\nCandidates: None'

        messages.append({"role": "user", "content": user_content})
        return messages

    def _stream_sse_deltas(
        self,
        payload: Dict[str, Any],
    ) -> Iterator[Tuple[Optional[str], Optional[Dict[str, Any]]]]:
        """Yields `(token_delta, final_timings_or_none)` from llama-server SSE stream."""
        with self._session.post(
            self.chat_url,
            json=payload,
            stream=True,
            timeout=self.request_timeout_s,
        ) as resp:
            if resp.status_code != 200:
                raise RuntimeError(f"llama-server HTTP {resp.status_code}: {resp.text[:240]}")

            for raw_line in resp.iter_lines(decode_unicode=True):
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

    def run_turn(
        self,
        raw_utterance: str,
        on_triage_resolved: Optional[Callable[[ResolvedTriage], None]] = None,
        on_speech_chunk: Optional[Callable[[str], None]] = None,
        record_history: bool = True,
    ) -> TurnResult:
        """
        Full Block 1 + Block 2 turn execution with early `[TAG]` interception and
        sentence-boundary TTS streaming.
        """
        t_start = time.perf_counter()
        prep = self.rag.prepare_turn(raw_utterance)
        messages = self.build_messages(raw_utterance, prep)
        grammar = VOICE_SINGLE_PASS_GRAMMAR if prep.should_inject_rag else FAST_BYPASS_GRAMMAR

        payload: Dict[str, Any] = {
            "model": "gemma",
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
        speech_buffer = ""
        emitted_chunks: List[str] = []

        t_tag_ms: Optional[float] = None
        t_first_chunk_ms: Optional[float] = None
        server_timings: Dict[str, Any] = {}

        for delta, timings in self._stream_sse_deltas(payload):
            if timings:
                server_timings = timings
            if not delta:
                continue

            raw_accum.append(delta)

            if tag_resolved is None:
                tag_buffer += delta
                # Wait until closing `]` + space, or safety cap at 24 chars
                if "]" in tag_buffer or len(tag_buffer) >= 24:
                    close_pos = tag_buffer.find("]")
                    if close_pos != -1:
                        prefix_part = tag_buffer[: close_pos + 1]
                        remainder = tag_buffer[close_pos + 1 :].lstrip()
                    else:
                        prefix_part = tag_buffer
                        remainder = ""

                    tag_resolved = self.rag.resolve_llm_tag(prefix_part, prep.candidates)
                    t_tag_ms = (time.perf_counter() - t_start) * 1000.0
                    if on_triage_resolved is not None:
                        on_triage_resolved(tag_resolved)
                    speech_buffer = remainder
                continue

            speech_buffer += delta
            parts = SENTENCE_END_RE.split(speech_buffer)
            if len(parts) > 1:
                for complete_sent in parts[:-1]:
                    clean_s = complete_sent.strip()
                    if clean_s:
                        if t_first_chunk_ms is None:
                            t_first_chunk_ms = (time.perf_counter() - t_start) * 1000.0
                        emitted_chunks.append(clean_s)
                        if on_speech_chunk is not None:
                            on_speech_chunk(clean_s)
                speech_buffer = parts[-1]

        full_raw = "".join(raw_accum).strip()

        # Finalize if stream ended before `]` or with trailing speech text
        if tag_resolved is None:
            tag_resolved = self.rag.resolve_llm_tag(full_raw, prep.candidates)
            t_tag_ms = (time.perf_counter() - t_start) * 1000.0
            if on_triage_resolved is not None:
                on_triage_resolved(tag_resolved)
            speech_buffer = tag_resolved.spoken_text

        tail = speech_buffer.strip()
        if tail:
            if t_first_chunk_ms is None:
                t_first_chunk_ms = (time.perf_counter() - t_start) * 1000.0
            emitted_chunks.append(tail)
            if on_speech_chunk is not None:
                on_speech_chunk(tail)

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

        if record_history and self.max_history_turns > 0 and full_spoken:
            self._history.append((raw_utterance, f"{final_triage.raw_tag} {full_spoken}"))

        total_ms = (time.perf_counter() - t_start) * 1000.0
        timings_out = {
            "rag_ms": round(prep.latency_ms, 2),
            "ttft_tag_ms": round(t_tag_ms or total_ms, 1),
            "ttfa_chunk1_ms": round(t_first_chunk_ms or total_ms, 1),
            "total_ms": round(total_ms, 1),
            "cache_n": float(server_timings.get("cache_n", 0)),
            "prompt_n": float(server_timings.get("prompt_n", 0)),
            "predicted_n": float(server_timings.get("predicted_n", 0)),
        }

        return TurnResult(
            utterance=raw_utterance,
            prep=prep,
            triage=final_triage,
            spoken_chunks=tuple(emitted_chunks),
            raw_output=full_raw,
            timings=timings_out,
        )