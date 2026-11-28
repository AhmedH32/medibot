"""
Voice Pipeline Text & Audio-Triage Utilities for MediBot:
- `sanitize_asr_transcript`: Filters Whisper `tiny.en` / `base.en` silence hallucinations.
- `ClauseStreamSplitter`: Order-aware, decimal/abbreviation-safe clause splitter with
  cross-chunk Gemma 4 thought-channel stripping and incremental `push()`/`flush()` API.
- `ClosedDoorAudioTriage`: Fail-closed contrastive embedding triage for closed-door checks.
"""

from enum import Enum
import re
from typing import Generator, Iterable, List, Optional, Tuple
from typing import Any


class DoorTriageState(Enum):
    CONFIRMED_OK = "CONFIRMED_OK"
    DISTRESS_DETECTED = "DISTRESS_DETECTED"
    NO_RESPONSE = "NO_RESPONSE"


# Known Whisper silence/noise hallucinations that must NEVER trigger replies or enter memory
WHISPER_HALLUCINATION_PHRASES = frozenset({
    "",
    "blank_audio",
    "blank audio",
    "silence",
    "inaudible",
    "music",
    "applause",
    "laughter",
    "thank you",
    "thank you very much",
    "thanks for watching",
    "thank you for watching",
    "please subscribe",
    "subscribe",
    "you",
    "bye",
    "um",
    "uh",
    "hmm",
    "huh",
    "oh",
    "ah",
})

_BRACKET_MARKER_RE = re.compile(r"\[[^\]]*\]|\([^)]*\)")
_NON_ALNUM_SPACE_RE = re.compile(r"[^a-z0-9\s']+")


def sanitize_asr_transcript(transcript: Optional[str]) -> str:
    """Strips Whisper bracket tags and returns '' for known silence hallucinations."""
    if not transcript:
        return ""
    without_markers = _BRACKET_MARKER_RE.sub(" ", transcript).strip()
    norm = _NON_ALNUM_SPACE_RE.sub(" ", without_markers.lower())
    norm = re.sub(r"\s+", " ", norm).strip()
    if norm in WHISPER_HALLUCINATION_PHRASES:
        return ""
    return re.sub(r"\s+", " ", without_markers).strip()


class ClauseStreamSplitter:
    """
    Order-aware, abbreviation/decimal-safe clause splitter with cross-chunk
    Gemma 4 thought-channel stripping (`<|channel>thought ... <channel|>`).
    Supports both streaming `push()`/`flush()` and generator `feed_tokens()`.
    """

    HARD_PUNCT: Tuple[str, ...] = (".", "?", "!", ";", ":", "\n")
    URGENT_ONE_WORD_PUNCT = frozenset({"?", "!"})
    # Title/Latin abbreviations that should not trigger sentence breaks; omits AM/PM so
    # time sentences ("It is 8:15 AM. How are you?") still split cleanly.
    ABBREVIATIONS = frozenset({
        "dr", "mr", "mrs", "ms", "prof", "st", "sr", "jr",
        "vs", "eg", "ie", "etc", "no",
    })
    _THOUGHT_OPEN = "<|channel>thought"
    _THOUGHT_CLOSE = "<channel|>"
    _CONTROL_TAGS = ("<|channel>thought", "<channel|>", "<|think|>", "<turn|>", "<eos>")

    def __init__(self, min_words_soft_comma: int = 4) -> None:
        self.min_words_soft_comma = int(min_words_soft_comma)
        self._buffer = ""
        self._raw_buf = ""
        self._in_thought = False

    def _consume_raw_into_clean_buffer(self, chunk: str, flush: bool = False) -> None:
        if chunk:
            self._raw_buf += chunk

        while self._raw_buf:
            if self._in_thought:
                end_idx = self._raw_buf.find(self._THOUGHT_CLOSE)
                if end_idx != -1:
                    self._raw_buf = self._raw_buf[end_idx + len(self._THOUGHT_CLOSE) :]
                    self._in_thought = False
                    continue
                if flush:
                    self._raw_buf = ""
                else:
                    keep = len(self._THOUGHT_CLOSE) - 1
                    self._raw_buf = self._raw_buf[-keep:]
                break

            for tag in ("<|think|>", "<turn|>", "<eos>"):
                if tag in self._raw_buf:
                    self._raw_buf = self._raw_buf.replace(tag, "")

            open_idx = self._raw_buf.find(self._THOUGHT_OPEN)
            if open_idx != -1:
                self._buffer += self._raw_buf[:open_idx]
                self._raw_buf = self._raw_buf[open_idx + len(self._THOUGHT_OPEN) :]
                self._in_thought = True
                continue

            if not flush:
                lt_idx = self._raw_buf.rfind("<")
                if lt_idx != -1:
                    tail = self._raw_buf[lt_idx:]
                    if any(tag.startswith(tail) for tag in self._CONTROL_TAGS):
                        self._buffer += self._raw_buf[:lt_idx]
                        self._raw_buf = tail
                        break

            self._buffer += self._raw_buf
            self._raw_buf = ""
            break

    def push(self, chunk: str) -> List[str]:
        """Consumes one token/delta and returns any complete clauses ready for TTS."""
        out: List[str] = []
        self._consume_raw_into_clean_buffer(chunk, flush=False)
        while True:
            clause = self._try_extract_clause(final=False)
            if not clause:
                break
            out.append(clause)
        return out

    def flush(self) -> List[str]:
        """Flushes any remaining buffered text at end-of-stream."""
        out: List[str] = []
        self._consume_raw_into_clean_buffer("", flush=True)
        while True:
            clause = self._try_extract_clause(final=True)
            if not clause:
                break
            out.append(clause)
        remainder = self._buffer.strip()
        self._buffer = ""
        if remainder:
            out.append(remainder)
        return out

    def feed_tokens(self, token_stream: Iterable[str]) -> Generator[str, None, None]:
        for tok in token_stream:
            for clause in self.push(tok):
                yield clause
        for clause in self.flush():
            yield clause

    def _is_valid_period(self, idx: int, final: bool) -> bool:
        buf = self._buffer
        if idx + 1 >= len(buf):
            if not final:
                return False
        else:
            nxt = buf[idx + 1]
            if not (nxt.isspace() or nxt in ('"', "'", ")")):
                return False

        # Guard decimals like "1.5"
        if idx > 0 and buf[idx - 1].isdigit() and (idx + 1 < len(buf) and buf[idx + 1].isdigit()):
            return False

        # Guard title/Latin abbreviations like "Dr." or "Mrs."
        prefix = buf[:idx].rstrip()
        last_word = prefix.split()[-1] if prefix.split() else ""
        cleaned_word = re.sub(r"[^a-zA-Z]", "", last_word).lower()
        if cleaned_word in self.ABBREVIATIONS:
            return False

        return True

    def _try_extract_clause(self, final: bool = False) -> Optional[str]:
        if not self._buffer.strip():
            return None

        best_idx: Optional[int] = None
        for i, ch in enumerate(self._buffer):
            if ch not in self.HARD_PUNCT:
                continue
            if ch == "." and not self._is_valid_period(i, final=final):
                continue
            # Guard clock times like "8:15" from splitting on the colon
            if ch == ":" and i > 0 and self._buffer[i - 1].isdigit() and (
                i + 1 < len(self._buffer) and self._buffer[i + 1].isdigit()
            ):
                continue

            candidate = self._buffer[: i + 1].strip()
            min_words = 1 if ch in self.URGENT_ONE_WORD_PUNCT else 2
            if len(candidate.split()) >= min_words:
                best_idx = i
                break

        if best_idx is not None:
            candidate = self._buffer[: best_idx + 1].strip()
            self._buffer = self._buffer[best_idx + 1 :]
            return candidate

        search_start = 0
        while True:
            comma_idx = self._buffer.find(",", search_start)
            if comma_idx == -1:
                break
            followed_by_space = (
                (comma_idx + 1 < len(self._buffer) and self._buffer[comma_idx + 1].isspace())
                or (final and comma_idx + 1 == len(self._buffer))
            )
            if followed_by_space:
                candidate = self._buffer[: comma_idx + 1].strip()
                if len(candidate.split()) >= self.min_words_soft_comma:
                    self._buffer = self._buffer[comma_idx + 1 :]
                    return candidate
            search_start = comma_idx + 1

        return None


class ClosedDoorAudioTriage:
    """
    Zero-regex, fail-closed closed-door bathroom/bedroom audio triage powered by
    1-token GBNF-constrained Gemma 4 E2B (`OK | DISTRESS | UNCLEAR`).
    - Strips Whisper silence hallucinations before classification.
    - Returns `CONFIRMED_OK` ONLY when Gemma 4 explicitly returns `"OK"`.
    - If `llm_engine` is unavailable/offline or returns `"UNCLEAR"`, fails closed
      to `DISTRESS_DETECTED` (when acoustic energy > -18 dBFS) or `NO_RESPONSE`.
    """

    ACOUSTIC_DISTRESS_DBFS: float = -18.0

    @classmethod
    def evaluate_reply(
        cls,
        transcript: Optional[str],
        audio_energy_db: float = -60.0,
        llm_engine: Optional[Any] = None,
    ) -> DoorTriageState:
        clean = sanitize_asr_transcript(transcript)
        if not clean:
            if audio_energy_db > cls.ACOUSTIC_DISTRESS_DBFS:
                return DoorTriageState.DISTRESS_DETECTED
            return DoorTriageState.NO_RESPONSE

        if llm_engine is not None:
            try:
                verdict = str(llm_engine.classify_closed_door(clean)).strip().upper()
                if verdict == "OK":
                    return DoorTriageState.CONFIRMED_OK
                if verdict == "DISTRESS":
                    return DoorTriageState.DISTRESS_DETECTED
            except Exception:
                pass

        if audio_energy_db > cls.ACOUSTIC_DISTRESS_DBFS:
            return DoorTriageState.DISTRESS_DETECTED
        return DoorTriageState.NO_RESPONSE
