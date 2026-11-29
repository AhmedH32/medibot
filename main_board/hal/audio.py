"""
Hardware Abstraction Layer for MediBot Subsystem 4 Audio:
- `compute_rms_dbfs`: Calibrated acoustic loudness in dBFS (-96.0 silence to 0.0 full scale).
- `AudioHalfDuplexController`: Gates mic/VAD during Piper TTS playback + echo decay tail.
- `MicrophoneVADCapture`: 16 kHz mono int16 live capture using `sounddevice.InputStream`
  with adaptive ambient noise-floor tracking, 300 ms pre-roll ring buffer, and silence
  hang-time endpointing (zero C-extension VAD dependencies).
- `WhisperASRClient`: Supports `faster_whisper` (in-process CTranslate2 INT8, zero disk I/O),
  `server` (`whisper-server` HTTP), `cli` (`whisper-cli`), and injectable `transcribe_fn`.
- `PiperTTSClient`: Persistent in-process `PiperVoice` (`onnxruntime`) with instant
  `stop_playback()` preemption, `ignore_stop` priority announcements, and defensive
  `piper-tts` 1.3+/1.8+ chunk decoding.
"""

from collections import deque
from contextlib import contextmanager
import io
import logging
import math
import os
import queue
import subprocess
import tempfile
import threading
import time
from typing import Any, Callable, Deque, Iterator, List, Optional, Union
import wave
import numpy as np
import requests

from ai.llm_voice_pipeline import sanitize_asr_transcript

logger = logging.getLogger("MediBot.HAL.Audio")


def compute_rms_dbfs(pcm_int16: np.ndarray) -> float:
    """Returns calibrated RMS loudness in dBFS (`-96.0` for digital silence, `0.0` full scale)."""
    if pcm_int16 is None or pcm_int16.size == 0:
        return -96.0
    arr = np.asarray(pcm_int16, dtype=np.float64)
    rms = float(np.sqrt(np.mean(arr * arr)))
    if rms <= 1e-9:
        return -96.0
    return round(20.0 * math.log10(rms / 32768.0), 2)


def pcm_int16_to_wav_bytes(pcm_int16: np.ndarray, sample_rate: int = 16000) -> bytes:
    arr = np.asarray(pcm_int16, dtype=np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(arr.tobytes())
    return buf.getvalue()


class AudioHalfDuplexController:
    """
    Prevents self-triggering echo loops by muting mic/VAD capture while Piper TTS is
    speaking plus a configurable room acoustic decay tail (`post_tts_tail_s`).
    """

    def __init__(self, post_tts_tail_s: float = 0.25) -> None:
        self.post_tts_tail_s = float(post_tts_tail_s)
        self._lock = threading.Lock()
        self._speaking = False
        self._last_spoke_end_mono: float = 0.0

    @property
    def is_speaking(self) -> bool:
        with self._lock:
            return self._speaking

    def begin_speaking(self) -> None:
        with self._lock:
            self._speaking = True

    def end_speaking(self) -> None:
        with self._lock:
            self._speaking = False
            self._last_spoke_end_mono = time.monotonic()

    @contextmanager
    def speaking_context(self) -> Iterator[None]:
        self.begin_speaking()
        try:
            yield
        finally:
            self.end_speaking()

    def should_accept_mic_frame(self, now_mono: Optional[float] = None) -> bool:
        now = time.monotonic() if now_mono is None else now_mono
        with self._lock:
            if self._speaking:
                return False
            if self._last_spoke_end_mono > 0.0 and (now - self._last_spoke_end_mono) < self.post_tts_tail_s:
                return False
            return True


class MicrophoneVADCapture:
    """
    Live 16 kHz mono int16 microphone capture with adaptive ambient-noise RMS VAD.
    - Captures 30 ms frames (`480` samples at 16 kHz) via `sounddevice.InputStream`.
    - Maintains a 300 ms pre-roll ring buffer so the first syllable is never clipped.
    - Respects `AudioHalfDuplexController` so MediBot never records its own TTS output.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        frame_ms: int = 30,
        input_device: Optional[Union[int, str]] = None,
        audio_gate: Optional[AudioHalfDuplexController] = None,
        min_speech_dbfs: float = -36.0,
        speech_margin_db: float = 10.0,
        silence_hang_s: float = 0.85,
        min_speech_s: float = 0.30,
        max_utterance_s: float = 15.0,
        pre_roll_ms: int = 300,
    ) -> None:
        self.sample_rate = int(sample_rate)
        self.frame_ms = int(frame_ms)
        self.frame_samples = int(self.sample_rate * self.frame_ms / 1000)
        self.input_device = input_device
        self.audio_gate = audio_gate
        self.min_speech_dbfs = float(min_speech_dbfs)
        self.speech_margin_db = float(speech_margin_db)
        self.silence_hang_frames = max(1, int(round(silence_hang_s * 1000.0 / frame_ms)))
        self.min_speech_frames = max(1, int(round(min_speech_s * 1000.0 / frame_ms)))
        self.max_utterance_frames = max(10, int(round(max_utterance_s * 1000.0 / frame_ms)))
        self.pre_roll_frames = max(1, int(round(pre_roll_ms / frame_ms)))

        self._ambient_dbfs: float = -55.0
        self._calibrated_frames: int = 0
        self._pre_roll: Deque[np.ndarray] = deque(maxlen=self.pre_roll_frames)
        self._speech_chunks: List[np.ndarray] = []
        self._in_speech: bool = False
        self._speech_frames: int = 0
        self._silence_frames: int = 0

    @property
    def current_threshold_dbfs(self) -> float:
        return max(self.min_speech_dbfs, self._ambient_dbfs + self.speech_margin_db)

    def reset_utterance_state(self) -> None:
        self._pre_roll.clear()
        self._speech_chunks.clear()
        self._in_speech = False
        self._speech_frames = 0
        self._silence_frames = 0

    def process_frame(self, frame_int16: np.ndarray) -> Optional[np.ndarray]:
        """
        Pure-NumPy state machine step (directly unit-testable without a microphone).
        Returns a complete int16 utterance array once speech starts and silence hangs
        for `silence_hang_s` (or hits `max_utterance_s`), otherwise returns `None`.
        """
        if self.audio_gate is not None and not self.audio_gate.should_accept_mic_frame():
            if self._in_speech:
                self.reset_utterance_state()
            return None

        frame = np.asarray(frame_int16, dtype=np.int16).ravel()
        db = compute_rms_dbfs(frame)

        if not self._in_speech:
            # Fast calibration over first ~0.5s, then gentle EMA tracking of room noise
            if self._calibrated_frames < 16:
                self._ambient_dbfs = (
                    db if self._calibrated_frames == 0 else (0.7 * self._ambient_dbfs + 0.3 * db)
                )
                self._calibrated_frames += 1
            elif db < self.current_threshold_dbfs:
                self._ambient_dbfs = 0.96 * self._ambient_dbfs + 0.04 * db

            self._pre_roll.append(frame.copy())
            if db >= self.current_threshold_dbfs:
                self._in_speech = True
                self._speech_chunks = list(self._pre_roll)
                self._speech_frames = 1
                self._silence_frames = 0
            return None

        # Inside active speech
        self._speech_chunks.append(frame.copy())
        if db >= (self.current_threshold_dbfs - 3.0):
            self._speech_frames += 1
            self._silence_frames = 0
        else:
            self._silence_frames += 1

        reached_end = (
            self._silence_frames >= self.silence_hang_frames
            or len(self._speech_chunks) >= self.max_utterance_frames
        )
        if not reached_end:
            return None

        utterance = (
            np.concatenate(self._speech_chunks)
            if self._speech_frames >= self.min_speech_frames
            else None
        )
        self.reset_utterance_state()
        return utterance

    def listen_once(
        self,
        stop_event: Optional[threading.Event] = None,
        timeout_s: Optional[float] = None,
    ) -> Optional[np.ndarray]:
        """Opens live mic via `sounddevice.InputStream` and blocks until one utterance completes."""
        import sounddevice as sd  # type: ignore

        frame_q: "queue.Queue[np.ndarray]" = queue.Queue(maxsize=128)

        def _callback(indata: np.ndarray, frames: int, time_info: Any, status: Any) -> None:
            if status:
                logger.debug("sounddevice input status: %s", status)
            try:
                frame_q.put_nowait(indata[:, 0].copy())
            except queue.Full:
                pass

        self.reset_utterance_state()
        deadline = (time.monotonic() + timeout_s) if timeout_s is not None else None

        with sd.InputStream(
            samplerate=self.sample_rate,
            channels=1,
            dtype="int16",
            blocksize=self.frame_samples,
            device=self.input_device,
            callback=_callback,
        ):
            while True:
                if stop_event is not None and stop_event.is_set():
                    return None
                if deadline is not None and time.monotonic() >= deadline:
                    return None
                try:
                    frame = frame_q.get(timeout=0.05)
                except queue.Empty:
                    continue
                utt = self.process_frame(frame)
                if utt is not None:
                    return utt


class WhisperASRClient:
    """
    Local ASR bridge supporting:
    - `mode="faster_whisper"`: In-process CTranslate2 INT8 (`tiny.en` / `base.en`, zero disk I/O)
    - `mode="server"`: Persistent `whisper-server` HTTP daemon (`POST /inference`)
    - `mode="cli"`: Subprocess `whisper-cli` fallback (0 MB idle RAM)
    - Injectable `transcribe_fn` for deterministic offline testing.
    """

    def __init__(
        self,
        mode: str = "faster_whisper",
        server_url: str = "http://127.0.0.1:8081/inference",
        cli_binary: str = "whisper-cli",
        model_path: str = "tiny.en",
        threads: int = 3,
        timeout_s: float = 10.0,
        compute_type: str = "int8",
        transcribe_fn: Optional[Callable[[np.ndarray, int], str]] = None,
    ) -> None:
        self.mode = mode
        self.server_url = server_url
        self.cli_binary = cli_binary
        self.model_path = model_path
        self.threads = int(threads)
        self.timeout_s = float(timeout_s)
        self.compute_type = compute_type
        self._transcribe_fn = transcribe_fn
        self._session = requests.Session() if (transcribe_fn is None and mode == "server") else None
        self._fw_model: Optional[Any] = None
        self._fw_lock = threading.Lock()

    def close(self) -> None:
        if self._session is not None:
            self._session.close()
            self._session = None

    def _get_faster_whisper_model(self) -> Any:
        with self._fw_lock:
            if self._fw_model is None:
                from faster_whisper import WhisperModel  # type: ignore

                model_id = self.model_path if self.model_path and not self.model_path.endswith(".bin") else "tiny.en"
                logger.info("Loading faster-whisper '%s' (cpu, %s, threads=%d)...", model_id, self.compute_type, self.threads)
                self._fw_model = WhisperModel(
                    model_id,
                    device="cpu",
                    compute_type=self.compute_type,
                    cpu_threads=self.threads,
                    local_files_only=os.path.isdir(model_id),
                )
            return self._fw_model

    def warmup(self) -> None:
        if self.mode == "faster_whisper" and self._transcribe_fn is None:
            self._get_faster_whisper_model()

    def transcribe(self, pcm_int16: np.ndarray, sample_rate: int = 16000) -> str:
        if pcm_int16 is None or pcm_int16.size == 0:
            return ""
        if self._transcribe_fn is not None:
            return sanitize_asr_transcript(self._transcribe_fn(pcm_int16, sample_rate))

        if self.mode == "faster_whisper":
            return self._transcribe_via_faster_whisper(pcm_int16, sample_rate)
        if self.mode == "server":
            try:
                return self._transcribe_via_server(pcm_int16, sample_rate)
            except Exception as e:
                logger.warning("whisper-server failed (%s); falling back to whisper-cli.", e)
                return self._transcribe_via_cli(pcm_int16, sample_rate)
        return self._transcribe_via_cli(pcm_int16, sample_rate)

    def _transcribe_via_faster_whisper(self, pcm_int16: np.ndarray, sample_rate: int) -> str:
        model = self._get_faster_whisper_model()
        if sample_rate == 16000:
            audio_input: Any = np.asarray(pcm_int16, dtype=np.float32).ravel() / 32768.0
        else:
            audio_input = io.BytesIO(pcm_int16_to_wav_bytes(pcm_int16, sample_rate=sample_rate))

        segments, _ = model.transcribe(
            audio_input,
            language="en",
            beam_size=1,
            temperature=0.0,
            vad_filter=True,
            condition_on_previous_text=False,
        )
        raw_text = " ".join(seg.text.strip() for seg in segments if seg.text and seg.text.strip())
        return sanitize_asr_transcript(raw_text)

    def _transcribe_via_server(self, pcm_int16: np.ndarray, sample_rate: int) -> str:
        wav_bytes = pcm_int16_to_wav_bytes(pcm_int16, sample_rate=sample_rate)
        if self._session is None:
            self._session = requests.Session()
        resp = self._session.post(
            self.server_url,
            files={"file": ("utterance.wav", wav_bytes, "audio/wav")},
            data={"response_format": "json", "temperature": "0.0"},
            timeout=(1.0, self.timeout_s),
        )
        resp.raise_for_status()
        body = resp.json()
        return sanitize_asr_transcript(str(body.get("text", "")))

    def _transcribe_via_cli(self, pcm_int16: np.ndarray, sample_rate: int) -> str:
        wav_bytes = pcm_int16_to_wav_bytes(pcm_int16, sample_rate=sample_rate)
        fd, wav_path = tempfile.mkstemp(prefix="medibot_asr_", suffix=".wav")
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(wav_bytes)
            proc = subprocess.run(
                [
                    self.cli_binary,
                    "-m", self.model_path,
                    "-f", wav_path,
                    "-t", str(self.threads),
                    "--no-timestamps",
                ],
                capture_output=True,
                text=True,
                timeout=self.timeout_s,
                check=False,
            )
            return sanitize_asr_transcript(proc.stdout)
        except Exception as e:
            logger.error("whisper-cli transcription failed: %s", e)
            return ""
        finally:
            try:
                os.unlink(wav_path)
            except OSError:
                pass


class PiperTTSClient:
    """
    Persistent Piper TTS client for gapless clause-level synthesis.
    Loads `piper.PiperVoice` once into `onnxruntime`; supports `stop_playback()` preemption,
    `ignore_stop=True` for critical FSM announcements, and injectable `speak_fn` for testing.
    """

    def __init__(
        self,
        voice_model_path: Optional[str] = None,
        output_device: Optional[Union[int, str]] = None,
        speak_fn: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.voice_model_path = voice_model_path
        self.output_device = output_device
        self._speak_fn = speak_fn
        self._voice: Optional[Any] = None
        self._stop_event = threading.Event()
        self._play_lock = threading.Lock()

        if self._speak_fn is None and voice_model_path and os.path.exists(voice_model_path):
            try:
                from piper import PiperVoice  # type: ignore

                self._voice = PiperVoice.load(voice_model_path)
                logger.info("Loaded PiperVoice from %s", voice_model_path)
            except Exception as e:
                logger.warning("Could not load in-process PiperVoice (%s): %s", voice_model_path, e)

    def stop_playback(self) -> None:
        """Aborts ongoing playback immediately (used when FALL_LOCK preempts dialogue)."""
        self._stop_event.set()
        try:
            import sounddevice as sd  # type: ignore

            sd.stop()
        except Exception:
            pass

    def reset_stop(self) -> None:
        self._stop_event.clear()

    def speak_clause(self, text: str, ignore_stop: bool = False) -> None:
        clean = (text or "").strip()
        if not clean or (not ignore_stop and self._stop_event.is_set()):
            return
        if self._speak_fn is not None:
            self._speak_fn(clean)
            return
        if self._voice is not None:
            with self._play_lock:
                if not ignore_stop and self._stop_event.is_set():
                    return
                try:
                    import sounddevice as sd  # type: ignore

                    audio_chunks: List[np.ndarray] = []
                    sample_rate = int(getattr(getattr(self._voice, "config", None), "sample_rate", 22050))
                    for chunk in self._voice.synthesize(clean):
                        if not ignore_stop and self._stop_event.is_set():
                            return
                        raw_bytes = getattr(chunk, "audio_int16_bytes", None)
                        if raw_bytes is None:
                            raw_bytes = bytes(chunk)
                        if hasattr(chunk, "sample_rate") and chunk.sample_rate:
                            sample_rate = int(chunk.sample_rate)
                        audio_chunks.append(np.frombuffer(raw_bytes, dtype=np.int16))
                    if audio_chunks and (ignore_stop or not self._stop_event.is_set()):
                        pcm = np.concatenate(audio_chunks)
                        sd.play(pcm, samplerate=sample_rate, device=self.output_device, blocking=True)
                    return
                except Exception as e:
                    logger.warning("Piper in-process playback failed (%s); falling back to log.", e)
        logger.info("[PiperTTS-Stub] %s", clean)