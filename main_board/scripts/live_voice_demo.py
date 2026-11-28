"""
Interactive Laptop End-to-End Voice Demo for MediBot (Blocks 1 + 2 + 3).
Speak into your laptop microphone -> faster-whisper (tiny.en INT8) -> MedicalRAG ->
Gemma 4 E2B (`llama-server`) -> Async Piper TTS playback + half-duplex echo gating.

Usage (from repo root, with `llama-server` running on 127.0.0.1:8080):
    PYTHONPATH=main_board python main_board/scripts/live_voice_demo.py
"""

import os
import sys
import threading

MAIN_BOARD_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if MAIN_BOARD_DIR not in sys.path:
    sys.path.insert(0, MAIN_BOARD_DIR)

from ai.llm_engine import MediBotLLMEngine
from ai.medical_rag import MedicalRAG
from ai.memory_manager import CompanionMemoryManager
from ai.voice_loop import VoiceCompanionLoop
from hal.audio import (
    AudioHalfDuplexController,
    MicrophoneVADCapture,
    PiperTTSClient,
    WhisperASRClient,
)


def main() -> None:
    data_dir = os.path.join(MAIN_BOARD_DIR, "data")
    rag = MedicalRAG()
    engine = MediBotLLMEngine(rag=rag, max_tokens=130)
    if not engine.check_health():
        print("[ERROR] llama-server is not reachable at http://127.0.0.1:8080")
        sys.exit(1)

    mem = CompanionMemoryManager(
        profile_file_path=os.path.join(data_dir, "core_profile.json"),
        chroma_persist_dir=os.path.join(data_dir, "chroma_episodic_db"),
    )
    audio_gate = AudioHalfDuplexController(post_tts_tail_s=0.35)
    local_fw = os.path.join(data_dir, "faster-whisper-tiny.en")
    asr = WhisperASRClient(mode="faster_whisper", model_path=local_fw if os.path.isdir(local_fw) else "tiny.en", threads=4)
    tts = PiperTTSClient(voice_model_path=os.path.join(data_dir, "en_US-lessac-medium.onnx"))
    mic = MicrophoneVADCapture(sample_rate=16000, audio_gate=audio_gate)

    def on_triage(triage, utterance):
        print(f"\n  [ALERT HOOK -> {triage.severity}] tag={triage.raw_tag} floor_lock={triage.floor_locked}")
        if triage.selected_protocol is not None:
            print(f"  [PROTOCOL] {triage.selected_protocol.cond_id}: {triage.selected_protocol.title}")

    loop = VoiceCompanionLoop(
        llm_engine=engine,
        memory_manager=mem,
        asr_client=asr,
        tts_client=tts,
        audio_gate=audio_gate,
        on_triage_event=on_triage,
    )

    print("Loading faster-whisper (tiny.en INT8) & warming Slot-0 KV cache...")
    asr.warmup()
    loop.ensure_kv_prefix_warmed()
    print("Ready! Speak into your microphone (Ctrl+C to exit).\n")

    stop_ev = threading.Event()
    try:
        while not stop_ev.is_set():
            print("[Listening...]", flush=True)
            pcm = mic.listen_once(stop_event=stop_ev)
            if pcm is None:
                continue
            print("[Transcribing + Thinking...]", flush=True)
            res = loop.handle_audio_utterance(pcm, sample_rate=16000)
            if res is None:
                print("  (Filtered silence/hallucination)\n")
                continue
            print(f'  You     : "{res.transcript}"')
            print(f"  MediBot : [{res.severity} | {res.triage.raw_tag}] {res.full_response}")
            print(
                f"  Timings : tag={res.ttft_tag_ms:.0f}ms | ttfa={res.ttfa_ms:.0f}ms | "
                f"total={res.total_ms:.0f}ms | clauses={len(res.spoken_clauses)}\n"
            )
            loop.tick_idle()
    except KeyboardInterrupt:
        print("\nShutting down cleanly...")
    finally:
        engine.close()
        asr.close()


if __name__ == "__main__":
    main()
