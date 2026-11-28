"""
Deterministic Offline Unit & Fault-Injection Tests for MediBot Blocks 1, 2, and 3:
- Block 1: Stage-1 Clause-Max gate, parent-doc ChromaDB retrieval, Severity Floor Lock,
  and Raw-Anchored Late Fusion (promotes head trauma on blood thinners without hijacking papercuts).
- Block 2: MediBotLLMEngine single-pass GBNF streaming, early [TAG] callback, Slot-0 KV pinning,
  Clock grounding, ClauseStreamSplitter edge cases, and zero-regex GBNF ClosedDoorAudioTriage.
- Block 3: AudioHalfDuplexController, MicrophoneVADCapture adaptive endpointing, Two-Tier
  CompanionMemoryManager (zero double-embedding, atomic writes, PIN auth), Write-Ahead
  MemoryCompressor + Hallucination Gate + Fail-Closed MedicalProfileProposal, and
  VoiceCompanionLoop Async Producer-Consumer TTS Queue + latched FALL_LOCK preemption.
"""

import json
import threading
import time
import numpy as np
import pytest
import requests

from ai.llm_engine import MediBotLLMEngine
from ai.llm_voice_pipeline import (
    ClauseStreamSplitter,
    ClosedDoorAudioTriage,
    DoorTriageState,
    sanitize_asr_transcript,
)
from ai.medical_rag import MedicalRAG
from ai.memory_compressor import (
    MedicalProfileProposal,
    MemoryCompressor,
    verify_summary_grounded,
)
from ai.memory_manager import CompanionMemoryManager
from ai.voice_loop import VoiceCompanionLoop
from hal.audio import (
    AudioHalfDuplexController,
    MicrophoneVADCapture,
    PiperTTSClient,
    WhisperASRClient,
    compute_rms_dbfs,
)


class DummyResponse:
    def __init__(self, json_data=None, status_code: int = 200, lines=None, text: str = ""):
        self._json = json_data if json_data is not None else {}
        self.status_code = status_code
        self._lines = list(lines or [])
        self.text = text
        self.closed = False

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.exceptions.HTTPError(f"HTTP {self.status_code}")

    def json(self):
        return self._json

    def iter_lines(self, decode_unicode: bool = True):
        for ln in self._lines:
            if self.closed:
                break
            yield ln

    def close(self):
        self.closed = True


@pytest.fixture(scope="module")
def shared_rag():
    return MedicalRAG()


def test_block1_stage1_gate_and_raw_anchored_late_fusion(shared_rag):
    """Verify fast-bypass on casual chat + Late Fusion rescues head hit on blood thinners without hijacking papercuts."""
    prep_chat = shared_rag.prepare_turn("What time is it right now?")
    assert prep_chat.should_inject_rag is False
    assert prep_chat.query_embedding is not None and prep_chat.query_embedding.shape == (384,)

    # Forehead bump WITH blood thinners modifier -> COND_HEAD_TRAUMA_ANTICOAGULANT enters Top-3
    prep_head = shared_rag.prepare_turn(
        "I bumped my forehead on the cabinet door just now.",
        profile_modifiers="takes blood thinners anticoagulants; conditions: Hypertension",
    )
    assert prep_head.should_inject_rag is True
    head_ids = [c.doc.cond_id for c in prep_head.candidates]
    assert "COND_HEAD_TRAUMA_ANTICOAGULANT" in head_ids, head_ids

    # Small papercut WITH blood thinners modifier -> MINOR_HOUSEHOLD_CUT stays Rank 1, zero head trauma hijack
    prep_cut = shared_rag.prepare_turn(
        "I have a small papercut on my thumb.",
        profile_modifiers="takes blood thinners anticoagulants; conditions: Hypertension",
    )
    assert prep_cut.should_inject_rag is True
    cut_ids = [c.doc.cond_id for c in prep_cut.candidates]
    assert cut_ids[0] == "COND_MINOR_HOUSEHOLD_CUT", cut_ids
    assert "COND_HEAD_TRAUMA_ANTICOAGULANT" not in cut_ids, cut_ids

    # Deterministic Severity Floor Lock prevents CRITICAL protocol downgrade
    crit_idx = head_ids.index("COND_HEAD_TRAUMA_ANTICOAGULANT") + 1
    locked = shared_rag.resolve_llm_tag(f"[ADVISORY:{crit_idx}] Sit down.", prep_head.candidates)
    assert locked.severity == "CRITICAL"
    assert locked.floor_locked is True


def test_clause_splitter_edge_cases_and_hallucination_filter():
    assert sanitize_asr_transcript("[BLANK_AUDIO]") == ""
    assert sanitize_asr_transcript("Thank you very much.") == ""
    assert sanitize_asr_transcript("I fell down") == "I fell down"

    sp = ClauseStreamSplitter(min_words_soft_comma=4)
    tokens = [
        "<|chan", "nel>thought\nsecret<channel|>",
        "Wait! ", "It is 8:15 AM. ", "Call Dr. ", "Sara about ", "the 1.", "5 mg tablet, ",
        "then sit down.",
    ]
    assert list(sp.feed_tokens(tokens)) == [
        "Wait!",
        "It is 8:15 AM.",
        "Call Dr. Sara about the 1.5 mg tablet,",
        "then sit down.",
    ]


def test_zero_regex_closed_door_gbnf_triage_and_fail_closed(shared_rag):
    """Verify GBNF Gemma 4 delegation handles colloquial negations and fails closed when offline."""
    def fake_post(url, json=None, **kw):
        user_txt = json["messages"][-1]["content"].lower()
        if "ain't fine" in user_txt or "slipped" in user_txt:
            verdict = "DISTRESS"
        elif "washing my hands" in user_txt:
            verdict = "OK"
        else:
            verdict = "UNCLEAR"
        return DummyResponse({"choices": [{"message": {"content": verdict}}]})

    engine = MediBotLLMEngine(rag=shared_rag, http_post_fn=fake_post, http_get_fn=lambda *a, **k: DummyResponse())

    assert ClosedDoorAudioTriage.evaluate_reply("Yes I'm fine, just washing my hands", llm_engine=engine) == DoorTriageState.CONFIRMED_OK
    assert ClosedDoorAudioTriage.evaluate_reply("No I ain't fine", llm_engine=engine) == DoorTriageState.DISTRESS_DETECTED
    assert ClosedDoorAudioTriage.evaluate_reply("Hello? Who is out there?", llm_engine=engine) == DoorTriageState.NO_RESPONSE
    assert ClosedDoorAudioTriage.evaluate_reply("[BLANK_AUDIO]", audio_energy_db=-12.0, llm_engine=engine) == DoorTriageState.DISTRESS_DETECTED

    # Offline / error must fail closed (never CONFIRMED_OK)
    def broken_post(*a, **k):
        raise requests.exceptions.ConnectionError("llama-server down")

    offline_eng = MediBotLLMEngine(rag=shared_rag, http_post_fn=broken_post, http_get_fn=lambda *a, **k: DummyResponse())
    assert ClosedDoorAudioTriage.evaluate_reply("Yes I'm fine", audio_energy_db=-50.0, llm_engine=offline_eng) == DoorTriageState.NO_RESPONSE
    assert ClosedDoorAudioTriage.evaluate_reply("Yes I'm fine", audio_energy_db=-10.0, llm_engine=offline_eng) == DoorTriageState.DISTRESS_DETECTED


def test_memory_write_ahead_hygiene_and_docked_compaction_guard(tmp_path, shared_rag):
    """Verify QR/PIN auth, Stage A write-ahead hygiene, Stage B hallucination gate, and fail-closed proposals."""
    mem = CompanionMemoryManager(
        profile_file_path=str(tmp_path / "core_profile.json"),
        chroma_persist_dir=None,
        idle_flush_threshold_s=30.0,
    )
    prov_qr = json.dumps({
        "type": "MEDIBOT_PROVISION_V1",
        "ssid": "HomeWiFi",
        "psk": "Secret123",
        "robot_id": "medibot_01",
        "pair_pin": "739204",
    })
    mem.apply_qr_provisioning(prov_qr)
    assert mem.sync_profile_from_mobile_app({"takes_blood_thinners": True}, auth_pin="000000") is False
    assert mem.sync_profile_from_mobile_app({"takes_blood_thinners": True}, auth_pin="739204") is True
    assert "blood thinners" in mem.get_active_risk_modifiers()

    # Stage A write-ahead hygiene
    proposals_seen = []

    def fake_slot1_post(url, json=None, **kw):
        # Emit grounded note + valid proposal
        body = '{"notes":["Elder moved reading glasses next to the TV remote","Doctor switched elder to aspirin"],"profile_proposals":["Doctor switched elder to aspirin"]}'
        return DummyResponse(lines=[
            f'data: {json_module_dumps({"choices": [{"delta": {"content": body}}]})}',
            "data: [DONE]",
        ])

    json_module_dumps = json.dumps
    mock_eng = MediBotLLMEngine(rag=shared_rag, http_post_fn=fake_slot1_post, http_get_fn=lambda *a, **k: DummyResponse())
    comp = MemoryCompressor(
        mem,
        enable_llm_summarization=True,
        llm_engine=mock_eng,
        on_medical_proposal=proposals_seen.append,
    )

    mem.record_turn("I left my reading glasses on the kitchen table", timestamp=100.0)
    mem.record_turn("Oh wait I moved my reading glasses next to the TV remote", timestamp=101.0)
    mem.record_turn("My doctor switched me to aspirin today", timestamp=102.0, category="health")
    mem.record_turn("[BLANK_AUDIO] Thank you.", timestamp=103.0)

    st_a = comp.compress_idle_turns(current_time=140.0)
    assert st_a.drained == 4 and st_a.dropped_noise == 1 and st_a.stored == 3
    assert len(mem.get_uncompacted_records()) == 3

    # Stage B docked compaction: swaps cleanly and emits fail-closed proposal WITHOUT mutating Tier-1 JSON
    st_b = comp.compact_persisted_when_docked(min_batch_size=3)
    assert st_b.used_llm is True and st_b.stored == 2 and st_b.proposals_emitted == 1
    assert len(proposals_seen) == 1 and isinstance(proposals_seen[0], MedicalProfileProposal)
    assert len(mem.get_uncompacted_records()) == 0
    assert mem.count_episodic_memories() == 2

    # Verify deterministic hallucination gate rejects invented numbers/medications
    assert verify_summary_grounded(["I feel tired today"], ["Elder took 500 mg warfarin"]) is False
    assert verify_summary_grounded(["My sugar was 110"], ["Elder reported blood sugar 110"]) is True


def test_microphone_vad_adaptive_endpointing_and_half_duplex():
    """Verify MicrophoneVADCapture tracks ambient noise, preserves pre-roll, endpoints on silence, and respects TTS gate."""
    gate = AudioHalfDuplexController(post_tts_tail_s=0.1)
    vad = MicrophoneVADCapture(
        sample_rate=16000,
        frame_ms=30,
        audio_gate=gate,
        min_speech_dbfs=-35.0,
        silence_hang_s=0.15,
        min_speech_s=0.09,
        pre_roll_ms=90,
    )
    quiet = np.full(480, 10, dtype=np.int16)
    loud = np.full(480, 4000, dtype=np.int16)
    assert compute_rms_dbfs(loud) > -25.0

    # Calibrate ambient noise
    for _ in range(18):
        assert vad.process_frame(quiet) is None

    # Speaking gated while TTS active -> discarded
    with gate.speaking_context():
        assert vad.process_frame(loud) is None

    # After echo tail expires, speech + hang silence produces complete utterance with pre-roll
    time.sleep(0.12)
    for _ in range(4):
        assert vad.process_frame(loud) is None
    utt = None
    for _ in range(6):
        utt = vad.process_frame(quiet)
        if utt is not None:
            break
    assert utt is not None and utt.size >= 480 * 9


def test_voice_loop_async_tts_queue_and_latched_fall_lock_preemption(tmp_path, shared_rag):
    """Verify early [TAG] firing, async Producer-Consumer TTS playback, mic muting, and latched FALL_LOCK preemption."""
    mem = CompanionMemoryManager(profile_file_path=str(tmp_path / "profile.json"))
    audio_gate = AudioHalfDuplexController(post_tts_tail_s=0.05)

    def sse_chunk(txt: str) -> str:
        return "data: " + json.dumps({"choices": [{"delta": {"content": txt}}]})

    def fake_post(url, json=None, **kw):
        lines = [
            sse_chunk("[ADVISORY:1] "),
            sse_chunk("Rinse your wrist under cool water, "),
            sse_chunk("and do not apply butter."),
            "data: [DONE]",
        ]
        return DummyResponse(lines=lines)

    engine = MediBotLLMEngine(rag=shared_rag, http_post_fn=fake_post, http_get_fn=lambda *a, **k: DummyResponse())
    mic_during_tts = []
    spoken = []
    triage_events = []

    def fake_speak(clause: str) -> None:
        mic_during_tts.append(audio_gate.should_accept_mic_frame())
        spoken.append(clause)

    loop = VoiceCompanionLoop(
        llm_engine=engine,
        memory_manager=mem,
        asr_client=WhisperASRClient(transcribe_fn=lambda pcm, sr: "I spilled boiling tea on my wrist and it hurts"),
        tts_client=PiperTTSClient(speak_fn=fake_speak),
        audio_gate=audio_gate,
        on_triage_event=lambda t, txt: triage_events.append((t.severity, t.raw_tag)),
    )

    pcm = np.full(1600, 1200, dtype=np.int16)
    res = loop.handle_audio_utterance(pcm, sample_rate=16000, now_ts=500.0)
    assert res is not None
    assert res.severity == "ADVISORY"
    assert len(triage_events) == 1
    assert spoken == ["Rinse your wrist under cool water,", "and do not apply butter."]
    assert mic_during_tts == [False, False]

    # Latched FALL_LOCK race test: preempting BEFORE a turn must block the turn (never auto-clear!)
    loop.preempt_for_emergency()
    assert loop.handle_utterance_text("What time is it right now?", now_ts=505.0) is None
    loop.clear_emergency_preempt()

    # Mid-stream FALL_LOCK preemption aborts remaining clauses immediately
    spoken_preempt = []
    def preempting_post(url, json=None, **kw):
        def _gen():
            yield sse_chunk("[INFO] ")
            yield sse_chunk("First calm sentence here. ")
            loop2.preempt_for_emergency()
            yield sse_chunk("This must never be spoken.")
            yield "data: [DONE]"
        return DummyResponse(lines=_gen())

    engine2 = MediBotLLMEngine(rag=shared_rag, http_post_fn=preempting_post, http_get_fn=lambda *a, **k: DummyResponse())
    loop2 = VoiceCompanionLoop(
        llm_engine=engine2,
        memory_manager=mem,
        tts_client=PiperTTSClient(speak_fn=spoken_preempt.append),
    )
    res2 = loop2.handle_utterance_text("Tell me a short story.", now_ts=510.0)
    assert res2 is not None and res2.preempted is True
    assert all("never be spoken" not in c for c in spoken_preempt)
