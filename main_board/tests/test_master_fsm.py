"""
Subsystem 5: Comprehensive Offline Unit & Concurrency Tests for MasterFSMArbiter,
FirebaseFCMBridge, and UARTDaemon stale-command dead-man guard.
"""

from datetime import datetime
import json
import threading
import time
from typing import Any, List, Optional, Tuple

import numpy as np
import pytest

from ai.llm_voice_pipeline import DoorTriageState
from ai.medical_rag import ResolvedTriage
from ai.memory_manager import CompanionMemoryManager
from cloud.fcm_bridge import FirebaseFCMBridge
from cloud.modal_verifier import Stage2Verdict, VerificationResult
from core.fsm_arbiter import FSMConfig, MasterFSMArbiter, RobotMode
from core.protocol import (
    FLAG_DIALOGUE_ACTIVE,
    FLAG_EMERGENCY_FALL,
    FLAG_MOTOR_ENABLE,
    TelemetryPacket,
)
from core.uart_daemon import OdometryPose, UARTDaemon
from tests.mock_pico import MockPicoServer
from vision.med_verifier import MedIntakeStatus
from vision.pose_tracker import DetectionBox, PersonSkeleton, TagPose3D


class FakeClock:
    """Single deterministic monotonic + wall clock injected into MasterFSMArbiter."""

    def __init__(self, mono: float = 0.0, wall: Optional[datetime] = None):
        self.mono = float(mono)
        self.wall = wall or datetime(2026, 11, 29, 12, 0, 0)

    def now_mono(self) -> float:
        return self.mono

    def now_wall(self) -> datetime:
        return self.wall

    def set(self, mono: float, wall: Optional[datetime] = None) -> None:
        self.mono = float(mono)
        if wall is not None:
            self.wall = wall


def _make_upright_skeleton(ts: float = 1.0, center_x: float = 0.50) -> PersonSkeleton:
    kps = np.zeros((17, 3), dtype=np.float32)
    kps[0] = [center_x, 0.22, 0.95]         # nose
    kps[5] = [center_x - 0.06, 0.34, 0.95]  # L shoulder
    kps[6] = [center_x + 0.06, 0.34, 0.95]  # R shoulder
    kps[9] = [center_x - 0.08, 0.55, 0.95]  # L wrist
    kps[10] = [center_x + 0.08, 0.55, 0.95] # R wrist
    kps[11] = [center_x - 0.05, 0.60, 0.95] # L hip
    kps[12] = [center_x + 0.05, 0.60, 0.95] # R hip
    kps[15] = [center_x - 0.05, 0.80, 0.95] # L ankle
    kps[16] = [center_x + 0.05, 0.80, 0.95] # R ankle
    bbox = DetectionBox(center_x - 0.12, 0.18, center_x + 0.12, 0.82, conf=0.95)
    return PersonSkeleton(kps, timestamp=ts, bbox=bbox)


def _make_fallen_skeleton(ts: float = 2.0) -> PersonSkeleton:
    kps = np.zeros((17, 3), dtype=np.float32)
    kps[0] = [0.28, 0.78, 0.95]
    kps[5] = [0.35, 0.78, 0.95]
    kps[6] = [0.36, 0.80, 0.95]
    kps[11] = [0.64, 0.79, 0.95]
    kps[12] = [0.65, 0.81, 0.95]
    kps[15] = [0.85, 0.80, 0.95]
    kps[16] = [0.86, 0.82, 0.95]
    bbox = DetectionBox(0.24, 0.72, 0.88, 0.86, conf=0.95)
    return PersonSkeleton(kps, timestamp=ts, bbox=bbox)


class FakeUART:
    def __init__(self, battery_pct: int = 85, sonar_cm: int = 150, stalled: bool = False):
        self.commands: List[Tuple[int, int, int]] = []
        self.emergency_locks: int = 0
        self.telemetry = TelemetryPacket(
            pitch=0,
            roll=0,
            delta_ticks_left=0,
            delta_ticks_right=0,
            sonar_dist_cm=sonar_cm,
            battery_pct=battery_pct,
            is_stalled=stalled,
        )
        self.pose = OdometryPose(0.0, 0.0, 0.0)

    def set_command(self, vx: int, wz: int, flags: int = FLAG_MOTOR_ENABLE) -> None:
        self.commands.append((vx, wz, flags))

    def trigger_emergency_fall_lock(self) -> None:
        self.emergency_locks += 1
        self.commands.append((0, 0, FLAG_MOTOR_ENABLE | FLAG_EMERGENCY_FALL))

    def get_telemetry(self) -> Optional[TelemetryPacket]:
        return self.telemetry

    def get_pose(self) -> OdometryPose:
        return self.pose


class FakeVoiceLoop:
    def __init__(self, door_result: DoorTriageState = DoorTriageState.CONFIRMED_OK):
        self.preempted = False
        self.preempt_calls = 0
        self.clear_calls = 0
        self.door_result = door_result

    def preempt_for_emergency(self) -> None:
        self.preempted = True
        self.preempt_calls += 1

    def clear_emergency_preempt(self) -> None:
        self.preempted = False
        self.clear_calls += 1

    def evaluate_closed_door_audio(self, pcm: np.ndarray, sample_rate: int = 16000) -> DoorTriageState:
        return self.door_result


class FakeAssembler:
    def __init__(self):
        self.recorded: List[Optional[PersonSkeleton]] = []

    def record_skeleton(self, skel: Optional[PersonSkeleton]) -> None:
        self.recorded.append(skel)


class FakeModalVerifier:
    def __init__(
        self,
        verdict: Stage2Verdict = Stage2Verdict.FALL_CONFIRMED,
        scene_class: str = "ON_FLOOR_FALL",
        gate_event: Optional[threading.Event] = None,
        on_verify_cb=None,
    ):
        self.assembler = FakeAssembler()
        self.verdict = verdict
        self.scene_class = scene_class
        self.gate_event = gate_event
        self.on_verify_cb = on_verify_cb
        self.calls = 0
        self.prewarms = 0

    def trigger_prewarm_async(self) -> None:
        self.prewarms += 1

    def assemble_and_verify(
        self, camera_stream: Any, latest_skeleton: Optional[PersonSkeleton], is_fast_plunge: bool = False
    ) -> VerificationResult:
        self.calls += 1
        if self.gate_event is not None:
            self.gate_event.wait(timeout=3.0)
        if self.on_verify_cb is not None:
            self.on_verify_cb()
        return VerificationResult(
            verdict=self.verdict,
            scene_class=self.scene_class,
            confidence=0.94,
            spatial_reasoning="test",
            used_offline_failover=False,
            served_by="fake_modal",
            frames_evaluated=1,
            reason="ok",
        )


def _make_memory(tmp_path) -> CompanionMemoryManager:
    mem = CompanionMemoryManager(
        profile_file_path=str(tmp_path / "core_profile.json"),
        chroma_persist_dir=None,
        med_schedule_path=str(tmp_path / "med_schedules.json"),
    )
    qr = json.dumps({
        "type": "MEDIBOT_PROVISION_V1",
        "ssid": "Home_5G",
        "psk": "secret123",
        "robot_id": "medibot_test_01",
        "pair_pin": "739204",
    })
    mem.apply_qr_provisioning(qr)
    return mem


def test_fcm_bridge_zero_media_invariant_and_local_mirror(tmp_path):
    bridge = FirebaseFCMBridge(
        robot_id="medibot_test_01",
        local_mirror_dir=str(tmp_path / "mirror"),
        enable_background_worker=False,
    )
    hb = bridge.enqueue_heartbeat(
        battery_pct=84,
        motor_stalled=False,
        current_mode="SAFE_FOLLOWING",
        user_visible=True,
        sonar_min_cm=140,
        now_epoch=1763480400,
    )
    assert hb["current_mode"] == "SAFE_FOLLOWING"
    hb_file = tmp_path / "mirror" / "medibot_test_01" / "status" / "robot_state.json"
    assert hb_file.is_file()
    assert json.loads(hb_file.read_text(encoding="utf-8"))["battery_pct"] == 84

    with pytest.raises(ValueError, match="zero-media"):
        bridge.enqueue_event(
            severity="INFO",
            category="TEST",
            title="Bad",
            summary="Should reject raw bytes",
            metadata={"frame": b"\xff\xd8\xff"},
        )
    with pytest.raises(ValueError, match="zero-media"):
        bridge.enqueue_event(
            severity="INFO",
            category="TEST",
            title="Bad",
            summary="Should reject ndarray",
            metadata={"frame": np.zeros((4, 4, 3), dtype=np.uint8)},
        )


def test_qr_provisioning_flow(tmp_path):
    mem = CompanionMemoryManager(
        profile_file_path=str(tmp_path / "core_profile.json"),
        chroma_persist_dir=None,
        med_schedule_path=str(tmp_path / "med_schedules.json"),
    )
    clock = FakeClock(0.0)
    uart = FakeUART()
    fcm = FirebaseFCMBridge(robot_id=None, enable_background_worker=False)
    wifi_calls: List[Tuple[str, str]] = []
    qr_queue: List[Optional[str]] = [
        None,
        '{"type":"WRONG"}',
        json.dumps({
            "type": "MEDIBOT_PROVISION_V1",
            "ssid": "Alex_WiFi",
            "psk": "pass999",
            "robot_id": "medibot_alex_01",
            "pair_pin": "654321",
        }),
    ]

    fsm = MasterFSMArbiter(
        uart_daemon=uart,
        fcm_bridge=fcm,
        memory_manager=mem,
        config=FSMConfig(start_in_provisioning=True),
        qr_decode_fn=lambda _img: qr_queue.pop(0) if qr_queue else None,
        wifi_connect_fn=lambda s, p: (wifi_calls.append((s, p)) or True),
        clock_fn=clock.now_mono,
        wall_dt_fn=clock.now_wall,
        run_async_workers=False,
    )
    assert fsm.mode == RobotMode.PROVISIONING
    assert uart.commands[-1] == (0, 0, 0)

    frame = np.zeros((16, 16, 3), dtype=np.uint8)
    clock.set(1.0)
    assert fsm.step_vision_frame(frame, None).mode == RobotMode.PROVISIONING
    clock.set(2.0)
    assert fsm.step_vision_frame(frame, None).mode == RobotMode.PROVISIONING
    clock.set(3.0)
    rep = fsm.step_vision_frame(frame, None)
    assert rep.mode == RobotMode.IDLE_STANDBY
    assert wifi_calls == [("Alex_WiFi", "pass999")]
    assert fcm.robot_id == "medibot_alex_01"
    assert any(e["category"] == "PROVISIONING_COMPLETE" for e in fcm.get_sent_events())


def test_voice_critical_does_not_self_gag_and_keeps_voice_responsive(tmp_path):
    mem = _make_memory(tmp_path)
    clock = FakeClock(1.0)
    uart = FakeUART()
    fcm = FirebaseFCMBridge(robot_id="medibot_test_01", enable_background_worker=False)
    voice = FakeVoiceLoop()
    fsm = MasterFSMArbiter(
        uart_daemon=uart,
        fcm_bridge=fcm,
        memory_manager=mem,
        voice_loop=voice,
        clock_fn=clock.now_mono,
        wall_dt_fn=clock.now_wall,
        run_async_workers=False,
    )

    fsm.step_vision_frame(None, _make_upright_skeleton(1.0))
    assert fsm.mode == RobotMode.SAFE_FOLLOWING

    assert fsm.on_dialogue_start() is True
    assert fsm.mode == RobotMode.ACTIVE_DIALOGUE
    assert fsm.target_vision_fps() == 2.0
    assert uart.commands[-1][2] == (FLAG_MOTOR_ENABLE | FLAG_DIALOGUE_ACTIVE)

    crit = ResolvedTriage(
        severity="CRITICAL",
        selected_index=1,
        selected_protocol=None,
        raw_tag="[CRITICAL:1]",
        spoken_text="Sit down right now. I am alerting Sara.",
        floor_locked=False,
        fallback_used=False,
    )
    fsm.on_triage_event(crit, "My chest feels very tight")
    assert voice.preempt_calls == 0
    assert fsm.mode == RobotMode.ACTIVE_DIALOGUE
    assert any(e["severity"] == "CRITICAL" for e in fcm.get_sent_events())

    fsm.on_dialogue_end()
    assert fsm.mode == RobotMode.CRITICAL_MEDICAL_HOLD

    # Elder can still ask follow-up questions during CRITICAL_MEDICAL_HOLD
    assert fsm.on_dialogue_start() is True
    assert fsm.mode == RobotMode.ACTIVE_DIALOGUE
    fsm.on_dialogue_end()
    assert fsm.mode == RobotMode.CRITICAL_MEDICAL_HOLD

    assert fsm.clear_critical_medical_hold("000000") is False
    assert fsm.mode == RobotMode.CRITICAL_MEDICAL_HOLD
    assert fsm.clear_critical_medical_hold("739204") is True
    assert fsm.mode == RobotMode.SAFE_FOLLOWING


def test_late_dialogue_end_cannot_unlock_emergency_fall_lock(tmp_path):
    mem = _make_memory(tmp_path)
    clock = FakeClock(1.0)
    uart = FakeUART()
    fcm = FirebaseFCMBridge(robot_id="medibot_test_01", enable_background_worker=False)
    voice = FakeVoiceLoop()
    modal = FakeModalVerifier(verdict=Stage2Verdict.FALL_CONFIRMED)
    fsm = MasterFSMArbiter(
        uart_daemon=uart,
        fcm_bridge=fcm,
        memory_manager=mem,
        voice_loop=voice,
        modal_verifier=modal,
        camera_stream=object(),
        clock_fn=clock.now_mono,
        wall_dt_fn=clock.now_wall,
        run_async_workers=False,
    )

    fsm.step_vision_frame(None, _make_upright_skeleton(1.0))
    assert fsm.on_dialogue_start() is True
    assert fsm.mode == RobotMode.ACTIVE_DIALOGUE

    clock.set(1.5)
    fsm.step_vision_frame(None, _make_fallen_skeleton(1.5))
    assert fsm.mode == RobotMode.EMERGENCY_FALL_LOCK
    assert voice.preempted is True
    assert uart.emergency_locks >= 1
    assert len(modal.assembler.recorded) >= 2

    # Late voice thread cleanup MUST NOT unlock emergency
    fsm.on_dialogue_end()
    assert fsm.mode == RobotMode.EMERGENCY_FALL_LOCK
    assert fsm.on_dialogue_start() is False

    assert fsm.reset_emergency_lock("111111") is False
    assert fsm.mode == RobotMode.EMERGENCY_FALL_LOCK
    assert fsm.reset_emergency_lock("739204") is True
    assert fsm.mode == RobotMode.IDLE_STANDBY
    assert voice.preempted is False


def test_p1_occlusion_vocal_gate_dpia_and_safe_recovery(tmp_path):
    mem = _make_memory(tmp_path)
    clock = FakeClock(1.0)
    uart = FakeUART()
    fcm = FirebaseFCMBridge(robot_id="medibot_test_01", enable_background_worker=False)
    voice = FakeVoiceLoop(door_result=DoorTriageState.CONFIRMED_OK)
    modal = FakeModalVerifier(
        verdict=Stage2Verdict.SAFE,
        scene_class="SAFELY_RESTING_ON_BED_OR_SOFA",
        on_verify_cb=voice.preempt_for_emergency,
    )
    fsm = MasterFSMArbiter(
        uart_daemon=uart,
        fcm_bridge=fcm,
        memory_manager=mem,
        voice_loop=voice,
        modal_verifier=modal,
        camera_stream=object(),
        record_reply_audio_fn=lambda: (np.ones(1600, dtype=np.int16), 16000),
        clock_fn=clock.now_mono,
        wall_dt_fn=clock.now_wall,
        run_async_workers=False,
    )

    s1 = _make_upright_skeleton(1.0)
    kps_low = np.zeros((17, 3), dtype=np.float32)
    kps_low[5] = [0.44, 0.76, 0.95]
    kps_low[6] = [0.56, 0.76, 0.95]
    kps_low[11] = [0.45, 0.92, 0.95]
    kps_low[12] = [0.55, 0.92, 0.95]
    s_low = PersonSkeleton(
        kps_low,
        timestamp=1.2,
        bbox=DetectionBox(0.38, 0.72, 0.62, 0.95, conf=0.95),
    )

    # Case A: Vocal triage returns CONFIRMED_OK -> Modal cloud scan MUST NOT run (DPIA invariant)
    fsm.step_vision_frame(None, s1)
    clock.set(1.3)
    fsm.step_vision_frame(None, None, buffered_replay_skeletons=[s1, s_low])
    assert modal.calls == 0
    assert fsm.mode == RobotMode.IDLE_STANDBY

    # Case B: Vocal triage returns NO_RESPONSE -> Modal P1 scan runs, returns SAFE,
    # does NOT crash on skeleton=None, and clears offline failover voice preemption
    voice.door_result = DoorTriageState.NO_RESPONSE
    clock.set(40.0)
    fsm.step_vision_frame(None, s1)
    clock.set(40.3)
    fsm.step_vision_frame(None, None, buffered_replay_skeletons=[s1, s_low])
    assert modal.calls == 1
    assert fsm.mode == RobotMode.IDLE_STANDBY
    assert voice.preempted is False
    assert voice.clear_calls >= 1


def test_standing_recovery_race_clears_late_failover_preempt_and_logs_advisory(tmp_path):
    mem = _make_memory(tmp_path)
    clock = FakeClock(1.0)
    uart = FakeUART()
    fcm = FirebaseFCMBridge(robot_id="medibot_test_01", enable_background_worker=False)
    voice = FakeVoiceLoop()
    gate = threading.Event()
    modal = FakeModalVerifier(
        verdict=Stage2Verdict.FALL_CONFIRMED,
        gate_event=gate,
        on_verify_cb=voice.preempt_for_emergency,
    )
    fsm = MasterFSMArbiter(
        uart_daemon=uart,
        fcm_bridge=fcm,
        memory_manager=mem,
        voice_loop=voice,
        modal_verifier=modal,
        camera_stream=object(),
        config=FSMConfig(standing_recovery_hold_s=3.0),
        clock_fn=clock.now_mono,
        wall_dt_fn=clock.now_wall,
        run_async_workers=True,
    )

    fsm.step_vision_frame(None, _make_upright_skeleton(1.0))
    clock.set(1.4)
    fsm.step_vision_frame(None, _make_fallen_skeleton(1.4))
    assert fsm.mode == RobotMode.FALL_VERIFYING

    # Elder stands back up for >= 3.0s while Modal job is still blocked
    clock.set(2.0)
    fsm.step_vision_frame(None, _make_upright_skeleton(2.0))
    assert fsm.mode == RobotMode.FALL_VERIFYING
    clock.set(5.1)
    fsm.step_vision_frame(None, _make_upright_skeleton(5.1))
    assert fsm.mode == RobotMode.SAFE_FOLLOWING

    # Unblock late Modal worker returning FALL_CONFIRMED + late voice preempt
    gate.set()
    deadline = time.perf_counter() + 2.0
    while time.perf_counter() < deadline:
        if any(e["category"] == "RECOVERED_FALL_DETECTED" for e in fcm.get_sent_events()):
            break
        time.sleep(0.01)

    assert fsm.mode == RobotMode.SAFE_FOLLOWING
    assert voice.preempted is False
    evts = [e for e in fcm.get_sent_events() if e["category"] == "RECOVERED_FALL_DETECTED"]
    assert len(evts) == 1 and evts[0]["severity"] == "ADVISORY"


def test_closed_door_grace_no_loop_and_auto_rescind(tmp_path):
    class FakePortal:
        def detect_tags(self, frame_bgr):
            return {
                0: TagPose3D(tag_id=0, distance_cm=100.0, lateral_offset_cm=-10.0, apparent_width_px=40.0),
                1: TagPose3D(tag_id=1, distance_cm=100.0, lateral_offset_cm=10.0, apparent_width_px=40.0),
            }

    mem = _make_memory(tmp_path)
    clock = FakeClock(1.0)
    uart = FakeUART()
    fcm = FirebaseFCMBridge(robot_id="medibot_test_01", enable_background_worker=False)
    voice = FakeVoiceLoop(door_result=DoorTriageState.CONFIRMED_OK)
    prompts: List[str] = []

    fsm = MasterFSMArbiter(
        uart_daemon=uart,
        fcm_bridge=fcm,
        memory_manager=mem,
        portal_detector=FakePortal(),
        voice_loop=voice,
        speak_prompt_fn=prompts.append,
        record_reply_audio_fn=lambda: (np.ones(1600, dtype=np.int16), 16000),
        config=FSMConfig(door_grace_period_s=60.0, door_recheck_interval_s=30.0),
        clock_fn=clock.now_mono,
        wall_dt_fn=clock.now_wall,
        run_async_workers=False,
    )
    frame = np.zeros((16, 16, 3), dtype=np.uint8)
    fsm.step_vision_frame(frame, _make_upright_skeleton(1.0))
    clock.set(2.0)
    fsm.step_vision_frame(frame, None)
    assert len(prompts) == 0  # Grace period not reached

    # Grace period elapses -> asks once -> CONFIRMED_OK
    clock.set(63.0)
    fsm.step_vision_frame(frame, None)
    assert len(prompts) == 1
    assert fsm.mode == RobotMode.IDLE_STANDBY

    # Next frame 1s later MUST NOT harass again (recheck_interval_s=30)
    clock.set(64.0)
    fsm.step_vision_frame(frame, None)
    assert len(prompts) == 1

    # After recheck interval -> NO_RESPONSE -> rescindable ADVISORY
    voice.door_result = DoorTriageState.NO_RESPONSE
    clock.set(95.0)
    fsm.step_vision_frame(frame, None)
    assert len(prompts) == 2
    assert fsm.pending_rescind_event_id is not None
    adv = [e for e in fcm.get_sent_events() if e["category"] == "CLOSED_DOOR_UNACCOUNTED"]
    assert len(adv) == 1 and adv[0]["rescindable"] is True

    # Elder reappears -> auto-rescind INFO emitted immediately
    clock.set(100.0)
    fsm.step_vision_frame(frame, _make_upright_skeleton(100.0))
    assert fsm.pending_rescind_event_id is None
    resc = [e for e in fcm.get_sent_events() if e["category"] == "CLOSED_DOOR_RESCIND"]
    assert len(resc) == 1 and resc[0]["severity"] == "INFO"
    assert resc[0]["metadata"]["rescinded_event_id"] == adv[0]["event_id"]


def test_medication_schedule_window_timeout_and_battery_hysteresis(tmp_path):
    class FakeMedVerifier:
        def __init__(self):
            self.confirm = False
            self.resets = 0

        def reset(self):
            self.resets += 1

        def update(self, skeleton):
            return MedIntakeStatus(self.confirm, self.confirm, 0.2 if self.confirm else 1.0, 1.3 if self.confirm else 0.0)

    mem = _make_memory(tmp_path)
    t_morning = datetime(2026, 11, 29, 9, 5, 0)
    clock = FakeClock(1.0, wall=t_morning)
    uart = FakeUART(battery_pct=20)
    fcm = FirebaseFCMBridge(robot_id="medibot_test_01", enable_background_worker=False)
    med_v = FakeMedVerifier()
    schedules = [
        {
            "schedule_id": "med_01",
            "medication_name": "Concor 5mg",
            "dosage_instructions": "1 tablet with water",
            "scheduled_time_24h": "09:00",
            "enabled": True,
            "verification_timeout_sec": 10,
        },
        {
            "schedule_id": "med_02",
            "medication_name": "Amlodipine 5mg",
            "dosage_instructions": "1 tablet",
            "scheduled_time_24h": "20:00",
            "enabled": True,
            "verification_timeout_sec": 10,
        },
    ]

    fsm = MasterFSMArbiter(
        uart_daemon=uart,
        fcm_bridge=fcm,
        memory_manager=mem,
        med_verifier=med_v,
        med_schedules_provider=lambda: schedules,
        clock_fn=clock.now_mono,
        wall_dt_fn=clock.now_wall,
        run_async_workers=False,
    )
    sk = _make_upright_skeleton(1.0)
    fsm.step_vision_frame(None, sk)
    assert fsm.mode == RobotMode.MEDICATION_CHECK
    assert med_v.resets == 1

    # Low battery alert fired once at 20%, must NOT spam at 19%
    uart.telemetry = TelemetryPacket(0, 0, 0, 0, 150, 19, False)
    med_v.confirm = True
    clock.set(3.0, wall=t_morning)
    fsm.step_vision_frame(None, sk)
    assert fsm.mode == RobotMode.SAFE_FOLLOWING
    assert len([e for e in fcm.get_sent_events() if e["category"] == "LOW_BATTERY"]) == 1
    assert len([e for e in fcm.get_sent_events() if e["category"] == "MEDICATION_VERIFIED"]) == 1

    # Same morning pill must not re-trigger today
    clock.set(4.0, wall=t_morning)
    fsm.step_vision_frame(None, sk)
    assert fsm.mode == RobotMode.SAFE_FOLLOWING

    # Battery recovers above 25%, then drops to 20% again -> re-arms hysteresis
    uart.telemetry = TelemetryPacket(0, 0, 0, 0, 150, 30, False)
    clock.set(5.0, wall=t_morning)
    fsm.step_vision_frame(None, sk)
    uart.telemetry = TelemetryPacket(0, 0, 0, 0, 150, 20, False)

    # Evening pill times out -> CRITICAL MEDICATION_MISSED
    med_v.confirm = False
    t_evening = datetime(2026, 11, 29, 20, 0, 0)
    clock.set(100.0, wall=t_evening)
    fsm.step_vision_frame(None, sk)
    assert fsm.mode == RobotMode.MEDICATION_CHECK
    clock.set(111.0, wall=t_evening)
    fsm.step_vision_frame(None, sk)
    assert fsm.mode == RobotMode.SAFE_FOLLOWING
    assert len([e for e in fcm.get_sent_events() if e["category"] == "MEDICATION_MISSED"]) == 1
    assert len([e for e in fcm.get_sent_events() if e["category"] == "LOW_BATTERY"]) == 2


def test_uart_daemon_stale_motion_cmd_deadman_guard():
    server = MockPicoServer(host="127.0.0.1", port=5556)
    server.start()
    time.sleep(0.05)
    daemon = UARTDaemon(
        port_url="socket://127.0.0.1:5556",
        tx_hz=50,
        sonar_stop_cm=20,
        motion_cmd_timeout_s=0.15,
    )
    try:
        daemon.start()
        daemon.set_command(vx=30, wz=10, flags=FLAG_MOTOR_ENABLE)
        time.sleep(0.06)
        assert server.current_cmd.vx == 30

        # Stop refreshing set_command -> dead-man guard must zero motion after 0.15s
        time.sleep(0.22)
        assert server.current_cmd.vx == 0 and server.current_cmd.wz == 0
        assert not server.watchdog_triggered

        # Emergency fall lock MUST outrank stale-command guard
        daemon.trigger_emergency_fall_lock()
        time.sleep(0.22)
        assert bool(server.current_cmd.flags & FLAG_EMERGENCY_FALL)
    finally:
        daemon.stop()
        server.stop()

def test_remote_companion_reset_command_pin_hash_and_dedup(tmp_path):
    mem = _make_memory(tmp_path)  # PIN = 739204
    clock = FakeClock(1.0)
    uart = FakeUART()
    fcm = FirebaseFCMBridge(
        robot_id="medibot_test_01",
        local_mirror_dir=str(tmp_path / "mirror"),
        enable_background_worker=False,
    )
    voice = FakeVoiceLoop()
    modal = FakeModalVerifier(verdict=Stage2Verdict.FALL_CONFIRMED)
    fsm = MasterFSMArbiter(
        uart_daemon=uart,
        fcm_bridge=fcm,
        memory_manager=mem,
        voice_loop=voice,
        modal_verifier=modal,
        camera_stream=object(),
        clock_fn=clock.now_mono,
        wall_dt_fn=clock.now_wall,
        run_async_workers=False,
    )

    # Trigger EMERGENCY_FALL_LOCK
    fsm.step_vision_frame(None, _make_upright_skeleton(1.0))
    clock.set(1.4)
    fsm.step_vision_frame(None, _make_fallen_skeleton(1.4))
    assert fsm.mode == RobotMode.EMERGENCY_FALL_LOCK
    assert voice.preempted is True

    cmd_path = tmp_path / "mirror" / "medibot_test_01" / "commands" / "reset.json"
    cmd_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Wrong pair_pin_hash -> REJECTED, robot remains locked
    cmd_path.write_text(
        json.dumps({
            "request_id": "rst_bad_01",
            "command": "RESET_EMERGENCY_FALL_LOCK",
            "pair_pin_hash": CompanionMemoryManager.hash_pin("000000"),
            "status": "PENDING",
        }),
        encoding="utf-8",
    )
    pending = fcm.fetch_pending_reset_command()
    assert pending is not None and pending["request_id"] == "rst_bad_01"
    outcome = fsm.handle_remote_reset_command(pending)
    assert outcome == "REJECTED"
    fcm.acknowledge_reset_command("rst_bad_01", outcome)
    assert fsm.mode == RobotMode.EMERGENCY_FALL_LOCK
    assert fcm.fetch_pending_reset_command() is None

    # 2. Valid pair_pin_hash -> ACKNOWLEDGED, unlocks FSM & voice, deduplicates repeat
    cmd_path.write_text(
        json.dumps({
            "request_id": "rst_good_01",
            "command": "RESET_EMERGENCY_FALL_LOCK",
            "pair_pin_hash": CompanionMemoryManager.hash_pin("739204"),
            "status": "PENDING",
        }),
        encoding="utf-8",
    )
    pending2 = fcm.fetch_pending_reset_command()
    assert pending2 is not None
    outcome2 = fsm.handle_remote_reset_command(pending2)
    assert outcome2 == "ACKNOWLEDGED"
    fcm.acknowledge_reset_command("rst_good_01", outcome2)
    assert fsm.mode == RobotMode.IDLE_STANDBY
    assert voice.preempted is False
    assert fsm.handle_remote_reset_command(pending2) == "IGNORED"
    assert any(e["category"] == "EMERGENCY_CLEARED" for e in fcm.get_sent_events())