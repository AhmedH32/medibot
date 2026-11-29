"""
Subsystem 5: Master Finite State Machine (FSM) Arbiter.

Coordinates Vision (pose, fall detection, medication verification, ArUco door check),
Cloud/Offline Fall Arbitration (ModalFallVerifier), Local Voice/RAG (VoiceCompanionLoop),
50 Hz Pico Motor Control (UARTDaemon), and Firebase/FCM notifications (FirebaseFCMBridge).

Key Safety Invariants:
  1. Strict priority ladder guarded by RLock:
     EMERGENCY_FALL_LOCK > FALL_VERIFYING > VOCAL_TRIAGE_CHECK
     > CRITICAL_MEDICAL_HOLD > CLOSED_DOOR_WATCH > MEDICATION_CHECK
     > ACTIVE_DIALOGUE > SAFE_FOLLOWING > IDLE_STANDBY > PROVISIONING.
  2. Single monotonic clock source (self._clock) shared by vision ticks and async callbacks.
  3. Late on_dialogue_end() callbacks NEVER unlock emergencies or higher-priority states.
  4. Voice [CRITICAL] immediately dispatches CRITICAL FCM without self-gagging TTS,
     then holds motors stationary in CRITICAL_MEDICAL_HOLD while keeping voice responsive.
  5. P1 occlusion (PLUNGED_BOTTOM_BLIND_SPOT) MUST run VOCAL_TRIAGE_CHECK before
     any cloud VLM scan (DPIA Section 6 invariant).
  6. Stage-2 SAFE and standing recovery clear any emergency voice preemption triggered
     by offline VLM failover so the mic is never left permanently deaf.
  7. EMERGENCY_FALL_LOCK is latched and clears ONLY via authenticated caregiver PIN
     (local plaintext PIN or remote SHA-256 pair_pin_hash command from companion app).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import Enum
import json
import logging
from pathlib import Path
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import numpy as np

from ai.llm_voice_pipeline import DoorTriageState
from ai.medical_rag import ResolvedTriage
from cloud.fcm_bridge import FirebaseFCMBridge
from cloud.modal_verifier import Stage2Verdict, VerificationResult
from core.protocol import (
    FLAG_DIALOGUE_ACTIVE,
    FLAG_EMERGENCY_FALL,
    FLAG_MOTOR_ENABLE,
)
from vision.fall_detector import FallAssessment, OmniFallDetector, PostureState
from vision.med_verifier import MedicationVerifier
from vision.pose_tracker import (
    DisappearanceMode,
    PersonSkeleton,
    PortalTagDetector,
    SafeFollowerController,
)

logger = logging.getLogger("MediBot.Core.FSMArbiter")


class RobotMode(Enum):
    PROVISIONING = "PROVISIONING"
    IDLE_STANDBY = "IDLE_STANDBY"
    SAFE_FOLLOWING = "SAFE_FOLLOWING"
    ACTIVE_DIALOGUE = "ACTIVE_DIALOGUE"
    MEDICATION_CHECK = "MEDICATION_CHECK"
    CLOSED_DOOR_WATCH = "CLOSED_DOOR_WATCH"
    CRITICAL_MEDICAL_HOLD = "CRITICAL_MEDICAL_HOLD"
    VOCAL_TRIAGE_CHECK = "VOCAL_TRIAGE_CHECK"
    FALL_VERIFYING = "FALL_VERIFYING"
    EMERGENCY_FALL_LOCK = "EMERGENCY_FALL_LOCK"


# Higher rank wins preemption checks
MODE_PRIORITY: Dict[RobotMode, int] = {
    RobotMode.PROVISIONING: 0,
    RobotMode.IDLE_STANDBY: 10,
    RobotMode.SAFE_FOLLOWING: 20,
    RobotMode.ACTIVE_DIALOGUE: 30,
    RobotMode.MEDICATION_CHECK: 40,
    RobotMode.CLOSED_DOOR_WATCH: 50,
    RobotMode.CRITICAL_MEDICAL_HOLD: 55,
    RobotMode.VOCAL_TRIAGE_CHECK: 60,
    RobotMode.FALL_VERIFYING: 70,
    RobotMode.EMERGENCY_FALL_LOCK: 100,
}


@dataclass(frozen=True)
class FSMConfig:
    tracking_fps: float = 15.0
    dialogue_fps: float = 2.0
    provisioning_fps: float = 5.0
    heartbeat_interval_s: float = 300.0
    low_battery_warn_pct: int = 20
    low_battery_reset_pct: int = 25
    door_frame_tag_id: int = 0
    door_leaf_tag_id: int = 1
    door_grace_period_s: float = 600.0
    door_recheck_interval_s: float = 300.0
    standing_recovery_hold_s: float = 3.0
    plunge_triage_cooldown_s: float = 30.0
    med_schedule_window_min: int = 30
    med_absent_grace_s: float = 300.0
    default_med_timeout_s: float = 180.0
    start_in_provisioning: bool = False


@dataclass(frozen=True)
class FSMTickReport:
    mode: RobotMode
    target_vision_fps: float
    user_visible: bool
    vx_cmd: int
    wz_cmd: int
    motor_flags: int


def _default_qr_decode(frame_bgr: np.ndarray) -> Optional[str]:
    try:
        import cv2  # type: ignore

        detector = cv2.QRCodeDetector()
        decoded, _, _ = detector.detectAndDecode(frame_bgr)
        return decoded.strip() if decoded else None
    except Exception as exc:
        logger.debug("QR decode failed: %s", exc)
        return None


class MasterFSMArbiter:
    """Thread-safe Master FSM coordinating all MediBot subsystems."""

    def __init__(
        self,
        *,
        uart_daemon: Any,
        fcm_bridge: FirebaseFCMBridge,
        memory_manager: Any,
        follower: Optional[SafeFollowerController] = None,
        fall_detector: Optional[OmniFallDetector] = None,
        med_verifier: Optional[MedicationVerifier] = None,
        portal_detector: Optional[PortalTagDetector] = None,
        modal_verifier: Optional[Any] = None,
        voice_loop: Optional[Any] = None,
        camera_stream: Optional[Any] = None,
        config: Optional[FSMConfig] = None,
        speak_prompt_fn: Optional[Callable[[str], None]] = None,
        record_reply_audio_fn: Optional[Callable[[], Tuple[np.ndarray, int]]] = None,
        qr_decode_fn: Optional[Callable[[np.ndarray], Optional[str]]] = None,
        wifi_connect_fn: Optional[Callable[[str, str], bool]] = None,
        med_schedules_provider: Optional[Callable[[], List[Dict[str, Any]]]] = None,
        clock_fn: Optional[Callable[[], float]] = None,
        wall_dt_fn: Optional[Callable[[], datetime]] = None,
        run_async_workers: bool = True,
    ) -> None:
        self._lock = threading.RLock()
        self.uart = uart_daemon
        self.fcm = fcm_bridge
        self.memory = memory_manager
        self.follower = follower or SafeFollowerController()
        self.fall_detector = fall_detector or OmniFallDetector()
        self.med_verifier = med_verifier or MedicationVerifier()
        self.portal_detector = portal_detector or PortalTagDetector()
        self.modal_verifier = modal_verifier
        self.voice_loop = voice_loop
        self.camera_stream = camera_stream
        self.cfg = config or FSMConfig()

        self._speak_prompt_fn = speak_prompt_fn
        self._record_reply_audio_fn = record_reply_audio_fn
        self._qr_decode_fn = qr_decode_fn or _default_qr_decode
        self._wifi_connect_fn = wifi_connect_fn
        self._med_schedules_provider = med_schedules_provider
        self._clock = clock_fn or time.monotonic
        self._wall_dt = wall_dt_fn or datetime.now
        self._run_async = run_async_workers

        # Core FSM state
        self._mode: RobotMode = (
            RobotMode.PROVISIONING if self.cfg.start_in_provisioning else RobotMode.IDLE_STANDBY
        )
        self._user_visible: bool = False
        self._last_posture_state: PostureState = PostureState.NO_PERSON
        self._last_cmd_tuple: Tuple[int, int, int] = (0, 0, 0)

        # Dialogue & critical medical hold tracking
        self._resume_mode_after_dialogue: RobotMode = RobotMode.IDLE_STANDBY
        self._pending_critical_medical_hold: bool = False

        # Heartbeat & battery hysteresis
        self._last_heartbeat_ts: float = -1e9
        self._low_battery_alerted: bool = False

        # Fall verification & standing recovery
        self._verify_job_id: int = 0
        self._verify_in_flight: bool = False
        self._verify_recovered: bool = False
        self._verify_trigger_center: Optional[Tuple[float, float]] = None
        self._verify_trigger_odom: Tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._upright_since_ts: Optional[float] = None
        self._emergency_reason: str = ""
        self._handled_reset_ids: Set[str] = set()

        # P1 vocal triage check
        self._vocal_triage_in_flight: bool = False
        self._plunge_triage_cooldown_until: float = 0.0

        # Closed-door watch & auto-rescind
        self._door_closed_since_ts: Optional[float] = None
        self._next_door_check_ts: float = 0.0
        self._door_check_in_flight: bool = False
        self._pending_rescind_event_id: Optional[str] = None

        # Medication reminder & verification state
        self._resolved_meds_by_date: Dict[str, Set[str]] = {}
        self._active_med_schedule: Optional[Dict[str, Any]] = None
        self._active_med_date_key: str = ""
        self._med_started_ts: float = 0.0
        self._med_visible_countdown_start_ts: Optional[float] = None

        self._apply_mode_motor_policy(0, 0)
        self._emit_heartbeat(force=True, now_mono=self._clock())

    @property
    def mode(self) -> RobotMode:
        with self._lock:
            return self._mode

    @property
    def pending_rescind_event_id(self) -> Optional[str]:
        with self._lock:
            return self._pending_rescind_event_id

    # ------------------------------------------------------------------
    # Public Hooks for VoiceCompanionLoop
    # ------------------------------------------------------------------

    def on_dialogue_start(self) -> bool:
        """
        Called by VoiceCompanionLoop when a voice turn begins.
        Returns True if ACTIVE_DIALOGUE was entered, False if blocked by higher-priority state.
        """
        with self._lock:
            if self._mode in (
                RobotMode.PROVISIONING,
                RobotMode.EMERGENCY_FALL_LOCK,
                RobotMode.FALL_VERIFYING,
                RobotMode.VOCAL_TRIAGE_CHECK,
                RobotMode.CLOSED_DOOR_WATCH,
            ):
                logger.info("Ignoring dialogue start while in %s.", self._mode.value)
                return False

            if self._mode != RobotMode.ACTIVE_DIALOGUE:
                self._resume_mode_after_dialogue = self._mode
                self._transition_to(RobotMode.ACTIVE_DIALOGUE, now_mono=self._clock())
                self._apply_mode_motor_policy(0, 0)
            return True

    def on_dialogue_end(self) -> None:
        """
        Called by VoiceCompanionLoop when a voice turn finishes.
        Strictly a no-op if the FSM was preempted by an emergency or higher-priority state.
        """
        with self._lock:
            if self._mode != RobotMode.ACTIVE_DIALOGUE:
                return

            now_mono = self._clock()
            if self._pending_critical_medical_hold:
                self._pending_critical_medical_hold = False
                self._transition_to(RobotMode.CRITICAL_MEDICAL_HOLD, now_mono=now_mono)
                self._apply_mode_motor_policy(0, 0)
                return

            if self._resume_mode_after_dialogue in (
                RobotMode.MEDICATION_CHECK,
                RobotMode.CRITICAL_MEDICAL_HOLD,
            ):
                target = self._resume_mode_after_dialogue
            else:
                target = RobotMode.SAFE_FOLLOWING if self._user_visible else RobotMode.IDLE_STANDBY
            self._transition_to(target, now_mono=now_mono)
            self._apply_mode_motor_policy(0, 0)

    def on_triage_event(self, triage: ResolvedTriage, transcript: str) -> None:
        """
        Called immediately on token 1 when Gemma 4 resolves [INFO]/[ADVISORY]/[CRITICAL].
        Never calls preempt_for_emergency() so MediBot finishes speaking its clinical guidance.
        """
        severity = str(triage.severity).upper()
        proto_id = getattr(triage.selected_protocol, "condition_id", None) if triage.selected_protocol else None
        proto_title = getattr(triage.selected_protocol, "title", None) if triage.selected_protocol else None

        if severity == "CRITICAL":
            category = "CRITICAL_SYMPTOM_TRIAGE"
            title = f"Critical Medical Alert: {proto_title or 'Urgent Symptom Reported'}"
        elif severity == "ADVISORY":
            category = "FIRST_AID_ASSIST"
            title = f"First-Aid Advisory: {proto_title or 'Minor Medical Assistance'}"
        else:
            category = "CONVERSATION_TURN"
            title = "Routine Voice Check-In"

        spoken_preview = (triage.spoken_text or "").strip()
        if spoken_preview:
            summary = f'Elder said: "{transcript}". MediBot responded: {spoken_preview}'
        else:
            summary = f'Elder said: "{transcript}". MediBot is providing voice guidance now.'

        tel = self._safe_get_telemetry()
        meta: Dict[str, Any] = {
            "raw_tag": triage.raw_tag,
            "floor_locked": bool(triage.floor_locked),
            "fallback_used": bool(triage.fallback_used),
        }
        if proto_id:
            meta["matched_protocol"] = str(proto_id)
        if tel is not None:
            meta["battery_pct"] = int(tel.battery_pct)

        self.fcm.enqueue_event(
            severity=severity,
            category=category,
            title=title,
            summary=summary,
            rescindable=False,
            metadata=meta,
        )

        if severity == "CRITICAL":
            with self._lock:
                if self._mode == RobotMode.ACTIVE_DIALOGUE:
                    self._pending_critical_medical_hold = True
                elif MODE_PRIORITY[self._mode] < MODE_PRIORITY[RobotMode.CRITICAL_MEDICAL_HOLD]:
                    self._transition_to(RobotMode.CRITICAL_MEDICAL_HOLD, now_mono=self._clock())
                    self._apply_mode_motor_policy(0, 0)

    # ------------------------------------------------------------------
    # Authenticated Caregiver Resets (Local PIN & Remote Companion App)
    # ------------------------------------------------------------------

    def _perform_emergency_lock_reset(self, source: str = "caregiver") -> None:
        with self._lock:
            if self._mode != RobotMode.EMERGENCY_FALL_LOCK:
                return
            self._emergency_reason = ""
            self._verify_in_flight = False
            self._verify_recovered = False
            self._upright_since_ts = None
            self.fall_detector.reset()
            if self.voice_loop is not None:
                self.voice_loop.clear_emergency_preempt()
            self._transition_to(RobotMode.IDLE_STANDBY, now_mono=self._clock())
            self._apply_mode_motor_policy(0, 0)
            self.fcm.enqueue_event(
                severity="INFO",
                category="EMERGENCY_CLEARED",
                title="Emergency Fall Lock Cleared",
                summary="Caregiver verified safety and cleared the emergency lock.",
                rescindable=False,
                metadata={"source": source, "battery_pct": self._battery_pct()},
            )

    def _perform_critical_hold_clear(self) -> None:
        with self._lock:
            self._pending_critical_medical_hold = False
            if self._mode == RobotMode.CRITICAL_MEDICAL_HOLD:
                target = RobotMode.SAFE_FOLLOWING if self._user_visible else RobotMode.IDLE_STANDBY
                self._transition_to(target, now_mono=self._clock())
                self._apply_mode_motor_policy(0, 0)

    def reset_emergency_lock(self, auth_pin: str) -> bool:
        """Clears latched EMERGENCY_FALL_LOCK only with valid 6-digit family PIN."""
        if not self.memory.verify_family_pin(auth_pin):
            logger.warning("Rejected EMERGENCY_FALL_LOCK reset: invalid PIN.")
            return False
        self._perform_emergency_lock_reset(source="local_pin")
        return True

    def clear_critical_medical_hold(self, auth_pin: str) -> bool:
        """Clears stationary CRITICAL_MEDICAL_HOLD after caregiver acknowledgement."""
        if not self.memory.verify_family_pin(auth_pin):
            logger.warning("Rejected CRITICAL_MEDICAL_HOLD reset: invalid PIN.")
            return False
        self._perform_critical_hold_clear()
        return True

    def handle_remote_reset_command(self, cmd_doc: Dict[str, Any]) -> str:
        """
        Processes a Firestore robots/{robot_id}/commands/reset document authenticated
        by SHA-256 pair_pin_hash (zero plaintext PIN in Firestore).
        Returns 'ACKNOWLEDGED', 'REJECTED', or 'IGNORED'.
        """
        req_id = str(cmd_doc.get("request_id", "")).strip()
        status = str(cmd_doc.get("status", "")).upper()
        command = str(cmd_doc.get("command", "")).upper()
        pin_hash = str(cmd_doc.get("pair_pin_hash", "")).strip()

        with self._lock:
            if not req_id or status != "PENDING" or req_id in self._handled_reset_ids:
                return "IGNORED"

            if len(self._handled_reset_ids) > 256:
                self._handled_reset_ids.clear()
            self._handled_reset_ids.add(req_id)

            if not self.memory.verify_family_pin_hash(pin_hash):
                logger.warning("Rejected remote reset '%s' (%s): invalid pair_pin_hash.", req_id, command)
                return "REJECTED"

            if command == "RESET_EMERGENCY_FALL_LOCK":
                self._perform_emergency_lock_reset(source="remote_companion_app")
                self._speak_async("Emergency lock has been cleared by your family.")
                return "ACKNOWLEDGED"

            if command == "CLEAR_CRITICAL_MEDICAL_HOLD":
                self._perform_critical_hold_clear()
                self._speak_async("Your family has acknowledged the alert. I am resuming standby.")
                return "ACKNOWLEDGED"

            logger.warning("Rejected unknown remote reset command '%s' (%s).", command, req_id)
            return "REJECTED"

    # ------------------------------------------------------------------
    # Main Per-Frame Vision & Orchestration Step
    # ------------------------------------------------------------------

    def step_vision_frame(
        self,
        frame_bgr: Optional[np.ndarray],
        skeleton: Optional[PersonSkeleton],
        *,
        buffered_replay_skeletons: Optional[List[PersonSkeleton]] = None,
    ) -> FSMTickReport:
        """
        Single-frame arbitration step called by the Vision loop.
        Uses self._clock() and self._wall_dt() as the single authoritative time source.
        """
        t_mono = float(self._clock())
        t_wall = self._wall_dt()

        # Feed skeleton history into ModalFallVerifier's assembler continuously
        if self.modal_verifier is not None and hasattr(self.modal_verifier, "assembler"):
            try:
                self.modal_verifier.assembler.record_skeleton(skeleton)
            except Exception as exc:
                logger.debug("assembler.record_skeleton failed: %s", exc)

        with self._lock:
            self._check_battery_alert()
            self._emit_heartbeat(force=False, now_mono=t_mono)

            if self._mode == RobotMode.PROVISIONING:
                self._handle_provisioning_frame(frame_bgr, t_mono)
                vx, wz, fl = self._apply_mode_motor_policy(0, 0)
                return FSMTickReport(self._mode, self.target_vision_fps(), False, vx, wz, fl)

            obs = self.follower.observe_and_control(
                skeleton, buffered_replay_skeletons=buffered_replay_skeletons
            )
            self._user_visible = bool(obs.target_visible)
            odom_tuple = self._odom_tuple()
            fall_assessment: FallAssessment = self.fall_detector.evaluate(
                skeleton,
                robot_odom=odom_tuple,
                is_docking_transit=False,
            )
            self._last_posture_state = fall_assessment.state

            # Auto-rescind any pending closed-door ADVISORY once elder reappears
            if self._user_visible:
                self._door_closed_since_ts = None
                self._plunge_triage_cooldown_until = 0.0
                self._maybe_auto_rescind_door_alert()

            # Prewarm stateless Modal GPU container during Stage-1 anomaly debouncing
            if (
                fall_assessment.state == PostureState.ANOMALY_DEBOUNCING
                and self.modal_verifier is not None
                and hasattr(self.modal_verifier, "trigger_prewarm_async")
            ):
                self.modal_verifier.trigger_prewarm_async()

            # Latched EMERGENCY_FALL_LOCK: re-assert hardware brake every tick
            if self._mode == RobotMode.EMERGENCY_FALL_LOCK:
                vx, wz, fl = self._apply_mode_motor_policy(0, 0)
                return FSMTickReport(self._mode, self.target_vision_fps(), self._user_visible, vx, wz, fl)

            # FALL_VERIFYING: check for sustained standing recovery while VLM runs
            if self._mode == RobotMode.FALL_VERIFYING:
                self._handle_fall_verifying_tick(skeleton, fall_assessment, t_mono)
                vx, wz, fl = self._apply_mode_motor_policy(0, 0)
                return FSMTickReport(self._mode, self.target_vision_fps(), self._user_visible, vx, wz, fl)

            # Highest-priority physical fall preemption
            if fall_assessment.is_fall_suspected:
                self._start_fall_verification(
                    skeleton=skeleton,
                    is_fast_plunge=fall_assessment.immediate_vocal_check,
                    odom_tuple=odom_tuple,
                    now_mono=t_mono,
                    speak_immediate_check=fall_assessment.immediate_vocal_check,
                    trigger_reason=f"Stage-1 {fall_assessment.anomaly_mode}",
                )
                vx, wz, fl = self._apply_mode_motor_policy(0, 0)
                return FSMTickReport(self._mode, self.target_vision_fps(), self._user_visible, vx, wz, fl)

            # P1 Occlusion / Bottom Blind-Spot Plunge -> VOCAL_TRIAGE_CHECK first (DPIA invariant)
            if (
                obs.disappearance_mode == DisappearanceMode.PLUNGED_BOTTOM_BLIND_SPOT
                and t_mono >= self._plunge_triage_cooldown_until
                and MODE_PRIORITY[self._mode] < MODE_PRIORITY[RobotMode.VOCAL_TRIAGE_CHECK]
            ):
                self._start_vocal_triage_check(odom_tuple=odom_tuple, now_mono=t_mono)
                vx, wz, fl = self._apply_mode_motor_policy(0, 0)
                return FSMTickReport(self._mode, self.target_vision_fps(), self._user_visible, vx, wz, fl)

            # Active async vocal/door checks hold position until worker finishes
            if self._mode in (RobotMode.VOCAL_TRIAGE_CHECK, RobotMode.CLOSED_DOOR_WATCH):
                vx, wz, fl = self._apply_mode_motor_policy(0, 0)
                return FSMTickReport(self._mode, self.target_vision_fps(), self._user_visible, vx, wz, fl)

            # Active dialogue or critical medical hold -> remain stationary
            if self._mode in (RobotMode.ACTIVE_DIALOGUE, RobotMode.CRITICAL_MEDICAL_HOLD):
                vx, wz, fl = self._apply_mode_motor_policy(0, 0)
                return FSMTickReport(self._mode, self.target_vision_fps(), self._user_visible, vx, wz, fl)

            # Closed-door ArUco watch (when elder vanished behind closed door)
            if (
                not self._user_visible
                and obs.disappearance_mode == DisappearanceMode.OCCLUDED_OR_DOORWAY
                and frame_bgr is not None
                and self._is_door_closed_in_frame(frame_bgr)
            ):
                if self._door_closed_since_ts is None:
                    self._door_closed_since_ts = t_mono
                elapsed_closed = t_mono - self._door_closed_since_ts
                if (
                    elapsed_closed >= self.cfg.door_grace_period_s
                    and t_mono >= self._next_door_check_ts
                    and MODE_PRIORITY[self._mode] < MODE_PRIORITY[RobotMode.CLOSED_DOOR_WATCH]
                ):
                    self._start_closed_door_watch(now_mono=t_mono)
                    vx, wz, fl = self._apply_mode_motor_policy(0, 0)
                    return FSMTickReport(self._mode, self.target_vision_fps(), False, vx, wz, fl)

            # Medication schedule trigger & verification
            if self._mode == RobotMode.MEDICATION_CHECK:
                self._handle_medication_check_tick(skeleton, t_mono)
                if self._mode == RobotMode.MEDICATION_CHECK:
                    if self._user_visible:
                        vx, wz, fl = self._apply_mode_motor_policy(0, 0)
                    else:
                        vx, wz, fl = self._send_raw_cmd(0, 0, FLAG_MOTOR_ENABLE)
                    return FSMTickReport(self._mode, self.target_vision_fps(), self._user_visible, vx, wz, fl)
            else:
                due_sched = self._find_due_medication_schedule(t_wall)
                if due_sched is not None and MODE_PRIORITY[self._mode] < MODE_PRIORITY[RobotMode.MEDICATION_CHECK]:
                    self._start_medication_check(due_sched, t_wall, t_mono)
                    vx, wz, fl = self._apply_mode_motor_policy(0, 0)
                    return FSMTickReport(self._mode, self.target_vision_fps(), self._user_visible, vx, wz, fl)

            # Normal tracking vs idle standby
            if self._user_visible:
                if self._mode != RobotMode.SAFE_FOLLOWING:
                    self._transition_to(RobotMode.SAFE_FOLLOWING, now_mono=t_mono)
                vx, wz, fl = self._apply_mode_motor_policy(obs.vx_cmd, obs.wz_cmd)
            else:
                if self._mode != RobotMode.IDLE_STANDBY:
                    self._transition_to(RobotMode.IDLE_STANDBY, now_mono=t_mono)
                vx, wz, fl = self._apply_mode_motor_policy(0, 0)

            return FSMTickReport(self._mode, self.target_vision_fps(), self._user_visible, vx, wz, fl)

    def target_vision_fps(self) -> float:
        with self._lock:
            if self._mode == RobotMode.PROVISIONING:
                return self.cfg.provisioning_fps
            if self._mode in (
                RobotMode.ACTIVE_DIALOGUE,
                RobotMode.CRITICAL_MEDICAL_HOLD,
                RobotMode.CLOSED_DOOR_WATCH,
                RobotMode.VOCAL_TRIAGE_CHECK,
                RobotMode.EMERGENCY_FALL_LOCK,
            ):
                return self.cfg.dialogue_fps
            return self.cfg.tracking_fps

    # ------------------------------------------------------------------
    # Provisioning Handler
    # ------------------------------------------------------------------

    def _handle_provisioning_frame(self, frame_bgr: Optional[np.ndarray], now_mono: float) -> None:
        if frame_bgr is None:
            return
        raw_qr = self._qr_decode_fn(frame_bgr)
        if not raw_qr:
            return
        try:
            payload = self.memory.apply_qr_provisioning(raw_qr)
        except Exception as exc:
            logger.warning("Rejected invalid provisioning QR: %s", exc)
            return

        if self._wifi_connect_fn is not None:
            ok = self._wifi_connect_fn(payload.ssid, payload.psk)
            if not ok:
                logger.error("Wi-Fi provisioning failed for SSID '%s'; staying in PROVISIONING.", payload.ssid)
                return

        self.fcm.set_robot_id(payload.robot_id)
        self._transition_to(RobotMode.IDLE_STANDBY, now_mono=now_mono)
        self.fcm.enqueue_event(
            severity="INFO",
            category="PROVISIONING_COMPLETE",
            title="MediBot Paired and Online",
            summary=f"MediBot connected to Wi-Fi '{payload.ssid}' and is ready to monitor.",
            rescindable=False,
            metadata={"robot_id": payload.robot_id, "battery_pct": self._battery_pct()},
        )
        self._speak_async("Wi-Fi is connected and I am ready to help.")

    # ------------------------------------------------------------------
    # Fall Verification & Standing Recovery
    # ------------------------------------------------------------------

    def _start_fall_verification(
        self,
        *,
        skeleton: Optional[PersonSkeleton],
        is_fast_plunge: bool,
        odom_tuple: Tuple[float, float, float],
        now_mono: float,
        speak_immediate_check: bool,
        trigger_reason: str,
    ) -> None:
        self._verify_job_id += 1
        job_id = self._verify_job_id
        self._verify_in_flight = True
        self._verify_recovered = False
        self._upright_since_ts = None
        self._verify_trigger_odom = odom_tuple
        self._verify_trigger_center = self._extract_skeleton_center(skeleton)
        self._transition_to(RobotMode.FALL_VERIFYING, now_mono=now_mono)
        self._apply_mode_motor_policy(0, 0)

        if speak_immediate_check:
            self._speak_async("I saw a sudden movement. Are you okay? Please stay still while I check.")

        def _worker() -> None:
            result = self._run_stage2_verifier(skeleton=skeleton, is_fast_plunge=is_fast_plunge)
            self._on_fall_verification_complete(job_id, result, trigger_reason)

        self._spawn(_worker, f"FallVerify-{job_id}")

    def _run_stage2_verifier(
        self, *, skeleton: Optional[PersonSkeleton], is_fast_plunge: bool
    ) -> VerificationResult:
        if self.modal_verifier is None or self.camera_stream is None:
            return VerificationResult(
                verdict=Stage2Verdict.FALL_CONFIRMED,
                scene_class="ON_FLOOR_FALL",
                confidence=1.0,
                spatial_reasoning="Verifier unavailable; fail-closed safety latch.",
                used_offline_failover=True,
                served_by="fail_closed_fallback",
                frames_evaluated=0,
                reason="missing_verifier",
            )
        try:
            return self.modal_verifier.assemble_and_verify(
                self.camera_stream, skeleton, is_fast_plunge=is_fast_plunge
            )
        except Exception as exc:
            logger.error("Stage-2 verifier raised exception (%s); failing closed.", exc)
            return VerificationResult(
                verdict=Stage2Verdict.FALL_CONFIRMED,
                scene_class="ON_FLOOR_FALL",
                confidence=0.0,
                spatial_reasoning=f"Verifier error: {exc}",
                used_offline_failover=True,
                served_by="exception_fail_closed",
                frames_evaluated=0,
                reason=str(exc),
            )

    def _handle_fall_verifying_tick(
        self,
        skeleton: Optional[PersonSkeleton],
        assessment: FallAssessment,
        now_mono: float,
    ) -> None:
        if (
            assessment.state == PostureState.UPRIGHT_OR_SEATED
            and skeleton is not None
            and skeleton.has_core_torso
        ):
            if self._upright_since_ts is None:
                self._upright_since_ts = now_mono
            elif (now_mono - self._upright_since_ts) >= self.cfg.standing_recovery_hold_s:
                logger.info("Sustained upright recovery detected during FALL_VERIFYING; releasing lock.")
                self._verify_recovered = True
                self._upright_since_ts = None
                if self.voice_loop is not None:
                    self.voice_loop.clear_emergency_preempt()
                self._transition_to(RobotMode.SAFE_FOLLOWING, now_mono=now_mono)
        else:
            self._upright_since_ts = None

    def _on_fall_verification_complete(
        self, job_id: int, result: VerificationResult, trigger_reason: str
    ) -> None:
        with self._lock:
            if job_id != self._verify_job_id:
                return
            self._verify_in_flight = False
            now_mono = float(self._clock())

            if self._verify_recovered:
                # Clear any late offline-failover voice preemption triggered after standing recovery
                if self.voice_loop is not None and self._mode != RobotMode.EMERGENCY_FALL_LOCK:
                    self.voice_loop.clear_emergency_preempt()
                if result.verdict == Stage2Verdict.FALL_CONFIRMED:
                    self.fcm.enqueue_event(
                        severity="ADVISORY",
                        category="RECOVERED_FALL_DETECTED",
                        title="Possible Fall Detected (Elder Stood Back Up)",
                        summary=(
                            "MediBot detected a possible fall, and your loved one appears "
                            "to have stood back up unassisted. Please check in soon."
                        ),
                        rescindable=False,
                        metadata={
                            "scene_class": result.scene_class,
                            "confidence": round(float(result.confidence), 3),
                            "served_by": result.served_by,
                            "trigger_reason": trigger_reason,
                            "battery_pct": self._battery_pct(),
                        },
                    )
                return

            if result.verdict == Stage2Verdict.SAFE:
                if (
                    self._verify_trigger_center is not None
                    and str(result.scene_class).upper() == "SUPPORTED_BY_FURNITURE"
                ):
                    cx, cy = self._verify_trigger_center
                    self.fall_detector.latch_safe_resting_zone(cx, cy, self._verify_trigger_odom)
                if self.voice_loop is not None:
                    self.voice_loop.clear_emergency_preempt()
                target = RobotMode.SAFE_FOLLOWING if self._user_visible else RobotMode.IDLE_STANDBY
                self._transition_to(target, now_mono=now_mono)
                self._apply_mode_motor_policy(0, 0)
                return

            self._engage_emergency_fall_lock(
                reason=f"Stage-2 {result.scene_class} ({result.served_by})",
                title="Emergency Fall Confirmed",
                summary=(
                    "MediBot detected a fall and locked its wheels for safety. "
                    "Please check on your loved one immediately."
                ),
                metadata={
                    "scene_class": result.scene_class,
                    "confidence": round(float(result.confidence), 3),
                    "served_by": result.served_by,
                    "trigger_reason": trigger_reason,
                    "used_offline_failover": bool(result.used_offline_failover),
                    "battery_pct": self._battery_pct(),
                },
                now_mono=now_mono,
            )

    def _engage_emergency_fall_lock(
        self,
        *,
        reason: str,
        title: str,
        summary: str,
        metadata: Dict[str, Any],
        now_mono: float,
    ) -> None:
        self._emergency_reason = reason
        self._transition_to(RobotMode.EMERGENCY_FALL_LOCK, now_mono=now_mono)
        self._apply_mode_motor_policy(0, 0)
        if self.voice_loop is not None:
            self.voice_loop.preempt_for_emergency()
        self.fcm.enqueue_event(
            severity="CRITICAL",
            category="FALL_CONFIRMED",
            title=title,
            summary=summary,
            rescindable=False,
            metadata=metadata,
        )
        self._speak_async("I have alerted your family for help. Please stay still; help is on the way.")

    # ------------------------------------------------------------------
    # P1 Occlusion Vocal Triage (Privacy Gate before Cloud Scan)
    # ------------------------------------------------------------------

    def _start_vocal_triage_check(
        self, *, odom_tuple: Tuple[float, float, float], now_mono: float
    ) -> None:
        if self._vocal_triage_in_flight:
            return
        self._vocal_triage_in_flight = True
        self._transition_to(RobotMode.VOCAL_TRIAGE_CHECK, now_mono=now_mono)
        self._apply_mode_motor_policy(0, 0)

        def _worker() -> None:
            state = self._run_vocal_check_exchange("I lost sight of you suddenly. Are you okay?")
            self._on_vocal_triage_complete(state, odom_tuple)

        self._spawn(_worker, "VocalTriageCheck")

    def _on_vocal_triage_complete(
        self, state: DoorTriageState, odom_tuple: Tuple[float, float, float]
    ) -> None:
        with self._lock:
            self._vocal_triage_in_flight = False
            if self._mode != RobotMode.VOCAL_TRIAGE_CHECK:
                return
            now_mono = float(self._clock())

            if state == DoorTriageState.CONFIRMED_OK:
                self._plunge_triage_cooldown_until = now_mono + self.cfg.plunge_triage_cooldown_s
                target = RobotMode.SAFE_FOLLOWING if self._user_visible else RobotMode.IDLE_STANDBY
                self._transition_to(target, now_mono=now_mono)
                self._apply_mode_motor_policy(0, 0)
                return

            if state == DoorTriageState.DISTRESS_DETECTED:
                self._engage_emergency_fall_lock(
                    reason="P1_OCCLUSION_VOCAL_DISTRESS",
                    title="Emergency: Elder Distress Reported",
                    summary="Your loved one moved out of view and asked for help during a voice safety check.",
                    metadata={"triage_state": state.value, "battery_pct": self._battery_pct()},
                    now_mono=now_mono,
                )
                return

            # If elder already returned visibly upright while we were listening, skip P1 cloud upload
            if self._user_visible and self._last_posture_state == PostureState.UPRIGHT_OR_SEATED:
                self._transition_to(RobotMode.SAFE_FOLLOWING, now_mono=now_mono)
                self._apply_mode_motor_policy(0, 0)
                return

            self._start_fall_verification(
                skeleton=None,
                is_fast_plunge=False,
                odom_tuple=odom_tuple,
                now_mono=now_mono,
                speak_immediate_check=False,
                trigger_reason="P1_OCCLUSION_NO_VOCAL_RESPONSE",
            )

    # ------------------------------------------------------------------
    # Closed-Door ArUco Watch & Auto-Rescind
    # ------------------------------------------------------------------

    def _is_door_closed_in_frame(self, frame_bgr: np.ndarray) -> bool:
        try:
            tags = self.portal_detector.detect_tags(frame_bgr)
            return PortalTagDetector.is_door_closed(
                tags, self.cfg.door_frame_tag_id, self.cfg.door_leaf_tag_id
            )
        except Exception as exc:
            logger.debug("PortalTagDetector failed: %s", exc)
            return False

    def _start_closed_door_watch(self, *, now_mono: float) -> None:
        if self._door_check_in_flight:
            return
        self._door_check_in_flight = True
        self._transition_to(RobotMode.CLOSED_DOOR_WATCH, now_mono=now_mono)
        self._apply_mode_motor_policy(0, 0)

        def _worker() -> None:
            state = self._run_vocal_check_exchange("Just checking in through the door. Is everything okay in there?")
            self._on_closed_door_check_complete(state)

        self._spawn(_worker, "ClosedDoorWatch")

    def _on_closed_door_check_complete(self, state: DoorTriageState) -> None:
        with self._lock:
            self._door_check_in_flight = False
            if self._mode != RobotMode.CLOSED_DOOR_WATCH:
                return
            now_mono = float(self._clock())

            if state == DoorTriageState.CONFIRMED_OK:
                self._next_door_check_ts = now_mono + self.cfg.door_recheck_interval_s
                self._transition_to(RobotMode.IDLE_STANDBY, now_mono=now_mono)
                self._apply_mode_motor_policy(0, 0)
                return

            if state == DoorTriageState.DISTRESS_DETECTED:
                self._engage_emergency_fall_lock(
                    reason="CLOSED_DOOR_DISTRESS",
                    title="Emergency: Distress Behind Closed Door",
                    summary="Your loved one called for help behind a closed door. Please check immediately.",
                    metadata={"triage_state": state.value, "battery_pct": self._battery_pct()},
                    now_mono=now_mono,
                )
                return

            evt = self.fcm.enqueue_event(
                severity="ADVISORY",
                category="CLOSED_DOOR_UNACCOUNTED",
                title="No Response Behind Closed Door",
                summary="Your loved one has been behind a closed door for an extended time and did not answer a voice check.",
                rescindable=True,
                metadata={"triage_state": state.value, "battery_pct": self._battery_pct()},
            )
            self._pending_rescind_event_id = evt["event_id"]
            self._next_door_check_ts = now_mono + self.cfg.door_recheck_interval_s
            self._transition_to(RobotMode.IDLE_STANDBY, now_mono=now_mono)
            self._apply_mode_motor_policy(0, 0)

    def _maybe_auto_rescind_door_alert(self) -> None:
        if not self._pending_rescind_event_id:
            return
        orig_id = self._pending_rescind_event_id
        self._pending_rescind_event_id = None
        self.fcm.enqueue_event(
            severity="INFO",
            category="CLOSED_DOOR_RESCIND",
            title="All Clear: Returned Safely",
            summary="Your loved one came out safely. The earlier closed-door advisory has been cleared.",
            rescindable=False,
            metadata={"rescinded_event_id": orig_id, "battery_pct": self._battery_pct()},
        )

    def _run_vocal_check_exchange(self, prompt_text: str) -> DoorTriageState:
        # Runs outside self._lock in worker thread: finish speaking before recording reply
        self._speak_blocking(prompt_text)
        if self._record_reply_audio_fn is None or self.voice_loop is None:
            return DoorTriageState.NO_RESPONSE
        try:
            pcm, sr = self._record_reply_audio_fn()
            if pcm is None or len(pcm) == 0:
                return DoorTriageState.NO_RESPONSE
            return self.voice_loop.evaluate_closed_door_audio(pcm, sample_rate=sr)
        except Exception as exc:
            logger.error("Vocal check exchange failed: %s", exc)
            return DoorTriageState.NO_RESPONSE

    # ------------------------------------------------------------------
    # Medication Reminders & Verification
    # ------------------------------------------------------------------

    def _load_med_schedules(self) -> List[Dict[str, Any]]:
        if self._med_schedules_provider is not None:
            return list(self._med_schedules_provider())
        path = getattr(self.memory, "med_schedule_path", None)
        if not path:
            return []
        try:
            raw = json.loads(Path(path).read_text(encoding="utf-8"))
            if isinstance(raw, dict) and isinstance(raw.get("schedules"), list):
                return list(raw["schedules"])
            if isinstance(raw, list):
                return list(raw)
        except Exception:
            return []
        return []

    def _find_due_medication_schedule(self, now_wall: datetime) -> Optional[Dict[str, Any]]:
        date_key = now_wall.strftime("%Y-%m-%d")
        done_today = self._resolved_meds_by_date.get(date_key, set())
        now_mins = now_wall.hour * 60 + now_wall.minute

        for sched in self._load_med_schedules():
            if not sched.get("enabled", True):
                continue
            sid = str(sched.get("schedule_id", ""))
            if not sid or sid in done_today:
                continue
            t_str = str(sched.get("scheduled_time_24h", ""))
            try:
                hh, mm = [int(x) for x in t_str.split(":")]
                sched_mins = hh * 60 + mm
            except Exception:
                continue
            delta = now_mins - sched_mins
            if 0 <= delta <= self.cfg.med_schedule_window_min:
                return sched
        return None

    def _start_medication_check(
        self, sched: Dict[str, Any], now_wall: datetime, now_mono: float
    ) -> None:
        self.med_verifier.reset()
        self._active_med_schedule = dict(sched)
        self._active_med_date_key = now_wall.strftime("%Y-%m-%d")
        self._med_started_ts = now_mono
        self._med_visible_countdown_start_ts = now_mono if self._user_visible else None
        self._transition_to(RobotMode.MEDICATION_CHECK, now_mono=now_mono)
        med_name = sched.get("medication_name", "your medication")
        dosage = sched.get("dosage_instructions", "")
        self._speak_async(f"It is time for {med_name}. {dosage}".strip())

    def _handle_medication_check_tick(
        self, skeleton: Optional[PersonSkeleton], now_mono: float
    ) -> None:
        sched = self._active_med_schedule
        if sched is None:
            self._transition_to(RobotMode.IDLE_STANDBY, now_mono=now_mono)
            return

        timeout_s = float(sched.get("verification_timeout_sec", self.cfg.default_med_timeout_s))
        if self._user_visible and self._med_visible_countdown_start_ts is None:
            self._med_visible_countdown_start_ts = now_mono

        status = self.med_verifier.update(skeleton)
        if status.intake_confirmed:
            self._mark_med_resolved(sched)
            self.fcm.enqueue_event(
                severity="INFO",
                category="MEDICATION_VERIFIED",
                title=f"Medication Verified: {sched.get('medication_name', 'Medication')}",
                summary=f"Confirmed scheduled medication '{sched.get('medication_name', '')}' was taken on time.",
                rescindable=False,
                metadata={
                    "schedule_id": str(sched.get("schedule_id", "")),
                    "hold_duration_s": round(float(status.hold_duration_s), 2),
                    "battery_pct": self._battery_pct(),
                },
            )
            self._speak_async("Thank you, I have recorded that you took your medication.")
            self._active_med_schedule = None
            target = RobotMode.SAFE_FOLLOWING if self._user_visible else RobotMode.IDLE_STANDBY
            self._transition_to(target, now_mono=now_mono)
            return

        visible_expired = (
            self._med_visible_countdown_start_ts is not None
            and (now_mono - self._med_visible_countdown_start_ts) >= timeout_s
        )
        absent_expired = (now_mono - self._med_started_ts) >= (timeout_s + self.cfg.med_absent_grace_s)

        if visible_expired or absent_expired:
            self._mark_med_resolved(sched)
            self.fcm.enqueue_event(
                severity="CRITICAL",
                category="MEDICATION_MISSED",
                title=f"Medication Missed: {sched.get('medication_name', 'Medication')}",
                summary=(
                    f"Scheduled medication '{sched.get('medication_name', '')}' was not confirmed "
                    "within the reminder window."
                ),
                rescindable=False,
                metadata={
                    "schedule_id": str(sched.get("schedule_id", "")),
                    "user_visible": self._user_visible,
                    "battery_pct": self._battery_pct(),
                },
            )
            self._active_med_schedule = None
            target = RobotMode.SAFE_FOLLOWING if self._user_visible else RobotMode.IDLE_STANDBY
            self._transition_to(target, now_mono=now_mono)

    def _mark_med_resolved(self, sched: Dict[str, Any]) -> None:
        sid = str(sched.get("schedule_id", ""))
        if not sid:
            return
        self._resolved_meds_by_date.setdefault(self._active_med_date_key, set()).add(sid)

    # ------------------------------------------------------------------
    # Low-Level Helpers (Motors, Heartbeat, Battery, Speech, Threading)
    # ------------------------------------------------------------------

    def _transition_to(self, new_mode: RobotMode, *, now_mono: float) -> None:
        if new_mode == self._mode:
            return
        old = self._mode
        self._mode = new_mode
        logger.info("FSM Transition: %s -> %s", old.value, new_mode.value)
        self._emit_heartbeat(force=True, now_mono=now_mono)

    def _apply_mode_motor_policy(self, desired_vx: int, desired_wz: int) -> Tuple[int, int, int]:
        if self._mode == RobotMode.EMERGENCY_FALL_LOCK:
            self.uart.trigger_emergency_fall_lock()
            self._last_cmd_tuple = (0, 0, FLAG_MOTOR_ENABLE | FLAG_EMERGENCY_FALL)
            return self._last_cmd_tuple

        if self._mode == RobotMode.PROVISIONING:
            return self._send_raw_cmd(0, 0, 0)

        if self._mode in (
            RobotMode.ACTIVE_DIALOGUE,
            RobotMode.CRITICAL_MEDICAL_HOLD,
            RobotMode.MEDICATION_CHECK,
            RobotMode.CLOSED_DOOR_WATCH,
            RobotMode.VOCAL_TRIAGE_CHECK,
            RobotMode.FALL_VERIFYING,
        ):
            return self._send_raw_cmd(0, 0, FLAG_MOTOR_ENABLE | FLAG_DIALOGUE_ACTIVE)

        if self._mode == RobotMode.SAFE_FOLLOWING:
            return self._send_raw_cmd(int(desired_vx), int(desired_wz), FLAG_MOTOR_ENABLE)

        return self._send_raw_cmd(0, 0, FLAG_MOTOR_ENABLE)

    def _send_raw_cmd(self, vx: int, wz: int, flags: int) -> Tuple[int, int, int]:
        self.uart.set_command(vx=vx, wz=wz, flags=flags)
        self._last_cmd_tuple = (vx, wz, flags)
        return self._last_cmd_tuple

    def _emit_heartbeat(self, *, force: bool, now_mono: float) -> None:
        if not force and (now_mono - self._last_heartbeat_ts) < self.cfg.heartbeat_interval_s:
            return
        self._last_heartbeat_ts = now_mono
        tel = self._safe_get_telemetry()
        self.fcm.enqueue_heartbeat(
            battery_pct=int(tel.battery_pct) if tel is not None else 100,
            motor_stalled=bool(tel.is_stalled) if tel is not None else False,
            current_mode=self._mode.value,
            user_visible=self._user_visible,
            sonar_min_cm=int(tel.sonar_dist_cm) if tel is not None else 255,
        )

    def _check_battery_alert(self) -> None:
        tel = self._safe_get_telemetry()
        if tel is None:
            return
        pct = int(tel.battery_pct)
        if pct <= self.cfg.low_battery_warn_pct and not self._low_battery_alerted:
            self._low_battery_alerted = True
            self.fcm.enqueue_event(
                severity="ADVISORY",
                category="LOW_BATTERY",
                title="MediBot Battery Low",
                summary=f"MediBot battery dropped to {pct}%. Please dock the robot to recharge.",
                rescindable=False,
                metadata={"battery_pct": pct},
            )
        elif pct > self.cfg.low_battery_reset_pct and self._low_battery_alerted:
            self._low_battery_alerted = False

    def _safe_get_telemetry(self) -> Any:
        try:
            return self.uart.get_telemetry()
        except Exception:
            return None

    def _battery_pct(self) -> int:
        tel = self._safe_get_telemetry()
        return int(tel.battery_pct) if tel is not None else 100

    def _odom_tuple(self) -> Tuple[float, float, float]:
        try:
            pose = self.uart.get_pose()
            return (float(pose.x_cm), float(pose.y_cm), float(pose.theta_deg))
        except Exception:
            return (0.0, 0.0, 0.0)

    @staticmethod
    def _extract_skeleton_center(skeleton: Optional[PersonSkeleton]) -> Optional[Tuple[float, float]]:
        if skeleton is None:
            return None
        if getattr(skeleton, "bbox", None) is not None:
            return skeleton.bbox.center
        try:
            sx, sy = skeleton.shoulder_midpoint
            hx, hy = skeleton.hip_midpoint
            return ((sx + hx) * 0.5, (sy + hy) * 0.5)
        except Exception:
            return None

    def _speak_blocking(self, text: str) -> None:
        if self._speak_prompt_fn is None or not text:
            return
        try:
            self._speak_prompt_fn(text)
        except Exception as exc:
            logger.warning("Prompt TTS failed: %s", exc)

    def _speak_async(self, text: str) -> None:
        if self._speak_prompt_fn is None or not text:
            return
        self._spawn(lambda: self._speak_blocking(text), "PromptTTS")

    def _spawn(self, target: Callable[[], None], name: str) -> None:
        if self._run_async:
            threading.Thread(target=target, name=name, daemon=True).start()
        else:
            target()