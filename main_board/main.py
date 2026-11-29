"""
MediBot Production Runtime Entrypoint (Subsystem 5).

Consolidates:
  - 50 Hz Pico UART Daemon (or in-process MockPicoServer via --mock-pico)
  - 30 FPS Ring-Buffered Camera + YOLO26n-pose + Retroactive Replay
  - Single-Owner Microphone VAD Arbiter + VoiceCompanionLoop (Gemma 4 E2B + Clinical RAG)
  - Stage-2 Privacy-Masked Cloud Fall Verifier (Modal Qwen3.6 + Offline Gemma 4 Failover)
  - Non-Blocking Firebase Firestore/FCM Bridge + Profile/Schedule Sync + Remote Reset Poller
  - MasterFSMArbiter + Optional Raspberry Pi 5 Per-Thread Core Pinning
"""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path
import queue
import signal
import subprocess
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import yaml

# Ensure main_board/ is on sys.path whether invoked from repo root or main_board/
MAIN_BOARD_DIR = Path(__file__).resolve().parent
if str(MAIN_BOARD_DIR) not in sys.path:
    sys.path.insert(0, str(MAIN_BOARD_DIR))

from ai.llm_engine import MediBotLLMEngine
from ai.medical_rag import MedicalRAG
from ai.memory_compressor import MedicalProfileProposal, MemoryCompressor
from ai.memory_manager import CompanionMemoryManager
from ai.voice_loop import VoiceCompanionLoop
from cloud.fcm_bridge import FirebaseFCMBridge
from cloud.modal_verifier import ModalFallVerifier
from core.fsm_arbiter import FSMConfig, MasterFSMArbiter, RobotMode
from core.uart_daemon import UARTDaemon
from hal.audio import (
    AudioHalfDuplexController,
    MicrophoneVADCapture,
    PiperTTSClient,
    WhisperASRClient,
)
from hal.camera import CameraStream
from vision.fall_detector import OmniFallDetector
from vision.med_verifier import MedicationVerifier
from vision.pose_tracker import (
    DetectionBox,
    PersonSkeleton,
    PortalTagDetector,
    SafeFollowerController,
)
from vision.privacy_masker import SegmentationPrivacyMasker

logger = logging.getLogger("MediBot.Main")


def _resolve_path(rel_or_abs: Optional[str]) -> str:
    if not rel_or_abs:
        return ""
    p = Path(rel_or_abs)
    return str(p if p.is_absolute() else (MAIN_BOARD_DIR / p))


def _pin_current_thread(cores: Optional[Sequence[int]], enabled: bool) -> None:
    if not enabled or not cores or not hasattr(os, "sched_setaffinity"):
        return
    try:
        os.sched_setaffinity(0, set(int(c) for c in cores))
        logger.info("Pinned thread '%s' to CPU cores %s", threading.current_thread().name, list(cores))
    except Exception as exc:
        logger.warning("Failed to pin thread '%s' to cores %s: %s", threading.current_thread().name, cores, exc)


def _connect_wifi_nmcli(ssid: str, psk: str) -> bool:
    """Connects Raspberry Pi OS to home Wi-Fi via NetworkManager; no-op stub on Windows."""
    if not sys.platform.startswith("linux"):
        logger.info("[WiFi-Stub] Non-Linux host; skipping nmcli connect for SSID '%s'.", ssid)
        return True
    try:
        res = subprocess.run(
            ["nmcli", "device", "wifi", "connect", ssid, "password", psk],
            capture_output=True,
            text=True,
            timeout=25.0,
            check=False,
        )
        if res.returncode != 0:
            logger.error("nmcli failed (rc=%d): %s", res.returncode, res.stderr.strip())
            return False
        return True
    except Exception as exc:
        logger.error("nmcli invocation failed: %s", exc)
        return False


class YOLOPoseEstimator:
    """Thin Ultralytics YOLO26n-pose wrapper returning normalized PersonSkeleton objects."""

    def __init__(self, model_path: str, imgsz: int = 320, conf: float = 0.35) -> None:
        self.model_path = model_path
        self.imgsz = int(imgsz)
        self.conf = float(conf)
        self._model: Optional[Any] = None

        if model_path and os.path.exists(model_path):
            try:
                from ultralytics import YOLO  # type: ignore

                self._model = YOLO(model_path)
                logger.info("Loaded YOLO pose model from %s", model_path)
            except Exception as exc:
                logger.warning("Failed to load YOLO pose model (%s): %s", model_path, exc)
        else:
            logger.warning("YOLO pose model not found at '%s'; running without live pose detections.", model_path)

    def infer(self, frame_bgr: np.ndarray, timestamp: float) -> Optional[PersonSkeleton]:
        if self._model is None or frame_bgr is None:
            return None
        h, w = frame_bgr.shape[:2]
        if h <= 0 or w <= 0:
            return None
        try:
            results = self._model.predict(
                frame_bgr, imgsz=self.imgsz, conf=self.conf, verbose=False
            )
        except Exception as exc:
            logger.debug("YOLO pose predict error: %s", exc)
            return None

        if not results:
            return None
        r0 = results[0]
        if r0.keypoints is None or r0.boxes is None or len(r0.boxes) == 0:
            return None

        confs = r0.boxes.conf.cpu().numpy()
        best_idx = int(np.argmax(confs))
        xyxy = r0.boxes.xyxy.cpu().numpy()[best_idx]
        box_conf = float(confs[best_idx])

        kps_data = r0.keypoints.data.cpu().numpy()[best_idx]
        if kps_data.shape[0] < 17:
            return None

        kps_norm = np.zeros((17, 3), dtype=np.float32)
        kps_norm[:, 0] = np.clip(kps_data[:17, 0] / float(w), 0.0, 1.0)
        kps_norm[:, 1] = np.clip(kps_data[:17, 1] / float(h), 0.0, 1.0)
        kps_norm[:, 2] = np.clip(kps_data[:17, 2], 0.0, 1.0)

        bbox = DetectionBox(
            x1=float(np.clip(xyxy[0] / float(w), 0.0, 1.0)),
            y1=float(np.clip(xyxy[1] / float(h), 0.0, 1.0)),
            x2=float(np.clip(xyxy[2] / float(w), 0.0, 1.0)),
            y2=float(np.clip(xyxy[3] / float(h), 0.0, 1.0)),
            conf=box_conf,
        )
        return PersonSkeleton(keypoints_norm=kps_norm, timestamp=timestamp, bbox=bbox)


class MicArbiter:
    """
    Single-owner microphone capture thread.
    Prevents ALSA EBUSY collisions by routing captured utterances either to
    an active FSM vocal-triage mailbox or to VoiceCompanionLoop.
    """

    def __init__(
        self,
        mic: MicrophoneVADCapture,
        voice_loop: VoiceCompanionLoop,
        fcm_bridge: FirebaseFCMBridge,
        stop_event: threading.Event,
        io_cores: Optional[Sequence[int]] = None,
        enable_pinning: bool = False,
    ) -> None:
        self.mic = mic
        self.voice_loop = voice_loop
        self.fcm = fcm_bridge
        self.stop_event = stop_event
        self._io_cores = io_cores
        self._enable_pinning = enable_pinning

        self._reply_requested = threading.Event()
        self._reply_mailbox: "queue.Queue[Tuple[np.ndarray, int]]" = queue.Queue(maxsize=1)
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="MicArbiter", daemon=True)
        self._thread.start()

    def join(self, timeout: float = 2.0) -> None:
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout)

    def request_reply_audio(self, timeout_s: float = 8.0) -> Tuple[np.ndarray, int]:
        """Diverts the next captured utterance to the FSM vocal/closed-door check."""
        while True:
            try:
                self._reply_mailbox.get_nowait()
            except queue.Empty:
                break
        self._reply_requested.set()
        try:
            return self._reply_mailbox.get(timeout=timeout_s)
        except queue.Empty:
            return np.zeros(0, dtype=np.int16), self.mic.sample_rate
        finally:
            self._reply_requested.clear()

    def _run(self) -> None:
        _pin_current_thread(self._io_cores, self._enable_pinning)
        logger.info("MicArbiter started (sample_rate=%d Hz).", self.mic.sample_rate)
        while not self.stop_event.is_set():
            try:
                pcm = self.mic.listen_once(stop_event=self.stop_event, timeout_s=None)
            except Exception as exc:
                logger.warning("Microphone capture unavailable (%s); retrying in 2.0s.", exc)
                self.stop_event.wait(2.0)
                continue

            if pcm is None or pcm.size == 0 or self.stop_event.is_set():
                continue

            if self._reply_requested.is_set():
                try:
                    self._reply_mailbox.put_nowait((pcm, self.mic.sample_rate))
                except queue.Full:
                    pass
                continue

            try:
                res = self.voice_loop.handle_audio_utterance(pcm, sample_rate=self.mic.sample_rate)
                if res is not None and not res.preempted and res.severity == "INFO":
                    self.fcm.enqueue_event(
                        severity="INFO",
                        category="CONVERSATION_TURN",
                        title="Routine Voice Check-In",
                        summary=f'Elder said: "{res.transcript}". Response: {res.full_response}',
                        rescindable=False,
                        metadata={
                            "ttft_tag_ms": res.ttft_tag_ms,
                            "ttfa_ms": res.ttfa_ms,
                            "total_ms": res.total_ms,
                        },
                    )
            except Exception as exc:
                logger.error("VoiceCompanionLoop turn failed: %s", exc)


class MediBotRuntime:
    """Top-level supervisor owning all MediBot threads and lifecycle hooks."""

    def __init__(self, cfg: Dict[str, Any], args: argparse.Namespace) -> None:
        self.cfg = cfg
        self.args = args
        self.stop_event = threading.Event()

        profile_name = args.profile or cfg.get("active_profile", "win11_laptop")
        self.profile_name = profile_name
        self.prof = cfg["profiles"][profile_name]
        self.cloud_cfg = cfg.get("cloud_verifier", {})
        self.slos = cfg.get("slos", {})
        self.door_cfg = cfg.get("door_portal", {})
        self.fb_cfg = cfg.get("firebase", {})

        compute_cfg = self.prof.get("compute", {})
        self.enable_pinning = bool(compute_cfg.get("enable_core_pinning", False))
        self.core_map = compute_cfg.get("core_map", {})

        # Optional in-process MockPicoServer for laptop dev & smoke tests
        self.mock_pico: Optional[Any] = None
        if args.mock_pico:
            from tests.mock_pico import MockPicoServer

            serial_cfg = self.prof["serial"]
            host = serial_cfg.get("mock_bind_host", "127.0.0.1")
            port = int(serial_cfg.get("mock_bind_port", 5555))
            self.mock_pico = MockPicoServer(host=host, port=port)
            self.mock_pico.start()
            time.sleep(0.05)

        # 1. UART Daemon (50 Hz)
        serial_cfg = self.prof["serial"]
        self.uart = UARTDaemon(
            port_url=serial_cfg["port"],
            baudrate=int(serial_cfg.get("baudrate", 115200)),
            tx_hz=int(self.slos.get("uart_tx_hz", 50)),
            sonar_stop_cm=int(self.slos.get("sonar_stop_cm", 20)),
            motion_cmd_timeout_s=float(self.slos.get("motion_cmd_timeout_s", 1.0)),
        )

        # 2. Memory & Clinical RAG
        ai_cfg = self.prof["ai"]
        self.memory = CompanionMemoryManager(
            profile_file_path=_resolve_path(ai_cfg["profile_path"]),
            chroma_persist_dir=_resolve_path(ai_cfg["chroma_episodic_dir"]),
            med_schedule_path=_resolve_path(ai_cfg["med_schedule_path"]),
            idle_flush_threshold_s=float(ai_cfg.get("idle_flush_threshold_s", 30.0)),
        )

        # 3. Firebase Firestore/FCM Bridge (auto-uses data/firebase_service_account.json if present)
        robot_id = self.memory.core_profile.get("robot_id") or self.fb_cfg.get("robot_id")
        cred_cfg = str(self.fb_cfg.get("credentials_path", "") or "").strip()
        default_cred = MAIN_BOARD_DIR / "data" / "firebase_service_account.json"
        if args.offline_firebase:
            resolved_creds = ""
        elif cred_cfg:
            resolved_creds = _resolve_path(cred_cfg)
        elif default_cred.is_file():
            resolved_creds = str(default_cred)
        else:
            resolved_creds = ""

        self.fcm = FirebaseFCMBridge(
            robot_id=str(robot_id) if robot_id else None,
            credentials_path=resolved_creds,
            local_mirror_dir=_resolve_path(self.fb_cfg.get("local_mirror_dir", "data/firebase_local_mirror")),
        )

        # 4. Audio HAL + VoiceCompanionLoop
        audio_cfg = self.prof["audio"]
        self.audio_gate = AudioHalfDuplexController(
            post_tts_tail_s=float(audio_cfg.get("post_tts_tail_s", 0.25))
        )
        self.mic = MicrophoneVADCapture(
            sample_rate=int(audio_cfg.get("sample_rate", 16000)),
            input_device=audio_cfg.get("input_device"),
            audio_gate=self.audio_gate,
        )
        self.asr = WhisperASRClient(
            mode=str(ai_cfg.get("whisper_mode", "faster_whisper")),
            server_url=str(ai_cfg.get("whisper_server_url", "http://127.0.0.1:8081/inference")),
            cli_binary=str(ai_cfg.get("whisper_cli_binary", "whisper-cli")),
            model_path=_resolve_path(ai_cfg.get("whisper_model_path", "tiny.en")),
            threads=int(compute_cfg.get("llm_threads", 3)),
        )
        self.tts = PiperTTSClient(
            voice_model_path=_resolve_path(ai_cfg.get("piper_voice_model")),
            output_device=audio_cfg.get("output_device"),
        )
        self.rag = MedicalRAG(
            corpus_dir=_resolve_path(ai_cfg["rag_corpus_dir"]),
            chroma_dir=_resolve_path(ai_cfg["chroma_clinical_dir"]),
            router_npz=_resolve_path(ai_cfg["triage_router_npz"]),
            tau_gate=float(ai_cfg.get("triage_tau_gate", 0.12)),
        )
        llama_base_url = str(ai_cfg.get("llama_server_url", "http://127.0.0.1:8080")).rstrip("/")
        self.llm = MediBotLLMEngine(rag=self.rag, llama_url=llama_base_url)

        def _on_medical_proposal(prop: MedicalProfileProposal) -> None:
            self.fcm.enqueue_event(
                severity="INFO",
                category="PROFILE_UPDATE_PROPOSAL",
                title="Suggested Elder Profile Update",
                summary=prop.proposed_note,
                rescindable=False,
                metadata={"source_count": len(prop.source_transcripts)},
            )

        self.compressor = MemoryCompressor(
            memory_manager=self.memory,
            enable_llm_summarization=bool(ai_cfg.get("enable_llm_summarization", False)),
            llm_engine=self.llm,
            on_medical_proposal=_on_medical_proposal,
        )

        # Late-bound FSM ref for VoiceCompanionLoop callbacks
        fsm_ref: List[Optional[MasterFSMArbiter]] = [None]
        self.voice_loop = VoiceCompanionLoop(
            llm_engine=self.llm,
            memory_manager=self.memory,
            asr_client=self.asr,
            tts_client=self.tts,
            audio_gate=self.audio_gate,
            memory_compressor=self.compressor,
            on_dialogue_start=lambda: fsm_ref[0].on_dialogue_start() if fsm_ref[0] else None,
            on_dialogue_end=lambda: fsm_ref[0].on_dialogue_end() if fsm_ref[0] else None,
            on_triage_event=lambda t, txt: fsm_ref[0].on_triage_event(t, txt) if fsm_ref[0] else None,
        )

        # 5. Vision & Stage-2 Cloud Fall Verifier
        vis_cfg = self.prof["vision"]
        self.camera: Optional[CameraStream] = (
            None
            if args.no_camera
            else CameraStream(camera_id=vis_cfg.get("camera_id", 0), target_fps=30)
        )
        self.pose_estimator = (
            None
            if args.no_camera
            else YOLOPoseEstimator(
                model_path=_resolve_path(vis_cfg["model_path"]),
                imgsz=int(vis_cfg.get("imgsz", 320)),
            )
        )
        self.privacy_masker = SegmentationPrivacyMasker(
            max_output_side_px=int(self.cloud_cfg.get("max_upload_side_px", 512)),
            normal_seg_conf=float(vis_cfg.get("normal_seg_conf", 0.25)),
            p1_occlusion_seg_conf=float(vis_cfg.get("p1_occlusion_seg_conf", 0.08)),
            seg_model_path=_resolve_path(vis_cfg.get("seg_model_path")),
            yunet_model_path=_resolve_path(vis_cfg.get("yunet_model_path")),
        )
        self.modal_verifier = ModalFallVerifier(
            modal_endpoint_url=str(self.cloud_cfg.get("modal_endpoint_url", "")),
            local_llama_url=f"{llama_base_url}/v1/chat/completions",
            connect_timeout_s=float(self.cloud_cfg.get("connect_timeout_s", 3.5)),
            read_timeout_s=float(self.cloud_cfg.get("read_timeout_s", 90.0)),
            local_failover_timeout=(
                float(self.cloud_cfg.get("local_failover_connect_s", 1.0)),
                float(self.cloud_cfg.get("local_failover_read_s", 20.0)),
            ),
            dispatch_mode=str(self.cloud_cfg.get("dispatch_mode", "single_tier")),
            hedge_delay_s=float(self.cloud_cfg.get("hedge_delay_s", 15.0)),
            min_resting_confidence=float(self.cloud_cfg.get("min_resting_confidence", 0.85)),
            max_upload_side_px=int(self.cloud_cfg.get("max_upload_side_px", 512)),
            privacy_masker=self.privacy_masker,
            preempt_voice_fn=self.voice_loop.preempt_for_emergency,
            modal_model=str(self.cloud_cfg.get("modal_model", "Qwen/Qwen3.6-35B-A3B-FP8")),
            local_failover_model=str(self.cloud_cfg.get("local_failover_model", "gemma-4-E2B-it-qat-Q4")),
        )

        # 6. MicArbiter + MasterFSMArbiter
        self.mic_arbiter: Optional[MicArbiter] = (
            None
            if args.no_audio
            else MicArbiter(
                mic=self.mic,
                voice_loop=self.voice_loop,
                fcm_bridge=self.fcm,
                stop_event=self.stop_event,
                io_cores=self.core_map.get("io_arbiter"),
                enable_pinning=self.enable_pinning,
            )
        )

        def _speak_fsm_prompt(text: str) -> None:
            with self.audio_gate.speaking_context():
                self.tts.speak_clause(text, ignore_stop=True)

        reply_timeout_s = float(self.door_cfg.get("vocal_reply_timeout_s", 8.0))
        record_reply_fn = (
            (lambda: self.mic_arbiter.request_reply_audio(timeout_s=reply_timeout_s))
            if self.mic_arbiter is not None
            else None
        )

        start_in_prov = bool(args.force_provisioning) or (
            profile_name == "pi5" and not self.memory.is_provisioned()
        )
        fsm_cfg = FSMConfig(
            tracking_fps=float(vis_cfg.get("tracking_fps", 15.0)),
            dialogue_fps=float(vis_cfg.get("dialogue_fps", 2.0)),
            heartbeat_interval_s=float(self.slos.get("fcm_heartbeat_sec", 300.0)),
            door_frame_tag_id=int(self.door_cfg.get("frame_tag_id", 0)),
            door_leaf_tag_id=int(self.door_cfg.get("leaf_tag_id", 1)),
            door_grace_period_s=float(self.door_cfg.get("grace_period_s", 600.0)),
            door_recheck_interval_s=float(self.door_cfg.get("recheck_interval_s", 300.0)),
            start_in_provisioning=start_in_prov,
        )

        self.fsm = MasterFSMArbiter(
            uart_daemon=self.uart,
            fcm_bridge=self.fcm,
            memory_manager=self.memory,
            follower=SafeFollowerController(),
            fall_detector=OmniFallDetector(),
            med_verifier=MedicationVerifier(),
            portal_detector=PortalTagDetector(),
            modal_verifier=self.modal_verifier,
            voice_loop=self.voice_loop,
            camera_stream=self.camera,
            config=fsm_cfg,
            speak_prompt_fn=_speak_fsm_prompt,
            record_reply_audio_fn=record_reply_fn,
            wifi_connect_fn=_connect_wifi_nmcli,
        )
        fsm_ref[0] = self.fsm

        self._housekeeping_thread: Optional[threading.Thread] = None

    def start(self) -> None:
        logger.info(
            "Starting MediBot runtime (profile=%s, mode=%s, firebase_live=%s)...",
            self.profile_name,
            self.fsm.mode.value,
            self.fcm.is_live,
        )
        self.fcm.start()
        self.uart.start()
        if self.camera is not None:
            self.camera.start()
        if self.mic_arbiter is not None:
            self.mic_arbiter.start()

        self._housekeeping_thread = threading.Thread(
            target=self._housekeeping_loop, name="HousekeepingSync", daemon=True
        )
        self._housekeeping_thread.start()

    def run_vision_loop(self) -> None:
        """Main thread executes the adaptive-FPS Vision + FSM arbitration loop."""
        _pin_current_thread(self.core_map.get("vision_pose"), self.enable_pinning)
        smoke_deadline = (
            time.monotonic() + float(self.args.smoke_seconds)
            if self.args.smoke_seconds is not None
            else None
        )

        was_visible = False
        last_visible_frame_ts = 0.0

        while not self.stop_event.is_set():
            if smoke_deadline is not None and time.monotonic() >= smoke_deadline:
                logger.info("Smoke duration (%.1fs) elapsed; shutting down cleanly.", self.args.smoke_seconds)
                self.stop_event.set()
                break

            tick_start = time.perf_counter()
            frame_bgr: Optional[np.ndarray] = None
            frame_ts: float = tick_start
            skeleton: Optional[PersonSkeleton] = None
            replay_skeletons: Optional[List[PersonSkeleton]] = None

            if self.camera is not None:
                frame_bgr, frame_ts = self.camera.read_latest()
                if frame_bgr is not None and self.pose_estimator is not None:
                    skeleton = self.pose_estimator.infer(frame_bgr, timestamp=frame_ts)

                if was_visible and skeleton is None and self.pose_estimator is not None:
                    buffered = self.camera.get_frames_since(last_visible_frame_ts, max_samples=5)
                    replay_skeletons = []
                    for buf_frame, buf_ts in buffered:
                        s_rep = self.pose_estimator.infer(buf_frame, timestamp=buf_ts)
                        if s_rep is not None:
                            replay_skeletons.append(s_rep)

            report = self.fsm.step_vision_frame(
                frame_bgr, skeleton, buffered_replay_skeletons=replay_skeletons
            )
            if report.user_visible:
                was_visible = True
                last_visible_frame_ts = frame_ts
            else:
                was_visible = False

            target_period = 1.0 / max(1.0, float(report.target_vision_fps))
            remaining = target_period - (time.perf_counter() - tick_start)
            if remaining > 0:
                self.stop_event.wait(remaining)

    def _housekeeping_loop(self) -> None:
        _pin_current_thread(self.core_map.get("io_arbiter"), self.enable_pinning)
        sync_interval = float(self.fb_cfg.get("sync_poll_interval_s", 30.0))
        last_sync_mono = -1e9

        while not self.stop_event.is_set():
            now = time.monotonic()
            try:
                # 1. Poll caregiver remote unlock commands (fast 1.5s cadence during emergencies)
                cmd_doc = self.fcm.fetch_pending_reset_command()
                if cmd_doc is not None:
                    req_id = str(cmd_doc.get("request_id", "")).strip()
                    outcome = self.fsm.handle_remote_reset_command(cmd_doc)
                    if req_id and outcome in ("ACKNOWLEDGED", "REJECTED"):
                        self.fcm.acknowledge_reset_command(req_id, outcome)

                # 2. Periodic remote profile & medication schedule sync
                if (now - last_sync_mono) >= sync_interval:
                    last_sync_mono = now
                    prof_doc, sched_list = self.fcm.fetch_remote_profile_and_schedules()
                    if prof_doc is not None:
                        self.memory.apply_trusted_remote_profile(prof_doc)
                    if sched_list is not None:
                        self.memory.apply_trusted_remote_medications(sched_list)

                self.voice_loop.ensure_kv_prefix_warmed()
                self.voice_loop.tick_idle()
            except Exception as exc:
                logger.debug("Housekeeping tick warning: %s", exc)

            in_alert_hold = self.fsm.mode in (
                RobotMode.EMERGENCY_FALL_LOCK,
                RobotMode.CRITICAL_MEDICAL_HOLD,
            )
            self.stop_event.wait(1.5 if in_alert_hold else 5.0)

    def stop(self) -> None:
        logger.info("Shutting down MediBot runtime...")
        self.stop_event.set()
        if self._housekeeping_thread is not None and self._housekeeping_thread.is_alive():
            self._housekeeping_thread.join(timeout=2.0)
        if self.mic_arbiter is not None:
            self.mic_arbiter.join(timeout=2.0)
        if self.camera is not None:
            self.camera.stop()
        self.uart.stop()
        self.fcm.stop()
        self.modal_verifier.close()
        self.llm.close()
        self.asr.close()
        self.memory.close()
        if self.mock_pico is not None:
            self.mock_pico.stop()
        logger.info("MediBot shutdown complete.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MediBot Main-Board Production Runtime")
    parser.add_argument("--config", default=str(MAIN_BOARD_DIR / "config" / "config.yaml"))
    parser.add_argument("--profile", default=None, help="Override active_profile (win11_laptop | pi5)")
    parser.add_argument("--mock-pico", action="store_true", help="Start in-process MockPicoServer")
    parser.add_argument("--no-camera", action="store_true", help="Run headless without opening webcam")
    parser.add_argument("--no-audio", action="store_true", help="Run headless without opening microphone")
    parser.add_argument("--offline-firebase", action="store_true", help="Force Local Mirror mode even if credentials exist")
    parser.add_argument("--force-provisioning", action="store_true", help="Boot directly into QR PROVISIONING")
    parser.add_argument("--smoke-seconds", type=float, default=None, help="Auto-exit cleanly after N seconds")
    parser.add_argument("--log-level", default="INFO")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, str(args.log_level).upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    cfg_path = Path(args.config)
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    runtime = MediBotRuntime(cfg=cfg, args=args)

    def _handle_signal(signum: int, _frame: Any) -> None:
        logger.info("Received signal %d; initiating graceful shutdown.", signum)
        runtime.stop_event.set()

    signal.signal(signal.SIGINT, _handle_signal)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle_signal)

    try:
        runtime.start()
        runtime.run_vision_loop()
    finally:
        runtime.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())