"""
Live End-to-End Verification: Laptop Python FSM <-> Live Firebase Firestore <-> Companion Mobile App.

Run from repo root while MediBot Companion is open on your phone:
    python main_board/tests/live_companion_e2e.py --robot-id medibot_alex_01 --pin 739202
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile
import time

import numpy as np

MAIN_BOARD_DIR = Path(__file__).resolve().parents[1]
if str(MAIN_BOARD_DIR) not in sys.path:
    sys.path.insert(0, str(MAIN_BOARD_DIR))

from ai.memory_manager import CompanionMemoryManager
from cloud.fcm_bridge import FirebaseFCMBridge
from cloud.modal_verifier import Stage2Verdict, VerificationResult
from core.fsm_arbiter import MasterFSMArbiter, RobotMode
from core.protocol import FLAG_MOTOR_ENABLE, TelemetryPacket
from core.uart_daemon import OdometryPose
from vision.pose_tracker import DetectionBox, PersonSkeleton


class StubUART:
    def __init__(self) -> None:
        self.telemetry = TelemetryPacket(
            pitch=0, roll=0, delta_ticks_left=0, delta_ticks_right=0,
            sonar_dist_cm=135, battery_pct=88, is_stalled=False,
        )
        self.pose = OdometryPose(0.0, 0.0, 0.0)

    def set_command(self, vx: int, wz: int, flags: int = FLAG_MOTOR_ENABLE) -> None:
        pass

    def trigger_emergency_fall_lock(self) -> None:
        pass

    def get_telemetry(self) -> TelemetryPacket:
        return self.telemetry

    def get_pose(self) -> OdometryPose:
        return self.pose


class StubFallConfirmedModal:
    class _Assembler:
        def record_skeleton(self, _s):
            pass

    assembler = _Assembler()

    def trigger_prewarm_async(self) -> None:
        pass

    def assemble_and_verify(self, _cam, _skel, is_fast_plunge: bool = False) -> VerificationResult:
        return VerificationResult(
            verdict=Stage2Verdict.FALL_CONFIRMED,
            scene_class="LYING_ON_FLOOR",
            confidence=0.96,
            spatial_reasoning="Simulated live E2E fall confirmation.",
            used_offline_failover=False,
            served_by="LIVE_E2E_SIMULATOR",
            frames_evaluated=1,
            reason="live_e2e_test",
        )


def _upright(ts: float) -> PersonSkeleton:
    kps = np.zeros((17, 3), dtype=np.float32)
    kps[0] = [0.50, 0.22, 0.95]
    kps[5] = [0.44, 0.34, 0.95]
    kps[6] = [0.56, 0.34, 0.95]
    kps[11] = [0.45, 0.60, 0.95]
    kps[12] = [0.55, 0.60, 0.95]
    kps[15] = [0.45, 0.80, 0.95]
    kps[16] = [0.55, 0.80, 0.95]
    return PersonSkeleton(kps, timestamp=ts, bbox=DetectionBox(0.38, 0.18, 0.62, 0.82, conf=0.95))


def _fallen(ts: float) -> PersonSkeleton:
    kps = np.zeros((17, 3), dtype=np.float32)
    kps[0] = [0.28, 0.78, 0.95]
    kps[5] = [0.35, 0.78, 0.95]
    kps[6] = [0.36, 0.80, 0.95]
    kps[11] = [0.64, 0.79, 0.95]
    kps[12] = [0.65, 0.81, 0.95]
    kps[15] = [0.85, 0.80, 0.95]
    kps[16] = [0.86, 0.82, 0.95]
    return PersonSkeleton(kps, timestamp=ts, bbox=DetectionBox(0.24, 0.72, 0.88, 0.86, conf=0.95))


def main() -> int:
    parser = argparse.ArgumentParser(description="Live Firestore <-> Companion App E2E Test")
    parser.add_argument("--robot-id", default="medibot_alex_01")
    parser.add_argument("--pin", required=True, help="The 6-digit pairing PIN registered in your phone app")
    parser.add_argument(
        "--creds",
        default=str(MAIN_BOARD_DIR / "data" / "firebase_service_account.json"),
    )
    parser.add_argument("--wait-sec", type=int, default=120)
    args = parser.parse_args()

    fcm = FirebaseFCMBridge(
        robot_id=args.robot_id,
        credentials_path=args.creds,
        enable_background_worker=False,
    )
    if not fcm.is_live:
        print(f"ERROR: Firebase Admin failed to initialize live with creds: {args.creds}")
        return 1

    print(f"\n[1/4] Connected LIVE to Firebase Firestore for robot_id='{args.robot_id}'")

    with tempfile.TemporaryDirectory() as tmp:
        mem = CompanionMemoryManager(
            profile_file_path=str(Path(tmp) / "core_profile.json"),
            chroma_persist_dir=None,
            med_schedule_path=str(Path(tmp) / "med_schedules.json"),
        )
        mem.apply_qr_provisioning(json.dumps({
            "type": "MEDIBOT_PROVISION_V1",
            "ssid": "TestNet",
            "psk": "TestPass",
            "robot_id": args.robot_id,
            "pair_pin": args.pin,
        }))

        prof, scheds = fcm.fetch_remote_profile_and_schedules()
        print(f"[2/4] Pulled from Firestore -> profile={'FOUND' if prof else 'NONE'}, schedules={len(scheds or [])}")
        if scheds:
            for s in scheds:
                print(f"      - {s.get('scheduled_time_24h')} | {s.get('medication_name')} ({s.get('dosage_instructions')})")

        fsm = MasterFSMArbiter(
            uart_daemon=StubUART(),
            fcm_bridge=fcm,
            memory_manager=mem,
            modal_verifier=StubFallConfirmedModal(),
            camera_stream=object(),
            run_async_workers=False,
        )

        # Send normal SAFE_FOLLOWING heartbeat first
        t0 = time.monotonic()
        fsm.step_vision_frame(None, _upright(t0))
        print("[3/4] Published SAFE_FOLLOWING heartbeat (88% battery, 135cm sonar).")
        print("      Check your phone Dashboard now — triggering simulated fall in 5 seconds...")
        time.sleep(5.0)

        # Trigger simulated EMERGENCY_FALL_LOCK
        fsm.step_vision_frame(None, _fallen(time.monotonic()))
        assert fsm.mode == RobotMode.EMERGENCY_FALL_LOCK, f"Unexpected mode: {fsm.mode}"
        print("\n[4/4] EMERGENCY_FALL_LOCK active & CRITICAL event published!")
        print("      -> Check your phone for the red EMERGENCY banner + local notification.")
        print(f"      -> Tap 'Clear Fall Lock (PIN)' and enter PIN '{args.pin}' (you can test a wrong PIN first!).")
        print(f"      Waiting up to {args.wait_sec}s for remote unlock...\n")

        deadline = time.monotonic() + args.wait_sec
        while time.monotonic() < deadline:
            cmd = fcm.fetch_pending_reset_command()
            if cmd is not None:
                req_id = str(cmd.get("request_id", ""))
                outcome = fsm.handle_remote_reset_command(cmd)
                if req_id and outcome in ("ACKNOWLEDGED", "REJECTED"):
                    fcm.acknowledge_reset_command(req_id, outcome)
                print(f"      [Command {req_id}] outcome={outcome} | fsm.mode={fsm.mode.value}")
                if outcome == "ACKNOWLEDGED" and fsm.mode == RobotMode.IDLE_STANDBY:
                    print("\nSUCCESS: Full App <-> Firestore <-> MediBot FSM loop verified end-to-end!")
                    return 0
            time.sleep(1.5)

        print("\nTIMEOUT: Did not receive a valid remote unlock within window.")
        return 2


if __name__ == "__main__":
    sys.exit(main())