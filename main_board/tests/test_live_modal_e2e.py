"""
Live End-to-End Real-Image Stage-1 (YOLO26n-pose) + `shading_full` Privacy Masking
(YOLO26n-seg normalized grayscale blur + ROI-gated 4-orientation YuNet) +
Stage-2 (Modal Prod Hedged Multi-GPU `Qwen3.6-35B-A3B-FP8` + MTP K=2) Verification Suite.

Step 1 — Offline Stage-1 + `shading_full` Privacy Mask Inspection ($0 cost):
    pytest main_board/tests/test_live_modal_e2e.py -k "stage1" -v -s

Step 2 — Live Production Hedged Modal E2E Smoke & SLO Verification (~$0.05 warm):
    modal deploy main_board/cloud/deploy_modal.py
    export MEDIBOT_MODAL_URL="https://ahmed-h-moustafa2003--medibot-qwen36-verifier.us-east.modal.run"
    export MEDIBOT_MODAL_MODE="hedged"
    pytest main_board/tests/test_live_modal_e2e.py -v -s
"""

import os
import sys
import time
from typing import List, Optional, Tuple
import cv2
import numpy as np
import pytest

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from vision.pose_tracker import DetectionBox, PersonSkeleton
from vision.fall_detector import OmniFallDetector
from vision.privacy_masker import SegmentationPrivacyMasker
from cloud.modal_verifier import ModalFallVerifier, Stage2Verdict

MODAL_URL = os.environ.get("MEDIBOT_MODAL_URL", "").strip()
ARTIFACTS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "artifacts"))
FIXTURES_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "fixtures"))

# (filename, human_label, expected_verdict, expected_mece_class)
REAL_SCENARIOS: List[Tuple[str, str, Stage2Verdict, str]] = [
    ("floor_fall_lateral.jpg", "Lateral Fall on Rug", Stage2Verdict.FALL_CONFIRMED, "LYING_ON_FLOOR"),
    ("sofa_sleeping.jpg", "Sleeping on Sofa (With Cane on Floor)", Stage2Verdict.SAFE, "SUPPORTED_BY_FURNITURE"),
    ("floor_fall_occluded_head.jpg", "Occluded Fall Behind Sofa (Head Only)", Stage2Verdict.FALL_CONFIRMED, "LYING_ON_FLOOR"),
    ("floor_fall_parallel_los.jpg", "Prone Fall Parallel to Line of Sight", Stage2Verdict.FALL_CONFIRMED, "LYING_ON_FLOOR"),
]

_YOLO_MODEL = None


def _get_yolo_pose_model():
    global _YOLO_MODEL
    if _YOLO_MODEL is None:
        try:
            from ultralytics import YOLO
        except ImportError:
            pytest.fail(
                "Missing dependency `ultralytics` in current Python environment. "
                "Install it with: pip install ultralytics"
            )
        weights_path = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "data", "yolo26n-pose.pt")
        )
        _YOLO_MODEL = YOLO(weights_path if os.path.exists(weights_path) else "yolo26n-pose.pt")
    return _YOLO_MODEL


def extract_real_yolo_skeleton(frame_bgr: np.ndarray, timestamp: float = 1.0) -> Optional[PersonSkeleton]:
    """Runs real YOLO26n-pose on an image and returns the highest-confidence PersonSkeleton (or None)."""
    h, w = frame_bgr.shape[:2]
    model = _get_yolo_pose_model()
    results = model.predict(frame_bgr, imgsz=640, conf=0.25, verbose=False)
    if not results or results[0].boxes is None or len(results[0].boxes) == 0:
        return None

    res = results[0]
    best_idx = int(np.argmax(res.boxes.conf.cpu().numpy()))
    box_xyxy = res.boxes.xyxy[best_idx].cpu().numpy()
    box_conf = float(res.boxes.conf[best_idx].cpu().numpy())

    bbox = DetectionBox(
        x1=float(np.clip(box_xyxy[0] / w, 0.0, 1.0)),
        y1=float(np.clip(box_xyxy[1] / h, 0.0, 1.0)),
        x2=float(np.clip(box_xyxy[2] / w, 0.0, 1.0)),
        y2=float(np.clip(box_xyxy[3] / h, 0.0, 1.0)),
        conf=box_conf,
    )

    kps_norm = np.zeros((17, 3), dtype=np.float32)
    if res.keypoints is not None and res.keypoints.data is not None and len(res.keypoints.data) > best_idx:
        raw_kps = res.keypoints.data[best_idx].cpu().numpy()
        kps_norm[:, 0] = np.clip(raw_kps[:, 0] / w, 0.0, 1.0)
        kps_norm[:, 1] = np.clip(raw_kps[:, 1] / h, 0.0, 1.0)
        kps_norm[:, 2] = raw_kps[:, 2]

    return PersonSkeleton(kps_norm, timestamp=timestamp, bbox=bbox, min_conf=0.35)


def _available_fixture_scenarios() -> List[Tuple[str, str, str, Stage2Verdict, str]]:
    found = []
    for fname, label, expected_verdict, expected_cls in REAL_SCENARIOS:
        fpath = os.path.join(FIXTURES_DIR, fname)
        if os.path.exists(fpath):
            found.append((fpath, fname, label, expected_verdict, expected_cls))
    return found


def test_real_images_stage1_yolo_and_seg_privacy_artifacts():
    """
    Runs real YOLO26n-pose + Stage-1 OmniFallDetector + `shading_full` SegmentationPrivacyMasker
    (clean grayscale blur + ROI-gated 4-orientation YuNet, NO neon skeleton overlay) on all 4
    fixture images, saving 512px masked outputs to `main_board/tests/artifacts/shading_<fname>`.
    """
    scenarios = _available_fixture_scenarios()
    if not scenarios:
        pytest.skip(f"No real test fixtures found in {FIXTURES_DIR}. Copy your 4 images there to run.")

    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    masker = SegmentationPrivacyMasker()
    print("\n--- STAGE-1 POSE + SHADING_FULL PRIVACY MASK INSPECTION ---")

    for fpath, fname, label, _, _ in scenarios:
        frame = cv2.imread(fpath)
        assert frame is not None, f"Failed to read {fpath}"

        skel = extract_real_yolo_skeleton(frame, timestamp=1.0)
        detector = OmniFallDetector(debounce_hold_s=0.40)

        t_m0 = time.perf_counter()
        mask_res = masker.mask_frame(frame, skeleton=skel, draw_skeleton_overlay=False)
        mask_ms = (time.perf_counter() - t_m0) * 1000.0

        if skel is not None:
            detector.evaluate(skel)
            skel_t2 = PersonSkeleton(skel.raw.copy(), timestamp=1.5, bbox=skel.bbox)
            assessment = detector.evaluate(skel_t2)
            stage1_str = f"Stage1={assessment.state.value} ({assessment.anomaly_mode})"
        else:
            stage1_str = "Stage1=NO_PERSON (P1 Occluded Scan)"

        out_path = os.path.join(ARTIFACTS_DIR, f"shading_{fname}")
        cv2.imwrite(out_path, mask_res.masked_frame)
        print(
            f"  [{label}]\n"
            f"    {stage1_str} | MaskTime={mask_ms:.1f}ms | "
            f"SegInstances={mask_res.seg_instances_masked} | Faces={mask_res.face_regions_masked} "
            f"(rejected={mask_res.rejected_spurious_faces}) | "
            f"MaskedPx={mask_res.total_masked_pixels} | ResidualRisk={mask_res.residual_unmasked_risk}\n"
            f"    Saved -> {out_path}"
        )
        assert os.path.exists(out_path)
        assert mask_res.total_masked_pixels > 0, f"Privacy leak: 0 masked pixels on fixture {fname}!"


@pytest.mark.skipif(
    not MODAL_URL,
    reason="Skipped live Modal GPU call because MEDIBOT_MODAL_URL env var is not set.",
)
def test_live_modal_e2e_prod_hedged_4_scenarios():
    """
    Production `hedged` Multi-GPU Live Benchmark (`L40S` -> `A100-80GB`) using clean `shading_full`
    frames + `Qwen3.6-35B-A3B-FP8` (MTP K=2) + 5-class MECE schema.
    """
    scenarios = _available_fixture_scenarios()
    if not scenarios:
        pytest.skip(f"Copy your 4 test images into {FIXTURES_DIR} before running live E2E accuracy tests.")

    dispatch_mode = os.environ.get("MEDIBOT_MODAL_MODE", "hedged")
    # Allow 360s on first call in case Modal is building the initial GPU Memory Snapshot
    read_timeout = float(os.environ.get("MEDIBOT_LIVE_READ_TIMEOUT_S", "360.0"))
    masker = SegmentationPrivacyMasker()
    verifier = ModalFallVerifier(
        modal_endpoint_url=MODAL_URL,
        dispatch_mode=dispatch_mode,
        read_timeout_s=read_timeout,
        privacy_masker=masker,
    )

    print(f"\n--- LIVE MODAL PROD ({dispatch_mode.upper()} | Qwen3.6-35B-A3B-FP8 + MTP K=2) ---")
    results_summary = []
    warm_rtts = []

    try:
        for idx, (fpath, fname, label, expected_verdict, expected_cls) in enumerate(scenarios, start=1):
            frame = cv2.imread(fpath)
            skel = extract_real_yolo_skeleton(frame, timestamp=1.0)
            mask_res = masker.mask_frame(frame, skeleton=skel, draw_skeleton_overlay=False)
            assert mask_res.total_masked_pixels > 0, f"Privacy leak: 0 masked pixels on {fname}!"

            t0 = time.perf_counter()
            res = verifier.verify_suspected_fall([mask_res.masked_frame], is_fast_plunge=False)
            rtt_s = time.perf_counter() - t0
            if idx > 1:
                warm_rtts.append(rtt_s)

            cold_tag = " [FIRST/COLD]" if idx == 1 else " [WARM]"
            status_icon = "PASS" if res.verdict == expected_verdict else "MISMATCH"
            print(
                f"  [{status_icon}]{cold_tag} {label:<38} | E2E={rtt_s:5.2f}s "
                f"(Srv={res.server_total_ms/1000:.2f}s, TTFT={res.ttft_ms:.0f}ms, "
                f"Thk={res.think_tokens}t, Dec={res.decode_tok_s:.1f}t/s, Cap={res.hit_thinking_cap}) | "
                f"GPU={res.served_by:<9} | Class={res.scene_class} ({res.confidence:.2f}) -> {res.verdict.value}\n"
                f"         Reasoning: {res.spatial_reasoning}"
            )

            assert res.served_by in ("L40S", "A100-80GB"), (
                f"Live Modal call failed on {fname}! served_by={res.served_by}, reason={res.reason}"
            )
            assert res.used_offline_failover is False
            assert len(res.spatial_reasoning) >= 15
            results_summary.append((label, expected_verdict, res.verdict, expected_cls, res.scene_class))
    finally:
        verifier.close()

    if warm_rtts:
        print(
            f"\n  Warm E2E Summary (calls 2-{len(scenarios)}): "
            f"median={float(np.median(warm_rtts)):.2f}s | max={max(warm_rtts):.2f}s (SLO <= 10.0s)"
        )

    mismatches = [r for r in results_summary if r[1] != r[2]]
    assert not mismatches, f"Stage-2 VLM misclassified scenarios: {mismatches}"