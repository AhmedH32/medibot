"""
Generates 2 labeled diagnostic contact sheets (`audit_falls.jpg` and `audit_negatives.jpg`)
across `tests/eval_set/` and `tests/fixtures/` with Stage-1 OmniFallDetector & YOLO26n-seg telemetry.
Usage:
    python main_board/tests/make_audit_sheets.py
"""
import os
from pathlib import Path
import sys
import cv2
import numpy as np

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
MAIN_BOARD_DIR = os.path.abspath(os.path.join(TESTS_DIR, ".."))
sys.path.insert(0, MAIN_BOARD_DIR)
sys.path.insert(0, TESTS_DIR)

from vision.fall_detector import OmniFallDetector
from vision.privacy_masker import SegmentationPrivacyMasker
from test_live_modal_e2e import extract_real_yolo_skeleton


def run_stage1_once(skel) -> str:
    if skel is None:
        return "NO_PERSON"
    try:
        det = OmniFallDetector(static_posture_hold_sec=0.0)
    except TypeError:
        det = OmniFallDetector()

    for fn_name in ("update", "evaluate", "detect", "process"):
        fn = getattr(det, fn_name, None)
        if callable(fn):
            try:
                res = fn(skel, now=1.0)
            except TypeError:
                res = fn(skel)
            state_obj = getattr(res, "state", res)
            return getattr(state_obj, "value", str(state_obj))
    return "UNKNOWN"


def make_sheet(items, out_path: Path, cols: int = 4, tile_w: int = 380, tile_h: int = 290):
    if not items:
        print(f"No items for {out_path}")
        return
    rows = (len(items) + cols - 1) // cols
    canvas = np.full((rows * tile_h, cols * tile_w, 3), 24, dtype=np.uint8)
    for idx, (img, line1, line2, color) in enumerate(items):
        r, c = divmod(idx, cols)
        y0, x0 = r * tile_h, c * tile_w
        img_area_h = tile_h - 46
        h, w = img.shape[:2]
        scale = min((tile_w - 8) / w, (img_area_h - 4) / h)
        nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
        ox = x0 + (tile_w - nw) // 2
        oy = y0 + 4 + (img_area_h - nh) // 2
        canvas[oy : oy + nh, ox : ox + nw] = resized
        cv2.putText(canvas, line1, (x0 + 6, y0 + tile_h - 26), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (235, 235, 235), 1, cv2.LINE_AA)
        cv2.putText(canvas, line2, (x0 + 6, y0 + tile_h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.37, color, 1, cv2.LINE_AA)
    cv2.imwrite(str(out_path), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    print(f"Saved -> {out_path} ({len(items)} tiles)")


def main():
    eval_dir = Path(TESTS_DIR) / "eval_set"
    fixtures_dir = Path(TESTS_DIR) / "fixtures"

    image_paths = []
    for root in (fixtures_dir, eval_dir):
        if not root.exists():
            continue
        for p in sorted(root.rglob("*")):
            if p.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                continue
            if p.name.startswith(("audit_", "seg_masked_", "mosaic_masked_")):
                continue
            image_paths.append(p)

    masker = SegmentationPrivacyMasker()
    falls, negs = [], []

    for p in image_paths:
        frame = cv2.imread(str(p))
        if frame is None:
            continue
        path_lower = str(p).lower()
        is_neg = (
            "sofa_sleeping" in p.name.lower()
            or "__ar" in p.name.lower()
            or any(tag in path_lower for tag in ("resting", "negative", "neg", "adl", "non_fall"))
        )
        skel = extract_real_yolo_skeleton(frame, timestamp=1.0)
        s1 = run_stage1_once(skel)
        mres = masker.mask_frame(frame, skeleton=skel, draw_skeleton_overlay=False)

        h, w = frame.shape[:2]
        line1 = f"{p.name[:45]}"
        line2 = f"{w}x{h} | S1:{s1[:13]} | Seg:{mres.seg_instances_masked} F:{mres.face_regions_masked} Px:{mres.total_masked_pixels}"
        color = (80, 220, 120) if mres.total_masked_pixels > 0 else (70, 90, 255)
        (negs if is_neg else falls).append((frame, line1, line2, color))

    out_dir = eval_dir if eval_dir.exists() else Path(TESTS_DIR)
    make_sheet(falls, out_dir / "audit_falls.jpg")
    make_sheet(negs, out_dir / "audit_negatives.jpg")


if __name__ == "__main__":
    main()