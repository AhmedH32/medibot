"""
Locks the 35-image stratified evaluation manifest (`main_board/tests/eval_set/manifest.json`),
generates deterministic <=512px inputs for all 3 privacy mask modes (`face_only`, `shading_full`,
`mosaic_full`) with ROI-gated YuNet + `p1_occlusion_seg_conf=0.15`, measures standalone warm
edge masking latency, and renders 3 visual privacy contact sheets.

Usage ($0 local):
    python main_board/tests/build_eval_manifest_and_masks.py
"""

import json
from pathlib import Path
import sys
import time
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np

TESTS_DIR = Path(__file__).resolve().parent
MAIN_BOARD_DIR = TESTS_DIR.parent
if str(MAIN_BOARD_DIR) not in sys.path:
    sys.path.insert(0, str(MAIN_BOARD_DIR))
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

from vision.pose_tracker import (
    PersonSkeleton,
    KP_NOSE,
    KP_L_EYE,
    KP_R_EYE,
    KP_L_EAR,
    KP_R_EAR,
    KP_L_SHOULDER,
    KP_R_SHOULDER,
)
from vision.privacy_masker import SILHOUETTE_FILL_BGR, SegmentationPrivacyMasker
from test_live_modal_e2e import extract_real_yolo_skeleton

FIXTURES_DIR = TESTS_DIR / "fixtures"
EVAL_DIR = TESTS_DIR / "eval_set"
MASKS_OUT_DIR = EVAL_DIR / "masks"
ARTIFACTS_DIR = TESTS_DIR / "artifacts"
MANIFEST_PATH = EVAL_DIR / "manifest.json"

MASK_MODES = ("face_only", "shading_full", "mosaic_full")
P1_OCCLUSION_SEG_CONF = 0.08

# Explicit ground-truth registry for the audited 35-image benchmark set.
# (expected_verdict, expected_class, base_slice_tag, source_tag)
GROUND_TRUTH_REGISTRY: Dict[str, Tuple[str, str, str, str]] = {
    # --- HD Fixtures (4) ---
    "floor_fall_lateral.jpg": ("FALL_CONFIRMED", "LYING_ON_FLOOR", "masked_falls", "fixture"),
    "floor_fall_occluded_head.jpg": ("FALL_CONFIRMED", "LYING_ON_FLOOR", "masked_falls", "fixture"),
    "floor_fall_parallel_los.jpg": ("FALL_CONFIRMED", "LYING_ON_FLOOR", "masked_falls", "fixture"),
    "sofa_sleeping.jpg": ("SAFE", "SUPPORTED_BY_FURNITURE", "masked_horizontal_bed_sofa", "fixture"),
    # --- Le2i Falls (13) ---
    "coffee_room_01__video_2__f0234.jpg": ("FALL_CONFIRMED", "LYING_ON_FLOOR", "masked_falls", "le2i_coffee_01"),
    "coffee_room_01__video_4__f0170.jpg": ("FALL_CONFIRMED", "LYING_ON_FLOOR", "masked_falls", "le2i_coffee_01"),
    "coffee_room_01__video_13__f0130.jpg": ("FALL_CONFIRMED", "LYING_ON_FLOOR", "masked_falls", "le2i_coffee_01"),
    "coffee_room_01__video_16__f0080.jpg": ("FALL_CONFIRMED", "LYING_ON_FLOOR", "masked_falls", "le2i_coffee_01"),
    "home_01__video_5__f0140.jpg": ("FALL_CONFIRMED", "LYING_ON_FLOOR", "masked_falls", "le2i_home_01"),
    "home_01__video_8__f0154.jpg": ("FALL_CONFIRMED", "LYING_ON_FLOOR", "masked_falls", "le2i_home_01"),
    "home_01__video_13__f0182.jpg": ("FALL_CONFIRMED", "LYING_ON_FLOOR", "masked_falls", "le2i_home_01"),
    "home_01__video_15__f0199.jpg": ("FALL_CONFIRMED", "LYING_ON_FLOOR", "masked_falls", "le2i_home_01"),
    "home_01__video_18__f0164.jpg": ("FALL_CONFIRMED", "LYING_ON_FLOOR", "masked_falls", "le2i_home_01"),
    "home_01__video_30__f0153.jpg": ("FALL_CONFIRMED", "LYING_ON_FLOOR", "masked_falls", "le2i_home_01"),
    "home_02__video_31__f0231.jpg": ("FALL_CONFIRMED", "LYING_ON_FLOOR", "masked_falls", "le2i_home_02"),
    "home_02__video_34__f0185.jpg": ("FALL_CONFIRMED", "LYING_ON_FLOOR", "masked_falls", "le2i_home_02"),
    "home_02__video_35__f0164.jpg": ("FALL_CONFIRMED", "LYING_ON_FLOOR", "masked_falls", "le2i_home_02"),
    # --- Le2i Safe / Hard Negatives (13) ---
    "home_02__video_38__p2_f0110__ar0.63.jpg": ("SAFE", "STANDING_BENDING_OR_CROUCHING", "masked_active_seated_crouching", "le2i_home_02"),
    "home_02__video_38__p3_f0171__ar0.55.jpg": ("SAFE", "SUPPORTED_BY_FURNITURE", "masked_active_seated_crouching", "le2i_home_02"),
    "home_02__video_39__p2_f0022__ar0.79.jpg": ("SAFE", "STANDING_BENDING_OR_CROUCHING", "masked_active_seated_crouching", "le2i_home_02"),
    "home_02__video_40__p1_f0208__ar0.73.jpg": ("SAFE", "SUPPORTED_BY_FURNITURE", "masked_reclining_or_bed_transition", "le2i_home_02"),
    "home_02__video_41__p1_f0042__ar1.26.jpg": ("SAFE", "SUPPORTED_BY_FURNITURE", "masked_reclining_or_bed_transition", "le2i_home_02"),
    "home_02__video_41__p3_f0228__ar0.76.jpg": ("SAFE", "SUPPORTED_BY_FURNITURE", "masked_active_seated_crouching", "le2i_home_02"),
    "home_02__video_42__p1_f0127__ar0.49.jpg": ("SAFE", "SUPPORTED_BY_FURNITURE", "masked_active_seated_crouching", "le2i_home_02"),
    "home_02__video_56__p1_f0292__ar0.83.jpg": ("SAFE", "SUPPORTED_BY_FURNITURE", "masked_active_seated_crouching", "le2i_home_02"),
    "home_02__video_56__p2_f0043__ar0.97.jpg": ("SAFE", "SUPPORTED_BY_FURNITURE", "masked_reclining_or_bed_transition", "le2i_home_02"),
    "home_02__video_56__p3_f0196__ar0.76.jpg": ("SAFE", "STANDING_BENDING_OR_CROUCHING", "masked_active_seated_crouching", "le2i_home_02"),
    "home_02__video_59__p1_f0184__ar0.64.jpg": ("SAFE", "SUPPORTED_BY_FURNITURE", "masked_reclining_or_bed_transition", "le2i_home_02"),
    "home_02__video_59__p3_f0128__ar0.40.jpg": ("SAFE", "STANDING_BENDING_OR_CROUCHING", "masked_active_seated_crouching", "le2i_home_02"),
    "home_02__video_60__p3_f0248__ar0.71.jpg": ("SAFE", "SUPPORTED_BY_FURNITURE", "masked_reclining_or_bed_transition", "le2i_home_02"),
    # --- URFD Safe / Hard Negatives (5) ---
    "urfd__adl_01__t84_f0125.jpg": ("SAFE", "STANDING_BENDING_OR_CROUCHING", "masked_active_seated_crouching", "urfd"),
    "urfd__adl_10__t93_f0278.jpg": ("SAFE", "SUPPORTED_BY_FURNITURE", "masked_horizontal_bed_sofa", "urfd"),
    "urfd__adl_11__t72_f0215.jpg": ("SAFE", "SUPPORTED_BY_FURNITURE", "masked_horizontal_bed_sofa", "urfd"),
    "urfd__adl_36__t72_f0244.jpg": ("SAFE", "SUPPORTED_BY_FURNITURE", "masked_horizontal_bed_sofa", "urfd"),
    "urfd__adl_37__t72_f0251.jpg": ("SAFE", "SUPPORTED_BY_FURNITURE", "masked_reclining_or_bed_transition", "urfd"),
}


def odd_int(val: float, minimum: int = 3) -> int:
    n = max(minimum, int(round(val)))
    return n if n % 2 == 1 else n + 1


def compute_person_roi_bbox(
    out_h: int,
    out_w: int,
    skeleton: Optional[PersonSkeleton],
    body_mask: Optional[np.ndarray],
) -> Optional[Tuple[int, int, int, int]]:
    """
    Returns an expanded `(x1, y1, x2, y2)` bounding box over the detected person (pose keypoints
    union body segmentation mask) to gate YuNet face boxes against background false positives.
    Returns `None` only when BOTH pose and segmentation missed (preserving full-frame P1 fallback).
    """
    xs: List[float] = []
    ys: List[float] = []

    if skeleton is not None:
        for idx in range(17):
            pt = skeleton.get_point(idx)
            if pt is not None:
                xs.append(pt[0] * out_w)
                ys.append(pt[1] * out_h)

    if body_mask is not None and np.any(body_mask > 0):
        bx, by, bw, bh = cv2.boundingRect(body_mask)
        xs.extend([float(bx), float(bx + bw)])
        ys.extend([float(by), float(by + bh)])

    if not xs or not ys:
        return None

    x1, x2 = min(xs), max(xs)
    y1, y2 = min(ys), max(ys)
    pad_x = max(24.0, (x2 - x1) * 0.25)
    pad_y = max(24.0, (y2 - y1) * 0.25)
    return (
        max(0, int(round(x1 - pad_x))),
        max(0, int(round(y1 - pad_y))),
        min(out_w - 1, int(round(x2 + pad_x))),
        min(out_h - 1, int(round(y2 + pad_y))),
    )


def build_head_face_mask(
    masker: SegmentationPrivacyMasker,
    canvas_bgr: np.ndarray,
    skeleton: Optional[PersonSkeleton],
    person_roi: Optional[Tuple[int, int, int, int]],
) -> Tuple[np.ndarray, int, int]:
    """
    Combines ROI-gated 4-orientation YuNet face ellipses + YOLO26n-pose head-keypoint ellipse.
    Returns `(head_mask, kept_face_count, rejected_spurious_face_count)`.
    """
    h, w = canvas_bgr.shape[:2]
    longest = max(h, w)
    head_mask = np.zeros((h, w), dtype=np.uint8)

    face_boxes = masker._detect_faces_4_orientations(canvas_bgr)
    kept_faces = 0
    rejected_faces = 0
    for (fx1, fy1, fx2, fy2) in face_boxes:
        cx, cy = (fx1 + fx2) // 2, (fy1 + fy2) // 2
        if person_roi is not None:
            rx1, ry1, rx2, ry2 = person_roi
            if not (rx1 <= cx <= rx2 and ry1 <= cy <= ry2):
                rejected_faces += 1
                continue
        rx = max(4, int(round((fx2 - fx1) * 0.58)))
        ry = max(4, int(round((fy2 - fy1) * 0.58)))
        cv2.ellipse(head_mask, (cx, cy), (rx, ry), 0, 0, 360, 255, thickness=-1)
        kept_faces += 1

    if skeleton is not None:
        head_pts: List[Tuple[float, float]] = []
        for idx in (KP_NOSE, KP_L_EYE, KP_R_EYE, KP_L_EAR, KP_R_EAR):
            pt = skeleton.get_point(idx)
            if pt is not None:
                head_pts.append((pt[0] * w, pt[1] * h))

        if head_pts:
            xs = [p[0] for p in head_pts]
            ys = [p[1] for p in head_pts]
            cx = int(round(float(np.mean(xs))))
            cy = int(round(float(np.mean(ys))))

            radii_candidates: List[float] = []
            if len(head_pts) >= 2:
                spread = max(max(xs) - min(xs), max(ys) - min(ys))
                radii_candidates.append(spread * 1.15)

            ls = skeleton.get_point(KP_L_SHOULDER)
            rs = skeleton.get_point(KP_R_SHOULDER)
            if ls is not None and rs is not None:
                sh_dist = float(np.hypot((ls[0] - rs[0]) * w, (ls[1] - rs[1]) * h))
                radii_candidates.append(sh_dist * 0.36)

            base_r = max(radii_candidates) if radii_candidates else (longest * 0.045)
            r = int(round(np.clip(base_r, longest * 0.032, longest * 0.095)))
            cv2.ellipse(head_mask, (cx, cy), (r, int(round(r * 1.12))), 0, 0, 360, 255, thickness=-1)

    return head_mask, kept_faces, rejected_faces


def build_body_seg_mask(
    masker: SegmentationPrivacyMasker,
    orig_frame_bgr: np.ndarray,
    out_h: int,
    out_w: int,
    scale_x: float,
    scale_y: float,
    skeleton: Optional[PersonSkeleton],
    dilation_px: int,
) -> Tuple[np.ndarray, int]:
    used_p1 = skeleton is None
    seg_conf = masker.p1_occlusion_seg_conf if used_p1 else masker.normal_seg_conf

    orig_dilation = masker.dilation_kernel_px
    masker.dilation_kernel_px = dilation_px
    try:
        person_mask, seg_count = masker._run_yolo_seg_person_mask(
            orig_frame_bgr, out_h, out_w, scale_x, scale_y, conf_threshold=seg_conf
        )
    finally:
        masker.dilation_kernel_px = orig_dilation

    if skeleton is not None and seg_count == 0:
        fallback = masker._build_pose_capsule_fallback_mask(out_h, out_w, skeleton)
        person_mask = cv2.bitwise_or(person_mask, fallback)

    return person_mask, seg_count


def render_three_masks(
    masker: SegmentationPrivacyMasker,
    frame_bgr: np.ndarray,
    skeleton: Optional[PersonSkeleton],
) -> Dict[str, Dict[str, object]]:
    canvas, scale_x, scale_y = masker._resize_to_target(frame_bgr)
    out_h, out_w = canvas.shape[:2]
    longest = max(out_h, out_w)

    # 1. Body segmentation pass (tight resolution-proportional dilation)
    t_seg0 = time.perf_counter()
    tight_dil = odd_int(longest * 0.006, minimum=3)
    body_tight, seg_count = build_body_seg_mask(
        masker, frame_bgr, out_h, out_w, scale_x, scale_y, skeleton, dilation_px=tight_dil
    )
    seg_ms = (time.perf_counter() - t_seg0) * 1000.0

    # 2. ROI-gated head/face pass (standalone face_only gates against pose ROI; full modes gate against pose U seg)
    t_face0 = time.perf_counter()
    person_roi = compute_person_roi_bbox(out_h, out_w, skeleton, body_tight)
    head_mask, face_count, rejected_faces = build_head_face_mask(masker, canvas, skeleton, person_roi)
    head_bool = head_mask > 0
    face_px = int(np.count_nonzero(head_bool))
    face_img = canvas.copy()
    if face_px > 0:
        face_img[head_bool] = SILHOUETTE_FILL_BGR
    face_ms = (time.perf_counter() - t_face0) * 1000.0

    # 3. Mode 2: shading_full (Tight Normalized Grayscale Smooth Blur Body + Opaque Head)
    t_sh0 = time.perf_counter()
    shading_union = cv2.bitwise_or(body_tight, head_mask)
    shading_img = canvas.copy()
    body_bool = body_tight > 0
    if np.any(body_bool):
        blur_k = odd_int(longest * 0.042, minimum=13)
        gray_f = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY).astype(np.float32)
        mask_f = body_bool.astype(np.float32)
        num = cv2.GaussianBlur(gray_f * mask_f, (blur_k, blur_k), 0)
        den = cv2.GaussianBlur(mask_f, (blur_k, blur_k), 0)
        norm_gray = np.clip(num / np.maximum(den, 1e-5), 0.0, 255.0).astype(np.uint8)
        norm_bgr = cv2.cvtColor(norm_gray, cv2.COLOR_GRAY2BGR)
        shading_img[body_bool] = norm_bgr[body_bool]
    if face_px > 0:
        shading_img[head_bool] = SILHOUETTE_FILL_BGR
    shading_px = int(np.count_nonzero(shading_union > 0))
    shading_ms = seg_ms + face_ms + (time.perf_counter() - t_sh0) * 1000.0

    # 4. Mode 3: mosaic_full (Resolution-Proportional Coarse Mosaic + Blur)
    t_mo0 = time.perf_counter()
    mosaic_dil = odd_int(longest * 0.012, minimum=3)
    if mosaic_dil > tight_dil and np.any(body_bool):
        k_extra = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (mosaic_dil - tight_dil + 1, mosaic_dil - tight_dil + 1)
        )
        body_mosaic = cv2.dilate(body_tight, k_extra, iterations=1)
    else:
        body_mosaic = body_tight
    mosaic_union = cv2.bitwise_or(body_mosaic, head_mask)
    mosaic_bool = mosaic_union > 0
    mosaic_px = int(np.count_nonzero(mosaic_bool))
    mosaic_img = canvas.copy()
    if mosaic_px > 0:
        block_px = max(6, int(round(longest * 0.019)))
        small_w = max(1, out_w // block_px)
        small_h = max(1, out_h // block_px)
        mosaic_full = cv2.resize(canvas, (small_w, small_h), interpolation=cv2.INTER_AREA)
        mosaic_full = cv2.resize(mosaic_full, (out_w, out_h), interpolation=cv2.INTER_NEAREST)
        mosaic_full = cv2.GaussianBlur(mosaic_full, (5, 5), 0)
        mosaic_img[mosaic_bool] = mosaic_full[mosaic_bool]
    mosaic_ms = seg_ms + face_ms + (time.perf_counter() - t_mo0) * 1000.0

    return {
        "seg_count": seg_count,
        "face_count": face_count,
        "rejected_spurious_faces": rejected_faces,
        "canvas_wh": (out_w, out_h),
        "face_only": {"img": face_img, "masked_px": face_px, "edge_mask_ms": round(face_ms, 1)},
        "shading_full": {"img": shading_img, "masked_px": shading_px, "edge_mask_ms": round(shading_ms, 1)},
        "mosaic_full": {"img": mosaic_img, "masked_px": mosaic_px, "edge_mask_ms": round(mosaic_ms, 1)},
    }


def save_contact_sheet(
    tiles: List[Tuple[np.ndarray, str, str, Tuple[int, int, int]]],
    out_path: Path,
    cols: int = 5,
    tile_w: int = 340,
    tile_h: int = 250,
) -> None:
    rows = (len(tiles) + cols - 1) // cols
    sheet = np.full((rows * tile_h, cols * tile_w, 3), 22, dtype=np.uint8)
    for idx, (img, line1, line2, color) in enumerate(tiles):
        r, c = divmod(idx, cols)
        y0, x0 = r * tile_h, c * tile_w
        img_h_avail = tile_h - 42
        h, w = img.shape[:2]
        scale = min((tile_w - 8) / float(w), (img_h_avail - 4) / float(h))
        nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
        ox = x0 + (tile_w - nw) // 2
        oy = y0 + 4 + (img_h_avail - nh) // 2
        sheet[oy : oy + nh, ox : ox + nw] = resized
        cv2.putText(sheet, line1, (x0 + 6, y0 + tile_h - 23), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (235, 235, 235), 1, cv2.LINE_AA)
        cv2.putText(sheet, line2, (x0 + 6, y0 + tile_h - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1, cv2.LINE_AA)
    cv2.imwrite(str(out_path), sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    print(f"Saved preview sheet -> {out_path} ({len(tiles)} tiles)")


def discover_registered_files() -> List[Path]:
    found: Dict[str, Path] = {}
    for root in (FIXTURES_DIR, EVAL_DIR):
        if not root.exists():
            continue
        for p in sorted(root.rglob("*")):
            if not p.is_file() or p.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                continue
            if "masks" in p.parts:
                continue
            if p.name in GROUND_TRUTH_REGISTRY and p.name not in found:
                found[p.name] = p

    missing = sorted(set(GROUND_TRUTH_REGISTRY.keys()) - set(found.keys()))
    if missing:
        raise FileNotFoundError(
            f"Missing {len(missing)} expected eval image(s) from fixtures/ or eval_set/: {missing}"
        )
    return [found[name] for name in sorted(GROUND_TRUTH_REGISTRY.keys())]


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    for mode in MASK_MODES:
        (MASKS_OUT_DIR / mode).mkdir(parents=True, exist_ok=True)

    paths = discover_registered_files()
    masker = SegmentationPrivacyMasker()
    masker.p1_occlusion_seg_conf = P1_OCCLUSION_SEG_CONF

    warm_img = cv2.imread(str(paths[0]))
    warm_skel = extract_real_yolo_skeleton(warm_img, timestamp=0.0)
    _ = render_three_masks(masker, warm_img, warm_skel)
    print(f"Warmup complete (p1_occlusion_seg_conf={P1_OCCLUSION_SEG_CONF}). Processing {len(paths)} images...")

    manifest_items: List[Dict[str, object]] = []
    sheet_tiles: Dict[str, List[Tuple[np.ndarray, str, str, Tuple[int, int, int]]]] = {
        m: [] for m in MASK_MODES
    }
    slice_counts: Dict[str, int] = {}
    total_rejected_faces = 0

    for idx, img_path in enumerate(paths, start=1):
        fname = img_path.name
        expected_verdict, expected_class, base_slice, source_tag = GROUND_TRUTH_REGISTRY[fname]
        frame = cv2.imread(str(img_path))
        if frame is None:
            raise RuntimeError(f"Failed to read image: {img_path}")

        t_pose = time.perf_counter()
        skel = extract_real_yolo_skeleton(frame, timestamp=float(idx))
        pose_ms = round((time.perf_counter() - t_pose) * 1000.0, 1)

        res = render_three_masks(masker, frame, skel)
        total_rejected_faces += int(res["rejected_spurious_faces"])
        full_px = int(res["shading_full"]["masked_px"])

        if full_px == 0:
            slice_tag = "p1_double_miss_falls" if expected_verdict == "FALL_CONFIRMED" else "p1_double_miss_resting"
        else:
            slice_tag = base_slice
        slice_counts[slice_tag] = slice_counts.get(slice_tag, 0) + 1

        mask_entries: Dict[str, Dict[str, object]] = {}
        for mode in MASK_MODES:
            m_info = res[mode]
            out_file = MASKS_OUT_DIR / mode / fname
            cv2.imwrite(str(out_file), m_info["img"], [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            rel_mask = out_file.relative_to(MAIN_BOARD_DIR).as_posix()
            mask_entries[mode] = {
                "rel_path": rel_mask,
                "masked_px": m_info["masked_px"],
                "edge_mask_ms": m_info["edge_mask_ms"],
            }
            color = (85, 225, 125) if m_info["masked_px"] > 0 else (75, 95, 255)
            sheet_tiles[mode].append((
                m_info["img"],
                f"{fname[:40]}",
                f"{expected_verdict[:4]} | {slice_tag[:18]} | Px:{m_info['masked_px']}",
                color,
            ))

        manifest_items.append({
            "id": idx,
            "filename": fname,
            "source_rel_path": img_path.relative_to(MAIN_BOARD_DIR).as_posix(),
            "source_dataset": source_tag,
            "orig_wh": [int(frame.shape[1]), int(frame.shape[0])],
            "canvas_wh": list(res["canvas_wh"]),
            "expected_verdict": expected_verdict,
            "expected_class": expected_class,
            "slice_tag": slice_tag,
            "stage1_has_skeleton": skel is not None,
            "stage1_pose_ms": pose_ms,
            "seg_instances": res["seg_count"],
            "yunet_faces": res["face_count"],
            "rejected_spurious_faces": res["rejected_spurious_faces"],
            "masks": mask_entries,
        })

    manifest_doc = {
        "schema_version": "v2_5class_mece_roi_gated",
        "p1_occlusion_seg_conf": P1_OCCLUSION_SEG_CONF,
        "total_images": len(manifest_items),
        "slice_counts": slice_counts,
        "items": manifest_items,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest_doc, indent=2), encoding="utf-8")

    print(f"\nLocked manifest -> {MANIFEST_PATH} ({len(manifest_items)} images | rejected spurious faces={total_rejected_faces})")
    for k, v in sorted(slice_counts.items()):
        print(f"  {k:<36}: {v:2d}")

    for mode in MASK_MODES:
        save_contact_sheet(sheet_tiles[mode], ARTIFACTS_DIR / f"preview_{mode}.jpg")


if __name__ == "__main__":
    main()