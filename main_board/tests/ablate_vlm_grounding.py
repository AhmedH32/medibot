"""
Zero-Redeploy 5-Cell Controlled Ablation for Stage-2 VLM Spatial Grounding.
Isolates Prompt Bias (Lever A) vs. Mask OOD Texture (Lever B) vs. Model Capacity (Lever C)
against the currently deployed `Qwen3-VL-30B-A3B-Instruct-AWQ` Modal endpoint.

Cells:
  0. Blind Control (512x288 solid gray canvas): Current Fall Prompt vs. Neutral Prompt
  1. Oracle Ceiling: Raw RGB (<=512px) + Current Fall Framing (descriptor="the person")
  2. Lever A Only:   Solid Blue + Green Skeleton + Neutral Quadrant-Grounding Prompt
  3. Lever B Only:   YOLO26n-seg/YuNet Heavy Mosaic+Blur (no skeleton) + Current Fall Framing
  4. Lever A + B:    YOLO26n-seg/YuNet Heavy Mosaic+Blur (no skeleton) + Neutral Quadrant-Grounding Prompt

Usage:
  # Optional $0 dry-run to generate & inspect `mosaic_masked_*.jpg` first:
  python main_board/tests/ablate_vlm_grounding.py --offline-only

  # Full live ablation against deployed Modal endpoint (zero redeploy):
  export MEDIBOT_MODAL_URL="https://ahmed-h-moustafa2003--qwen3-vl-verifier.modal.run"
  python main_board/tests/ablate_vlm_grounding.py
"""

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np
import requests

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
MAIN_BOARD_DIR = os.path.abspath(os.path.join(TESTS_DIR, ".."))
if MAIN_BOARD_DIR not in sys.path:
    sys.path.insert(0, MAIN_BOARD_DIR)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from cloud.schemas import (
    FallSceneVerdict,
    build_fall_verifier_system_prompt,
    get_verdict_json_schema,
)
from cloud.modal_verifier import ModalFallVerifier, Stage2Verdict
from vision.pose_tracker import PersonSkeleton
from vision.privacy_masker import SegmentationPrivacyMasker
from test_live_modal_e2e import (
    ARTIFACTS_DIR,
    FIXTURES_DIR,
    REAL_SCENARIOS,
    extract_real_yolo_skeleton,
)

DEFAULT_MODAL_URL = "https://ahmed-h-moustafa2003--qwen3-vl-verifier.modal.run"
MIN_RESTING_CONF = 0.85


# ---------------------------------------------------------------------------
# 1. Prompt Builders (Zero Prompt-Input Contradictions, Same XGrammar Schema)
# ---------------------------------------------------------------------------

def build_fall_framing_prompt(visual_descriptor: str, privacy_note: str) -> str:
    """
    Preserves the exact fall-safety framing of production `schemas.py` while swapping ONLY
    the visual descriptor so Raw RGB and Mosaic cells don't contradict the image pixels.
    """
    schema_str = json.dumps(get_verdict_json_schema(), indent=2)
    return (
        "You are a high-precision geriatric fall-safety vision arbitrator.\n"
        "The room, furniture (sofas, cushions, armchairs, beds, tables), and floor are shown in FULL NATURAL COLOR.\n"
        f"{privacy_note}\n\n"
        "Classify strictly based on WHAT SURFACE DIRECTLY SUPPORTS THE PERSON'S BODY:\n"
        f"1. SAFELY_RESTING_ON_BED_OR_SOFA: {visual_descriptor} is resting ON TOP of an elevated "
        "sofa seat cushion, sofa pillows, or bed mattress. IGNORE objects like canes, slippers, or papers on "
        "the floor if the person's body itself is clearly elevated on the sofa or bed.\n"
        f"2. ON_FLOOR_OR_GROUND: {visual_descriptor}—or a partially visible head/limb peeking behind "
        "furniture—is lying directly on the carpet, rug, or floor plane.\n"
        "3. SLUMPED_AGAINST_WALL_OR_OBJECT: The person is collapsed awkwardly against a wall, table, or furniture base.\n"
        "4. AMBIGUOUS_OR_OCCLUDED: You cannot determine the support surface with high certainty.\n\n"
        "First write 1-2 brief sentences (under 35 words) in `spatial_reasoning`, then output `scene_class` and `confidence`.\n"
        "Output ONLY a single valid JSON object adhering strictly to this Pydantic JSON Schema:\n"
        f"{schema_str}"
    )


def build_neutral_grounding_prompt(visual_descriptor: str, privacy_note: str) -> str:
    """
    Removes fall-emergency priming and forces explicit 2D quadrant + directly-underlying-object
    localization inside `spatial_reasoning` before emitting `scene_class`.
    """
    schema_str = json.dumps(get_verdict_json_schema(), indent=2)
    return (
        "You are an objective indoor-scene spatial geometry analyzer.\n"
        f"{privacy_note}\n\n"
        "Follow these exact steps inside `spatial_reasoning` (1-2 concise sentences, under 35 words):\n"
        f"Step 1: State the exact 2D image quadrant (e.g., upper-right, center, lower-center, mid-right) where {visual_descriptor} is located, or state 'no person visible'.\n"
        "Step 2: Name the exact physical surface directly underneath and touching their body/head (e.g., elevated beige sofa cushions vs. patterned floor carpet).\n"
        "Step 3: Ignore objects elsewhere in the room (such as a cane or papers on the carpet) if they are spatially separate from the person.\n\n"
        "Then assign `scene_class` strictly from your Step 1-2 observation:\n"
        "- SAFELY_RESTING_ON_BED_OR_SOFA: Body/torso lies on top of elevated sofa cushions, armchair, or bed mattress.\n"
        "- ON_FLOOR_OR_GROUND: Body—or a partially visible head/limb peeking from behind furniture—rests directly on the floor, rug, or carpet.\n"
        "- SLUMPED_AGAINST_WALL_OR_OBJECT: Body is slumped upright/sideways against a wall or furniture base.\n"
        "- AMBIGUOUS_OR_OCCLUDED: No person/mask is visible anywhere in the image, or the supporting surface cannot be verified.\n\n"
        "Output ONLY a single valid JSON object adhering strictly to this Pydantic JSON Schema:\n"
        f"{schema_str}"
    )


# ---------------------------------------------------------------------------
# 2. Mask Generators (Exact Same Binary Mask Coverage: Solid Blue vs. Mosaic+Blur)
# ---------------------------------------------------------------------------

def build_raw_512_frame(frame_bgr: np.ndarray, max_side: int = 512) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return frame_bgr.copy()
    scale = max_side / float(longest)
    return cv2.resize(
        frame_bgr,
        (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
        interpolation=cv2.INTER_AREA,
    )


def build_heavy_mosaic_blur_frame(
    masker: SegmentationPrivacyMasker,
    frame_bgr: np.ndarray,
    skeleton: Optional[PersonSkeleton],
    block_px: int = 10,
    blur_ksize: int = 7,
) -> Tuple[np.ndarray, int]:
    """
    Uses the EXACT same YOLO26n-seg + 4-orientation YuNet binary mask as `SegmentationPrivacyMasker`,
    but replaces flat opaque blue + green wireframe with heavy coarse pixelation + Gaussian blur
    so facial identity is destroyed while 3D shading and sofa-cushion contact boundaries survive.
    """
    canvas, scale_x, scale_y = masker._resize_to_target(frame_bgr)
    out_h, out_w = canvas.shape[:2]

    used_p1 = skeleton is None
    seg_conf = masker.p1_occlusion_seg_conf if used_p1 else masker.normal_seg_conf

    person_mask, seg_count = masker._run_yolo_seg_person_mask(
        frame_bgr, out_h, out_w, scale_x, scale_y, conf_threshold=seg_conf
    )

    if used_p1 or seg_count == 0:
        for (fx1, fy1, fx2, fy2) in masker._detect_faces_4_orientations(canvas):
            cx, cy = (fx1 + fx2) // 2, (fy1 + fy2) // 2
            rx, ry = max(1, (fx2 - fx1) // 2), max(1, (fy2 - fy1) // 2)
            cv2.ellipse(person_mask, (cx, cy), (rx, ry), 0, 0, 360, 255, thickness=-1)

    if skeleton is not None and seg_count == 0:
        fallback = masker._build_pose_capsule_fallback_mask(out_h, out_w, skeleton)
        person_mask = cv2.bitwise_or(person_mask, fallback)

    masked_bool = person_mask > 0
    masked_px = int(np.count_nonzero(masked_bool))
    if masked_px == 0:
        return canvas, 0

    # Coarse mosaic down-up + Gaussian blur applied strictly inside the human contour
    small_w = max(1, out_w // block_px)
    small_h = max(1, out_h // block_px)
    mosaic = cv2.resize(canvas, (small_w, small_h), interpolation=cv2.INTER_AREA)
    mosaic = cv2.resize(mosaic, (out_w, out_h), interpolation=cv2.INTER_NEAREST)
    if blur_ksize >= 3 and blur_ksize % 2 == 1:
        mosaic = cv2.GaussianBlur(mosaic, (blur_ksize, blur_ksize), 0)

    out = canvas.copy()
    out[masked_bool] = mosaic[masked_bool]
    return out, masked_px


# ---------------------------------------------------------------------------
# 3. Direct Modal Caller (Reuses Persistent TLS Session, Dynamic system_prompt)
# ---------------------------------------------------------------------------

def call_modal_single(
    session: requests.Session,
    modal_url: str,
    frame_bgr: np.ndarray,
    system_prompt: str,
    read_timeout_s: float = 180.0,
) -> Dict[str, Any]:
    b64_img = ModalFallVerifier._encode_jpeg_b64(frame_bgr, max_side=512)
    payload = {
        "model": "QuantTrio/Qwen3-VL-30B-A3B-Instruct-AWQ",
        "dispatch_mode": "hedged",
        "hedge_delay_s": 15.0,
        "system_prompt": system_prompt,
        "images_b64": [b64_img],
    }

    t0 = time.perf_counter()
    try:
        resp = session.post(modal_url, json=payload, timeout=(4.0, read_timeout_s))
        rtt_s = time.perf_counter() - t0
        resp.raise_for_status()
        data = resp.json()
        parsed = FallSceneVerdict.model_validate(data)
        verdict = (
            Stage2Verdict.SAFELY_RESTING_ON_BED_OR_SOFA
            if (parsed.scene_class == "SAFELY_RESTING_ON_BED_OR_SOFA" and parsed.confidence >= MIN_RESTING_CONF)
            else Stage2Verdict.FALL_CONFIRMED
        )
        return {
            "ok": True,
            "rtt_s": rtt_s,
            "gpu": str(data.get("served_by_gpu", "UNKNOWN")),
            "scene_class": parsed.scene_class,
            "confidence": parsed.confidence,
            "verdict": verdict,
            "reasoning": parsed.spatial_reasoning,
        }
    except Exception as e:
        return {
            "ok": False,
            "rtt_s": time.perf_counter() - t0,
            "gpu": "ERROR",
            "scene_class": "ERROR",
            "confidence": 0.0,
            "verdict": None,
            "reasoning": str(e),
        }


# ---------------------------------------------------------------------------
# 4. Main Ablation Runner
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="5-Cell VLM Grounding & Privacy-Mask Ablation")
    parser.add_argument(
        "--url",
        default=os.environ.get("MEDIBOT_MODAL_URL", DEFAULT_MODAL_URL).strip(),
        help="Deployed Modal verify_router URL",
    )
    parser.add_argument(
        "--offline-only",
        action="store_true",
        help="Generate & save `mosaic_masked_*.jpg` locally ($0) without calling Modal.",
    )
    args = parser.parse_args()

    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    masker = SegmentationPrivacyMasker()

    print("\n=== PREPARING 4 REAL FIXTURES (RAW, SOLID-BLUE, HEAVY MOSAIC+BLUR) ===")
    prepared: List[Dict[str, Any]] = []
    for fname, label, expected in REAL_SCENARIOS:
        fpath = os.path.join(FIXTURES_DIR, fname)
        if not os.path.exists(fpath):
            raise FileNotFoundError(f"Missing fixture image: {fpath}")
        frame = cv2.imread(fpath)
        skel = extract_real_yolo_skeleton(frame, timestamp=1.0)

        raw_512 = build_raw_512_frame(frame, max_side=512)
        blue_res = masker.mask_frame(frame, skeleton=skel, draw_skeleton_overlay=True)
        mosaic_img, mosaic_px = build_heavy_mosaic_blur_frame(masker, frame, skel)

        mosaic_path = os.path.join(ARTIFACTS_DIR, f"mosaic_masked_{fname}")
        cv2.imwrite(mosaic_path, mosaic_img)
        print(
            f"  [{label:<38}] BluePx={blue_res.total_masked_pixels:5d} | "
            f"MosaicPx={mosaic_px:5d} -> Saved {mosaic_path}"
        )

        prepared.append({
            "fname": fname,
            "label": label,
            "short": fname.replace(".jpg", ""),
            "expected": expected,
            "raw": raw_512,
            "blue": blue_res.masked_frame,
            "mosaic": mosaic_img,
        })

    if args.offline_only:
        print("\n[--offline-only] Done! Inspect `main_board/tests/artifacts/mosaic_masked_*.jpg` before running live.")
        return

    # Prompt definitions
    prompt_current_blue = build_fall_verifier_system_prompt()
    prompt_current_raw = build_fall_framing_prompt(
        visual_descriptor="The person",
        privacy_note="The unmasked indoor scene and person are shown in full color for diagnostic benchmarking.",
    )
    prompt_current_mosaic = build_fall_framing_prompt(
        visual_descriptor="The heavily pixelated/blurred person",
        privacy_note=(
            "For privacy, ONLY the person's body/head pixels are heavily pixelated and blurred; "
            "the surrounding room, sofas, cushions, and carpet are sharp and unmodified."
        ),
    )
    prompt_neutral_blue = build_neutral_grounding_prompt(
        visual_descriptor="the solid opaque blue human silhouette (or blue oval over an occluded head)",
        privacy_note=(
            "The room, furniture, and carpet are in full natural color. ONLY human pixels are painted "
            "as a solid opaque blue silhouette (sometimes with thin green skeleton lines on top)."
        ),
    )
    prompt_neutral_mosaic = build_neutral_grounding_prompt(
        visual_descriptor="the heavily pixelated/blurred person (or blurred head peeking behind furniture)",
        privacy_note=(
            "The room, furniture, and carpet are sharp and unmodified. ONLY human pixels are heavily "
            "pixelated and blurred for privacy."
        ),
    )

    session = requests.Session()
    scorecard: Dict[str, Dict[str, str]] = {}

    try:
        # --- CELL 0: Blind Control (Solid Gray 512x288) ---
        print(f"\n=== CELL 0: BLIND CONTROL (512x288 SOLID GRAY) -> {args.url} ===")
        gray_canvas = np.full((288, 512, 3), 128, dtype=np.uint8)
        for tag, prompt in [
            ("Blind + Current Fall Prompt", prompt_current_blue),
            ("Blind + Neutral Prompt     ", prompt_neutral_blue),
        ]:
            res = call_modal_single(session, args.url, gray_canvas, prompt)
            print(
                f"  [{tag}] RTT={res['rtt_s']:5.2f}s | GPU={res['gpu']:<9} | "
                f"Class={res['scene_class']} ({res['confidence']:.2f})\n"
                f"      Reasoning: {res['reasoning']}"
            )

        # --- CELLS 1-4: 2x2 Matrix + Oracle ---
        cells = [
            ("Cell 1: Oracle (Raw RGB + Fall Prompt)", "raw", prompt_current_raw),
            ("Cell 2: Lever A (Blue+Skel + Neutral)", "blue", prompt_neutral_blue),
            ("Cell 3: Lever B (Mosaic+Blur + Fall)", "mosaic", prompt_current_mosaic),
            ("Cell 4: Lever A+B (Mosaic+Blur + Neutral)", "mosaic", prompt_neutral_mosaic),
        ]

        for cell_name, img_key, prompt in cells:
            print(f"\n=== {cell_name} ===")
            scorecard[cell_name] = {}
            passed_count = 0

            for item in prepared:
                res = call_modal_single(session, args.url, item[img_key], prompt)
                is_pass = res["ok"] and (res["verdict"] == item["expected"])
                if is_pass:
                    passed_count += 1
                icon = "PASS" if is_pass else "FAIL"
                scorecard[cell_name][item["short"]] = f"{icon} ({res['scene_class'][:12]} {res['confidence']:.2f})"
                print(
                    f"  [{icon}] {item['label']:<38} | RTT={res['rtt_s']:5.2f}s | GPU={res['gpu']:<9} | "
                    f"Class={res['scene_class']} ({res['confidence']:.2f})\n"
                    f"         Reasoning: {res['reasoning']}"
                )

            scorecard[cell_name]["TOTAL"] = f"{passed_count}/{len(prepared)}"

    finally:
        session.close()

    # --- Compact Summary Table ---
    print("\n================ ABLATION SCORECARD ================")
    headers = [item["short"] for item in prepared] + ["TOTAL"]
    print(f"{'Cell':<43} | " + " | ".join(f"{h:<23}" for h in headers))
    print("-" * (46 + 26 * len(headers)))
    for cell_name, row in scorecard.items():
        vals = " | ".join(f"{row.get(h, '-'):<23}" for h in headers)
        print(f"{cell_name:<43} | {vals}")


if __name__ == "__main__":
    main()