"""
Event-Driven Instance-Segmentation Privacy Masker (`shading_full` + P1 Occlusion Policy).
- Preserves 100% of the room, sofa cushions, beds, and floor in natural full-color RGB.
- Masks human body pixels via on-demand `YOLO26n-seg` (COCO class 0, `retina_masks=True`)
  using normalized masked grayscale smooth blur (destroying clothing/skin identity while
  preserving 3D shading and furniture contact edges).
- Redacts biometric head/face pixels with a solid opaque slate-blue oval via ROI-gated
  4-orientation OpenCV YuNet (`0/90/180/270 deg`) + YOLO26n-pose head keypoints.
- P1 Occlusion Policy: When Stage-1 pose detects 0 people (`skeleton is None`), drops
  `YOLO26n-seg` to `conf=0.08`; if both pose and seg miss, YuNet runs ungated full-frame
  to mask partially visible or sideways fallen heads.
"""

from dataclasses import dataclass
import logging
import os
import threading
import time
import urllib.request
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np

from vision.pose_tracker import (
    PersonSkeleton,
    KP_NOSE,
    KP_L_EYE,
    KP_R_EYE,
    KP_L_EAR,
    KP_R_EAR,
    KP_L_SHOULDER,
    KP_R_SHOULDER,
    KP_L_ELBOW,
    KP_R_ELBOW,
    KP_L_WRIST,
    KP_R_WRIST,
    KP_L_HIP,
    KP_R_HIP,
    KP_L_KNEE,
    KP_R_KNEE,
    KP_L_ANKLE,
    KP_R_ANKLE,
)

logger = logging.getLogger("MediBot.Vision.PrivacyMasker")

SEG_MODEL_FILENAME = "yolo26n-seg.pt"
YUNET_MODEL_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data"))

SILHOUETTE_FILL_BGR = (185, 115, 45)
SKELETON_LINE_BGR = (0, 255, 100)

SKELETON_EDGES: Tuple[Tuple[int, int], ...] = (
    (KP_NOSE, KP_L_SHOULDER),
    (KP_NOSE, KP_R_SHOULDER),
    (KP_L_SHOULDER, KP_R_SHOULDER),
    (KP_L_SHOULDER, KP_L_ELBOW),
    (KP_L_ELBOW, KP_L_WRIST),
    (KP_R_SHOULDER, KP_R_ELBOW),
    (KP_R_ELBOW, KP_R_WRIST),
    (KP_L_SHOULDER, KP_L_HIP),
    (KP_R_SHOULDER, KP_R_HIP),
    (KP_L_HIP, KP_R_HIP),
    (KP_L_HIP, KP_L_KNEE),
    (KP_L_KNEE, KP_L_ANKLE),
    (KP_R_HIP, KP_R_KNEE),
    (KP_R_KNEE, KP_R_ANKLE),
)


def _odd_int(val: float, minimum: int = 3) -> int:
    n = max(minimum, int(round(val)))
    return n if n % 2 == 1 else n + 1


@dataclass(frozen=True)
class PrivacyMaskResult:
    masked_frame: np.ndarray
    seg_instances_masked: int
    face_regions_masked: int
    total_masked_pixels: int
    used_p1_occlusion_pass: bool
    used_pose_capsule_fallback: bool
    residual_unmasked_risk: bool
    rejected_spurious_faces: int = 0
    edge_mask_ms: float = 0.0


_MODEL_LOAD_LOCK = threading.RLock()
_SHARED_SEG_MODEL = None
_SHARED_SEG_MODELS: Dict[str, object] = {}
_SHARED_YUNET_PATH: Optional[str] = None
_SHARED_YUNET_DETECTORS: Dict[Tuple[float, str], object] = {}


def _get_yolo_seg_model(model_path: Optional[str] = None):
    global _SHARED_SEG_MODEL
    with _MODEL_LOAD_LOCK:
        if model_path is None:
            if _SHARED_SEG_MODEL is None:
                from ultralytics import YOLO

                local_weights = os.path.join(DATA_DIR, SEG_MODEL_FILENAME)
                _SHARED_SEG_MODEL = YOLO(
                    local_weights if os.path.exists(local_weights) else SEG_MODEL_FILENAME
                )
            return _SHARED_SEG_MODEL

        resolved = os.path.abspath(model_path)
        if resolved not in _SHARED_SEG_MODELS:
            from ultralytics import YOLO

            if os.path.exists(resolved):
                target = resolved
            else:
                data_candidate = os.path.join(DATA_DIR, os.path.basename(model_path))
                target = data_candidate if os.path.exists(data_candidate) else model_path
            _SHARED_SEG_MODELS[resolved] = YOLO(target)
        return _SHARED_SEG_MODELS[resolved]


def _ensure_yunet_onnx(custom_path: Optional[str] = None) -> Optional[str]:
    global _SHARED_YUNET_PATH
    with _MODEL_LOAD_LOCK:
        if custom_path and os.path.exists(custom_path):
            return custom_path
        if _SHARED_YUNET_PATH and os.path.exists(_SHARED_YUNET_PATH):
            return _SHARED_YUNET_PATH

        target_path = custom_path or os.path.join(DATA_DIR, "face_detection_yunet_2023mar.onnx")
        os.makedirs(os.path.dirname(os.path.abspath(target_path)), exist_ok=True)
        if not os.path.exists(target_path):
            try:
                req = urllib.request.Request(YUNET_MODEL_URL, headers={"User-Agent": "MediBot/1.0"})
                with urllib.request.urlopen(req, timeout=8.0) as resp, open(target_path, "wb") as out_f:
                    out_f.write(resp.read())
                logger.info("Downloaded YuNet face detector ONNX to %s", target_path)
            except Exception as e:
                logger.warning(
                    "YuNet ONNX missing/download failed (%s); P1 face pass disabled until %s is present.",
                    e,
                    target_path,
                )
                return None

        if custom_path is None:
            _SHARED_YUNET_PATH = target_path
        return target_path


def _get_yunet_detector(score_threshold: float, yunet_model_path: Optional[str] = None):
    if not hasattr(cv2, "FaceDetectorYN"):
        logger.warning("cv2.FaceDetectorYN unavailable in this OpenCV build; face pass skipped.")
        return None

    with _MODEL_LOAD_LOCK:
        yunet_path = _ensure_yunet_onnx(yunet_model_path)
        if yunet_path is None:
            return None

        cache_key = (float(score_threshold), os.path.abspath(yunet_path))
        cached = _SHARED_YUNET_DETECTORS.get(cache_key)
        if cached is not None:
            return cached

        try:
            detector = cv2.FaceDetectorYN.create(
                yunet_path, "", (320, 320), score_threshold, 0.3, 50
            )
            _SHARED_YUNET_DETECTORS[cache_key] = detector
            return detector
        except Exception as e:
            logger.warning("Failed to initialize YuNet FaceDetectorYN (%s).", e)
            return None


class SegmentationPrivacyMasker:
    """
    On-demand `shading_full` privacy masker executed ONLY during suspected-fall or
    unaccounted-elder verification triggers.
    """

    def __init__(
        self,
        max_output_side_px: int = 512,
        normal_seg_conf: float = 0.25,
        p1_occlusion_seg_conf: float = 0.08,
        yunet_score_threshold: float = 0.50,
        dilation_kernel_px: int = 3,
        nms_free: bool = False,
        enable_yolo_seg: bool = True,
        enable_face_detector: bool = True,
        seg_model_path: Optional[str] = None,
        yunet_model_path: Optional[str] = None,
    ):
        self.max_output_side_px = max_output_side_px
        self.normal_seg_conf = normal_seg_conf
        self.p1_occlusion_seg_conf = p1_occlusion_seg_conf
        self.yunet_score_threshold = yunet_score_threshold
        self.dilation_kernel_px = dilation_kernel_px
        self.nms_free = nms_free
        self.enable_yolo_seg = enable_yolo_seg
        self.enable_face_detector = enable_face_detector
        self.seg_model_path = seg_model_path
        self.yunet_model_path = yunet_model_path

    def _resize_to_target(self, frame_bgr: np.ndarray) -> Tuple[np.ndarray, float, float]:
        orig_h, orig_w = frame_bgr.shape[:2]
        longest = max(orig_h, orig_w)
        if longest <= self.max_output_side_px:
            return frame_bgr.copy(), 1.0, 1.0
        scale = self.max_output_side_px / float(longest)
        new_w = max(1, int(round(orig_w * scale)))
        new_h = max(1, int(round(orig_h * scale)))
        resized = cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
        return resized, new_w / float(orig_w), new_h / float(orig_h)

    def _run_yolo_seg_person_mask(
        self,
        orig_frame_bgr: np.ndarray,
        out_h: int,
        out_w: int,
        scale_x: float,
        scale_y: float,
        conf_threshold: float,
        dilation_px: Optional[int] = None,
    ) -> Tuple[np.ndarray, int]:
        mask = np.zeros((out_h, out_w), dtype=np.uint8)
        if not self.enable_yolo_seg:
            return mask, 0

        try:
            model = _get_yolo_seg_model(self.seg_model_path)
            predict_kwargs = {
                "imgsz": 640,
                "conf": conf_threshold,
                "classes": [0],
                "retina_masks": True,
                "verbose": False,
            }
            if self.nms_free:
                predict_kwargs["nms"] = False

            results = model.predict(orig_frame_bgr, **predict_kwargs)
        except Exception as e:
            logger.warning("YOLO26n-seg inference skipped (%s).", e)
            return mask, 0

        if not results or results[0].masks is None or not results[0].masks.xy:
            return mask, 0

        instances = 0
        for poly in results[0].masks.xy:
            if poly is None or len(poly) < 3:
                continue
            pts = np.empty_like(poly, dtype=np.int32)
            pts[:, 0] = np.clip(np.round(poly[:, 0] * scale_x), 0, out_w - 1).astype(np.int32)
            pts[:, 1] = np.clip(np.round(poly[:, 1] * scale_y), 0, out_h - 1).astype(np.int32)
            cv2.fillPoly(mask, [pts], 255)
            instances += 1

        dil_k = self.dilation_kernel_px if dilation_px is None else dilation_px
        if instances > 0 and dil_k > 1:
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dil_k, dil_k))
            mask = cv2.dilate(mask, k, iterations=1)

        return mask, instances

    def _detect_faces_4_orientations(self, canvas_bgr: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """
        Runs cached YuNet (`cv2.FaceDetectorYN`) at 0, 90, 180, and 270 degrees so sideways
        or inverted fallen heads peeking out behind furniture are detected and masked cleanly.
        """
        if not self.enable_face_detector:
            return []

        detector = _get_yunet_detector(self.yunet_score_threshold, self.yunet_model_path)
        if detector is None:
            return []

        h, w = canvas_bgr.shape[:2]
        rotations: Tuple[Tuple[str, Optional[int]], ...] = (
            ("0", None),
            ("90cw", cv2.ROTATE_90_CLOCKWISE),
            ("180", cv2.ROTATE_180),
            ("90ccw", cv2.ROTATE_90_COUNTERCLOCKWISE),
        )
        detected_boxes: List[Tuple[int, int, int, int]] = []

        for rot_name, rot_code in rotations:
            rot_img = canvas_bgr if rot_code is None else cv2.rotate(canvas_bgr, rot_code)
            rh, rw = rot_img.shape[:2]
            raw_boxes: List[Tuple[int, int, int, int]] = []

            try:
                detector.setInputSize((rw, rh))
                _, faces = detector.detect(rot_img)
                if faces is not None:
                    for f in faces:
                        fx, fy, fw, fh = int(f[0]), int(f[1]), int(f[2]), int(f[3])
                        raw_boxes.append((fx, fy, fx + fw, fy + fh))
            except Exception as e:
                logger.warning("YuNet pass (%s) failed: %s", rot_name, e)
                continue

            for (rx1, ry1, rx2, ry2) in raw_boxes:
                if rot_name == "0":
                    ox1, oy1, ox2, oy2 = rx1, ry1, rx2, ry2
                elif rot_name == "90cw":
                    ox1, ox2 = min(ry1, ry2), max(ry1, ry2)
                    oy1, oy2 = h - 1 - max(rx1, rx2), h - 1 - min(rx1, rx2)
                elif rot_name == "180":
                    ox1, ox2 = w - 1 - max(rx1, rx2), w - 1 - min(rx1, rx2)
                    oy1, oy2 = h - 1 - max(ry1, ry2), h - 1 - min(ry1, ry2)
                else:  # 90ccw
                    ox1, ox2 = w - 1 - max(ry1, ry2), w - 1 - min(ry1, ry2)
                    oy1, oy2 = min(rx1, rx2), max(rx1, rx2)

                bw = max(1, ox2 - ox1)
                bh = max(1, oy2 - oy1)
                pad_x = int(bw * 0.20)
                pad_y = int(bh * 0.20)
                detected_boxes.append((
                    max(0, ox1 - pad_x),
                    max(0, oy1 - pad_y),
                    min(w - 1, ox2 + pad_x),
                    min(h - 1, oy2 + pad_y),
                ))

        return detected_boxes

    @staticmethod
    def _compute_person_roi_bbox(
        out_h: int,
        out_w: int,
        skeleton: Optional[PersonSkeleton],
        body_mask: Optional[np.ndarray],
    ) -> Optional[Tuple[int, int, int, int]]:
        """
        Expanded `(x1, y1, x2, y2)` ROI over detected human pixels (`pose U body_mask`).
        Returns `None` ONLY when both pose and segmentation miss, keeping P1 YuNet ungated.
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

    def _build_head_face_mask(
        self,
        canvas_bgr: np.ndarray,
        skeleton: Optional[PersonSkeleton],
        person_roi: Optional[Tuple[int, int, int, int]],
    ) -> Tuple[np.ndarray, int, int]:
        """ROI-gated 4-orientation YuNet ellipses + Stage-1 pose head-keypoint ellipse."""
        h, w = canvas_bgr.shape[:2]
        longest = max(h, w)
        head_mask = np.zeros((h, w), dtype=np.uint8)

        face_boxes = self._detect_faces_4_orientations(canvas_bgr)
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

                radii: List[float] = []
                if len(head_pts) >= 2:
                    radii.append(max(max(xs) - min(xs), max(ys) - min(ys)) * 1.15)
                ls = skeleton.get_point(KP_L_SHOULDER)
                rs = skeleton.get_point(KP_R_SHOULDER)
                if ls is not None and rs is not None:
                    sh_dist = float(np.hypot((ls[0] - rs[0]) * w, (ls[1] - rs[1]) * h))
                    radii.append(sh_dist * 0.36)

                base_r = max(radii) if radii else (longest * 0.045)
                r = int(round(np.clip(base_r, longest * 0.032, longest * 0.095)))
                cv2.ellipse(head_mask, (cx, cy), (r, int(round(r * 1.12))), 0, 0, 360, 255, thickness=-1)

        return head_mask, kept_faces, rejected_faces

    @staticmethod
    def _build_pose_capsule_fallback_mask(
        out_h: int, out_w: int, skeleton: PersonSkeleton
    ) -> np.ndarray:
        mask = np.zeros((out_h, out_w), dtype=np.uint8)
        bx1 = max(0, int(round(skeleton.bbox.x1 * out_w)))
        by1 = max(0, int(round(skeleton.bbox.y1 * out_h)))
        bx2 = min(out_w - 1, int(round(skeleton.bbox.x2 * out_w)))
        by2 = min(out_h - 1, int(round(skeleton.bbox.y2 * out_h)))

        if bx2 > bx1 and by2 > by1:
            cv2.rectangle(mask, (bx1, by1), (bx2, by2), 255, thickness=-1)

        thickness = max(14, int(round(min(out_h, out_w) * 0.06)))
        for idx_a, idx_b in SKELETON_EDGES:
            pt_a = skeleton.get_point(idx_a)
            pt_b = skeleton.get_point(idx_b)
            if pt_a is not None and pt_b is not None:
                p1 = (int(round(pt_a[0] * out_w)), int(round(pt_a[1] * out_h)))
                p2 = (int(round(pt_b[0] * out_w)), int(round(pt_b[1] * out_h)))
                cv2.line(mask, p1, p2, 255, thickness=thickness)

        for head_idx in (KP_NOSE, KP_L_EYE, KP_R_EYE, KP_L_EAR, KP_R_EAR):
            pt = skeleton.get_point(head_idx)
            if pt is not None:
                center = (int(round(pt[0] * out_w)), int(round(pt[1] * out_h)))
                cv2.circle(mask, center, thickness, 255, thickness=-1)

        return mask

    @staticmethod
    def _draw_clean_skeleton_overlay(
        canvas_bgr: np.ndarray, skeleton: Optional[PersonSkeleton]
    ) -> None:
        if skeleton is None:
            return
        h, w = canvas_bgr.shape[:2]
        for idx_a, idx_b in SKELETON_EDGES:
            pt_a = skeleton.get_point(idx_a)
            pt_b = skeleton.get_point(idx_b)
            if pt_a is not None and pt_b is not None:
                p1 = (int(round(pt_a[0] * w)), int(round(pt_a[1] * h)))
                p2 = (int(round(pt_b[0] * w)), int(round(pt_b[1] * h)))
                cv2.line(canvas_bgr, p1, p2, SKELETON_LINE_BGR, thickness=2, lineType=cv2.LINE_AA)

        for idx in range(17):
            pt = skeleton.get_point(idx)
            if pt is not None:
                center = (int(round(pt[0] * w)), int(round(pt[1] * h)))
                cv2.circle(canvas_bgr, center, 3, SKELETON_LINE_BGR, thickness=-1, lineType=cv2.LINE_AA)

    def mask_frame(
        self,
        frame_bgr: np.ndarray,
        skeleton: Optional[PersonSkeleton] = None,
        draw_skeleton_overlay: bool = False,
    ) -> PrivacyMaskResult:
        """
        Applies `shading_full` privacy masking (`YOLO26n-seg` normalized grayscale blur body +
        ROI-gated 4-orientation YuNet & pose head opaque slate-blue oval) on a <=512px canvas
        while keeping the entire surrounding room in unmodified natural RGB.
        """
        t0 = time.perf_counter()
        canvas, scale_x, scale_y = self._resize_to_target(frame_bgr)
        out_h, out_w = canvas.shape[:2]
        longest = max(out_h, out_w)

        used_p1_pass = skeleton is None
        seg_conf = self.p1_occlusion_seg_conf if used_p1_pass else self.normal_seg_conf
        tight_dil = _odd_int(longest * 0.006, minimum=3)

        body_mask, seg_count = self._run_yolo_seg_person_mask(
            frame_bgr,
            out_h,
            out_w,
            scale_x,
            scale_y,
            conf_threshold=seg_conf,
            dilation_px=tight_dil,
        )

        used_pose_fallback = False
        if skeleton is not None and seg_count == 0:
            fallback_mask = self._build_pose_capsule_fallback_mask(out_h, out_w, skeleton)
            body_mask = cv2.bitwise_or(body_mask, fallback_mask)
            used_pose_fallback = True

        person_roi = self._compute_person_roi_bbox(out_h, out_w, skeleton, body_mask)
        head_mask, kept_faces, rejected_faces = self._build_head_face_mask(
            canvas, skeleton, person_roi
        )

        # Render `shading_full`: normalized masked grayscale blur on body + opaque slate-blue head
        body_bool = body_mask > 0
        if np.any(body_bool):
            blur_k = _odd_int(longest * 0.042, minimum=13)
            gray_f = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY).astype(np.float32)
            mask_f = body_bool.astype(np.float32)
            num = cv2.GaussianBlur(gray_f * mask_f, (blur_k, blur_k), 0)
            den = cv2.GaussianBlur(mask_f, (blur_k, blur_k), 0)
            norm_gray = np.clip(num / np.maximum(den, 1e-5), 0.0, 255.0).astype(np.uint8)
            norm_bgr = cv2.cvtColor(norm_gray, cv2.COLOR_GRAY2BGR)
            canvas[body_bool] = norm_bgr[body_bool]

        head_bool = head_mask > 0
        if np.any(head_bool):
            canvas[head_bool] = SILHOUETTE_FILL_BGR

        if draw_skeleton_overlay and skeleton is not None:
            self._draw_clean_skeleton_overlay(canvas, skeleton)

        union_px = int(np.count_nonzero(cv2.bitwise_or(body_mask, head_mask) > 0))
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        residual_risk = union_px == 0

        return PrivacyMaskResult(
            masked_frame=canvas,
            seg_instances_masked=seg_count,
            face_regions_masked=kept_faces,
            total_masked_pixels=union_px,
            used_p1_occlusion_pass=used_p1_pass,
            used_pose_capsule_fallback=used_pose_fallback,
            residual_unmasked_risk=residual_risk,
            rejected_spurious_faces=rejected_faces,
            edge_mask_ms=elapsed_ms,
        )