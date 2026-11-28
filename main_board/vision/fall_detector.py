"""
Stage-1 High-Recall "Inversion of Proof" Fall Detector (`OmniFallDetector`).
- Evaluates geometric posture invariants (torso tilt, optical-axis foreshortening,
  bounding-box aspect ratio, vertical drop velocity, and crumpled/occluded heaps)
  with 0.40s temporal debouncing.
- Splits vocal-check timing between fast-path plunges (t=0.0s immediate TTS) and
  slow horizontal postures (defer to Stage-2 Modal `Qwen3.6-35B-A3B-FP8` arbitration).
- Guards verified furniture Safe-Zone latches with yaw-panning odometry compensation
  and an autonomous docking transit bypass.
- Privacy redaction is owned exclusively by `vision.privacy_masker.SegmentationPrivacyMasker`
  (`shading_full` + ROI-gated 4-orientation YuNet).
"""

from dataclasses import dataclass
from enum import Enum
import math
from typing import Optional, Tuple

from vision.pose_tracker import PersonSkeleton


class PostureState(Enum):
    NO_PERSON = "NO_PERSON"
    UPRIGHT_OR_SEATED = "UPRIGHT_OR_SEATED"
    ANOMALY_DEBOUNCING = "ANOMALY_DEBOUNCING"
    SUSPECTED_FALL = "SUSPECTED_FALL"


@dataclass(frozen=True)
class FallAssessment:
    state: PostureState
    is_fall_suspected: bool
    immediate_vocal_check: bool  # True on fast plunge (t=0.0s TTS); False on slow recline (wait for Modal)
    anomaly_mode: str
    torso_angle_deg: float
    foreshortening_ratio: float
    vertical_drop_delta: float


class OmniFallDetector:
    def __init__(
        self,
        max_safe_tilt_deg: float = 42.0,
        min_safe_foreshortening: float = 0.80,
        max_safe_bbox_aspect: float = 0.90,
        fast_drop_delta_y: float = 0.18,
        debounce_hold_s: float = 0.40,
        camera_hfov_deg: float = 60.0,
    ):
        self.max_safe_tilt_deg = max_safe_tilt_deg
        self.min_safe_foreshortening = min_safe_foreshortening
        self.max_safe_bbox_aspect = max_safe_bbox_aspect
        self.fast_drop_delta_y = fast_drop_delta_y
        self.debounce_hold_s = debounce_hold_s
        self.camera_hfov_rad = math.radians(camera_hfov_deg)

        self._last_safe_y: Optional[float] = None
        self._anomaly_start_time: Optional[float] = None
        self._latched_mode: str = "NONE"

        # Spatial Safe-Zone Latch anchored to robot odometry pose (x_cm, y_cm, theta_deg)
        self._safe_zone_center: Optional[Tuple[float, float]] = None
        self._safe_zone_odom: Optional[Tuple[float, float, float]] = None

    def reset(self) -> None:
        self._last_safe_y = None
        self._anomaly_start_time = None
        self._latched_mode = "NONE"
        self._safe_zone_center = None
        self._safe_zone_odom = None

    def latch_safe_resting_zone(
        self,
        center_x: float,
        center_y: float,
        robot_odom: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> None:
        """
        Latches verified elevated resting coordinates (bed/sofa) along with robot odometry,
        and anchors `_last_safe_y` to the furniture elevation so a subsequent roll-off
        onto the floor triggers an immediate fast-drop emergency.

        CALLER CONTRACT (5-class MECE): Invoke ONLY when Stage-2 confirms
        `scene_class == "SUPPORTED_BY_FURNITURE"`. Never latch for
        `STANDING_BENDING_OR_CROUCHING` (floor-level activity must not suppress a
        subsequent collapse in the same image region).
        """
        self._safe_zone_center = (center_x, center_y)
        self._safe_zone_odom = robot_odom
        self._last_safe_y = center_y
        self._anomaly_start_time = None

    def _is_inside_safe_zone(
        self,
        cx: float,
        cy: float,
        current_odom: Tuple[float, float, float],
        is_docking_transit: bool,
    ) -> bool:
        if self._safe_zone_center is None or self._safe_zone_odom is None:
            return False

        sx, sy = self._safe_zone_center
        if (cy - sy) > 0.08:
            self._safe_zone_center = None
            self._safe_zone_odom = None
            return False

        if is_docking_transit:
            return True

        ox, oy, otheta = self._safe_zone_odom
        nx, ny, ntheta = current_odom
        dist_moved_cm = math.hypot(nx - ox, ny - oy)
        d_theta_deg = (ntheta - otheta + 180.0) % 360.0 - 180.0

        if dist_moved_cm > 10.0 or abs(d_theta_deg) > 25.0:
            self._safe_zone_center = None
            self._safe_zone_odom = None
            return False

        d_cx = -math.radians(d_theta_deg) / self.camera_hfov_rad
        panned_sx = sx + d_cx

        if abs(cx - panned_sx) > 0.14:
            self._safe_zone_center = None
            self._safe_zone_odom = None
            return False
        return True

    def evaluate(
        self,
        skeleton: Optional[PersonSkeleton],
        robot_odom: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        is_docking_transit: bool = False,
    ) -> FallAssessment:
        if skeleton is None or skeleton.bbox.conf < 0.35:
            return FallAssessment(
                state=PostureState.NO_PERSON,
                is_fall_suspected=False,
                immediate_vocal_check=False,
                anomaly_mode="NONE",
                torso_angle_deg=0.0,
                foreshortening_ratio=0.0,
                vertical_drop_delta=0.0,
            )

        now = skeleton.timestamp

        # 1. Crumpled / Occluded Heap (Bounding box present, torso keypoints missing)
        if not skeleton.has_unilateral_torso:
            is_tall_edge_exit = (
                (skeleton.bbox.x1 <= 0.06 or skeleton.bbox.x2 >= 0.94)
                and skeleton.bbox.y1 < 0.45
                and skeleton.bbox.aspect_ratio < 0.75
            )
            if not is_tall_edge_exit and (skeleton.bbox.y1 >= 0.45 or skeleton.bbox.aspect_ratio >= 0.85):
                bbox_cx = 0.5 * (skeleton.bbox.x1 + skeleton.bbox.x2)
                bbox_cy = 0.5 * (skeleton.bbox.y1 + skeleton.bbox.y2)
                if self._is_inside_safe_zone(bbox_cx, bbox_cy, robot_odom, is_docking_transit):
                    return FallAssessment(
                        state=PostureState.UPRIGHT_OR_SEATED,
                        is_fall_suspected=False,
                        immediate_vocal_check=False,
                        anomaly_mode="NONE",
                        torso_angle_deg=0.0,
                        foreshortening_ratio=1.0,
                        vertical_drop_delta=0.0,
                    )
                return self._trigger_or_debounce(
                    now=now,
                    mode="CRUMPLED_OCCLUDED",
                    angle=90.0,
                    r_comp=0.0,
                    drop_delta=0.25,
                    fast_path=False,
                )
            return FallAssessment(
                state=PostureState.UPRIGHT_OR_SEATED,
                is_fall_suspected=False,
                immediate_vocal_check=False,
                anomaly_mode="NONE",
                torso_angle_deg=0.0,
                foreshortening_ratio=1.0,
                vertical_drop_delta=0.0,
            )

        # 2. Compute Geometric Invariants on Valid Torso
        _, sh_y = skeleton.shoulder_midpoint
        _, hip_y = skeleton.hip_midpoint
        centroid_y = 0.5 * (sh_y + hip_y)
        centroid_x = 0.5 * (skeleton.shoulder_midpoint[0] + skeleton.hip_midpoint[0])

        torso_angle = skeleton.torso_angle_deg
        sh_width = max(0.04, skeleton.shoulder_width)
        v_span = skeleton.vertical_torso_span
        r_comp = v_span / sh_width
        bbox_ar = skeleton.bbox.aspect_ratio

        drop_delta = 0.0
        if self._last_safe_y is not None:
            drop_delta = max(0.0, sh_y - self._last_safe_y)

        # 3. Evaluate Inversion-of-Proof Safety Invariants
        anomaly_mode = "NONE"
        if torso_angle >= self.max_safe_tilt_deg:
            anomaly_mode = "LATERAL_OR_SLUMPED"
        elif r_comp <= self.min_safe_foreshortening and skeleton.has_core_torso:
            anomaly_mode = "OPTICAL_AXIS_COLLAPSE"
        elif bbox_ar >= self.max_safe_bbox_aspect:
            anomaly_mode = "BBOX_COLLAPSE"

        if anomaly_mode != "NONE":
            is_fast_drop = drop_delta >= self.fast_drop_delta_y
            # Check Safe-Zone latch first (clears latch if cy dropped > 0.08)
            inside_safe = self._is_inside_safe_zone(
                centroid_x, centroid_y, robot_odom, is_docking_transit
            )
            if not is_fast_drop and inside_safe:
                return FallAssessment(
                    state=PostureState.UPRIGHT_OR_SEATED,
                    is_fall_suspected=False,
                    immediate_vocal_check=False,
                    anomaly_mode="NONE",
                    torso_angle_deg=torso_angle,
                    foreshortening_ratio=r_comp,
                    vertical_drop_delta=0.0,
                )

            return self._trigger_or_debounce(
                now=now,
                mode=anomaly_mode,
                angle=torso_angle,
                r_comp=r_comp,
                drop_delta=drop_delta,
                fast_path=is_fast_drop,
            )

        self._anomaly_start_time = None
        self._latched_mode = "NONE"
        self._safe_zone_center = None
        self._safe_zone_odom = None
        self._last_safe_y = sh_y

        return FallAssessment(
            state=PostureState.UPRIGHT_OR_SEATED,
            is_fall_suspected=False,
            immediate_vocal_check=False,
            anomaly_mode="NONE",
            torso_angle_deg=torso_angle,
            foreshortening_ratio=r_comp,
            vertical_drop_delta=0.0,
        )

    def _trigger_or_debounce(
        self,
        now: float,
        mode: str,
        angle: float,
        r_comp: float,
        drop_delta: float,
        fast_path: bool,
    ) -> FallAssessment:
        if self._anomaly_start_time is None:
            self._anomaly_start_time = now
            self._latched_mode = mode

        elapsed = now - self._anomaly_start_time
        if fast_path or elapsed >= self.debounce_hold_s:
            return FallAssessment(
                state=PostureState.SUSPECTED_FALL,
                is_fall_suspected=True,
                immediate_vocal_check=fast_path,
                anomaly_mode=self._latched_mode,
                torso_angle_deg=angle,
                foreshortening_ratio=r_comp,
                vertical_drop_delta=drop_delta,
            )

        return FallAssessment(
            state=PostureState.ANOMALY_DEBOUNCING,
            is_fall_suspected=False,
            immediate_vocal_check=False,
            anomaly_mode=mode,
            torso_angle_deg=angle,
            foreshortening_ratio=r_comp,
            vertical_drop_delta=drop_delta,
        )