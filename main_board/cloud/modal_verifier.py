"""
Incident Frame Assembler & Stage-2 Cloud Fall Verifier Client.
- Pulls the latest settled frame from `CameraStream` and applies `shading_full` privacy masking
  (`YOLO26n-seg` normalized grayscale blur + ROI-gated 4-orientation YuNet opaque head oval).
- Reuses a persistent `requests.Session()` for HTTP Keep-Alive / TLS session reuse.
- Supports non-blocking speculative pre-warming (`GET /health`) with 150s read timeout so
  Modal does not abort cold GPU-snapshot restores mid-wake.
- Enforces `cloud.schemas.FallSceneVerdict` (5-class MECE + `is_safe_scene` at >=0.85) with
  local Gemma 4 E2B `/v1/chat/completions` JSON-schema failover (preempting active voice turns
  first) and strict fail-closed safety guarantees.
"""

import base64
from collections import deque
from dataclasses import dataclass
from enum import Enum
import json
import logging
import os
import re
import threading
import time
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple
import cv2
import numpy as np
import requests

from cloud.schemas import (
    FallSceneVerdict,
    MIN_SAFE_CONFIDENCE,
    build_fall_verifier_system_prompt,
    get_verdict_json_schema,
    is_safe_scene,
)
from hal.camera import CameraStream
from vision.pose_tracker import DetectionBox, PersonSkeleton
from vision.privacy_masker import SegmentationPrivacyMasker

logger = logging.getLogger("MediBot.Cloud.ModalVerifier")

DEFAULT_MODAL_ENDPOINT_URL = os.getenv(
    "MEDIBOT_MODAL_VERIFY_URL",
    "https://ahmed-h-moustafa2003--medibot-qwen36-verifier.us-east.modal.run/verify",
)


class Stage2Verdict(Enum):
    FALL_CONFIRMED = "FALL_CONFIRMED"
    SAFE = "SAFE"
    # Backward-compatible alias for legacy callers/tests referencing the old enum member
    SAFELY_RESTING_ON_BED_OR_SOFA = "SAFE"


@dataclass(frozen=True)
class VerificationResult:
    verdict: Stage2Verdict
    scene_class: str
    confidence: float
    spatial_reasoning: str
    used_offline_failover: bool
    served_by: str
    frames_evaluated: int
    reason: str
    ttft_ms: float = 0.0
    server_total_ms: float = 0.0
    think_tokens: int = 0
    decode_tok_s: float = 0.0
    hit_thinking_cap: bool = False
    mtp_active: bool = False


class IncidentFrameAssembler:
    def __init__(
        self,
        max_history: int = 30,
        window_s: float = 1.2,
        max_burst_frames: int = 1,
        privacy_masker: Optional[SegmentationPrivacyMasker] = None,
    ):
        self.window_s = window_s
        self.max_burst_frames = max_burst_frames
        self._lock = threading.Lock()
        self._skel_history: Deque[PersonSkeleton] = deque(maxlen=max_history)
        self.masker = privacy_masker or SegmentationPrivacyMasker()

    def record_skeleton(self, skeleton: Optional[PersonSkeleton]) -> None:
        if skeleton is not None and skeleton.bbox.conf >= 0.20:
            with self._lock:
                self._skel_history.append(skeleton)

    def _build_temporal_union_skeleton(
        self, frame_ts: float, latest_skeleton: PersonSkeleton
    ) -> PersonSkeleton:
        with self._lock:
            history = list(self._skel_history)
        if not history:
            return latest_skeleton

        nearest = min(history, key=lambda s: abs(s.timestamp - frame_ts))
        union_box = DetectionBox(
            x1=min(nearest.bbox.x1, latest_skeleton.bbox.x1),
            y1=min(nearest.bbox.y1, latest_skeleton.bbox.y1),
            x2=max(nearest.bbox.x2, latest_skeleton.bbox.x2),
            y2=max(nearest.bbox.y2, latest_skeleton.bbox.y2),
            conf=max(nearest.bbox.conf, latest_skeleton.bbox.conf),
        )
        return PersonSkeleton(
            keypoints_norm=nearest.raw.copy(),
            timestamp=frame_ts,
            bbox=union_box,
            min_conf=nearest.min_conf,
        )

    def assemble_masked_burst(
        self,
        camera_stream: CameraStream,
        latest_skeleton: Optional[PersonSkeleton],
    ) -> List[np.ndarray]:
        if latest_skeleton is not None:
            self.record_skeleton(latest_skeleton)
            if self.max_burst_frames == 1:
                latest_frame, frame_ts = camera_stream.read_latest()
                raw_samples = [(latest_frame, frame_ts)] if latest_frame is not None else []
            else:
                since_ts = max(0.0, latest_skeleton.timestamp - self.window_s)
                raw_samples = camera_stream.get_frames_since(
                    since_timestamp=since_ts, max_samples=self.max_burst_frames
                )
        else:
            latest_frame, frame_ts = camera_stream.read_latest()
            raw_samples = [(latest_frame, frame_ts)] if latest_frame is not None else []

        if not raw_samples:
            latest_frame, frame_ts = camera_stream.read_latest()
            if latest_frame is not None:
                raw_samples = [(latest_frame, frame_ts)]

        masked_burst: List[np.ndarray] = []
        for raw_frame, f_ts in raw_samples:
            aligned_skel = (
                self._build_temporal_union_skeleton(f_ts, latest_skeleton)
                if latest_skeleton is not None
                else None
            )
            mask_res = self.masker.mask_frame(
                raw_frame,
                skeleton=aligned_skel,
                draw_skeleton_overlay=False,
            )
            masked_burst.append(mask_res.masked_frame)

        return masked_burst


class ModalFallVerifier:
    def __init__(
        self,
        modal_endpoint_url: str = DEFAULT_MODAL_ENDPOINT_URL,
        local_llama_url: str = "http://127.0.0.1:8080/v1/chat/completions",
        connect_timeout_s: float = 3.5,
        read_timeout_s: float = 90.0,
        local_failover_timeout: Tuple[float, float] = (1.0, 20.0),
        dispatch_mode: str = "hedged",
        hedge_delay_s: float = 12.0,
        min_resting_confidence: float = MIN_SAFE_CONFIDENCE,
        max_upload_side_px: int = 512,
        jpeg_quality: int = 92,
        http_post_fn: Optional[Callable[..., Any]] = None,
        privacy_masker: Optional[SegmentationPrivacyMasker] = None,
        preempt_voice_fn: Optional[Callable[[], None]] = None,
        modal_model: str = "Qwen/Qwen3.6-35B-A3B-FP8",
        local_failover_model: str = "gemma-4-E2B-it-qat-Q4",
    ):
        self.modal_endpoint_url = modal_endpoint_url.rstrip("/")
        self.modal_health_url = self._derive_health_url(self.modal_endpoint_url)
        self.local_llama_url = local_llama_url
        self.connect_timeout_s = connect_timeout_s
        self.read_timeout_s = read_timeout_s
        self.local_failover_timeout = local_failover_timeout
        self.dispatch_mode = dispatch_mode
        self.hedge_delay_s = hedge_delay_s
        self.min_resting_confidence = min_resting_confidence
        self.max_upload_side_px = max_upload_side_px
        self.jpeg_quality = jpeg_quality
        self._preempt_voice_fn = preempt_voice_fn
        self.modal_model = modal_model
        self.local_failover_model = local_failover_model

        self._session: Optional[requests.Session] = None if http_post_fn is not None else requests.Session()
        self._http_post = http_post_fn or self._session.post
        self._system_prompt = build_fall_verifier_system_prompt()
        self._verdict_schema = get_verdict_json_schema()
        self.assembler = IncidentFrameAssembler(privacy_masker=privacy_masker)
        self._last_prewarm_ts: float = 0.0
        self._prewarm_lock = threading.Lock()

    @staticmethod
    def _derive_health_url(verify_url: str) -> str:
        base = verify_url[:-7] if verify_url.endswith("/verify") else verify_url
        return f"{base.rstrip('/')}/health"

    def close(self) -> None:
        if self._session is not None:
            self._session.close()
            self._session = None

    def trigger_prewarm_async(self, min_interval_s: float = 60.0) -> None:
        """
        Fire-and-forget container wake-up called when Stage-1 first detects a candidate
        floor posture (before dwell expires), hiding Modal GPU-snapshot restore latency.
        Uses a 150s read timeout so the client never disconnects mid-restore.
        """
        if self._session is None:
            return
        with self._prewarm_lock:
            now = time.monotonic()
            if now - self._last_prewarm_ts < min_interval_s:
                return
            self._last_prewarm_ts = now

        def _ping() -> None:
            try:
                if self._session is not None:
                    self._session.get(self.modal_health_url, timeout=(self.connect_timeout_s, 150.0))
            except Exception:
                pass

        threading.Thread(target=_ping, daemon=True, name="modal-prewarm").start()

    @staticmethod
    def _encode_jpeg_b64(
        frame_bgr: np.ndarray,
        resize_hw: Optional[Tuple[int, int]] = None,
        max_side: Optional[int] = 512,
        quality: int = 92,
    ) -> str:
        img = frame_bgr
        if resize_hw is not None:
            img = cv2.resize(frame_bgr, (resize_hw[1], resize_hw[0]), interpolation=cv2.INTER_AREA)
        elif max_side is not None:
            h, w = frame_bgr.shape[:2]
            longest = max(h, w)
            if longest > max_side:
                scale = max_side / float(longest)
                new_w = max(1, int(round(w * scale)))
                new_h = max(1, int(round(h * scale)))
                img = cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)

        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if not ok:
            raise ValueError("Failed to encode frame to JPEG")
        return base64.b64encode(buf.tobytes()).decode("ascii")

    def assemble_and_verify(
        self,
        camera_stream: CameraStream,
        latest_skeleton: Optional[PersonSkeleton],
        is_fast_plunge: bool = False,
    ) -> VerificationResult:
        masked_frames = self.assembler.assemble_masked_burst(camera_stream, latest_skeleton)
        return self.verify_suspected_fall(masked_frames, is_fast_plunge=is_fast_plunge)

    def verify_suspected_fall(
        self,
        privacy_masked_frames: List[np.ndarray],
        is_fast_plunge: bool = False,
    ) -> VerificationResult:
        num_frames = len(privacy_masked_frames)
        if num_frames == 0:
            return VerificationResult(
                verdict=Stage2Verdict.FALL_CONFIRMED,
                scene_class="UNCERTAIN_OR_OCCLUDED",
                confidence=0.0,
                spatial_reasoning="No image frames were available for verification.",
                used_offline_failover=False,
                served_by="LOCAL_SAFETY_GATE",
                frames_evaluated=0,
                reason="No frames provided; failing closed to FALL_CONFIRMED.",
            )

        if is_fast_plunge:
            return VerificationResult(
                verdict=Stage2Verdict.FALL_CONFIRMED,
                scene_class="LYING_ON_FLOOR",
                confidence=1.0,
                spatial_reasoning="Fast vertical downward plunge detected locally.",
                used_offline_failover=False,
                served_by="LOCAL_FAST_PLUNGE_LOCK",
                frames_evaluated=num_frames,
                reason="Fast-path vertical plunge bypasses cloud safe suppression.",
            )

        # Dispatch single latest settled frame (matches `--limit-mm-per-prompt '{"image": 1}'`)
        settled_frame = privacy_masked_frames[-1]
        settled_b64 = self._encode_jpeg_b64(
            settled_frame,
            max_side=self.max_upload_side_px,
            quality=self.jpeg_quality,
        )
        payload = {
            "model": self.modal_model,
            "dispatch_mode": self.dispatch_mode,
            "hedge_delay_s": self.hedge_delay_s,
            "system_prompt": self._system_prompt,
            "image_b64": settled_b64,
            "images_b64": [settled_b64],
        }

        try:
            resp = self._http_post(
                self.modal_endpoint_url,
                json=payload,
                timeout=(self.connect_timeout_s, self.read_timeout_s),
            )
            resp.raise_for_status()
            data = resp.json()
            served_by = str(data.get("served_by_gpu", "L40S"))
            return self._evaluate_pydantic_verdict(
                data,
                used_offline_failover=False,
                served_by=served_by,
                frames_evaluated=1,
            )
        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError, TimeoutError) as e:
            logger.warning(
                "Modal unreachable/timed out (%s). Preempting voice and failing over to local Gemma 4 E2B.",
                e,
            )
            return self._run_local_gemma4_failover(settled_frame)
        except Exception as e:
            logger.error("Modal verification error (%s). Defaulting to FALL_CONFIRMED.", e)
            return VerificationResult(
                verdict=Stage2Verdict.FALL_CONFIRMED,
                scene_class="UNCERTAIN_OR_OCCLUDED",
                confidence=0.0,
                spatial_reasoning="Cloud verification error occurred; failing closed.",
                used_offline_failover=False,
                served_by="ERROR_FALLBACK",
                frames_evaluated=1,
                reason=f"Cloud error fallback: {e}",
            )

    @staticmethod
    def _extract_local_verdict_dict(body: Dict[str, Any]) -> Dict[str, Any]:
        """Handles OpenAI `/v1/chat/completions`, legacy `/completion`, and fenced JSON."""
        raw_content: Any = None
        choices = body.get("choices")
        if isinstance(choices, list) and choices:
            msg = choices[0].get("message") or {}
            raw_content = msg.get("content")
        elif "content" in body:
            raw_content = body.get("content")
        else:
            return body

        if isinstance(raw_content, dict):
            return raw_content
        text = str(raw_content or "").strip()
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", text, re.DOTALL)
            if match:
                return json.loads(match.group(0))
            raise

    def _run_local_gemma4_failover(self, latest_masked_frame: np.ndarray) -> VerificationResult:
        # Abort any in-flight voice stream or idle summary so Gemma 4 gets all 3 ARM cores immediately
        if self._preempt_voice_fn is not None:
            try:
                self._preempt_voice_fn()
            except Exception as e:
                logger.warning("Voice preemption callback raised: %s", e)

        single_b64 = self._encode_jpeg_b64(
            latest_masked_frame, resize_hw=(384, 384), max_side=None, quality=85
        )
        local_payload = {
            "model": self.local_failover_model,
            "temperature": 0.0,
            "max_tokens": 128,
            "cache_prompt": False,
            "chat_template_kwargs": {"enable_thinking": False},
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "FallSceneVerdict",
                    "strict": True,
                    "schema": self._verdict_schema,
                },
            },
            "messages": [
                {"role": "system", "content": self._system_prompt},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{single_b64}"},
                        },
                        {
                            "type": "text",
                            "text": "Classify the person's physical support surface strictly per the system rules.",
                        },
                    ],
                },
            ],
        }
        try:
            resp = self._http_post(
                self.local_llama_url,
                json=local_payload,
                timeout=self.local_failover_timeout,
            )
            resp.raise_for_status()
            parsed = self._extract_local_verdict_dict(resp.json())
            return self._evaluate_pydantic_verdict(
                parsed,
                used_offline_failover=True,
                served_by="LOCAL_GEMMA4_E2B",
                frames_evaluated=1,
            )
        except Exception as e:
            logger.error("Local Gemma 4 E2B failover failed (%s). Defaulting to FALL_CONFIRMED.", e)
            return VerificationResult(
                verdict=Stage2Verdict.FALL_CONFIRMED,
                scene_class="UNCERTAIN_OR_OCCLUDED",
                confidence=0.0,
                spatial_reasoning="Local offline failover failed; failing closed.",
                used_offline_failover=True,
                served_by="LOCAL_FAILSAFE",
                frames_evaluated=1,
                reason=f"Offline emergency fallback: {e}",
            )

    def _evaluate_pydantic_verdict(
        self,
        data: Dict[str, Any],
        used_offline_failover: bool,
        served_by: str,
        frames_evaluated: int,
    ) -> VerificationResult:
        reasoning_text = str(data.get("spatial_reasoning", ""))
        ttft_ms = float(data.get("ttft_ms", 0.0) or 0.0)
        server_total_ms = float(data.get("server_total_ms", 0.0) or 0.0)
        think_tokens = int(data.get("think_tokens", 0) or 0)
        decode_tok_s = float(data.get("decode_tok_s", 0.0) or 0.0)
        hit_cap = bool(data.get("hit_thinking_cap", False))
        mtp_active = bool(data.get("mtp_active", False))

        try:
            parsed = FallSceneVerdict.model_validate(data)
        except Exception as e:
            return VerificationResult(
                verdict=Stage2Verdict.FALL_CONFIRMED,
                scene_class="UNCERTAIN_OR_OCCLUDED",
                confidence=0.0,
                spatial_reasoning=reasoning_text or "Response failed Pydantic schema validation.",
                used_offline_failover=used_offline_failover,
                served_by=served_by,
                frames_evaluated=frames_evaluated,
                reason=f"Pydantic schema validation failed ({e}); failing closed.",
                ttft_ms=ttft_ms,
                server_total_ms=server_total_ms,
                think_tokens=think_tokens,
                decode_tok_s=decode_tok_s,
                hit_thinking_cap=hit_cap,
                mtp_active=mtp_active,
            )

        if is_safe_scene(parsed.scene_class, parsed.confidence, self.min_resting_confidence):
            return VerificationResult(
                verdict=Stage2Verdict.SAFE,
                scene_class=parsed.scene_class,
                confidence=parsed.confidence,
                spatial_reasoning=reasoning_text,
                used_offline_failover=used_offline_failover,
                served_by=served_by,
                frames_evaluated=frames_evaluated,
                reason=f"Verified safe posture ({parsed.scene_class}, conf={parsed.confidence:.2f}).",
                ttft_ms=ttft_ms,
                server_total_ms=server_total_ms,
                think_tokens=think_tokens,
                decode_tok_s=decode_tok_s,
                hit_thinking_cap=hit_cap,
                mtp_active=mtp_active,
            )

        return VerificationResult(
            verdict=Stage2Verdict.FALL_CONFIRMED,
            scene_class=parsed.scene_class,
            confidence=parsed.confidence,
            spatial_reasoning=reasoning_text,
            used_offline_failover=used_offline_failover,
            served_by=served_by,
            frames_evaluated=frames_evaluated,
            reason=f"Emergency confirmed ({parsed.scene_class}, conf={parsed.confidence:.2f}).",
            ttft_ms=ttft_ms,
            server_total_ms=server_total_ms,
            think_tokens=think_tokens,
            decode_tok_s=decode_tok_s,
            hit_thinking_cap=hit_cap,
            mtp_active=mtp_active,
        )