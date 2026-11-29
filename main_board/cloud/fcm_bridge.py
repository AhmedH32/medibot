"""
Subsystem C: Non-Blocking Firebase Firestore & FCM Bridge.
Strictly adheres to docs/contracts/firebase_fcm_contract.md.

Zero-Media Privacy Invariant:
  Rejects any raw camera frames, bytes, numpy arrays, or audio payloads
  before serialization or transmission.

Dual Operating Mode:
  - Live Mode: Uses firebase_admin when credentials_path is valid and installed.
    Pushes ADVISORY/CRITICAL alerts via send_each_for_multicast() to registered
    caregiver device tokens under robots/{robot_id}/fcm_tokens/*.
  - Local Mirror Mode: Persists exact contract JSON documents under
    main_board/data/firebase_local_mirror/ for offline development & pytest.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import queue
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("MediBot.Cloud.FCMBridge")

VALID_SEVERITIES = frozenset({"INFO", "ADVISORY", "CRITICAL"})


def _atomic_write_json(target: Path, payload: Any) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8", newline="\n")
    os.replace(tmp, target)


def _assert_zero_media_payload(obj: Any, path: str = "root") -> None:
    """Enforces the zero-image/zero-audio Firebase privacy invariant recursively."""
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return
    if isinstance(obj, (bytes, bytearray, memoryview)):
        raise ValueError(f"Firebase zero-media violation: binary bytes at {path}")
    if hasattr(obj, "dtype") and hasattr(obj, "shape"):
        raise ValueError(f"Firebase zero-media violation: ndarray at {path}")
    if isinstance(obj, dict):
        for k, v in obj.items():
            if not isinstance(k, str):
                raise ValueError(f"Non-string key at {path}: {type(k).__name__}")
            _assert_zero_media_payload(v, f"{path}.{k}")
        return
    if isinstance(obj, (list, tuple)):
        for i, item in enumerate(obj):
            _assert_zero_media_payload(item, f"{path}[{i}]")
        return
    raise ValueError(f"Unsupported non-JSON type at {path}: {type(obj).__name__}")


@dataclass(frozen=True)
class RobotHeartbeat:
    last_ping_epoch: int
    battery_pct: int
    motor_stalled: bool
    current_mode: str
    user_visible: bool
    sonar_min_cm: int

    def to_contract_dict(self) -> Dict[str, Any]:
        return {
            "last_ping_epoch": int(self.last_ping_epoch),
            "battery_pct": max(0, min(100, int(self.battery_pct))),
            "motor_stalled": bool(self.motor_stalled),
            "current_mode": str(self.current_mode),
            "user_visible": bool(self.user_visible),
            "sonar_min_cm": max(0, min(255, int(self.sonar_min_cm))),
        }


@dataclass(frozen=True)
class CloudEvent:
    event_id: str
    timestamp_epoch: int
    severity: str
    category: str
    title: str
    summary: str
    rescindable: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_contract_dict(self) -> Dict[str, Any]:
        sev = str(self.severity).upper()
        if sev not in VALID_SEVERITIES:
            raise ValueError(f"Invalid severity '{self.severity}'. Must be one of {sorted(VALID_SEVERITIES)}.")
        doc = {
            "event_id": str(self.event_id),
            "timestamp_epoch": int(self.timestamp_epoch),
            "severity": sev,
            "category": str(self.category),
            "title": str(self.title),
            "summary": str(self.summary),
            "rescindable": bool(self.rescindable),
            "metadata": dict(self.metadata),
        }
        _assert_zero_media_payload(doc)
        return doc


class FirebaseFCMBridge:
    """
    Asynchronous Firestore + FCM bridge with bounded background queue,
    multicast caregiver push delivery, remote command polling, and Local Mirror fallback.
    """

    def __init__(
        self,
        robot_id: Optional[str] = None,
        credentials_path: Optional[str] = None,
        local_mirror_dir: Optional[str] = None,
        queue_maxsize: int = 128,
        enable_background_worker: bool = True,
        fcm_topic_prefix: str = "medibot_",
    ) -> None:
        self._lock = threading.RLock()
        self.robot_id: Optional[str] = robot_id.strip() if robot_id else None
        self.credentials_path = credentials_path.strip() if credentials_path else ""
        self.local_mirror_dir = Path(local_mirror_dir) if local_mirror_dir else None
        self.fcm_topic_prefix = fcm_topic_prefix
        self._enable_worker = enable_background_worker

        self._queue: queue.Queue[Tuple[str, Dict[str, Any]]] = queue.Queue(maxsize=queue_maxsize)
        self._stop_event = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None

        self._firebase_live = False
        self._firestore_client: Any = None
        self._messaging_mod: Any = None

        self._sent_heartbeats: List[Dict[str, Any]] = []
        self._sent_events: List[Dict[str, Any]] = []
        self._dropped_count: int = 0
        self._event_seq: int = 0

        self._init_firebase_if_configured()

    def _init_firebase_if_configured(self) -> None:
        if not self.credentials_path:
            logger.info("Firebase credentials_path empty; running in Local Mirror mode.")
            return
        cred_file = Path(self.credentials_path)
        if not cred_file.is_file():
            logger.warning("Firebase credentials file not found at %s; falling back to Local Mirror mode.", cred_file)
            return
        try:
            import firebase_admin  # type: ignore
            from firebase_admin import credentials, firestore, messaging  # type: ignore

            if not firebase_admin._apps:
                cred = credentials.Certificate(str(cred_file))
                firebase_admin.initialize_app(cred)
            self._firestore_client = firestore.client()
            self._messaging_mod = messaging
            self._firebase_live = True
            logger.info("Firebase Admin initialized live (robot_id=%s).", self.robot_id)
        except Exception as exc:
            logger.warning("Firebase Admin init failed (%s); falling back to Local Mirror mode.", exc)
            self._firebase_live = False

    @property
    def is_live(self) -> bool:
        return self._firebase_live

    def set_robot_id(self, robot_id: str) -> None:
        with self._lock:
            self.robot_id = robot_id.strip()

    def start(self) -> None:
        if not self._enable_worker:
            return
        with self._lock:
            if self._worker_thread is not None and self._worker_thread.is_alive():
                return
            self._stop_event.clear()
            self._worker_thread = threading.Thread(
                target=self._worker_loop, name="FirebaseFCMWorker", daemon=True
            )
            self._worker_thread.start()

    def stop(self, flush_timeout_s: float = 2.0) -> None:
        self._stop_event.set()
        if self._worker_thread is not None and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=flush_timeout_s)
        self.flush_pending_sync()

    def flush_pending_sync(self) -> int:
        processed = 0
        while True:
            try:
                kind, payload = self._queue.get_nowait()
            except queue.Empty:
                break
            try:
                self._dispatch_one(kind, payload)
                processed += 1
            except Exception as exc:
                logger.error("Firebase dispatch error (%s): %s", kind, exc)
            finally:
                self._queue.task_done()
        return processed

    def generate_event_id(self, now_epoch: Optional[float] = None) -> str:
        with self._lock:
            self._event_seq += 1
            seq = self._event_seq
        ts = now_epoch if now_epoch is not None else time.time()
        dt = datetime.fromtimestamp(ts, tz=timezone.utc)
        return f"evt_{dt.strftime('%Y%m%d_%H%M%S')}_{seq:04d}"

    def enqueue_heartbeat(
        self,
        *,
        battery_pct: int,
        motor_stalled: bool,
        current_mode: str,
        user_visible: bool,
        sonar_min_cm: int,
        now_epoch: Optional[float] = None,
    ) -> Dict[str, Any]:
        ts = int(now_epoch if now_epoch is not None else time.time())
        hb = RobotHeartbeat(
            last_ping_epoch=ts,
            battery_pct=battery_pct,
            motor_stalled=motor_stalled,
            current_mode=current_mode,
            user_visible=user_visible,
            sonar_min_cm=sonar_min_cm,
        ).to_contract_dict()
        self._enqueue("heartbeat", hb)
        return hb

    def enqueue_event(
        self,
        *,
        severity: str,
        category: str,
        title: str,
        summary: str,
        rescindable: bool = False,
        metadata: Optional[Dict[str, Any]] = None,
        event_id: Optional[str] = None,
        now_epoch: Optional[float] = None,
    ) -> Dict[str, Any]:
        ts = now_epoch if now_epoch is not None else time.time()
        eid = event_id or self.generate_event_id(ts)
        evt = CloudEvent(
            event_id=eid,
            timestamp_epoch=int(ts),
            severity=severity,
            category=category,
            title=title,
            summary=summary,
            rescindable=rescindable,
            metadata=metadata or {},
        ).to_contract_dict()
        self._enqueue("event", evt)
        return evt

    def fetch_remote_profile_and_schedules(
        self,
    ) -> Tuple[Optional[Dict[str, Any]], Optional[List[Dict[str, Any]]]]:
        with self._lock:
            rid = self.robot_id
        if not rid:
            return None, None

        if self._firebase_live and self._firestore_client is not None:
            profile_doc = None
            schedules_list = None
            try:
                p_snap = (
                    self._firestore_client.collection("robots")
                    .document(rid)
                    .collection("config")
                    .document("user_profile")
                    .get()
                )
                if p_snap.exists:
                    profile_doc = p_snap.to_dict()
            except Exception as exc:
                logger.warning("Failed to poll remote user_profile: %s", exc)
            try:
                s_snap = (
                    self._firestore_client.collection("robots")
                    .document(rid)
                    .collection("schedules")
                    .document("medications")
                    .get()
                )
                if s_snap.exists:
                    raw = s_snap.to_dict() or {}
                    if isinstance(raw.get("schedules"), list):
                        schedules_list = raw["schedules"]
            except Exception as exc:
                logger.warning("Failed to poll remote med schedules: %s", exc)
            return profile_doc, schedules_list

        if self.local_mirror_dir is not None:
            base = self.local_mirror_dir / rid
            profile_doc = None
            schedules_list = None
            p_file = base / "config" / "user_profile.json"
            s_file = base / "schedules" / "medications.json"
            if p_file.is_file():
                try:
                    profile_doc = json.loads(p_file.read_text(encoding="utf-8"))
                except Exception as exc:
                    logger.warning("Invalid mirrored user_profile.json: %s", exc)
            if s_file.is_file():
                try:
                    raw = json.loads(s_file.read_text(encoding="utf-8"))
                    if isinstance(raw, dict) and isinstance(raw.get("schedules"), list):
                        schedules_list = raw["schedules"]
                except Exception as exc:
                    logger.warning("Invalid mirrored medications.json: %s", exc)
            return profile_doc, schedules_list

        return None, None

    def fetch_pending_reset_command(self) -> Optional[Dict[str, Any]]:
        """
        Polls robots/{robot_id}/commands/reset and returns the document
        ONLY if its status is 'PENDING'.
        """
        with self._lock:
            rid = self.robot_id
        if not rid:
            return None

        if self._firebase_live and self._firestore_client is not None:
            try:
                snap = (
                    self._firestore_client.collection("robots")
                    .document(rid)
                    .collection("commands")
                    .document("reset")
                    .get()
                )
                if snap.exists:
                    doc = snap.to_dict() or {}
                    if str(doc.get("status", "")).upper() == "PENDING":
                        return doc
            except Exception as exc:
                logger.warning("Failed to poll remote reset command: %s", exc)
            return None

        if self.local_mirror_dir is not None:
            cmd_file = self.local_mirror_dir / rid / "commands" / "reset.json"
            if cmd_file.is_file():
                try:
                    doc = json.loads(cmd_file.read_text(encoding="utf-8"))
                    if isinstance(doc, dict) and str(doc.get("status", "")).upper() == "PENDING":
                        return doc
                except Exception as exc:
                    logger.warning("Invalid mirrored reset.json: %s", exc)
        return None

    def acknowledge_reset_command(
        self,
        request_id: str,
        status: str,
        handled_epoch: Optional[float] = None,
    ) -> None:
        """Marks robots/{robot_id}/commands/reset as ACKNOWLEDGED or REJECTED."""
        with self._lock:
            rid = self.robot_id
        if not rid:
            return

        ts = int(handled_epoch if handled_epoch is not None else time.time())
        update_doc = {
            "request_id": str(request_id),
            "status": str(status).upper(),
            "handled_epoch": ts,
        }
        _assert_zero_media_payload(update_doc)

        if self._firebase_live and self._firestore_client is not None:
            try:
                (
                    self._firestore_client.collection("robots")
                    .document(rid)
                    .collection("commands")
                    .document("reset")
                    .set(update_doc, merge=True)
                )
            except Exception as exc:
                logger.warning("Failed to acknowledge remote reset command: %s", exc)

        if self.local_mirror_dir is not None:
            cmd_file = self.local_mirror_dir / rid / "commands" / "reset.json"
            existing: Dict[str, Any] = {}
            if cmd_file.is_file():
                try:
                    existing = json.loads(cmd_file.read_text(encoding="utf-8"))
                except Exception:
                    existing = {}
            existing.update(update_doc)
            _atomic_write_json(cmd_file, existing)

    def get_sent_heartbeats(self) -> List[Dict[str, Any]]:
        with self._lock:
            return list(self._sent_heartbeats)

    def get_sent_events(self) -> List[Dict[str, Any]]:
        with self._lock:
            return list(self._sent_events)

    @property
    def dropped_count(self) -> int:
        with self._lock:
            return self._dropped_count

    def _enqueue(self, kind: str, payload: Dict[str, Any]) -> None:
        if not self._enable_worker:
            self._dispatch_one(kind, payload)
            return
        try:
            self._queue.put_nowait((kind, payload))
        except queue.Full:
            try:
                old_kind, old_payload = self._queue.get_nowait()
                self._queue.task_done()
                if old_kind == "event" and old_payload.get("severity") == "CRITICAL" and payload.get("severity") != "CRITICAL":
                    self._queue.put_nowait((old_kind, old_payload))
                    with self._lock:
                        self._dropped_count += 1
                    return
                self._queue.put_nowait((kind, payload))
                with self._lock:
                    self._dropped_count += 1
            except queue.Empty:
                pass

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                kind, payload = self._queue.get(timeout=0.1)
            except queue.Empty:
                continue
            try:
                self._dispatch_one(kind, payload)
            except Exception as exc:
                logger.error("Firebase background worker error (%s): %s", kind, exc)
            finally:
                self._queue.task_done()

    def _send_fcm_multicast(self, rid: str, payload: Dict[str, Any]) -> None:
        if self._messaging_mod is None or self._firestore_client is None:
            return
        if payload.get("severity") not in ("ADVISORY", "CRITICAL"):
            return

        tokens_ref = (
            self._firestore_client.collection("robots")
            .document(rid)
            .collection("fcm_tokens")
        )
        token_entries: List[Tuple[str, str]] = []
        try:
            for snap in tokens_ref.stream():
                data = snap.to_dict() or {}
                tok = str(data.get("fcm_token", "")).strip()
                if tok:
                    token_entries.append((snap.id, tok))
        except Exception as exc:
            logger.warning("Failed to list caregiver fcm_tokens: %s", exc)
            return

        if not token_entries:
            logger.debug("No registered FCM device tokens for %s; Firestore event written only.", rid)
            return

        is_critical = payload["severity"] == "CRITICAL"
        channel_id = "medibot_critical_v2" if is_critical else "default"
        sound_name = "emergency_siren" if is_critical else "default"
        msg = self._messaging_mod.MulticastMessage(
            tokens=[tok for _, tok in token_entries],
            notification=self._messaging_mod.Notification(
                title=payload["title"],
                body=payload["summary"],
            ),
            data={
                "event_id": str(payload["event_id"]),
                "severity": str(payload["severity"]),
                "category": str(payload["category"]),
                "rescindable": "true" if payload["rescindable"] else "false",
                "robot_id": rid,
            },
            android=self._messaging_mod.AndroidConfig(
                priority="high",
                notification=self._messaging_mod.AndroidNotification(
                    channel_id=channel_id,
                    sound=sound_name,
                    priority="max" if is_critical else "high",
                    visibility="public" if is_critical else "private",
                ),
            ),
        )

        try:
            batch_resp = self._messaging_mod.send_each_for_multicast(msg)
            logger.info(
                "FCM multicast (%s) -> success=%d failure=%d",
                payload["severity"],
                batch_resp.success_count,
                batch_resp.failure_count,
            )
            if batch_resp.failure_count > 0:
                for (doc_id, _), send_resp in zip(token_entries, batch_resp.responses):
                    if send_resp.success:
                        continue
                    exc_str = str(send_resp.exception or "").lower()
                    if "not-registered" in exc_str or "unregistered" in exc_str or "invalid" in exc_str:
                        try:
                            tokens_ref.document(doc_id).delete()
                            logger.info("Pruned stale FCM token doc '%s'.", doc_id)
                        except Exception:
                            pass
        except Exception as exc:
            logger.warning("FCM multicast send failed: %s", exc)

    def _dispatch_one(self, kind: str, payload: Dict[str, Any]) -> None:
        _assert_zero_media_payload(payload)
        with self._lock:
            rid = self.robot_id or "unprovisioned"
            if kind == "heartbeat":
                self._sent_heartbeats.append(payload)
                if len(self._sent_heartbeats) > 256:
                    self._sent_heartbeats = self._sent_heartbeats[-256:]
            elif kind == "event":
                self._sent_events.append(payload)
                if len(self._sent_events) > 512:
                    self._sent_events = self._sent_events[-512:]

        if self.local_mirror_dir is not None:
            base = self.local_mirror_dir / rid
            if kind == "heartbeat":
                _atomic_write_json(base / "status" / "robot_state.json", payload)
            elif kind == "event":
                _atomic_write_json(base / "events_log" / f"{payload['event_id']}.json", payload)

        if not self._firebase_live or self._firestore_client is None or rid == "unprovisioned":
            return

        robot_ref = self._firestore_client.collection("robots").document(rid)
        if kind == "heartbeat":
            robot_ref.collection("status").document("robot_state").set(payload, merge=True)
        elif kind == "event":
            robot_ref.collection("events_log").document(payload["event_id"]).set(payload)
            self._send_fcm_multicast(rid, payload)