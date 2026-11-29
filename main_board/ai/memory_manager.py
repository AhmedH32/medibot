"""
Two-Tier Companion Memory Engine powered by ChromaDB (`ONNXMiniLM_L6_V2`):
- Tier 1 (`core_profile.json` & `med_schedules.json`): Mobile-app-synced elder profile
  authenticated by 6-digit pairing PIN (`hmac.compare_digest`) or trusted Firestore sync,
  persisted via atomic temp-file + `fsync` + `os.replace()`, with Slot-0 KV-cache re-warm tracking.
- Tier 2 (ChromaDB `medibot_episodic_memories` in dedicated `chroma_episodic_db`):
  Thread-safe turn buffer flushed after `idle_flush_threshold_s` (30.0s) of silence,
  reusing Stage-1 embeddings (zero duplicate ONNX calls) and tracking `compacted` /
  `verified` flags for crash-safe write-ahead hygiene.
"""

from dataclasses import dataclass
import hashlib
import hmac
import json
import os
import re
import tempfile
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import chromadb
from chromadb.config import Settings
import numpy as np

from .medical_rag import embed_normalized, get_shared_onnx_embedder


@dataclass(frozen=True)
class ProvisioningPayload:
    ssid: str
    psk: str
    robot_id: str
    pair_pin_hash: str


def _atomic_write_json(target_path: str, payload: Any) -> None:
    """Crash/brownout-safe JSON persistence using same-dir temp file + fsync + atomic os.replace."""
    abs_target = os.path.abspath(target_path)
    parent_dir = os.path.dirname(abs_target)
    os.makedirs(parent_dir, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".tmp_medibot_", suffix=".json", dir=parent_dir)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, abs_target)
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


class CompanionMemoryManager:
    _PROFILE_SYNC_KEYS: Tuple[str, ...] = (
        "updated_epoch",
        "user_name",
        "age",
        "blood_type",
        "takes_blood_thinners",
        "known_conditions",
        "allergies",
        "first_aid_kit_location",
        "primary_family_contact",
        "daily_digest_note",
    )

    def __init__(
        self,
        profile_file_path: str,
        chroma_persist_dir: Optional[str] = None,
        med_schedule_path: Optional[str] = None,
        idle_flush_threshold_s: float = 30.0,
        min_retrieval_similarity: float = 0.25,
    ) -> None:
        self.profile_file_path = profile_file_path
        self.med_schedule_path = med_schedule_path or os.path.join(
            os.path.dirname(os.path.abspath(profile_file_path)), "med_schedules.json"
        )
        self.idle_flush_threshold_s = float(idle_flush_threshold_s)
        self.min_retrieval_similarity = float(min_retrieval_similarity)
        self._lock = threading.RLock()

        self._onnx_ef = get_shared_onnx_embedder()
        settings = Settings(allow_reset=True, anonymized_telemetry=False)
        if chroma_persist_dir:
            os.makedirs(chroma_persist_dir, exist_ok=True)
            self._client = chromadb.PersistentClient(path=chroma_persist_dir, settings=settings)
        else:
            self._client = chromadb.EphemeralClient(settings=settings)

        self._collection = self._client.get_or_create_collection(
            name="medibot_episodic_memories",
            embedding_function=self._onnx_ef,
            metadata={"hnsw:space": "cosine"},
        )

        self._pending_turns: List[Tuple[str, str, float]] = []
        self._last_interaction_ts: Optional[float] = None
        self._flush_seq: int = 0
        self.needs_kv_cache_rewarm: bool = True
        self.runtime_digest_note: Optional[str] = None

        self.core_profile: Dict[str, Any] = self._load_core_profile()
        self.med_schedules: List[Dict[str, Any]] = self._load_med_schedules()

    @staticmethod
    def hash_pin(pin: str) -> str:
        return hashlib.sha256(pin.strip().encode("utf-8")).hexdigest()

    def _load_core_profile(self) -> Dict[str, Any]:
        if os.path.exists(self.profile_file_path):
            try:
                with open(self.profile_file_path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                pass
        return {
            "robot_id": "medibot_alex_01",
            "pair_pin_hash": self.hash_pin("000000"),
            "user_name": "Grandpa Hassan",
            "age": 78,
            "takes_blood_thinners": False,
            "known_conditions": ["Hypertension"],
            "allergies": [],
            "first_aid_kit_location": "the top drawer of the hallway cabinet",
            "primary_family_contact": "Sara (Daughter)",
            "daily_digest_note": "Feeling comfortable at home.",
        }

    def _load_med_schedules(self) -> List[Dict[str, Any]]:
        if os.path.exists(self.med_schedule_path):
            try:
                with open(self.med_schedule_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    return list(data.get("schedules", []))
            except Exception:
                pass
        return []

    def _save_core_profile(self) -> None:
        _atomic_write_json(self.profile_file_path, self.core_profile)

    def is_provisioned(self) -> bool:
        """True only after real QR provisioning saved a non-default PIN hash on disk."""
        with self._lock:
            if not os.path.exists(self.profile_file_path):
                return False
            pin_hash = str(self.core_profile.get("pair_pin_hash", ""))
            robot_id = str(self.core_profile.get("robot_id", "")).strip()
            return bool(robot_id) and bool(pin_hash) and pin_hash != self.hash_pin("000000")

    def apply_qr_provisioning(self, qr_json_str: str) -> ProvisioningPayload:
        data = json.loads(qr_json_str)
        if data.get("type") != "MEDIBOT_PROVISION_V1":
            raise ValueError("Invalid MediBot provisioning QR payload")

        with self._lock:
            pin_hash = self.hash_pin(str(data["pair_pin"]))
            self.core_profile["robot_id"] = str(data["robot_id"])
            self.core_profile["pair_pin_hash"] = pin_hash
            self._save_core_profile()

            return ProvisioningPayload(
                ssid=str(data["ssid"]),
                psk=str(data["psk"]),
                robot_id=str(data["robot_id"]),
                pair_pin_hash=pin_hash,
            )

    def verify_family_pin_hash(self, candidate_pin_hash: str) -> bool:
        """Verifies a SHA-256 hex PIN hash (zero-plaintext-PIN Firestore reset auth)."""
        with self._lock:
            expected = str(self.core_profile.get("pair_pin_hash", "")).strip().lower()
            candidate = str(candidate_pin_hash or "").strip().lower()
            if not expected or not candidate:
                return False
            return hmac.compare_digest(candidate, expected)

    def verify_family_pin(self, candidate_pin: str) -> bool:
        return self.verify_family_pin_hash(self.hash_pin(candidate_pin))

    def sync_profile_from_mobile_app(self, new_profile_payload: Dict[str, Any], auth_pin: str) -> bool:
        with self._lock:
            if not self.verify_family_pin(auth_pin):
                return False

            for key in self._PROFILE_SYNC_KEYS:
                if key in new_profile_payload:
                    self.core_profile[key] = new_profile_payload[key]

            self._save_core_profile()
            self.needs_kv_cache_rewarm = True
            return True

    def sync_medications_from_mobile_app(self, schedules_list: List[Dict[str, Any]], auth_pin: str) -> bool:
        with self._lock:
            if not self.verify_family_pin(auth_pin):
                return False
            self.med_schedules = list(schedules_list)
            _atomic_write_json(self.med_schedule_path, {"schedules": self.med_schedules})
            self.needs_kv_cache_rewarm = True
            return True

    def apply_trusted_remote_profile(self, new_profile_payload: Dict[str, Any]) -> bool:
        """
        Applies a Firestore-authenticated profile update (no plaintext PIN in doc).
        Returns True and marks KV-cache dirty ONLY if at least one field actually changed.
        """
        with self._lock:
            changed = False
            for key in self._PROFILE_SYNC_KEYS:
                if key in new_profile_payload and self.core_profile.get(key) != new_profile_payload[key]:
                    self.core_profile[key] = new_profile_payload[key]
                    changed = True
            if not changed:
                return False
            self._save_core_profile()
            self.needs_kv_cache_rewarm = True
            return True

    def apply_trusted_remote_medications(self, schedules_list: List[Dict[str, Any]]) -> bool:
        """
        Applies a Firestore-authenticated schedule update.
        Returns True and marks KV-cache dirty ONLY if schedules changed.
        """
        with self._lock:
            incoming = list(schedules_list)
            if incoming == self.med_schedules:
                return False
            self.med_schedules = incoming
            _atomic_write_json(self.med_schedule_path, {"schedules": self.med_schedules})
            self.needs_kv_cache_rewarm = True
            return True

    def get_pinned_system_profile_block(self) -> str:
        with self._lock:
            p = self.core_profile
            conds = ", ".join(p.get("known_conditions", [])) or "None"
            allergies = ", ".join(p.get("allergies", [])) or "None"
            thinner_note = "Yes (Caution on bleeding/falls)" if p.get("takes_blood_thinners") else "No"
            med_names = ", ".join(
                f"{m.get('medication_name')} at {m.get('scheduled_time_24h')}" for m in self.med_schedules
            ) or "None scheduled"

            return (
                f"Elder Name: {p.get('user_name')} (Age {p.get('age')})\n"
                f"Primary Family Contact: {p.get('primary_family_contact')}\n"
                f"First-Aid Kit Location: {p.get('first_aid_kit_location')}\n"
                f"Chronic Conditions: {conds} | Blood Thinners: {thinner_note} | Allergies: {allergies}\n"
                f"Scheduled Medications: {med_names}\n"
                f"Baseline Note: {p.get('daily_digest_note')}"
            )

    def get_active_risk_modifiers(self) -> str:
        """Returns a compact, neutral risk-modifier string from Tier-1 JSON for Late Fusion RAG."""
        with self._lock:
            p = self.core_profile
            parts: List[str] = []
            if p.get("takes_blood_thinners"):
                parts.append("takes blood thinners anticoagulants")
            conds = [str(c).strip() for c in p.get("known_conditions", []) if str(c).strip()]
            if conds:
                parts.append("conditions: " + ", ".join(conds))
            allergies = [str(a).strip() for a in p.get("allergies", []) if str(a).strip()]
            if allergies:
                parts.append("allergies: " + ", ".join(allergies))
            return "; ".join(parts)

    def mark_kv_cache_warmed(self) -> None:
        with self._lock:
            self.needs_kv_cache_rewarm = False

    def record_turn(self, user_text: str, timestamp: float, category: str = "conversation") -> None:
        clean = re.sub(r"\s+", " ", user_text or "").strip()
        with self._lock:
            if len(clean.split()) >= 3:
                self._pending_turns.append((clean, category, float(timestamp)))
            self._last_interaction_ts = float(timestamp)

    def drain_pending_if_idle(self, current_time: float) -> List[Tuple[str, str, float]]:
        with self._lock:
            if not self._pending_turns or self._last_interaction_ts is None:
                return []
            if (current_time - self._last_interaction_ts) < self.idle_flush_threshold_s:
                return []
            drained = list(self._pending_turns)
            self._pending_turns.clear()
            return drained

    def has_near_duplicate(self, embedding_vec: np.ndarray, threshold: float) -> bool:
        """Public encapsulated check against existing archive vectors."""
        with self._lock:
            if self._collection.count() == 0:
                return False
            vec_list = np.asarray(embedding_vec, dtype=np.float32).ravel().tolist()
            res = self._collection.query(query_embeddings=[vec_list], n_results=1)
            dists = (res.get("distances") or [[]])[0]
            if not dists:
                return False
            return (1.0 - float(dists[0])) >= float(threshold)

    def upsert_episodic_records(
        self,
        records: Sequence[Tuple[str, str, float]],
        embeddings: Optional[np.ndarray] = None,
        compacted: bool = False,
        verified: bool = False,
    ) -> int:
        if not records:
            return 0
        with self._lock:
            ids: List[str] = []
            docs: List[str] = []
            metas: List[Dict[str, Any]] = []
            for text_val, category, ts in records:
                self._flush_seq += 1
                rec_id = f"mem_{int(ts * 1000)}_{self._flush_seq}"
                date_str = time.strftime("%Y-%m-%d", time.localtime(ts))
                ids.append(rec_id)
                docs.append(text_val)
                metas.append({
                    "date": date_str,
                    "category": category,
                    "timestamp_epoch": float(ts),
                    "compacted": bool(compacted),
                    "verified": bool(verified),
                })

            emb_arr = (
                np.asarray(embeddings, dtype=np.float32)
                if embeddings is not None
                else embed_normalized(docs, embedder=self._onnx_ef)
            )
            self._collection.upsert(
                ids=ids,
                documents=docs,
                embeddings=emb_arr.tolist(),
                metadatas=metas,
            )
            return len(ids)

    def get_uncompacted_records(self, limit: int = 24) -> List[Tuple[str, str, str, float]]:
        """Returns oldest persisted `compacted == False` rows as `(id, text, category, ts)`."""
        with self._lock:
            if self._collection.count() == 0:
                return []
            res = self._collection.get(where={"compacted": False}, include=["documents", "metadatas"])
            ids = res.get("ids") or []
            docs = res.get("documents") or []
            metas = res.get("metadatas") or []
            rows: List[Tuple[str, str, str, float]] = []
            for rec_id, doc, meta in zip(ids, docs, metas):
                m = meta or {}
                rows.append((
                    str(rec_id),
                    str(doc),
                    str(m.get("category", "conversation")),
                    float(m.get("timestamp_epoch", 0.0)),
                ))
            rows.sort(key=lambda r: r[3])
            return rows[:limit]

    def replace_compacted_records(
        self,
        old_ids: Sequence[str],
        new_records: Sequence[Tuple[str, str, float]],
        new_embeddings: Optional[np.ndarray] = None,
    ) -> int:
        """
        Crash-safe transactional swap: upserts new `compacted=True` records FIRST,
        then deletes `old_ids`. Power loss never deletes memories before replacements land.
        """
        with self._lock:
            inserted = self.upsert_episodic_records(
                new_records,
                embeddings=new_embeddings,
                compacted=True,
                verified=False,
            )
            if old_ids:
                self._collection.delete(ids=list(old_ids))
            return inserted

    def mark_records_compacted(self, record_ids: Sequence[str]) -> int:
        """Marks existing raw rows `compacted=True` without altering their text."""
        if not record_ids:
            return 0
        with self._lock:
            res = self._collection.get(ids=list(record_ids), include=["metadatas"])
            ids = res.get("ids") or []
            metas = res.get("metadatas") or []
            if not ids:
                return 0
            updated_metas = []
            for m in metas:
                copy_m = dict(m or {})
                copy_m["compacted"] = True
                updated_metas.append(copy_m)
            self._collection.update(ids=ids, metadatas=updated_metas)
            return len(ids)

    def maybe_flush_on_idle(self, current_time: float) -> int:
        drained = self.drain_pending_if_idle(current_time)
        if not drained:
            return 0
        return self.upsert_episodic_records(drained)

    def prune_oldest_episodic_memories(self, max_records: int) -> int:
        with self._lock:
            total = self._collection.count()
            if total <= max_records:
                return 0
            existing = self._collection.get(include=["metadatas"])
            ids = existing.get("ids") or []
            metas = existing.get("metadatas") or []
            paired = sorted(
                zip(ids, metas),
                key=lambda pair: float((pair[1] or {}).get("timestamp_epoch", 0.0)),
            )
            excess = len(paired) - max_records
            to_delete = [rec_id for rec_id, _ in paired[:excess]]
            if to_delete:
                self._collection.delete(ids=to_delete)
            return len(to_delete)

    def retrieve_top_episodic_memories(
        self,
        query_text: str,
        top_k: int = 3,
        category_filter: Optional[str] = None,
        min_similarity: Optional[float] = None,
        query_embedding: Optional[np.ndarray] = None,
    ) -> List[str]:
        """
        Retrieves Top-K semantically relevant memories. Accepts precomputed `query_embedding`
        from Stage 1 (`MedicalRAG`) to avoid running `ONNXMiniLM_L6_V2` twice per turn.
        """
        cutoff = self.min_retrieval_similarity if min_similarity is None else float(min_similarity)
        with self._lock:
            total_items = self._collection.count()
            if total_items == 0:
                return []

            where_clause = {"category": category_filter} if category_filter else None
            q_vec = (
                np.asarray(query_embedding, dtype=np.float32).ravel()
                if query_embedding is not None
                else embed_normalized([query_text], embedder=self._onnx_ef)[0]
            )
            try:
                res = self._collection.query(
                    query_embeddings=[q_vec.tolist()],
                    n_results=min(int(top_k), total_items),
                    where=where_clause,
                )
            except Exception:
                return []

            docs = res["documents"][0] if res.get("documents") and res["documents"][0] else []
            metas = res["metadatas"][0] if res.get("metadatas") and res["metadatas"][0] else []
            dists = res["distances"][0] if res.get("distances") and res["distances"][0] else []

            formatted: List[str] = []
            for doc_str, meta, dist in zip(docs, metas, dists):
                sim = 1.0 - float(dist)
                if sim < cutoff:
                    continue
                m = meta or {}
                d_str = m.get("date", "Past")
                if m.get("category") == "health" and not m.get("verified", False):
                    formatted.append(f"[{d_str}, unverified health remark] {doc_str}")
                else:
                    formatted.append(f"[{d_str}] {doc_str}")
            return formatted

    def count_episodic_memories(self) -> int:
        with self._lock:
            return int(self._collection.count())

    def close(self) -> None:
        pass