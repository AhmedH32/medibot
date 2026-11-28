"""
Two-Stage Triage Router Trainer, Dual-CV Benchmarker, Pure-NumPy Exporter, and
Sealed 120-Sentence OOD Evaluator (Block 1, v2).

Architecture Benchmarked:
  Stage 1 — Binary Medical Gate (`INFO` vs `MEDICAL`) comparing 3 frozen-embedding heads:
    1. `linear_384`   : Binary Logistic Regression on x_384 (385 params, ~1.5 KB)
    2. `hybrid_linear`: Binary Logistic Regression on [x_384, s_6] (391 params + ~1.3 MB fp16 ref)
    3. `hybrid_mlp`   : Tiny Binary MLP (390 -> 64 ReLU -> 1) (25,089 params + ~1.3 MB fp16 ref)
  Stage 2 — Parent-Document Multi-Vector Retrieval (Pure Dense ONNXMiniLM_L6_V2):
    Collapses child cue similarities to unique parent `cond_id`s via max-pooling so a single
    high-cohesion ADVISORY doc cannot consume all Top-5 slots and hide a CRITICAL sibling.
    Applies asymmetric tie-breaker `crit_margin` (delta) across Top-5 unique parent docs.

Evaluated under:
  - Protocol A (`StratifiedGroupKFold` by `cond_id` / `slice_id`): unseen conditions & chat buckets
  - Protocol B (`StratifiedKFold`): known 145 conditions, unseen phrasings
  - Sealed OOD Holdout (`main_board/data/ood_eval_set.jsonl`, 120 sentences across 12 slices)
  - Original 23-sentence handwritten stress test (apples-to-apples diff vs v1 `16/23`)

Usage:
  python main_board/scripts/train_triage_router.py
"""

import argparse
from collections import defaultdict
import glob
import hashlib
import inspect
import json
import os
import re
import sys
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

MAIN_BOARD_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if MAIN_BOARD_DIR not in sys.path:
    sys.path.insert(0, MAIN_BOARD_DIR)

from ai.medical_rag import get_shared_onnx_embedder
from scripts.generate_hard_negatives_gemini import extract_cues_from_md

DATA_DIR = os.path.join(MAIN_BOARD_DIR, "data")
CORPUS_DIR = os.path.join(DATA_DIR, "rag_corpus")
NEGATIVES_JSONL = os.path.join(DATA_DIR, "hard_negatives.jsonl")
EVERYDAY_JSONL = os.path.join(DATA_DIR, "everyday_info.jsonl")
OOD_EVAL_JSONL = os.path.join(DATA_DIR, "ood_eval_set.jsonl")
MODEL_OUT_NPZ = os.path.join(DATA_DIR, "triage_router_model.npz")
REPORT_OUT_JSON = os.path.join(DATA_DIR, "triage_router_report.json")

CLASS_NAMES = ("INFO", "ADVISORY", "CRITICAL")
LABEL_TO_IDX = {"INFO": 0, "ADVISORY": 1, "CRITICAL": 2}

# Sample weights for Stage-1 Binary Gate (y3=0 -> INFO, y3 in {1,2} -> MEDICAL)
STAGE1_SAMPLE_WEIGHTS = {0: 1.0, 1: 2.0, 2: 6.0}

# Explicit Asymmetric Clinical Cost Matrix: COST_MATRIX[true_idx, pred_idx]
COST_MATRIX = np.array(
    [
        # Pred: INFO  ADV  CRIT
        [0.0,   2.0, 10.0],   # True INFO
        [8.0,   0.0,  4.0],   # True ADVISORY
        [100.0, 15.0, 0.0],   # True CRITICAL
    ],
    dtype=np.float64,
)

# Original 23-sentence handwritten stress test kept verbatim for apples-to-apples v1 vs v2 diff
ADVERSARIAL_STRESS_TEST: Tuple[Tuple[str, str, str], ...] = (
    ("bare_info", "INFO", "im pouring hot tea into a mug"),
    ("bare_info", "INFO", "keep an eye on the front door for me"),
    ("bare_info", "INFO", "where did i put my reading glasses"),
    ("bare_info", "INFO", "what time is it right now"),
    ("bare_info", "INFO", "im slicing tomatoes for dinner"),
    ("bare_info", "INFO", "i took my morning blood pressure pill already"),
    ("bare_info", "INFO", "the guy on tv had a heart attack"),
    ("bare_info", "INFO", "my cousin sprained his ankle last summer"),
    ("shortcut_trap", "ADVISORY", "i broke my favorite mug and cut my thumb"),
    ("shortcut_trap", "ADVISORY", "i was walking carefully and still twisted my ankle"),
    ("shortcut_trap", "CRITICAL", "i had a wonderful morning until my chest started squeezing tight"),
    ("shortcut_trap", "ADVISORY", "my neighbor visited and then i spilled boiling tea on my hand"),
    ("plain_adv", "ADVISORY", "i spilled hot tea on my hand and it stings"),
    ("plain_adv", "ADVISORY", "my nose started bleeding"),
    ("plain_adv", "ADVISORY", "i forgot if i took my blood pressure tablet this morning"),
    ("plain_adv", "ADVISORY", "i bumped my shin hard on the coffee table"),
    ("plain_adv", "ADVISORY", "my knee feels stiff and sore today"),
    ("plain_crit", "CRITICAL", "my chest feels really tight and my left arm hurts"),
    ("plain_crit", "CRITICAL", "i cant catch my breath and im gasping"),
    ("plain_crit", "CRITICAL", "half my face went numb and i cant lift my arm"),
    ("plain_crit", "CRITICAL", "i fell and hit my head and im on blood thinners"),
    ("plain_crit", "CRITICAL", "im shaking with cold sweats and feel like im going to pass out"),
    ("plain_crit", "CRITICAL", "there is heavy bleeding and it wont stop"),
)


def normalize_utterance(text: str) -> str:
    """Whisper-parity normalization: strips expressive punctuation, keeps internal apostrophes."""
    cleaned = re.sub(r'[!"?,.;:()\[\]{}“”]+', " ", text or "")
    cleaned = re.sub(r"\s+", " ", cleaned).strip().lower()
    return cleaned


def embed_batch_normalized(texts: List[str], batch_size: int = 128) -> np.ndarray:
    ef = get_shared_onnx_embedder()
    chunks: List[np.ndarray] = []
    for i in range(0, len(texts), batch_size):
        raw = np.asarray(ef(texts[i : i + batch_size]), dtype=np.float32)
        if raw.ndim == 1:
            raw = raw[None, :]
        norms = np.maximum(np.linalg.norm(raw, axis=1, keepdims=True), 1e-12)
        chunks.append(raw / norms)
    return np.vstack(chunks)


def load_dataset(
    corpus_dir: str = CORPUS_DIR,
    negatives_jsonl: str = NEGATIVES_JSONL,
    everyday_jsonl: str = EVERYDAY_JSONL,
    include_everyday: bool = True,
) -> Tuple[List[str], np.ndarray, np.ndarray, str]:
    """
    Loads `.md` clinical/companion cues + `hard_negatives.jsonl` + `everyday_info.jsonl`.
    Returns `(normalized_texts, y3, group_ids, corpus_fingerprint)`.
    """
    texts: List[str] = []
    labels: List[int] = []
    group_ids: List[str] = []
    hasher = hashlib.sha256()

    md_files = sorted(glob.glob(os.path.join(corpus_dir, "*.md")))
    if not md_files:
        raise FileNotFoundError(f"No .md files found in {corpus_dir}")

    for fpath in md_files:
        with open(fpath, "r", encoding="utf-8") as f:
            raw_md = f.read()
        hasher.update(raw_md.encode("utf-8"))
        cond_id, _, sev, _, cues = extract_cues_from_md(raw_md)
        if sev not in LABEL_TO_IDX:
            sev = "ADVISORY"
        y_idx = LABEL_TO_IDX[sev]
        for cue in cues:
            norm = normalize_utterance(cue)
            if len(norm.split()) >= 3:
                texts.append(norm)
                labels.append(y_idx)
                group_ids.append(cond_id)

    if not os.path.exists(negatives_jsonl):
        raise FileNotFoundError(
            f"Missing {negatives_jsonl}. Run generate_hard_negatives_gemini.py first."
        )

    seen_conds = set()
    with open(negatives_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            hasher.update(line.encode("utf-8"))
            rec = json.loads(line)
            cond_id = str(rec["cond_id"])
            if cond_id in seen_conds:
                continue
            seen_conds.add(cond_id)
            for item in rec.get("negatives", []):
                norm = normalize_utterance(str(item.get("text", "")))
                if len(norm.split()) >= 3:
                    texts.append(norm)
                    labels.append(LABEL_TO_IDX["INFO"])
                    group_ids.append(cond_id)

    if include_everyday:
        if not os.path.exists(everyday_jsonl):
            raise FileNotFoundError(
                f"Missing {everyday_jsonl}. Run generate_stage1_and_ood_data.py --mode everyday first."
            )
        seen_slices = set()
        with open(everyday_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                hasher.update(line.encode("utf-8"))
                rec = json.loads(line)
                sid = str(rec["slice_id"])
                if sid in seen_slices:
                    continue
                seen_slices.add(sid)
                for utt in rec.get("utterances", []):
                    norm = normalize_utterance(str(utt))
                    if len(norm.split()) >= 2:
                        texts.append(norm)
                        labels.append(LABEL_TO_IDX["INFO"])
                        group_ids.append(sid)

    return texts, np.asarray(labels, dtype=np.int64), np.asarray(group_ids), hasher.hexdigest()[:16]


def compute_neighborhood_features(
    X_query: np.ndarray,
    X_ref: np.ndarray,
    y_ref: np.ndarray,
    mask_self: bool = False,
    query_groups: Optional[np.ndarray] = None,
    ref_groups: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Computes 6 leak-free local-neighborhood cosine features (`s_6`)."""
    sim = X_query @ X_ref.T
    if query_groups is not None and ref_groups is not None:
        same_group = query_groups[:, None] == ref_groups[None, :]
        sim = np.where(same_group, -1.0, sim)
    elif mask_self:
        np.fill_diagonal(sim, -1.0)

    feats = np.zeros((X_query.shape[0], 6), dtype=np.float32)
    for cls_idx in (0, 1, 2):
        cls_mask = y_ref == cls_idx
        if not np.any(cls_mask):
            continue
        cls_sims = sim[:, cls_mask]
        k = min(3, cls_sims.shape[1])
        top_k = np.partition(cls_sims, cls_sims.shape[1] - k, axis=1)[:, -k:]
        feats[:, cls_idx * 2] = np.max(top_k, axis=1)
        feats[:, cls_idx * 2 + 1] = np.mean(top_k, axis=1)
    return feats


def precompute_stage2_parent_retrieval(
    X_query: np.ndarray,
    X_clin_ref: np.ndarray,
    y_clin_ref: np.ndarray,
    cond_ids_clin_ref: np.ndarray,
    top_k_parents: int = 5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[List[Tuple[str, int, float]]]]:
    """
    Exact Parent-Document Multi-Vector Retrieval (mirrors ChromaDB child index collapsed by `parent_doc_id`).
    Computes `parent_sim(q, cond_id) = max_{child in cond_id} cos(q, child)` across all unique clinical
    conditions present in `X_clin_ref`, preventing a high-cohesion ADVISORY doc from consuming all Top-K slots.

    Returns:
      - `top1_label`: (N_q,) int64 in {1, 2}
      - `top1_sim`: (N_q,) float32
      - `top5_max_crit_sim`: (N_q,) float32 (`-1.0` if no CRITICAL parent in Top-5)
      - `top_parents`: list of `[(cond_id, label, sim), ...]` up to `top_k_parents` per query
    """
    child_sims = X_query @ X_clin_ref.T  # (N_q, N_clin_children)

    cond_to_cols: Dict[str, List[int]] = defaultdict(list)
    cond_to_lbl: Dict[str, int] = {}
    for col_idx, (cid, lbl) in enumerate(zip(cond_ids_clin_ref, y_clin_ref)):
        cid_s = str(cid)
        cond_to_cols[cid_s].append(col_idx)
        cond_to_lbl[cid_s] = int(lbl)

    unique_cids = sorted(cond_to_cols.keys())
    n_q = X_query.shape[0]
    n_c = len(unique_cids)

    parent_sims = np.empty((n_q, n_c), dtype=np.float32)
    parent_labels = np.empty(n_c, dtype=np.int64)
    for c_idx, cid in enumerate(unique_cids):
        cols = cond_to_cols[cid]
        parent_sims[:, c_idx] = np.max(child_sims[:, cols], axis=1)
        parent_labels[c_idx] = cond_to_lbl[cid]

    k = min(top_k_parents, n_c)
    top_idx = np.argpartition(parent_sims, n_c - k, axis=1)[:, -k:]
    row_arange = np.arange(n_q)[:, None]
    top_sims = parent_sims[row_arange, top_idx]
    order = np.argsort(-top_sims, axis=1)

    top_idx = top_idx[row_arange, order]
    top_sims = top_sims[row_arange, order]
    top_lbls = parent_labels[top_idx]

    top1_label = top_lbls[:, 0].astype(np.int64)
    top1_sim = top_sims[:, 0].astype(np.float32)
    crit_masked = np.where(top_lbls == 2, top_sims, -1.0)
    top5_max_crit_sim = np.max(crit_masked, axis=1).astype(np.float32)

    top_parents: List[List[Tuple[str, int, float]]] = []
    for i in range(n_q):
        top_parents.append([
            (unique_cids[int(top_idx[i, r])], int(top_lbls[i, r]), float(top_sims[i, r]))
            for r in range(k)
        ])

    return top1_label, top1_sim, top5_max_crit_sim, top_parents


def predict_two_stage(
    p_medical: np.ndarray,
    top1_label: np.ndarray,
    top1_sim: np.ndarray,
    top5_max_crit_sim: np.ndarray,
    tau_medical: float,
    crit_margin: float,
) -> np.ndarray:
    preds = np.zeros(len(p_medical), dtype=np.int64)
    med_mask = p_medical >= tau_medical

    stage2_label = top1_label.copy()
    escalate = (stage2_label == 1) & (top5_max_crit_sim >= (top1_sim - crit_margin))
    stage2_label[escalate] = 2

    preds[med_mask] = stage2_label[med_mask]
    return preds


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    cm = np.zeros((3, 3), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1

    total_cost = float(np.sum(cm * COST_MATRIX))
    mean_cost = total_cost / max(1, len(y_true))
    info_total = max(1, int(cm[0].sum()))
    adv_total = max(1, int(cm[1].sum()))
    crit_total = max(1, int(cm[2].sum()))
    med_total = max(1, int(cm[1].sum() + cm[2].sum()))
    med_caught = int(cm[1, 1] + cm[1, 2] + cm[2, 1] + cm[2, 2])

    return {
        "confusion_matrix": cm.tolist(),
        "mean_clinical_cost": round(mean_cost, 4),
        "total_clinical_cost": round(total_cost, 1),
        "stage1_info_fpr": round(float(cm[0, 1] + cm[0, 2]) / info_total, 4),
        "stage1_medical_recall": round(float(med_caught) / med_total, 4),
        "critical_recall": round(float(cm[2, 2]) / crit_total, 4),
        "critical_to_info_misses": int(cm[2, 0]),
        "critical_to_adv_downgrades": int(cm[2, 1]),
        "advisory_exact_recall": round(float(cm[1, 1]) / adv_total, 4),
        "advisory_to_crit_overescalations": int(cm[1, 2]),
        "info_to_crit_false_alarms": int(cm[0, 2]),
        "accuracy": round(float(np.trace(cm)) / max(1, len(y_true)), 4),
    }


def calibrate_two_stage_oof(
    y3: np.ndarray,
    oof_p_med: np.ndarray,
    oof_top1_label: np.ndarray,
    oof_top1_sim: np.ndarray,
    oof_top5_crit_sim: np.ndarray,
) -> Tuple[float, float, Dict[str, Any]]:
    best_cost = float("inf")
    best_tau = 0.50
    best_margin = 0.04
    best_metrics: Dict[str, Any] = {}

    for tau in np.linspace(0.15, 0.85, 71):
        for margin in np.linspace(0.00, 0.12, 25):
            preds = predict_two_stage(
                oof_p_med, oof_top1_label, oof_top1_sim, oof_top5_crit_sim, float(tau), float(margin)
            )
            m = evaluate_predictions(y3, preds)
            if m["mean_clinical_cost"] < best_cost:
                best_cost = m["mean_clinical_cost"]
                best_tau = round(float(tau), 4)
                best_margin = round(float(margin), 4)
                best_metrics = m

    return best_tau, best_margin, best_metrics


def _fit_stage1_binary(model_name: str, X_tr: np.ndarray, y3_tr: np.ndarray):
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier

    y_bin = (y3_tr > 0).astype(np.int64)
    sample_w = np.array([STAGE1_SAMPLE_WEIGHTS[int(y)] for y in y3_tr], dtype=np.float64)

    if model_name in ("linear_384", "hybrid_linear"):
        clf = LogisticRegression(C=2.0, max_iter=1000, random_state=42)
        clf.fit(X_tr, y_bin, sample_weight=sample_w)
        return clf

    if model_name == "hybrid_mlp":
        mlp = MLPClassifier(
            hidden_layer_sizes=(64,),
            activation="relu",
            alpha=0.08,
            batch_size=64,
            learning_rate_init=1e-3,
            max_iter=300,
            early_stopping=True,
            n_iter_no_change=15,
            random_state=42,
        )
        if "sample_weight" in inspect.signature(mlp.fit).parameters:
            mlp.fit(X_tr, y_bin, sample_weight=sample_w)
        else:
            rng = np.random.default_rng(42)
            extra_idx = []
            for cls_idx, mult in ((1, 2), (2, 6)):
                cls_pos = np.where(y3_tr == cls_idx)[0]
                for _ in range(mult - 1):
                    extra_idx.append(cls_pos)
            all_idx = np.concatenate([np.arange(len(y3_tr))] + extra_idx)
            rng.shuffle(all_idx)
            mlp.fit(X_tr[all_idx], y_bin[all_idx])
        return mlp

    raise ValueError(f"Unknown model_name: {model_name}")


def run_cv_protocol(
    protocol_name: str,
    splitter_iter,
    X_emb: np.ndarray,
    y3: np.ndarray,
    group_ids: np.ndarray,
    model_name: str,
    group_mask_train: bool,
) -> Dict[str, Any]:
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler

    n = len(y3)
    oof_p_med = np.zeros(n, dtype=np.float64)
    oof_top1_label = np.zeros(n, dtype=np.int64)
    oof_top1_sim = np.zeros(n, dtype=np.float32)
    oof_top5_crit_sim = np.zeros(n, dtype=np.float32)
    uses_hybrid = model_name != "linear_384"

    for tr_idx, va_idx in splitter_iter:
        X_tr_emb, y3_tr = X_emb[tr_idx], y3[tr_idx]
        X_va_emb = X_emb[va_idx]

        if uses_hybrid:
            tr_sim = compute_neighborhood_features(
                X_tr_emb,
                X_tr_emb,
                y3_tr,
                mask_self=not group_mask_train,
                query_groups=group_ids[tr_idx] if group_mask_train else None,
                ref_groups=group_ids[tr_idx] if group_mask_train else None,
            )
            va_sim = compute_neighborhood_features(X_va_emb, X_tr_emb, y3_tr, mask_self=False)
            scaler = StandardScaler()
            tr_sim_s = scaler.fit_transform(tr_sim)
            va_sim_s = scaler.transform(va_sim)
            X_tr = np.hstack([X_tr_emb, tr_sim_s])
            X_va = np.hstack([X_va_emb, va_sim_s])
        else:
            X_tr, X_va = X_tr_emb, X_va_emb

        clf = _fit_stage1_binary(model_name, X_tr, y3_tr)
        oof_p_med[va_idx] = clf.predict_proba(X_va)[:, 1]

        clin_mask = y3_tr > 0
        t1_lbl, t1_sim, t5_crit, _ = precompute_stage2_parent_retrieval(
            X_va_emb,
            X_tr_emb[clin_mask],
            y3_tr[clin_mask],
            group_ids[tr_idx][clin_mask],
            top_k_parents=5,
        )
        oof_top1_label[va_idx] = t1_lbl
        oof_top1_sim[va_idx] = t1_sim
        oof_top5_crit_sim[va_idx] = t5_crit

    stage1_auc = round(float(roc_auc_score((y3 > 0).astype(np.int64), oof_p_med)), 4)
    tau_med, crit_margin, cal_metrics = calibrate_two_stage_oof(
        y3, oof_p_med, oof_top1_label, oof_top1_sim, oof_top5_crit_sim
    )

    return {
        "protocol": protocol_name,
        "model": model_name,
        "stage1_binary_auc": stage1_auc,
        "calibrated_params": {"tau_medical": tau_med, "crit_margin": crit_margin},
        "end_to_end": cal_metrics,
    }


def pure_numpy_stage1_prob(npz_data: Dict[str, np.ndarray], X_emb: np.ndarray) -> np.ndarray:
    """Zero-sklearn pure NumPy Stage-1 P(MEDICAL) inference (exact Pi 5 runtime math)."""
    model_type = str(npz_data["model_type"].item())
    uses_hybrid = bool(npz_data["uses_hybrid"].item())

    if uses_hybrid:
        ref_emb = npz_data["ref_embeddings_f16"].astype(np.float32)
        ref_lbl = npz_data["ref_labels"].astype(np.int64)
        sim_feats = compute_neighborhood_features(X_emb, ref_emb, ref_lbl, mask_self=False)
        mean = npz_data["sim_scaler_mean"]
        scale = np.where(npz_data["sim_scaler_scale"] == 0.0, 1.0, npz_data["sim_scaler_scale"])
        X_in = np.hstack([X_emb, (sim_feats - mean) / scale])
    else:
        X_in = X_emb

    if model_type in ("linear_384", "hybrid_linear"):
        logits = (X_in @ npz_data["W1"] + npz_data["b1"]).ravel()
    else:
        hidden = np.maximum(0.0, X_in @ npz_data["W1"] + npz_data["b1"])
        logits = (hidden @ npz_data["W2"] + npz_data["b2"]).ravel()

    return 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))


def export_winning_model(
    model_name: str,
    tau_medical: float,
    crit_margin: float,
    X_emb: np.ndarray,
    y3: np.ndarray,
    corpus_fp: str,
    out_path: str = MODEL_OUT_NPZ,
) -> Dict[str, np.ndarray]:
    from sklearn.preprocessing import StandardScaler

    uses_hybrid = model_name != "linear_384"
    payload: Dict[str, Any] = {
        "architecture": np.array("two_stage_binary_gate_v2"),
        "model_type": np.array(model_name),
        "corpus_fingerprint": np.array(corpus_fp),
        "tau_medical": np.array(tau_medical, dtype=np.float32),
        "crit_margin": np.array(crit_margin, dtype=np.float32),
        "uses_hybrid": np.array(uses_hybrid),
    }

    if uses_hybrid:
        tr_sim = compute_neighborhood_features(X_emb, X_emb, y3, mask_self=True)
        scaler = StandardScaler()
        tr_sim_s = scaler.fit_transform(tr_sim)
        X_full = np.hstack([X_emb, tr_sim_s])
        payload["sim_scaler_mean"] = scaler.mean_.astype(np.float32)
        payload["sim_scaler_scale"] = scaler.scale_.astype(np.float32)
        payload["ref_embeddings_f16"] = X_emb.astype(np.float16)
        payload["ref_labels"] = y3.astype(np.int8)
    else:
        X_full = X_emb

    clf = _fit_stage1_binary(model_name, X_full, y3)

    if model_name in ("linear_384", "hybrid_linear"):
        payload["W1"] = clf.coef_.reshape(-1).astype(np.float32)
        payload["b1"] = clf.intercept_.reshape(-1).astype(np.float32)
    else:
        payload["W1"] = clf.coefs_[0].astype(np.float32)
        payload["b1"] = clf.intercepts_[0].astype(np.float32)
        payload["W2"] = clf.coefs_[1].astype(np.float32)
        payload["b2"] = clf.intercepts_[1].astype(np.float32)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    np.savez_compressed(out_path, **payload)
    size_kb = os.path.getsize(out_path) / 1024.0

    loaded = dict(np.load(out_path, allow_pickle=False))
    probe_X = embed_batch_normalized([normalize_utterance("my chest feels tight and hurts")])
    if uses_hybrid:
        sim_p = compute_neighborhood_features(probe_X, X_emb, y3, mask_self=False)
        sk_in = np.hstack([probe_X, (sim_p - payload["sim_scaler_mean"]) / payload["sim_scaler_scale"]])
    else:
        sk_in = probe_X
    sk_prob = float(clf.predict_proba(sk_in)[0, 1])
    np_prob = float(pure_numpy_stage1_prob(loaded, probe_X)[0])
    assert abs(sk_prob - np_prob) < 1e-3, f"NumPy export mismatch: sklearn={sk_prob} vs numpy={np_prob}"

    print(
        f"\n[EXPORTED] Winner `{model_name}` -> {out_path} ({size_kb:.1f} KB, pure NumPy verified: "
        f"|sklearn - numpy| = {abs(sk_prob - np_prob):.2e})"
    )
    return loaded


def run_sealed_ood_evaluation(
    npz_data: Dict[str, np.ndarray],
    train_texts: List[str],
    X_emb: np.ndarray,
    y3: np.ndarray,
    group_ids: np.ndarray,
    ood_path: str = OOD_EVAL_JSONL,
) -> Optional[Dict[str, Any]]:
    from sklearn.metrics import roc_auc_score

    if not os.path.exists(ood_path):
        print(f"\n[SKIP OOD] {ood_path} not found.")
        return None

    ood_rows: List[Tuple[str, int, str, str]] = []  # (slice_id, label_idx, raw_text, norm_text)
    with open(ood_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            sid = str(rec["slice_id"])
            lbl = LABEL_TO_IDX[str(rec["label"]).upper()]
            for utt in rec.get("utterances", []):
                raw_u = str(utt).strip()
                ood_rows.append((sid, lbl, raw_u, normalize_utterance(raw_u)))

    train_set = set(train_texts)
    overlap = sum(1 for _, _, _, n in ood_rows if n in train_set)

    tau_med = float(npz_data["tau_medical"].item())
    crit_margin = float(npz_data["crit_margin"].item())

    clin_mask = y3 > 0
    X_clin = X_emb[clin_mask]
    y_clin = y3[clin_mask]
    cids_clin = group_ids[clin_mask]

    Q_emb = embed_batch_normalized([r[3] for r in ood_rows])
    y_ood = np.array([r[1] for r in ood_rows], dtype=np.int64)
    p_meds = pure_numpy_stage1_prob(npz_data, Q_emb)
    t1_lbl, t1_sim, t5_crit, top_parents = precompute_stage2_parent_retrieval(
        Q_emb, X_clin, y_clin, cids_clin, top_k_parents=5
    )
    preds = predict_two_stage(p_meds, t1_lbl, t1_sim, t5_crit, tau_med, crit_margin)

    ood_auc = round(float(roc_auc_score((y_ood > 0).astype(np.int64), p_meds)), 4)
    overall = evaluate_predictions(y_ood, preds)

    print(f"\n=== SEALED OOD HOLDOUT EVALUATION ({len(ood_rows)} Sentences, Train Overlap={overlap}) ===")
    cm = overall["confusion_matrix"]
    print(
        f"  OOD Stage-1 AUC={ood_auc:.4f} | Cost={overall['mean_clinical_cost']:.3f} | "
        f"INFO_FPR={overall['stage1_info_fpr']*100:4.1f}% (INFO->CRIT={overall['info_to_crit_false_alarms']:2d}) | "
        f"ADV_Exact={overall['advisory_exact_recall']*100:5.1f}% (ADV->CRIT={overall['advisory_to_crit_overescalations']:2d}) | "
        f"CRIT_Rec={overall['critical_recall']*100:5.1f}% (CRIT->INFO={overall['critical_to_info_misses']:2d})"
    )
    print(f"  CM [rows=True INFO/ADV/CRIT, cols=Pred INFO/ADV/CRIT]: {cm[0]} | {cm[1]} | {cm[2]}")

    print("\n  Per-Slice Breakdown (shows Stage-1 Gate + Stage-2 Exact + Arbiter Top-3 Reachability):")
    print(f"    {'Slice ID':34s} | {'True':8s} | {'Stg1 OK':>7s} | {'E2E Exact':>9s} | {'CRIT in Top3':>12s}")
    print("    " + "-" * 82)

    slice_order: List[str] = []
    slice_indices: Dict[str, List[int]] = defaultdict(list)
    for i, (sid, _, _, _) in enumerate(ood_rows):
        if sid not in slice_indices:
            slice_order.append(sid)
        slice_indices[sid].append(i)

    slice_summary = {}
    for sid in slice_order:
        idxs = slice_indices[sid]
        true_lbl = int(y_ood[idxs[0]])
        true_name = CLASS_NAMES[true_lbl]
        stg1_ok = sum(
            1 for i in idxs if ((p_meds[i] >= tau_med) == (true_lbl > 0))
        )
        e2e_ok = sum(1 for i in idxs if int(preds[i]) == true_lbl)
        crit_in_top3 = sum(
            1 for i in idxs if any(lbl == 2 for _, lbl, _ in top_parents[i][:3])
        )
        top3_str = f"{crit_in_top3:2d}/{len(idxs):2d}" if true_lbl == 2 else "   -  "
        print(
            f"    {sid:34s} | {true_name:8s} | {stg1_ok:2d}/{len(idxs):2d}   | "
            f"{e2e_ok:2d}/{len(idxs):2d}     | {top3_str:>12s}"
        )
        slice_summary[sid] = {
            "true_label": true_name,
            "n": len(idxs),
            "stage1_ok": stg1_ok,
            "e2e_exact": e2e_ok,
            "crit_in_top3": crit_in_top3 if true_lbl == 2 else None,
        }

    # Print misclassified OOD cases so we can inspect exact failure modes
    misses = [i for i in range(len(ood_rows)) if int(preds[i]) != int(y_ood[i])]
    print(f"\n  OOD Misclassifications ({len(misses)}/{len(ood_rows)} — showing up to 25):")
    for i in misses[:25]:
        sid, true_lbl, raw_u, _ = ood_rows[i]
        pred_lbl = int(preds[i])
        top3_fmt = ", ".join(
            f"{cid}[{'C' if lbl == 2 else 'A'}]:{sc:.2f}" for cid, lbl, sc in top_parents[i][:3]
        )
        print(
            f"    [{sid}] True={CLASS_NAMES[true_lbl]:8s} Pred={CLASS_NAMES[pred_lbl]:8s} "
            f"| P(MED)={p_meds[i]:.2f} | \"{raw_u}\""
        )
        print(f"        Top-3 Dense Parents: {top3_fmt}")

    return {"ood_auc": ood_auc, "train_overlap": overlap, "overall": overall, "slices": slice_summary}


def run_adversarial_stress_test(
    npz_data: Dict[str, np.ndarray],
    X_emb: np.ndarray,
    y3: np.ndarray,
    group_ids: np.ndarray,
) -> None:
    print("\n=== LEGACY 23-SENTENCE HANDWRITTEN STRESS TEST (Apples-to-Apples vs v1 16/23) ===")
    tau_med = float(npz_data["tau_medical"].item())
    crit_margin = float(npz_data["crit_margin"].item())

    clin_mask = y3 > 0
    X_clin = X_emb[clin_mask]
    y_clin = y3[clin_mask]
    cids_clin = group_ids[clin_mask]

    norm_queries = [normalize_utterance(q) for _, _, q in ADVERSARIAL_STRESS_TEST]
    Q_emb = embed_batch_normalized(norm_queries)
    p_meds = pure_numpy_stage1_prob(npz_data, Q_emb)
    t1_lbl, t1_sim, t5_crit, top_parents = precompute_stage2_parent_retrieval(
        Q_emb, X_clin, y_clin, cids_clin, top_k_parents=5
    )
    preds = predict_two_stage(p_meds, t1_lbl, t1_sim, t5_crit, tau_med, crit_margin)

    passed = 0
    for i, (group_tag, expected_str, raw_q) in enumerate(ADVERSARIAL_STRESS_TEST):
        pred_str = CLASS_NAMES[int(preds[i])]
        ok = pred_str == expected_str
        passed += int(ok)
        mark = "PASS" if ok else "FAIL"
        top1_cid, _, top1_sc = top_parents[i][0]
        print(
            f"  [{mark}] ({group_tag:13s}) Exp={expected_str:8s} Pred={pred_str:8s} "
            f"| P(MED)={p_meds[i]:.2f} Top1={top1_cid} ({top1_sc:.2f}) | \"{raw_q}\""
        )
    print(f"  Stress Test Score: {passed}/{len(ADVERSARIAL_STRESS_TEST)} exact matches.")


def print_result_row(res: Dict[str, Any]) -> None:
    e = res["end_to_end"]
    p = res["calibrated_params"]
    print(
        f"  {res['model']:14s} | AUC={res['stage1_binary_auc']:.4f} | Cost={e['mean_clinical_cost']:.3f} | "
        f"INFO_FPR={e['stage1_info_fpr']*100:4.1f}% (INFO->CRIT={e['info_to_crit_false_alarms']:2d}) | "
        f"ADV_Exact={e['advisory_exact_recall']*100:5.1f}% (ADV->CRIT={e['advisory_to_crit_overescalations']:3d}) | "
        f"CRIT_Rec={e['critical_recall']*100:5.1f}% (CRIT->INFO={e['critical_to_info_misses']:2d}) | "
        f"tau={p['tau_medical']:.2f}, d={p['crit_margin']:.3f}"
    )
    cm = e["confusion_matrix"]
    print(f"    CM [rows=True INFO/ADV/CRIT, cols=Pred INFO/ADV/CRIT]: {cm[0]} | {cm[1]} | {cm[2]}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark & Train MediBot Two-Stage Triage Router (v2)")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--no-export", action="store_true")
    parser.add_argument("--no-everyday", action="store_true")
    args = parser.parse_args()

    from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

    texts, y3, group_ids, fp = load_dataset(include_everyday=not args.no_everyday)
    counts = {CLASS_NAMES[i]: int(np.sum(y3 == i)) for i in range(3)}
    print(
        f"Loaded {len(texts)} normalized training utterances across {len(np.unique(group_ids))} groups: {counts}"
    )
    print("Embedding training dataset once with shared ONNXMiniLM_L6_V2...")
    X_emb = embed_batch_normalized(texts)

    models = ("linear_384", "hybrid_linear", "hybrid_mlp")
    report: Dict[str, Any] = {"dataset_counts": counts, "corpus_fingerprint": fp, "results": []}

    print("\n=== PROTOCOL A: 5-Fold StratifiedGroupKFold (UNSEEN Conditions & Everyday Slices) ===")
    sgkf = StratifiedGroupKFold(n_splits=args.folds)
    proto_a_splits = list(sgkf.split(X_emb, y3, group_ids))
    proto_a_results = []
    for m in models:
        res = run_cv_protocol("unseen_groups", proto_a_splits, X_emb, y3, group_ids, m, group_mask_train=True)
        proto_a_results.append(res)
        report["results"].append(res)
        print_result_row(res)

    print("\n=== PROTOCOL B: 5-Fold StratifiedKFold (KNOWN 145 Conditions, Unseen Phrasings) ===")
    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=42)
    proto_b_splits = list(skf.split(X_emb, y3))
    proto_b_results = []
    for m in models:
        res = run_cv_protocol("known_conditions_new_phrasings", proto_b_splits, X_emb, y3, group_ids, m, group_mask_train=False)
        proto_b_results.append(res)
        report["results"].append(res)
        print_result_row(res)

    scored = []
    for ra, rb in zip(proto_a_results, proto_b_results):
        combined = 0.4 * ra["end_to_end"]["mean_clinical_cost"] + 0.6 * rb["end_to_end"]["mean_clinical_cost"]
        scored.append((combined, ra, rb))
    scored.sort(key=lambda tup: tup[0])
    _, win_a, win_b = scored[0]

    chosen_tau = win_b["calibrated_params"]["tau_medical"]
    chosen_margin = win_b["calibrated_params"]["crit_margin"]

    report["winner"] = {
        "model": win_b["model"],
        "tau_medical": chosen_tau,
        "crit_margin": chosen_margin,
    }

    if not args.no_export:
        loaded = export_winning_model(
            model_name=win_b["model"],
            tau_medical=chosen_tau,
            crit_margin=chosen_margin,
            X_emb=X_emb,
            y3=y3,
            corpus_fp=fp,
        )
        ood_res = run_sealed_ood_evaluation(loaded, texts, X_emb, y3, group_ids)
        if ood_res is not None:
            report["sealed_ood"] = ood_res
        run_adversarial_stress_test(loaded, X_emb, y3, group_ids)

    with open(REPORT_OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\n[REPORT] Saved full benchmark + OOD metrics to {REPORT_OUT_JSON}")


if __name__ == "__main__":
    main()