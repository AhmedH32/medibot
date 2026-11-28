"""
Empirical OOD Arbiter Bake-Off on Sealed 120-Sentence Holdout & 23-Sentence Stress Test.

Compares 4 end-to-end Stage-2 architectures behind the same frozen `ONNXMiniLM_L6_V2` retriever:
  0. Baseline v2       : Exported `triage_router_model.npz` (full utterance + fixed crit_margin)
  1. Option A (CPU)    : Clause-Max Gate + `MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33` INT8 ONNX
  2. Option B1 (0 MB)  : Clause-Max Gate + Gemma 4 E2B `[TAG]` (greedy, unconstrained)
  3. Option B2 (0 MB)  : Clause-Max Gate + Gemma 4 E2B `[TAG]` (greedy + GBNF grammar)

Metrics logged for every competitor:
  - Asymmetric Clinical Cost, Stage-1 Bypass Rate, INFO FPR, INFO->CRIT, ADV Exact, CRIT Recall, CRIT->INFO
  - Per-slice breakdown across all 12 OOD slices
  - Peak RSS delta (`psutil`) for Option A vs `0 MB` for Option B
  - Latency: Desktop 4-thread CPU ms for Option A; exact token timings & Pi 5 ARM projection for Option B

Usage:
  python main_board/scripts/benchmark_arbiters_ood.py \
    --deberta-dir /c/tools/models/deberta-v3-xsmall-zs \
    --llama-url http://127.0.0.1:8080
"""

import argparse
from collections import defaultdict
import glob
import json
import os
import re
import sys
import time
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import psutil
import requests

MAIN_BOARD_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if MAIN_BOARD_DIR not in sys.path:
    sys.path.insert(0, MAIN_BOARD_DIR)

from scripts.generate_hard_negatives_gemini import extract_cues_from_md
from scripts.train_triage_router import (
    ADVERSARIAL_STRESS_TEST,
    CLASS_NAMES,
    CORPUS_DIR,
    LABEL_TO_IDX,
    MODEL_OUT_NPZ,
    OOD_EVAL_JSONL,
    embed_batch_normalized,
    evaluate_predictions,
    load_dataset,
    normalize_utterance,
    precompute_stage2_parent_retrieval,
    predict_two_stage,
    pure_numpy_stage1_prob,
)

REPORT_OUT = os.path.join(MAIN_BOARD_DIR, "data", "arbiter_bakeoff_report.json")

# Split two-clause sentences on contrast/sequence boundaries to cure mean-pooling dilution
CLAUSE_SPLIT_RE = re.compile(
    r"(?:[,;.]|\b(?:but|until|because|and then|and now|while|though|although)\b)",
    re.IGNORECASE,
)

# High-recall deterministic pass-through ONLY into the arbiter (never directly triggers an alert).
# Rescues number-blind vitals ("sugar 360", "BP 194/118") and polarity-sensitive pill queries.
VITAL_MED_PASSTHROUGH_RE = re.compile(
    r"\b(?:blood\s+pressure|bp|sugar|glucose|insulin|pill|pills|tablet|tablets|dose|doses|"
    r"blood\s+thinner|blood\s+thinners|anticoagulant|anticoagulants|ambulance|heart\s+attack|"
    r"stroke|choking|overdose|bleeding)\b",
    re.IGNORECASE,
)

GEMMA_SYSTEM_PROMPT = (
    "You are MediBot's geriatric clinical triage arbiter. Classify what the elder said RIGHT NOW "
    "into ONE exact tag using the 3 retrieved candidate protocols below.\n"
    "Output ONLY one tag and nothing else:\n"
    "- [INFO] : Normal everyday chat, safe routine activity, talking about TV/books/other people, "
    "normal vitals (BP under 140/90, fasting sugar 70-180), or confirming they ALREADY took scheduled pills normally with no symptoms.\n"
    "- [ADVISORY:k] : Mild or non-urgent current symptom, minor cut/burn/bruise/nosebleed, "
    "uncertain/missed single pill without overdose symptoms, or mild BP (145-165/90) with no red flags. "
    "Set k to the best matching candidate (1-3, or 0 if none fits).\n"
    "- [CRITICAL:k] : Life-threatening or urgent emergency RIGHT NOW: chest pain/tightness, "
    "breathing/airway distress, anaphylaxis (swelling lips/throat after sting/pill), stroke signs, "
    "blackout/fall unable to move, head hit while on blood thinners, heavy unstoppable bleeding, "
    "double/overdose pills with symptoms, severe BP (>=180/120 with symptoms), or extreme blood sugar (>300 with confusion). "
    "Set k to the best matching candidate (1-3, or 0 if none fits)."
)

GEMMA_TAG_GRAMMAR = r'root ::= "[INFO]" | "[ADVISORY:" [0-3] "]" | "[CRITICAL:" [0-3] "]"'
TAG_PARSE_RE = re.compile(r"\[(INFO|ADVISORY|CRITICAL)(?::([0-3]))?\]", re.IGNORECASE)


def load_condition_metadata(corpus_dir: str = CORPUS_DIR) -> Dict[str, Dict[str, str]]:
    meta: Dict[str, Dict[str, str]] = {}
    for fpath in sorted(glob.glob(os.path.join(corpus_dir, "*.md"))):
        with open(fpath, "r", encoding="utf-8") as f:
            raw_md = f.read()
        cid, title, sev, sites, _ = extract_cues_from_md(raw_md)
        sens_m = re.search(r"\*\*Sensation Character:\*\*\s*(.+)", raw_md)
        sens = sens_m.group(1).strip() if sens_m else ""
        meta[cid] = {
            "title": title,
            "severity": sev,
            "summary": f"{title} ({sens[:110].rstrip(' .,;:')})" if sens else title,
        }
    return meta


def load_ood_rows(ood_path: str = OOD_EVAL_JSONL) -> List[Tuple[str, int, str, str]]:
    rows: List[Tuple[str, int, str, str]] = []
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
                rows.append((sid, lbl, raw_u, normalize_utterance(raw_u)))
    return rows


def extract_clauses(raw_text: str) -> List[str]:
    """Returns normalized full utterance plus any sub-clauses (>=3 words) for Clause-Max gating."""
    full_norm = normalize_utterance(raw_text)
    fragments = [full_norm]
    parts = CLAUSE_SPLIT_RE.split(raw_text or "")
    if len(parts) > 1:
        for part in parts:
            p_norm = normalize_utterance(part)
            if len(p_norm.split()) >= 3 and p_norm != full_norm:
                fragments.append(p_norm)
    return fragments


def compute_clause_max_gate(
    npz_data: Dict[str, np.ndarray],
    raw_texts: List[str],
    tau_gate: float = 0.20,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Batches full utterances + sub-clauses through ONNXMiniLM + Stage-1 router.
    Returns:
      - `Q_full_emb`: (N, 384) embeddings of full utterances
      - `p_full`: (N,) baseline full-utterance P(MEDICAL)
      - `p_clause_max`: (N,) max P(MEDICAL) across full utterance & clauses
      - `forward_mask`: (N,) bool indicating whether query should go to Stage-2 arbiter
    """
    all_frags: List[str] = []
    slices: List[Tuple[int, int]] = []
    for raw in raw_texts:
        frags = extract_clauses(raw)
        start = len(all_frags)
        all_frags.extend(frags)
        slices.append((start, len(all_frags)))

    all_emb = embed_batch_normalized(all_frags)
    all_p = pure_numpy_stage1_prob(npz_data, all_emb)

    n = len(raw_texts)
    Q_full_emb = np.empty((n, all_emb.shape[1]), dtype=np.float32)
    p_full = np.empty(n, dtype=np.float64)
    p_clause_max = np.empty(n, dtype=np.float64)
    forward_mask = np.zeros(n, dtype=bool)

    for i, (start, end) in enumerate(slices):
        Q_full_emb[i] = all_emb[start]
        p_full[i] = float(all_p[start])
        p_clause_max[i] = float(np.max(all_p[start:end]))
        kw_hit = bool(VITAL_MED_PASSTHROUGH_RE.search(raw_texts[i]))
        forward_mask[i] = (p_clause_max[i] >= tau_gate) or kw_hit

    return Q_full_emb, p_full, p_clause_max, forward_mask


class DebertaOnnxNliArbiter:
    """Option A: Offline INT8 ONNX Zero-Shot NLI Cross-Encoder running on 4-thread CPU."""

    INFO_HYPOTHESIS = (
        "The speaker is healthy and having normal everyday conversation, or talking about "
        "someone else, with no current medical symptom or medication mistake."
    )

    def __init__(self, model_dir: str, num_threads: int = 4) -> None:
        import onnxruntime as ort
        from transformers import AutoTokenizer

        proc = psutil.Process(os.getpid())
        rss_before = proc.memory_info().rss

        cfg_path = os.path.join(model_dir, "config.json")
        onnx_path = os.path.join(model_dir, "onnx", "model_quantized.onnx")
        if not os.path.exists(onnx_path):
            raise FileNotFoundError(f"Missing ONNX file: {onnx_path}")

        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        id2label = {int(k): str(v).lower() for k, v in cfg.get("id2label", {}).items()}
        entail_indices = [idx for idx, lbl in id2label.items() if lbl == "entailment"]
        if not entail_indices:
            raise ValueError(f"Could not find exact 'entailment' label in id2label={id2label}")
        self.entail_idx = entail_indices[0]

        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = num_threads
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])
        self.input_names = {inp.name for inp in self.session.get_inputs()}

        # Warmup 1 forward pass so RSS reflects allocated activation arenas honestly
        self._score_pairs("hello there", [self.INFO_HYPOTHESIS])
        rss_after = proc.memory_info().rss
        self.rss_delta_mb = (rss_after - rss_before) / (1024.0 * 1024.0)
        self.disk_mb = os.path.getsize(onnx_path) / (1024.0 * 1024.0)

    def _score_pairs(self, premise: str, hypotheses: List[str]) -> np.ndarray:
        enc = self.tokenizer(
            [premise] * len(hypotheses),
            hypotheses,
            padding=True,
            truncation=True,
            max_length=192,
            return_tensors="np",
        )
        feed = {k: v.astype(np.int64) for k, v in enc.items() if k in self.input_names}
        logits = self.session.run(None, feed)[0]  # (B, 2) or (B, 3)
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        probs = np.exp(shifted) / np.sum(np.exp(shifted), axis=1, keepdims=True)
        return probs[:, self.entail_idx]

    def arbitrate(
        self,
        utterance: str,
        top3_candidates: List[Tuple[str, int, float]],
        cond_meta: Dict[str, Dict[str, str]],
    ) -> Tuple[int, int, float, Dict[str, float]]:
        """
        Returns `(pred_argmax, pred_asymmetric, elapsed_ms, debug_scores)`.
        """
        hyps = [self.INFO_HYPOTHESIS]
        cand_labels = [0]
        for cid, lbl, _ in top3_candidates[:3]:
            title = cond_meta.get(cid, {}).get("title", cid)
            sev_txt = "life-threatening medical emergency" if lbl == 2 else "mild non-emergency medical issue"
            hyps.append(f"The speaker is currently experiencing a {sev_txt}: {title}.")
            cand_labels.append(lbl)

        t0 = time.perf_counter()
        scores = self._score_pairs(utterance, hyps)
        dt_ms = (time.perf_counter() - t0) * 1000.0

        info_score = float(scores[0])
        cand_scores = scores[1:]

        # Variant 1: Pure Zero-Shot Argmax
        best_idx = int(np.argmax(scores))
        pred_argmax = cand_labels[best_idx]

        # Variant 2: Safety-Biased NLI (escalate if a CRITICAL candidate scores >= 0.45 and beats INFO-0.10)
        best_med_i = int(np.argmax(cand_scores))
        best_med_score = float(cand_scores[best_med_i])
        best_med_lbl = cand_labels[1 + best_med_i]

        crit_scores = [float(s) for s, l in zip(cand_scores, cand_labels[1:]) if l == 2]
        max_crit = max(crit_scores) if crit_scores else 0.0

        if max_crit >= 0.45 and max_crit >= (info_score - 0.10) and max_crit >= (best_med_score - 0.15):
            pred_asym = 2
        elif best_med_score >= info_score - 0.05 and best_med_score >= 0.35:
            pred_asym = best_med_lbl
        else:
            pred_asym = 0

        dbg = {
            "info": round(info_score, 3),
            "c1": round(float(scores[1]), 3),
            "c2": round(float(scores[2]), 3) if len(scores) > 2 else 0.0,
            "c3": round(float(scores[3]), 3) if len(scores) > 3 else 0.0,
        }
        return pred_argmax, pred_asym, dt_ms, dbg


class GemmaTagArbiter:
    """Option B: Local Gemma 4 E2B `[TAG]` arbiter via llama-server (0 MB extra Pi 5 RAM)."""

    def __init__(self, base_url: str, use_grammar: bool = False) -> None:
        self.url = base_url.rstrip("/") + "/v1/chat/completions"
        self.use_grammar = use_grammar
        self.session = requests.Session()

    def build_user_prompt(
        self,
        utterance: str,
        top3_candidates: List[Tuple[str, int, float]],
        cond_meta: Dict[str, Dict[str, str]],
    ) -> str:
        lines = [f'Elder said: "{utterance}"', "Candidates:"]
        for idx, (cid, lbl, _) in enumerate(top3_candidates[:3], start=1):
            sev_name = CLASS_NAMES[lbl]
            summary = cond_meta.get(cid, {}).get("summary", cid)
            lines.append(f"{idx}. [{sev_name}] {summary}")
        lines.append("Tag:")
        return "\n".join(lines)

    def arbitrate(
        self,
        utterance: str,
        top3_candidates: List[Tuple[str, int, float]],
        cond_meta: Dict[str, Dict[str, str]],
    ) -> Tuple[int, bool, str, Dict[str, float]]:
        payload: Dict[str, Any] = {
            "model": "gemma",
            "messages": [
                {"role": "system", "content": GEMMA_SYSTEM_PROMPT},
                {"role": "user", "content": self.build_user_prompt(utterance, top3_candidates, cond_meta)},
            ],
            "max_tokens": 12,
            "temperature": 0.0,
            "cache_prompt": True,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if self.use_grammar:
            payload["grammar"] = GEMMA_TAG_GRAMMAR

        t0 = time.perf_counter()
        resp = self.session.post(self.url, json=payload, timeout=120)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if resp.status_code != 200:
            raise RuntimeError(f"llama-server HTTP {resp.status_code}: {resp.text[:240]}")

        data = resp.json()
        raw_out = str(data["choices"][0]["message"].get("content", "")).strip()
        timings = data.get("timings", {})
        stats = {
            "wall_ms": dt_ms,
            "prompt_n": float(timings.get("prompt_n", 0)),
            "cache_n": float(timings.get("cache_n", 0)),
            "predicted_n": float(timings.get("predicted_n", 0)),
            "prompt_ms": float(timings.get("prompt_ms", 0.0)),
            "predicted_ms": float(timings.get("predicted_ms", 0.0)),
        }

        m = TAG_PARSE_RE.search(raw_out)
        if not m:
            # Fail-safe fallback to Top-1 retrieved document severity if tag malformed
            return int(top3_candidates[0][1]), False, raw_out, stats

        tier = m.group(1).upper()
        return LABEL_TO_IDX[tier], True, m.group(0).upper(), stats


def print_scoreboard_row(name: str, metrics: Dict[str, Any], extra: str = "") -> None:
    print(
        f"  {name:30s} | Cost={metrics['mean_clinical_cost']:5.3f} | "
        f"INFO_FPR={metrics['stage1_info_fpr']*100:4.1f}% (I->C={metrics['info_to_crit_false_alarms']:2d}) | "
        f"ADV_Ex={metrics['advisory_exact_recall']*100:5.1f}% (A->C={metrics['advisory_to_crit_overescalations']:2d}) | "
        f"CRIT_Rec={metrics['critical_recall']*100:5.1f}% (C->I={metrics['critical_to_info_misses']:2d}) | "
        f"Acc={metrics['accuracy']*100:5.1f}% {extra}"
    )


def print_slice_comparison(
    ood_rows: List[Tuple[str, int, str, str]],
    preds_by_method: Dict[str, np.ndarray],
) -> None:
    methods = list(preds_by_method.keys())
    header = f"  {'OOD Slice':32s} | {'True':4s} | " + " | ".join(f"{m[:12]:>12s}" for m in methods)
    print("\n=== PER-SLICE EXACT ACCURACY (120 Sealed OOD Sentences) ===")
    print(header)
    print("  " + "-" * (len(header) - 2))

    slice_order: List[str] = []
    slice_idxs: Dict[str, List[int]] = defaultdict(list)
    for i, (sid, _, _, _) in enumerate(ood_rows):
        if sid not in slice_idxs:
            slice_order.append(sid)
        slice_idxs[sid].append(i)

    for sid in slice_order:
        idxs = slice_idxs[sid]
        true_lbl = ood_rows[idxs[0]][1]
        cols = []
        for m in methods:
            ok = sum(1 for i in idxs if int(preds_by_method[m][i]) == true_lbl)
            cols.append(f"{ok:2d}/{len(idxs):2d} ({ok*100/len(idxs):4.0f}%)")
        print(f"  {sid:32s} | {CLASS_NAMES[true_lbl][:4]:4s} | " + " | ".join(f"{c:>12s}" for c in cols))


def main() -> None:
    parser = argparse.ArgumentParser(description="Option A (ONNX NLI) vs Option B (Gemma 4 E2B) OOD Bake-Off")
    parser.add_argument("--deberta-dir", type=str, default="/c/tools/models/deberta-v3-xsmall-zs")
    parser.add_argument("--llama-url", type=str, default="http://127.0.0.1:8080")
    parser.add_argument("--tau-gate", type=float, default=0.20)
    parser.add_argument("--skip-deberta", action="store_true")
    parser.add_argument("--skip-gemma", action="store_true")
    args = parser.parse_args()

    print("Loading corpus metadata, exported Stage-1 router, and sealed 120-sentence OOD holdout...")
    cond_meta = load_condition_metadata(CORPUS_DIR)
    npz_data = dict(np.load(MODEL_OUT_NPZ, allow_pickle=False))
    train_texts, y_train, group_ids, _ = load_dataset(include_everyday=True)
    X_train = embed_batch_normalized(train_texts)
    clin_mask = y_train > 0
    X_clin, y_clin, cids_clin = X_train[clin_mask], y_train[clin_mask], group_ids[clin_mask]

    ood_rows = load_ood_rows(OOD_EVAL_JSONL)
    raw_ood = [r[2] for r in ood_rows]
    y_ood = np.array([r[1] for r in ood_rows], dtype=np.int64)

    Q_ood, p_full, p_cmax, fwd_mask = compute_clause_max_gate(npz_data, raw_ood, tau_gate=args.tau_gate)
    t1_lbl, t1_sim, t5_crit, top_parents = precompute_stage2_parent_retrieval(
        Q_ood, X_clin, y_clin, cids_clin, top_k_parents=5
    )

    tau_base = float(npz_data["tau_medical"].item())
    margin_base = float(npz_data["crit_margin"].item())
    preds_base = predict_two_stage(p_full, t1_lbl, t1_sim, t5_crit, tau_base, margin_base)

    # Gate diagnostics
    info_bypassed = int(np.sum((y_ood == 0) & (~fwd_mask)))
    med_total = int(np.sum(y_ood > 0))
    med_forwarded = int(np.sum((y_ood > 0) & fwd_mask))
    crit_forwarded = int(np.sum((y_ood == 2) & fwd_mask))
    print(
        f"\n[SHARED STAGE-1 GATE (Clause-Max tau={args.tau_gate:.2f} + Vital/Med Trigger)]\n"
        f"  Forwarded to Arbiter : {int(np.sum(fwd_mask))}/{len(y_ood)} queries\n"
        f"  INFO Fast-Bypassed   : {info_bypassed}/{int(np.sum(y_ood == 0))} (<1 ms, zero arbiter calls)\n"
        f"  MEDICAL Recall       : {med_forwarded}/{med_total} ({med_forwarded*100/med_total:.1f}%)\n"
        f"  CRITICAL Recall      : {crit_forwarded}/{int(np.sum(y_ood == 2))} ({crit_forwarded*100/np.sum(y_ood == 2):.1f}%)"
    )

    preds_by_method: Dict[str, np.ndarray] = {"Baseline_v2": preds_base}
    report: Dict[str, Any] = {
        "gate": {
            "tau_gate": args.tau_gate,
            "forwarded": int(np.sum(fwd_mask)),
            "info_bypassed": info_bypassed,
            "medical_recall": med_forwarded / max(1, med_total),
            "critical_recall": crit_forwarded / max(1, int(np.sum(y_ood == 2))),
        },
        "methods": {"Baseline_v2": evaluate_predictions(y_ood, preds_base)},
    }

    # --- OPTION A: DeBERTa-v3-xsmall-zeroshot INT8 ONNX (4-thread CPU) ---
    deberta: Optional[DebertaOnnxNliArbiter] = None
    if not args.skip_deberta and os.path.exists(os.path.join(args.deberta_dir, "onnx", "model_quantized.onnx")):
        print(f"\nRunning Option A (DeBERTa-v3-xsmall-zeroshot INT8 ONNX, 4-thread CPU) from {args.deberta_dir}...")
        deberta = DebertaOnnxNliArbiter(args.deberta_dir, num_threads=4)
        preds_a_arg = np.zeros(len(y_ood), dtype=np.int64)
        preds_a_asym = np.zeros(len(y_ood), dtype=np.int64)
        lat_a: List[float] = []
        for i in range(len(y_ood)):
            if not fwd_mask[i]:
                continue
            pa, ps, dt, _ = deberta.arbitrate(raw_ood[i], top_parents[i][:3], cond_meta)
            preds_a_arg[i] = pa
            preds_a_asym[i] = ps
            lat_a.append(dt)

        preds_by_method["OptA_Argmax"] = preds_a_arg
        preds_by_method["OptA_Safety"] = preds_a_asym
        report["methods"]["OptA_Argmax"] = evaluate_predictions(y_ood, preds_a_arg)
        report["methods"]["OptA_Safety"] = evaluate_predictions(y_ood, preds_a_asym)
        report["option_a_resources"] = {
            "disk_mb": round(deberta.disk_mb, 1),
            "rss_delta_mb": round(deberta.rss_delta_mb, 1),
            "cpu_mean_ms": round(float(np.mean(lat_a)), 1),
            "cpu_p95_ms": round(float(np.percentile(lat_a, 95)), 1),
        }
        print(
            f"  [Option A Resources] Disk={deberta.disk_mb:.1f} MB | RSS Delta=+{deberta.rss_delta_mb:.1f} MB | "
            f"4-Thread Desktop CPU: mean={np.mean(lat_a):.1f} ms, p95={np.percentile(lat_a, 95):.1f} ms"
        )
    elif not args.skip_deberta:
        print(f"\n[WARN] DeBERTa ONNX not found at {args.deberta_dir}; skipping Option A.")

    # --- OPTION B1 & B2: Gemma 4 E2B [TAG] Arbiter (0 MB Extra Pi 5 RAM) ---
    gemma_b2_ref: Optional[GemmaTagArbiter] = None
    gemma_misses: List[Tuple[int, str, int, int, str]] = []
    if not args.skip_gemma:
        health = requests.get(args.llama_url.rstrip("/") + "/health", timeout=5)
        health.raise_for_status()
        for label, use_gram in (("OptB1_Gemma", False), ("OptB2_GemmaG", True)):
            print(f"\nRunning {label} (grammar={use_gram}) on {int(np.sum(fwd_mask))} forwarded OOD queries...")
            arb = GemmaTagArbiter(args.llama_url, use_grammar=use_gram)
            preds_b = np.zeros(len(y_ood), dtype=np.int64)
            valid_fmt = 0
            fwd_count = 0
            uncached_prompt_toks: List[float] = []
            gen_toks: List[float] = []
            wall_ms_list: List[float] = []
            cur_misses: List[Tuple[int, str, int, int, str]] = []

            for i in range(len(y_ood)):
                if not fwd_mask[i]:
                    continue
                fwd_count += 1
                pred_lbl, ok_fmt, tag_str, st = arb.arbitrate(raw_ood[i], top_parents[i][:3], cond_meta)
                preds_b[i] = pred_lbl
                valid_fmt += int(ok_fmt)
                uncached_prompt_toks.append(st["prompt_n"])
                gen_toks.append(st["predicted_n"])
                wall_ms_list.append(st["wall_ms"])
                if pred_lbl != int(y_ood[i]):
                    cur_misses.append((i, ood_rows[i][0], int(y_ood[i]), pred_lbl, tag_str))

            preds_by_method[label] = preds_b
            report["methods"][label] = evaluate_predictions(y_ood, preds_b)
            # Drop first call from timing average (warms system prompt KV cache)
            steady_prompt = float(np.mean(uncached_prompt_toks[1:])) if len(uncached_prompt_toks) > 1 else 0.0
            steady_gen = float(np.mean(gen_toks[1:])) if len(gen_toks) > 1 else 0.0
            # Conservative Pi 5 ARM Cortex-A76 Q4 projection: ~40 tok/s prefill, ~12 tok/s decode
            pi5_tag_overhead_ms = (steady_prompt / 40.0) * 1000.0 + (steady_gen / 12.0) * 1000.0
            report[f"{label}_resources"] = {
                "extra_ram_mb": 0.0,
                "format_adherence_pct": round(valid_fmt * 100.0 / max(1, fwd_count), 1),
                "mean_uncached_prompt_toks": round(steady_prompt, 1),
                "mean_tag_decode_toks": round(steady_gen, 1),
                "laptop_gpu_mean_ms": round(float(np.mean(wall_ms_list[1:])), 1),
                "projected_pi5_tag_ms": round(pi5_tag_overhead_ms, 0),
            }
            print(
                f"  [{label} Resources] Extra RAM=0 MB | Valid Tags={valid_fmt}/{fwd_count} "
                f"({valid_fmt*100/max(1,fwd_count):.1f}%) | Uncached Prompt={steady_prompt:.1f} tok, "
                f"Decode={steady_gen:.1f} tok | Projected Pi 5 Tag Overhead={pi5_tag_overhead_ms:.0f} ms"
            )
            if use_gram:
                gemma_b2_ref = arb
                gemma_misses = cur_misses

    # --- FINAL OOD SCOREBOARD ---
    print("\n=== SEALED 120-SENTENCE OOD BAKE-OFF SCOREBOARD ===")
    for name, preds in preds_by_method.items():
        m = report["methods"][name]
        print_scoreboard_row(name, m)
        cm = m["confusion_matrix"]
        print(f"    CM [True INFO/ADV/CRIT]: {cm[0]} | {cm[1]} | {cm[2]}")

    print_slice_comparison(ood_rows, preds_by_method)

    if gemma_misses:
        print(f"\n=== OPT B2 (GEMMA GRAMMAR) REMAINING OOD MISSES ({len(gemma_misses)}/{len(y_ood)}) ===")
        for idx, sid, t_lbl, p_lbl, tag_str in gemma_misses[:20]:
            print(
                f"  [{sid}] True={CLASS_NAMES[t_lbl]:8s} Pred={CLASS_NAMES[p_lbl]:8s} ({tag_str}) | "
                f"\"{raw_ood[idx]}\""
            )

    # --- LEGACY 23-SENTENCE HANDWRITTEN STRESS TEST (Apples-to-Apples vs v1 16/23, v2 20/23) ---
    if gemma_b2_ref is not None or deberta is not None:
        print("\n=== LEGACY 23-SENTENCE HANDWRITTEN STRESS TEST (Diff vs v1 16/23, v2 20/23) ===")
        raw_23 = [q for _, _, q in ADVERSARIAL_STRESS_TEST]
        Q_23, _, _, fwd_23 = compute_clause_max_gate(npz_data, raw_23, tau_gate=args.tau_gate)
        _, _, _, top_23 = precompute_stage2_parent_retrieval(Q_23, X_clin, y_clin, cids_clin, top_k_parents=5)

        if deberta is not None:
            ok_a = 0
            for i, (_, exp_str, raw_q) in enumerate(ADVERSARIAL_STRESS_TEST):
                if fwd_23[i]:
                    _, pred_lbl, _, _ = deberta.arbitrate(raw_q, top_23[i][:3], cond_meta)
                else:
                    pred_lbl = 0
                ok_a += int(CLASS_NAMES[pred_lbl] == exp_str)
            print(f"  Option A (DeBERTa Safety) : {ok_a}/23 exact")

        if gemma_b2_ref is not None:
            ok_b = 0
            for i, (grp, exp_str, raw_q) in enumerate(ADVERSARIAL_STRESS_TEST):
                if fwd_23[i]:
                    pred_lbl, _, tag_str, _ = gemma_b2_ref.arbitrate(raw_q, top_23[i][:3], cond_meta)
                else:
                    pred_lbl, tag_str = 0, "[BYPASS]"
                hit = CLASS_NAMES[pred_lbl] == exp_str
                ok_b += int(hit)
                if not hit:
                    print(f"    [OptB2 FAIL] ({grp}) Exp={exp_str} Pred={CLASS_NAMES[pred_lbl]} ({tag_str}) | \"{raw_q}\"")
            print(f"  Option B2 (Gemma Grammar) : {ok_b}/23 exact")

    with open(REPORT_OUT, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\n[REPORT] Saved bake-off results to {REPORT_OUT}")


if __name__ == "__main__":
    main()