"""
Deterministic Leave-One-Cue-Out (LOCO) Corpus Collision & Hubness Auditor (Block 1).

Measures exact O(N^2) pairwise retrieval across all clinical `.md` cues under 4 retrievers:
  1. `dense_minilm`    : Frozen ONNXMiniLM_L6_V2 cosine similarity
  2. `bm25_lexical`    : Pure-NumPy Okapi BM25 (k1=1.5, b=0.75, stopword-filtered)
  3. `hybrid_linear`   : 0.70 * dense + 0.30 * row-max-normalized BM25
  4. `hybrid_rrf`      : Reciprocal Rank Fusion (k=60) over Dense + BM25 rankings

Outputs:
  - Apples-to-apples Condition Recall@1/@3/@5 & Severity Recall@1 across all 4 retrievers
  - Top-12 worst "Thief / Hub" conditions (with all their cues printed for surgical cleanup)
  - Top-15 worst CRITICAL cues hijacked by ADVISORY docs (diagnosing missed emergencies)

Usage:
  python main_board/scripts/audit_corpus_collisions.py
"""

from collections import Counter, defaultdict
import glob
import math
import os
import re
import sys
from typing import Dict, List, Tuple
import numpy as np

MAIN_BOARD_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if MAIN_BOARD_DIR not in sys.path:
    sys.path.insert(0, MAIN_BOARD_DIR)

from ai.medical_rag import get_shared_onnx_embedder
from scripts.generate_hard_negatives_gemini import extract_cues_from_md

CORPUS_DIR = os.path.join(MAIN_BOARD_DIR, "data", "rag_corpus")

STOPWORDS = frozenset({
    "i", "me", "my", "myself", "i'm", "im", "i've", "ive", "i'd", "i'll",
    "you", "your", "we", "our", "the", "a", "an", "and", "or", "but", "if",
    "is", "am", "are", "was", "were", "be", "been", "being", "have", "has",
    "had", "do", "does", "did", "to", "of", "in", "on", "at", "by", "for",
    "with", "about", "into", "from", "as", "that", "this", "it", "its", "it's",
    "so", "just", "very", "really", "all", "like", "right", "now", "here",
    "there", "out", "up", "down", "over", "feel", "feels", "feeling", "got",
    "get", "getting", "robot", "please", "help", "can", "could", "would",
})


def normalize_for_dense(text: str) -> str:
    cleaned = re.sub(r'[!"?,.;:()\[\]{}“”]+', " ", text or "")
    return re.sub(r"\s+", " ", cleaned).strip().lower()


def tokenize_for_bm25(text: str) -> List[str]:
    tokens = re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)?", (text or "").lower())
    return [t for t in tokens if len(t) > 1 and t not in STOPWORDS]


def embed_normalized(texts: List[str], batch_size: int = 128) -> np.ndarray:
    ef = get_shared_onnx_embedder()
    chunks: List[np.ndarray] = []
    for i in range(0, len(texts), batch_size):
        raw = np.asarray(ef(texts[i : i + batch_size]), dtype=np.float32)
        if raw.ndim == 1:
            raw = raw[None, :]
        norms = np.maximum(np.linalg.norm(raw, axis=1, keepdims=True), 1e-12)
        chunks.append(raw / norms)
    return np.vstack(chunks)


def build_bm25_similarity_matrix(
    raw_texts: List[str],
    k1: float = 1.5,
    b: float = 0.75,
) -> np.ndarray:
    """Computes exact off-diagonal N x N Okapi BM25 similarity matrix in pure NumPy."""
    n_docs = len(raw_texts)
    tokenized = [tokenize_for_bm25(t) for t in raw_texts]

    vocab: Dict[str, int] = {}
    df_counts: Counter = Counter()
    for toks in tokenized:
        for t in set(toks):
            if t not in vocab:
                vocab[t] = len(vocab)
            df_counts[t] += 1

    v_size = len(vocab)
    lengths = np.array([len(t) for t in tokenized], dtype=np.float32)
    avgdl = float(np.mean(lengths)) if n_docs > 0 else 1.0
    avgdl = max(avgdl, 1.0)

    idf = np.zeros(v_size, dtype=np.float32)
    for tok, idx in vocab.items():
        df = df_counts[tok]
        idf[idx] = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))

    W_doc = np.zeros((n_docs, v_size), dtype=np.float32)
    Q_bin = np.zeros((n_docs, v_size), dtype=np.float32)

    for i, toks in enumerate(tokenized):
        if not toks:
            continue
        tf = Counter(toks)
        denom_base = k1 * (1.0 - b + b * (lengths[i] / avgdl))
        for tok, freq in tf.items():
            j = vocab[tok]
            W_doc[i, j] = idf[j] * ((freq * (k1 + 1.0)) / (freq + denom_base))
            Q_bin[i, j] = 1.0

    S_bm25 = Q_bin @ W_doc.T
    # Zero out self-match BEFORE any downstream normalization so diagonal never distorts scaling
    np.fill_diagonal(S_bm25, 0.0)
    return S_bm25


def build_rrf_matrix(S_dense: np.ndarray, S_bm25: np.ndarray, k: int = 60) -> np.ndarray:
    """Computes Reciprocal Rank Fusion over off-diagonal Dense and BM25 rankings."""
    n = S_dense.shape[0]
    S_d = S_dense.copy()
    S_b = S_bm25.copy()
    np.fill_diagonal(S_d, -1e9)
    np.fill_diagonal(S_b, -1e9)

    order_d = np.argsort(-S_d, axis=1)
    order_b = np.argsort(-S_b, axis=1)

    ranks_d = np.empty_like(order_d)
    ranks_b = np.empty_like(order_b)
    rows = np.arange(n)[:, None]
    pos = np.arange(1, n + 1)[None, :]
    ranks_d[rows, order_d] = pos
    ranks_b[rows, order_b] = pos

    rrf = (1.0 / (k + ranks_d.astype(np.float32))) + (1.0 / (k + ranks_b.astype(np.float32)))
    np.fill_diagonal(rrf, -1e9)
    return rrf


def evaluate_loco_matrix(
    score_mat: np.ndarray,
    cond_ids: List[str],
    severities: List[str],
    raw_cues: List[str],
) -> Dict[str, object]:
    """Leave-One-Cue-Out parent-document retrieval evaluation."""
    n = len(cond_ids)
    r1 = r3 = r5 = 0
    crit_total = crit_sev_ok = 0
    adv_total = adv_sev_ok = 0

    cond_total_cues: Counter = Counter(cond_ids)
    cond_self_r1: Counter = Counter()
    theft_total: Counter = Counter()
    theft_cross_sev: Counter = Counter()
    theft_examples: Dict[str, List[Tuple[str, str, str, float, str]]] = defaultdict(list)
    crit_stolen_by_adv: List[Tuple[float, str, str, str, str]] = []

    for i in range(n):
        row = score_mat[i].copy()
        row[i] = -1e9
        order = np.argsort(-row)

        # Collapse child cues -> top-5 unique parent conditions (exact ChromaDB multi-vector behavior)
        top_conds: List[str] = []
        top_sevs: List[str] = []
        top_best_child: List[int] = []
        seen = set()
        for j in order:
            cid = cond_ids[j]
            if cid not in seen:
                seen.add(cid)
                top_conds.append(cid)
                top_sevs.append(severities[j])
                top_best_child.append(int(j))
                if len(top_conds) == 5:
                    break

        true_cid = cond_ids[i]
        true_sev = severities[i]
        pred_cid = top_conds[0]
        pred_sev = top_sevs[0]
        pred_child_idx = top_best_child[0]
        pred_score = float(row[pred_child_idx])

        if true_cid == pred_cid:
            r1 += 1
            cond_self_r1[true_cid] += 1
        if true_cid in top_conds[:3]:
            r3 += 1
        if true_cid in top_conds[:5]:
            r5 += 1

        if true_sev == "CRITICAL":
            crit_total += 1
            if pred_sev == "CRITICAL":
                crit_sev_ok += 1
            else:
                crit_stolen_by_adv.append(
                    (pred_score, true_cid, raw_cues[i], pred_cid, raw_cues[pred_child_idx])
                )
        else:
            adv_total += 1
            if pred_sev == "ADVISORY":
                adv_sev_ok += 1

        if pred_cid != true_cid:
            theft_total[pred_cid] += 1
            if pred_sev != true_sev:
                theft_cross_sev[pred_cid] += 1
            theft_examples[pred_cid].append(
                (true_cid, true_sev, raw_cues[i], pred_score, raw_cues[pred_child_idx])
            )

    return {
        "n": n,
        "cond_r1": r1 / max(1, n),
        "cond_r3": r3 / max(1, n),
        "cond_r5": r5 / max(1, n),
        "crit_sev_r1": crit_sev_ok / max(1, crit_total),
        "crit_stolen_count": crit_total - crit_sev_ok,
        "adv_sev_r1": adv_sev_ok / max(1, adv_total),
        "adv_hijacked_count": adv_total - adv_sev_ok,
        "cond_total_cues": cond_total_cues,
        "cond_self_r1": cond_self_r1,
        "theft_total": theft_total,
        "theft_cross_sev": theft_cross_sev,
        "theft_examples": theft_examples,
        "crit_stolen_by_adv": sorted(crit_stolen_by_adv, key=lambda x: -x[0]),
    }


def main() -> None:
    md_files = sorted(glob.glob(os.path.join(CORPUS_DIR, "*.md")))
    if not md_files:
        print(f"No .md files found in {CORPUS_DIR}")
        sys.exit(1)

    raw_cues: List[str] = []
    norm_cues: List[str] = []
    cond_ids: List[str] = []
    severities: List[str] = []
    cond_to_cues: Dict[str, List[str]] = {}
    cond_to_sev: Dict[str, str] = {}
    skipped_info = 0

    for fpath in md_files:
        with open(fpath, "r", encoding="utf-8") as f:
            raw_md = f.read()
        cid, _, sev, _, cues = extract_cues_from_md(raw_md)
        if sev == "INFO":
            skipped_info += 1
            continue
        cond_to_cues[cid] = list(cues)
        cond_to_sev[cid] = sev
        for cue in cues:
            norm = normalize_for_dense(cue)
            if len(norm.split()) >= 3:
                raw_cues.append(cue)
                norm_cues.append(norm)
                cond_ids.append(cid)
                severities.append(sev)

    print(
        f"Auditing {len(raw_cues)} clinical cues across {len(cond_to_cues)} conditions "
        f"(skipped {skipped_info} INFO companion files)."
    )

    X_dense = embed_normalized(norm_cues)
    S_dense = X_dense @ X_dense.T
    np.fill_diagonal(S_dense, -1.0)

    S_bm25 = build_bm25_similarity_matrix(raw_cues)
    row_max = np.maximum(np.max(S_bm25, axis=1, keepdims=True), 1e-6)
    S_bm25_norm = S_bm25 / row_max
    S_hybrid_lin = 0.70 * S_dense + 0.30 * S_bm25_norm
    np.fill_diagonal(S_hybrid_lin, -1.0)

    S_hybrid_rrf = build_rrf_matrix(S_dense, S_bm25, k=60)

    retrievers = [
        ("dense_minilm", S_dense),
        ("bm25_lexical", S_bm25),
        ("hybrid_linear", S_hybrid_lin),
        ("hybrid_rrf", S_hybrid_rrf),
    ]

    print("\n=== LEAVE-ONE-CUE-OUT (LOCO) RETRIEVAL BENCHMARK (All 145 Clinical Conditions) ===")
    print(
        f"  {'Retriever':14s} | {'Cond R@1':>8s} | {'Cond R@3':>8s} | {'Cond R@5':>8s} | "
        f"{'CRIT Sev R@1':>12s} (missed) | {'ADV Sev R@1':>11s} (hijacked)"
    )
    print("  " + "-" * 92)

    results = {}
    for name, mat in retrievers:
        res = evaluate_loco_matrix(mat, cond_ids, severities, raw_cues)
        results[name] = res
        print(
            f"  {name:14s} | {res['cond_r1']*100:7.1f}% | {res['cond_r3']*100:7.1f}% | "
            f"{res['cond_r5']*100:7.1f}% | {res['crit_sev_r1']*100:11.1f}% ({res['crit_stolen_count']:2d})   | "
            f"{res['adv_sev_r1']*100:10.1f}% ({res['adv_hijacked_count']:2d})"
        )

    # Use Hybrid Linear (best representation of production Stage-2) to report worst hubs
    focus = results["hybrid_linear"]
    theft_total: Counter = focus["theft_total"]
    theft_cross_sev: Counter = focus["theft_cross_sev"]
    cond_self_r1: Counter = focus["cond_self_r1"]
    cond_total_cues: Counter = focus["cond_total_cues"]
    theft_examples = focus["theft_examples"]

    # Rank hubs prioritizing cross-severity damage first, then total cross-condition thefts
    hub_ranking = sorted(
        theft_total.keys(),
        key=lambda c: (theft_cross_sev[c] * 3 + theft_total[c], theft_cross_sev[c]),
        reverse=True,
    )

    print("\n=== TOP 12 WORST HUB / THIEF CONDITIONS (Under `hybrid_linear`) ===")
    for rank, cid in enumerate(hub_ranking[:12], start=1):
        sev = cond_to_sev[cid]
        own_ok = cond_self_r1[cid]
        own_tot = cond_total_cues[cid]
        print(
            f"\n#{rank:02d} {cid} [{sev}] | "
            f"Cross-Sev Thefts={theft_cross_sev[cid]} | Total Thefts={theft_total[cid]} | "
            f"Self-Cohesion R@1={own_ok}/{own_tot}"
        )
        print("  Own Cues:")
        for c in cond_to_cues[cid]:
            print(f"    - {c}")
        print("  Sample Stolen Queries (top 3):")
        ex_sorted = sorted(theft_examples[cid], key=lambda x: -x[3])[:3]
        for victim_cid, victim_sev, victim_cue, sc, winning_cue in ex_sorted:
            flag = " [SEV FLIP!]" if victim_sev != sev else ""
            print(f"    * Stole from {victim_cid} [{victim_sev}]{flag} (score={sc:.2f})")
            print(f"      Query : \"{victim_cue}\"")
            print(f"      Matched: \"{winning_cue}\"")

    print("\n=== TOP 15 WORST CRITICAL CUES STOLEN BY ADVISORY DOCS (`hybrid_linear`) ===")
    for idx, (sc, true_cid, q_cue, thief_cid, thief_cue) in enumerate(focus["crit_stolen_by_adv"][:15], start=1):
        print(f"  {idx:02d}. {true_cid} -> stolen by {thief_cid} (score={sc:.2f})")
        print(f"      CRIT Query : \"{q_cue}\"")
        print(f"      ADV  Winner: \"{thief_cue}\"")


if __name__ == "__main__":
    main()