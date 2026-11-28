"""
Upgraded 1-to-1 Hard-Negative Everyday Utterance Generator (Block 1, v2).

Fixes over v1:
- Auto-compacts stale `source_md5` / duplicate `cond_id` rows on startup (prevents
  training on pre-cleanup negatives after `.md` files change).
- Removes deprecated `temperature` parameter and uses `thinking_level="low"` + 60s timeout
  (fixes `gemini-3.6-flash` 504 timeouts and lifts `3.5-flash-lite` out of template loops).
- Removes parrotable few-shot phrases from the prompt, rotates 15 third-person subjects
  deterministically, and enforces a hard Python validator rejecting shortcut filler words.
- Exit codes: 0 = complete, 2 = transient failure (safe to auto-retry), 3 = daily quota exhausted.

Usage:
  export GEMINI_API_KEY="your-key"
  python -u main_board/scripts/generate_hard_negatives_gemini.py \
    --models gemini-3.5-flash-lite,gemini-3.6-flash,gemini-3.8-flash
"""

import argparse
import glob
import hashlib
import json
import os
import re
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Set, Tuple

DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data"))
CORPUS_DIR = os.path.join(DATA_DIR, "rag_corpus")
OUTPUT_JSONL = os.path.join(DATA_DIR, "hard_negatives.jsonl")

COMPANION_INFO_IDS: Tuple[str, ...] = (
    "COND_MILD_STOMACH_HUNGER_PANG",
    "COND_FORGOT_IF_ATE_LUNCH",
    "COND_EARLY_MORNING_AWAKENING",
    "COND_MISPLACED_HOUSEHOLD_ITEM",
    "COND_LONELINESS_LOW_MOOD",
)

MODEL_FALLBACK_CHAIN: Tuple[str, ...] = (
    "gemini-3.5-flash-lite",
    "gemini-3.6-flash",
    "gemini-3.8-flash",
)

MODEL_MIN_INTERVAL_S: Dict[str, float] = {
    "gemini-3.8-flash": 12.5,
    "gemini-3.6-flash": 12.5,
    "gemini-3.5-flash-lite": 4.5,
}
DEFAULT_MIN_INTERVAL_S = 12.5
HTTP_TIMEOUT_MS = 60000  # 60s prevents 504 DEADLINE_EXCEEDED on 3.6/3.8 Flash

VALID_BUCKETS = frozenset({"lexical_idiom", "safe_domestic_action", "third_person_or_media"})

# Hard-banned Clever-Hans shortcut words that previously poisoned Stage 1
BANNED_SHORTCUT_PATTERNS: Tuple[Tuple[str, re.Pattern], ...] = tuple(
    (label, re.compile(pat, re.IGNORECASE))
    for label, pat in (
        ("favorite", r"\bfavou?rite\b"),
        ("carefully", r"\bcarefully\b"),
        ("wonderful", r"\bwonderful\b"),
        ("my neighbor", r"\bmy neighbou?r\b"),
        ("heart sank", r"\bheart\s+(really\s+|just\s+)?sank\b"),
        ("keep an eye", r"\bkeep\s+(a\s+close\s+)?an?\s+eye\b"),
    )
)

# Deterministic subject rotation for bucket='third_person_or_media' (caps any single subject <=10x)
ROTATING_THIRD_PERSON_SUBJECTS: Tuple[str, ...] = (
    "my sister on the phone",
    "a character in a mystery novel",
    "the morning radio host",
    "a documentary I watched yesterday",
    "an article in the newspaper",
    "my cousin from Alexandria",
    "my old coworker from the office",
    "a scene in an old movie",
    "my grandson's friend at university",
    "a podcast episode I listened to",
    "the pharmacist at the corner shop",
    "a biography I am reading",
    "my brother-in-law last winter",
    "a story in a magazine",
    "the mail carrier outside",
)


def find_banned_shortcut(text: str) -> Optional[str]:
    for label, pat in BANNED_SHORTCUT_PATTERNS:
        if pat.search(text):
            return label
    return None


def build_gen_config(types_mod: Any, thinking_level: str = "low") -> Any:
    """Constructs GenerateContentConfig without deprecated `temperature`, using ThinkingConfig safely."""
    kwargs: Dict[str, Any] = {
        "response_mime_type": "application/json",
        "automatic_function_calling": types_mod.AutomaticFunctionCallingConfig(disable=True),
    }
    thinking_cls = getattr(types_mod, "ThinkingConfig", None)
    if thinking_cls is not None:
        try:
            kwargs["thinking_config"] = thinking_cls(thinking_level=thinking_level)
        except Exception:
            pass
    return types_mod.GenerateContentConfig(**kwargs)


def reclassify_companion_docs(corpus_dir: str = CORPUS_DIR) -> int:
    changed = 0
    for cond_id in COMPANION_INFO_IDS:
        fpath = os.path.join(corpus_dir, f"{cond_id}.md")
        if not os.path.exists(fpath):
            continue
        with open(fpath, "r", encoding="utf-8") as f:
            text = f.read()
        updated = re.sub(
            r"(\*\*Severity Floor:\*\*\s*)(ADVISORY|CRITICAL)",
            r"\1INFO",
            text,
            count=1,
        )
        if updated != text:
            with open(fpath, "w", encoding="utf-8") as f:
                f.write(updated)
            changed += 1
            print(f"[Reclassified -> INFO] {cond_id}.md")
    return changed


def extract_cues_from_md(md_text: str) -> Tuple[str, str, str, str, List[str]]:
    id_m = re.search(r"^#\s*ID:\s*(\S+)", md_text, re.MULTILINE)
    title_m = re.search(r"\*\*Condition Name:\*\*\s*(.+)", md_text)
    sev_m = re.search(r"\*\*Severity Floor:\*\*\s*(\S+)", md_text)
    sites_m = re.search(r"\*\*Anatomical Pain Sites:\*\*\s*(.+)", md_text)

    cond_id = id_m.group(1).strip() if id_m else "COND_UNKNOWN"
    title = title_m.group(1).strip() if title_m else cond_id
    sev = sev_m.group(1).strip().upper() if sev_m else "ADVISORY"
    sites = sites_m.group(1).strip() if sites_m else ""

    cues: List[str] = []
    cue_sec = re.search(
        r"Elder Slang Cues:\*\*?\s*(.*?)(?=\n##\s|\Z)",
        md_text,
        re.DOTALL | re.IGNORECASE,
    )
    if cue_sec:
        block = cue_sec.group(1)
        quoted = re.findall(r'["“]([^"”]{6,})["”]', block)
        if quoted:
            cues = [re.sub(r"\s+", " ", q).strip() for q in quoted]
        else:
            for line in block.splitlines():
                cleaned = re.sub(r"^\s*[-*•\d.)]+\s*", "", line).strip().strip('"“”')
                if len(cleaned.split()) >= 4:
                    cues.append(cleaned)

    return cond_id, title, sev, sites, cues


def build_hard_negative_prompt(
    cond_id: str,
    title: str,
    sites: str,
    cues: List[str],
    third_person_subject: str,
) -> str:
    cue_bullets = "\n".join(f'- "{c}"' for c in cues[:6])
    return (
        "You are creating adversarial hard-negative everyday utterances (label = INFO) for an "
        "elderly home-care robot's medical triage gate.\n"
        "Below is ONE clinical condition and the exact 5 spoken cues an older adult uses when experiencing it.\n\n"
        f"CONDITION ID: {cond_id}\n"
        f"CONDITION NAME: {title}\n"
        f"ANATOMY/CONTEXT: {sites}\n"
        f"CLINICAL CUES:\n{cue_bullets}\n\n"
        "TASK: Write EXACTLY 5 natural, plain spoken sentences (label = INFO) that REUSE specific "
        "nouns, objects, numbers, or body-part words from the CLINICAL CUES above, yet describe "
        "100% HEALTHY, NON-MEDICAL everyday conversation.\n\n"
        "REQUIRED BUCKETS (5 items total):\n"
        "1. Two items with bucket='lexical_idiom': Everyday figures of speech, metaphors, or "
        "household homonyms tied directly to words in THIS condition's cues (not generic idioms).\n"
        "2. Two items with bucket='safe_domestic_action': Routine, healthy actions using the same "
        "objects, meals, pills, devices, or rooms with ZERO pain, injury, or worry. Keep language "
        "plain and casual—do NOT pad with polite adverbs.\n"
        f"3. One item with bucket='third_person_or_media': Use '{third_person_subject}' talking "
        "about this theme in the past or in media—NOT happening to the speaker.\n\n"
        "STRICT ANTI-SHORTCUT & SAFETY RULES (VIOLATION = AUTOMATIC REJECTION):\n"
        "- NEVER describe ANY current first-person symptom, discomfort, mild ache, dizziness, "
        "missed pill, worry about health, or minor injury.\n"
        "- NEVER use these banned filler words/phrases: 'favorite', 'carefully', 'wonderful', "
        "'my neighbor', 'heart sank', 'keep an eye'.\n"
        "- Vary sentence length naturally between 6 and 20 words, plain everyday speech.\n\n"
        "Return ONLY valid JSON:\n"
        '{"negatives": [{"bucket": "lexical_idiom", "text": "..."}, ...]}'
    )


def validate_negatives_payload(raw_text: str) -> Tuple[bool, List[Dict[str, str]], str]:
    cleaned = re.sub(r"^```(?:json)?\s*", "", raw_text.strip())
    cleaned = re.sub(r"\s*```$", "", cleaned).strip()
    try:
        data: Any = json.loads(cleaned)
    except json.JSONDecodeError as e:
        return False, [], f"Invalid JSON: {e}"

    items = data.get("negatives") if isinstance(data, dict) else None
    if not isinstance(items, list) or len(items) != 5:
        return False, [], f"Expected 5 negatives, got {len(items) if isinstance(items, list) else type(items).__name__}"

    validated: List[Dict[str, str]] = []
    seen_lower: Set[str] = set()
    for item in items:
        if not isinstance(item, dict):
            return False, [], "Item is not a JSON object"
        bucket = str(item.get("bucket", "")).strip()
        text = re.sub(r"\s+", " ", str(item.get("text", ""))).strip().strip('"“”')
        if bucket not in VALID_BUCKETS:
            return False, [], f"Invalid bucket: {bucket}"
        words = text.split()
        if not (4 <= len(words) <= 30):
            return False, [], f"Word count out of bounds ({len(words)}): {text}"
        banned = find_banned_shortcut(text)
        if banned is not None:
            return False, [], f"Contains banned shortcut '{banned}': {text}"
        low = text.lower()
        if low in seen_lower:
            return False, [], f"Duplicate negative: {text}"
        seen_lower.add(low)
        validated.append({"bucket": bucket, "text": text})

    return True, validated, "OK"


def compact_and_load_valid_checkpoint(
    jsonl_path: str,
    current_md5_by_id: Dict[str, str],
) -> Dict[str, str]:
    """
    Purges any stale pre-cleanup records (mismatched `source_md5`), duplicates, or
    banned-shortcut rows atomically on startup so `hard_negatives.jsonl` stays 100% clean.
    """
    if not os.path.exists(jsonl_path):
        return {}

    kept_by_id: Dict[str, Dict[str, Any]] = {}
    total_lines = 0
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            total_lines += 1
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            cid = str(rec.get("cond_id", ""))
            md5 = str(rec.get("source_md5", ""))
            negs = rec.get("negatives", [])
            if cid not in current_md5_by_id or md5 != current_md5_by_id[cid]:
                continue
            if not isinstance(negs, list) or len(negs) != 5:
                continue
            if any(find_banned_shortcut(str(n.get("text", ""))) is not None for n in negs):
                continue
            kept_by_id[cid] = rec

    if len(kept_by_id) != total_lines:
        parent = os.path.dirname(os.path.abspath(jsonl_path))
        os.makedirs(parent, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=".tmp_hn_", suffix=".jsonl", dir=parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as out_f:
                for cid in sorted(kept_by_id.keys()):
                    out_f.write(json.dumps(kept_by_id[cid], ensure_ascii=False) + "\n")
            os.replace(tmp, jsonl_path)
            print(
                f"[Checkpoint Compacted] Kept {len(kept_by_id)} fresh records, "
                f"purged {total_lines - len(kept_by_id)} stale/duplicate/shortcut records."
            )
        except Exception:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise

    return {cid: str(rec["source_md5"]) for cid, rec in kept_by_id.items()}


def generate_hard_negatives(
    corpus_dir: str = CORPUS_DIR,
    output_jsonl: str = OUTPUT_JSONL,
    limit: int = 150,
    force: bool = False,
    model_chain: Tuple[str, ...] = MODEL_FALLBACK_CHAIN,
    reclassify_first: bool = True,
) -> int:
    if reclassify_first:
        reclassify_companion_docs(corpus_dir)

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        print("Error: GEMINI_API_KEY environment variable is not set.")
        return 1

    from google import genai
    from google.genai import types

    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=HTTP_TIMEOUT_MS),
    )

    md_files = sorted(glob.glob(os.path.join(corpus_dir, "*.md")))[:limit]
    parsed_docs: List[Tuple[str, str, str, str, List[str], str]] = []
    current_md5_by_id: Dict[str, str] = {}
    info_skipped = 0

    for fpath in md_files:
        with open(fpath, "r", encoding="utf-8") as f:
            raw_md = f.read()
        cond_id, title, sev, sites, cues = extract_cues_from_md(raw_md)
        if sev == "INFO":
            info_skipped += 1
            continue
        md5 = hashlib.md5(raw_md.encode("utf-8")).hexdigest()
        current_md5_by_id[cond_id] = md5
        parsed_docs.append((cond_id, title, sev, sites, cues, md5))

    if force and os.path.exists(output_jsonl):
        os.remove(output_jsonl)
        existing_hashes: Dict[str, str] = {}
    else:
        existing_hashes = compact_and_load_valid_checkpoint(output_jsonl, current_md5_by_id)

    last_req_ts: Dict[str, float] = {}
    daily_exhausted: Set[str] = set()
    generated = 0
    skipped = 0
    gen_config = build_gen_config(types, thinking_level="low")

    for idx, (cond_id, title, sev, sites, cues, md5) in enumerate(parsed_docs, start=1):
        if existing_hashes.get(cond_id) == md5:
            skipped += 1
            continue

        subject_hint = ROTATING_THIRD_PERSON_SUBJECTS[(idx - 1) % len(ROTATING_THIRD_PERSON_SUBJECTS)]
        prompt = build_hard_negative_prompt(cond_id, title, sites, cues, subject_hint)
        saved = False

        active_models = [m for m in model_chain if m not in daily_exhausted]
        if not active_models:
            print("\n[DAILY_QUOTA_STOP] All models hit daily RPD cap. Resume after midnight PT reset.")
            return 3

        for model_name in active_models:
            min_interval = MODEL_MIN_INTERVAL_S.get(model_name, DEFAULT_MIN_INTERVAL_S)
            last_ts = last_req_ts.get(model_name, 0.0)
            elapsed = time.monotonic() - last_ts
            if last_ts > 0.0 and elapsed < min_interval:
                time.sleep(min_interval - elapsed)

            try:
                last_req_ts[model_name] = time.monotonic()
                print(f"[{idx:03d}/{len(parsed_docs):03d}] {model_name} -> {cond_id} ({sev})...")
                resp = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=gen_config,
                )
                ok, negatives, err = validate_negatives_payload(resp.text or "")
                if not ok:
                    print(f"  [Validation Failed on {model_name}] {err}. Cascading...")
                    continue

                record = {
                    "cond_id": cond_id,
                    "source_md5": md5,
                    "severity_floor": sev,
                    "model_used": model_name,
                    "negatives": negatives,
                }
                os.makedirs(os.path.dirname(output_jsonl), exist_ok=True)
                with open(output_jsonl, "a", encoding="utf-8") as out_f:
                    out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
                    out_f.flush()

                existing_hashes[cond_id] = md5
                generated += 1
                saved = True
                print(f"  [OK] Appended 5 clean hard negatives for {cond_id}")
                break

            except Exception as e:
                err_str = str(e)
                print(f"  [{model_name} Error] {err_str[:200]}")
                if "PerDay" in err_str or "RPD" in err_str or "daily" in err_str.lower():
                    daily_exhausted.add(model_name)
                    print(f"  [Quota] Marking {model_name} daily-exhausted for this run.")

        if not saved:
            if len(daily_exhausted) == len(model_chain):
                print("\n[DAILY_QUOTA_STOP] All models hit daily RPD cap.")
                return 3
            print(f"\n[RETRYABLE_STOP] Transient failure on {cond_id}. Checkpoint saved; safe to retry.")
            return 2

    print(
        f"\n[Done] Generated: {generated} | Resumed/Skipped: {skipped} | "
        f"Companion INFO skipped: {info_skipped} | Total: {len(existing_hashes)}/{len(parsed_docs)}"
    )
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Clean 1-to-1 Hard Negatives (v2)")
    parser.add_argument("--limit", type=int, default=150)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--no-reclassify", action="store_true")
    parser.add_argument("--models", type=str, default=",".join(MODEL_FALLBACK_CHAIN))
    args = parser.parse_args()
    chain = tuple(m.strip() for m in args.models.split(",") if m.strip())
    code = generate_hard_negatives(
        corpus_dir=CORPUS_DIR,
        output_jsonl=OUTPUT_JSONL,
        limit=args.limit,
        force=args.force,
        model_chain=chain,
        reclassify_first=not args.no_reclassify,
    )
    sys.exit(code)


if __name__ == "__main__":
    main()