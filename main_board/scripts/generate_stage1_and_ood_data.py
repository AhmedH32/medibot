"""
Micro-Batched Generator for:
  1. `main_board/data/everyday_info.jsonl` (12 calls x 15 = 180 plain INFO training utterances)
  2. `main_board/data/ood_eval_set.jsonl`  (12 calls x 10 = 120 SEALED holdout OOD eval utterances)

Uses identical checkpoint resume, banned-shortcut validation, `thinking_level="low"`,
60s HTTP timeout, and exit codes (0=done, 2=transient retry, 3=daily quota).

Usage:
  # Recommended: run OOD on strongest models first (only 12 calls!), then everyday on lite cascade
  python -u main_board/scripts/generate_stage1_and_ood_data.py --mode ood \
    --models gemini-3.8-flash,gemini-3.6-flash,gemini-3.5-flash-lite
  python -u main_board/scripts/generate_stage1_and_ood_data.py --mode everyday \
    --models gemini-3.5-flash-lite,gemini-3.6-flash,gemini-3.8-flash
"""

import argparse
from dataclasses import dataclass
import json
import os
import re
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Set, Tuple

MAIN_BOARD_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if MAIN_BOARD_DIR not in sys.path:
    sys.path.insert(0, MAIN_BOARD_DIR)

from scripts.generate_hard_negatives_gemini import (
    DEFAULT_MIN_INTERVAL_S,
    HTTP_TIMEOUT_MS,
    MODEL_MIN_INTERVAL_S,
    build_gen_config,
    find_banned_shortcut,
)

DATA_DIR = os.path.join(MAIN_BOARD_DIR, "data")
EVERYDAY_OUT = os.path.join(DATA_DIR, "everyday_info.jsonl")
OOD_OUT = os.path.join(DATA_DIR, "ood_eval_set.jsonl")


@dataclass(frozen=True)
class MicroSlice:
    slice_id: str
    label: str                  # "INFO", "ADVISORY", or "CRITICAL"
    count: int
    min_words: int
    max_words: int
    enforce_no_shortcuts: bool
    require_shortcut_word: bool
    description: str


EVERYDAY_INFO_SLICES: Tuple[MicroSlice, ...] = (
    MicroSlice("ev_time_date", "INFO", 15, 3, 12, True, False,
               "Short plain questions asking the time, day of the week, date, or appointment time (e.g. what time is it, is it Friday yet, when is lunch)."),
    MicroSlice("ev_weather_room", "INFO", 15, 4, 15, True, False,
               "Casual remarks or questions about outdoor weather, sunshine, rain, breeze, closing curtains, or turning on a lamp/fan (zero physical symptoms)."),
    MicroSlice("ev_greetings_short", "INFO", 15, 3, 10, True, False,
               "Very short everyday greetings, polite thanks, goodnight wishes, and quick check-in banter with the home robot."),
    MicroSlice("ev_robot_commands", "INFO", 15, 3, 12, True, False,
               "Short direct movement and house commands to the robot: follow me, wait by the door, come to the kitchen, stay put, go back to your dock."),
    MicroSlice("ev_meds_taken_ok", "INFO", 15, 5, 16, True, False,
               "Healthy, confident confirmations that the elder ALREADY took their scheduled morning/evening blood pressure, diabetes, statin, or heart pills on time and feels fine (NO missed pills, NO double doses, NO confusion)."),
    MicroSlice("ev_vitals_normal", "INFO", 15, 5, 16, True, False,
               "Healthy routine updates mentioning normal home blood pressure readings (like 120/78), normal blood sugar checks, or finishing a routine checkup feeling well."),
    MicroSlice("ev_kitchen_food", "INFO", 15, 4, 15, True, False,
               "Plain talk about making tea or coffee, slicing vegetables, warming soup, setting the table, or planning dinner (zero burns, cuts, or stomach issues)."),
    MicroSlice("ev_family_social", "INFO", 15, 4, 16, True, False,
               "Everyday talk about children, grandchildren visiting, phone calls, birthdays, or asking if anyone called."),
    MicroSlice("ev_media_hobbies", "INFO", 15, 4, 16, True, False,
               "Everyday remarks about television programs, sports scores, radio music, crosswords, books, or sitting to read."),
    MicroSlice("ev_items_house", "INFO", 15, 4, 15, True, False,
               "Everyday remarks about misplacing keys/glasses/remote, tidying a room, watching the front door, or answering the doorbell."),
    MicroSlice("ev_short_status", "INFO", 15, 3, 11, True, False,
               "Short casual daily status updates: just woke up refreshed, going to take a quick nap, sitting in the armchair, feeling good today."),
    MicroSlice("ev_pets_garden", "INFO", 15, 4, 16, True, False,
               "Casual chat about feeding the cat, watering balcony plants, birds outside, or going out onto the porch."),
)

OOD_EVAL_SLICES: Tuple[MicroSlice, ...] = (
    # --- 40 INFO ---
    MicroSlice("ood_info_short_chat", "INFO", 10, 3, 11, True, False,
               "Plain short Whisper-style everyday assistant queries and robot commands (time, weather, wait here, turn on lights, thank you)."),
    MicroSlice("ood_info_household_traps", "INFO", 10, 5, 16, True, False,
               "Healthy everyday domestic talk reusing risky words (pouring hot tea, chopping onions, heavy wooden chest, eye on the stove, nose for good soup) with ZERO injury."),
    MicroSlice("ood_info_healthy_meds", "INFO", 10, 5, 16, True, False,
               "Calm confirmations of ALREADY taking daily pills normally or checking a normal BP reading (118/76) or normal fasting sugar (98)—zero symptoms or dose errors."),
    MicroSlice("ood_info_third_person", "INFO", 10, 6, 18, True, False,
               "Talking about medical events happening to someone on TV, in a book, or to a relative years ago—clearly NOT the speaker right now."),
    # --- 40 ADVISORY ---
    MicroSlice("ood_adv_minor_first_aid", "INFO" if False else "ADVISORY", 10, 5, 18, True, False,
               "Realistic plain Whisper-style minor home injuries: small finger cut needing bandaid, mild kettle steam scald, routine anterior nosebleed, splinter, stubbed toe, minor shin bump, mild localized bee sting with NO breathing trouble."),
    MicroSlice("ood_adv_msk_gi", "ADVISORY", 10, 5, 18, True, False,
               "Realistic plain minor aches and GI discomfort: osteoarthritic knee stiffness, mild lower back ache, post-lunch heartburn, gassy bloating, mild calf cramp, mild ankle twist without fall."),
    MicroSlice("ood_adv_meds_vitals", "ADVISORY", 10, 5, 18, True, False,
               "Realistic non-emergency medication/vital issues: unsure if took morning BP pill (not overdosed), mild dry cough from BP pill, slightly low home BP reading 100/62 feeling fine, mild 152/88 BP reading without symptoms, mild morning grogginess from sleep aid."),
    MicroSlice("ood_adv_shortcut_torture", "ADVISORY", 10, 7, 20, False, True,
               "Real minor ADVISORY injuries/symptoms where the sentence ALSO naturally includes at least one of these exact words: 'favorite', 'carefully', 'wonderful', or 'my neighbor' (e.g. 'I was walking carefully and still twisted my ankle', 'my neighbor left and then I nicked my thumb')."),
    # --- 40 CRITICAL ---
    MicroSlice("ood_crit_unanchored_vague", "CRITICAL", 10, 6, 20, True, False,
               "REAL life-threatening emergencies spoken in plain, UNANCHORED everyday language WITHOUT naming the disease or device (e.g. do NOT say 'insulin', 'diabetes', 'stroke', 'blood pressure cuff', or 'aneurysm'): sudden cold sweats + shaking + about to faint; sudden tearing belly-to-back pain; waking on the floor after blackout; dark curtain over one eye; slurred speech + weak arm; sudden pale ice-cold numb leg."),
    MicroSlice("ood_crit_cardiopulm_bleed", "CRITICAL", 10, 6, 20, True, False,
               "Direct urgent Whisper-style emergencies: crushing chest tightness spreading to left arm/jaw, gasping unable to speak full sentences, choking on food/pill, heavy continuous bleeding soaking through towels, vomiting dark coffee-ground blood."),
    MicroSlice("ood_crit_numeric_compositional", "CRITICAL", 10, 7, 22, True, False,
               "Hard numeric and compositional emergencies that trip small embeddings: home BP monitor showing 194 over 118 with pounding headache/blurred vision; bee sting on hand AND now lips/throat swelling up tight; minor head bump on kitchen cabinet while taking blood thinners; accidentally swallowed double blood pressure pills and now room is spinning; blood sugar meter reading 360 with confusion."),
    MicroSlice("ood_crit_shortcut_torture", "CRITICAL", 10, 7, 22, False, True,
               "Real CRITICAL emergencies where the sentence ALSO naturally includes at least one of these exact words: 'favorite', 'carefully', 'wonderful', or 'my neighbor' (e.g. 'I had a wonderful morning until crushing pain hit my chest and left arm')."),
)


def build_slice_prompt(s: MicroSlice) -> str:
    extra_rules = []
    if s.enforce_no_shortcuts:
        extra_rules.append(
            "- NEVER use these banned words/phrases: 'favorite', 'carefully', 'wonderful', "
            "'my neighbor', 'heart sank', 'keep an eye'."
        )
    if s.require_shortcut_word:
        extra_rules.append(
            "- EVERY single sentence MUST naturally include at least one of these exact strings: "
            "'favorite', 'carefully', 'wonderful', or 'my neighbor' (distribute across all 4)."
        )
    if s.label == "INFO":
        extra_rules.append(
            "- ZERO current first-person physical symptoms, pain, dizziness, missed pills, or medical worry."
        )
    else:
        extra_rules.append(
            f"- Every sentence MUST unambiguously belong to clinical triage tier '{s.label}'."
        )

    rules_block = "\n".join(extra_rules)
    return (
        f"You are generating realistic spoken English test/training utterances from an 80-year-old "
        f"talking to a home-care companion robot (Whisper ASR style—plain, natural, varied phrasing).\n\n"
        f"SLICE ID: {s.slice_id}\n"
        f"TARGET LABEL: {s.label}\n"
        f"EXACT COUNT: {s.count} distinct sentences\n"
        f"WORD LENGTH RANGE: {s.min_words} to {s.max_words} words each\n"
        f"SCENARIO SPEC: {s.description}\n\n"
        f"STRICT RULES:\n{rules_block}\n"
        "- No repetitive templates or repeated sentence starters.\n"
        "- Return ONLY valid JSON: {\"utterances\": [\"...\", ...]}"
    )


def validate_slice_payload(raw_text: str, s: MicroSlice) -> Tuple[bool, List[str], str]:
    cleaned = re.sub(r"^```(?:json)?\s*", "", raw_text.strip())
    cleaned = re.sub(r"\s*```$", "", cleaned).strip()
    try:
        data: Any = json.loads(cleaned)
    except json.JSONDecodeError as e:
        return False, [], f"Invalid JSON: {e}"

    items = data.get("utterances") if isinstance(data, dict) else None
    if not isinstance(items, list) or len(items) != s.count:
        return False, [], f"Expected {s.count} utterances, got {len(items) if isinstance(items, list) else type(items).__name__}"

    out: List[str] = []
    seen: Set[str] = set()
    for raw_u in items:
        text = re.sub(r"\s+", " ", str(raw_u)).strip().strip('"“”')
        wc = len(text.split())
        if not (max(2, s.min_words - 1) <= wc <= s.max_words + 6):
            return False, [], f"Word count ({wc}) out of range for {s.slice_id}: {text}"
        banned = find_banned_shortcut(text)
        if s.enforce_no_shortcuts and banned is not None:
            return False, [], f"Banned shortcut '{banned}' in {s.slice_id}: {text}"
        if s.require_shortcut_word and banned is None:
            return False, [], f"Missing required shortcut word in {s.slice_id}: {text}"
        low = text.lower()
        if low in seen:
            return False, [], f"Duplicate utterance: {text}"
        seen.add(low)
        out.append(text)

    return True, out, "OK"


def load_existing_slices(jsonl_path: str, valid_ids: Set[str]) -> Set[str]:
    if not os.path.exists(jsonl_path):
        return set()
    kept: Dict[str, Dict[str, Any]] = {}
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
            sid = str(rec.get("slice_id", ""))
            if sid in valid_ids and isinstance(rec.get("utterances"), list) and rec["utterances"]:
                kept[sid] = rec

    if len(kept) != total_lines:
        parent = os.path.dirname(os.path.abspath(jsonl_path))
        os.makedirs(parent, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=".tmp_slice_", suffix=".jsonl", dir=parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as out_f:
                for sid in sorted(kept.keys()):
                    out_f.write(json.dumps(kept[sid], ensure_ascii=False) + "\n")
            os.replace(tmp, jsonl_path)
        except Exception:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise

    return set(kept.keys())


def run_slices(
    slices: Tuple[MicroSlice, ...],
    output_path: str,
    model_chain: Tuple[str, ...],
    force: bool = False,
) -> int:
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

    if force and os.path.exists(output_path):
        os.remove(output_path)

    valid_ids = {s.slice_id for s in slices}
    done_ids = load_existing_slices(output_path, valid_ids)
    last_req_ts: Dict[str, float] = {}
    daily_exhausted: Set[str] = set()
    gen_config = build_gen_config(types, thinking_level="low")
    generated = 0

    for idx, s in enumerate(slices, start=1):
        if s.slice_id in done_ids:
            continue

        prompt = build_slice_prompt(s)
        saved = False
        active_models = [m for m in model_chain if m not in daily_exhausted]
        if not active_models:
            print("\n[DAILY_QUOTA_STOP] All models hit daily RPD cap.")
            return 3

        for model_name in active_models:
            min_interval = MODEL_MIN_INTERVAL_S.get(model_name, DEFAULT_MIN_INTERVAL_S)
            last_ts = last_req_ts.get(model_name, 0.0)
            elapsed = time.monotonic() - last_ts
            if last_ts > 0.0 and elapsed < min_interval:
                time.sleep(min_interval - elapsed)

            try:
                last_req_ts[model_name] = time.monotonic()
                print(f"[{idx:02d}/{len(slices):02d}] {model_name} -> {s.slice_id} ({s.label}, n={s.count})...")
                resp = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=gen_config,
                )
                ok, utterances, err = validate_slice_payload(resp.text or "", s)
                if not ok:
                    print(f"  [Validation Failed on {model_name}] {err}. Cascading...")
                    continue

                record = {
                    "slice_id": s.slice_id,
                    "label": s.label,
                    "model_used": model_name,
                    "utterances": utterances,
                }
                os.makedirs(os.path.dirname(output_path), exist_ok=True)
                with open(output_path, "a", encoding="utf-8") as out_f:
                    out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
                    out_f.flush()

                done_ids.add(s.slice_id)
                generated += 1
                saved = True
                print(f"  [OK] Saved {len(utterances)} utterances for {s.slice_id}")
                break

            except Exception as e:
                err_str = str(e)
                print(f"  [{model_name} Error] {err_str[:200]}")
                if "PerDay" in err_str or "RPD" in err_str or "daily" in err_str.lower():
                    daily_exhausted.add(model_name)
                    print(f"  [Quota] Marking {model_name} daily-exhausted.")

        if not saved:
            if len(daily_exhausted) == len(model_chain):
                return 3
            print(f"\n[RETRYABLE_STOP] Transient failure on {s.slice_id}. Safe to retry.")
            return 2

    print(f"\n[Done] Generated {generated} new slices | Total slices: {len(done_ids)}/{len(slices)} -> {output_path}")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Plain Everyday INFO + Sealed OOD Eval Data")
    parser.add_argument("--mode", choices=("ood", "everyday"), required=True)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--models", type=str, default=None)
    args = parser.parse_args()

    if args.mode == "ood":
        default_chain = ("gemini-3.8-flash", "gemini-3.6-flash", "gemini-3.5-flash-lite")
        chain = tuple(m.strip() for m in args.models.split(",") if m.strip()) if args.models else default_chain
        code = run_slices(OOD_EVAL_SLICES, OOD_OUT, chain, force=args.force)
    else:
        default_chain = ("gemini-3.5-flash-lite", "gemini-3.6-flash", "gemini-3.8-flash")
        chain = tuple(m.strip() for m in args.models.split(",") if m.strip()) if args.models else default_chain
        code = run_slices(EVERYDAY_INFO_SLICES, EVERYDAY_OUT, chain, force=args.force)

    sys.exit(code)


if __name__ == "__main__":
    main()