"""
Pack & Surgical Patch Utility for 7-Batch Semantic Corpus Cleanup.

Usage:
  1. Pack 145 non-INFO `.md` files into 7 domain-clustered JSON files:
     python main_board/scripts/corpus_cleanup_tool.py pack

  2. Save each branch response as `main_board/data/cleanup_patches/batch_1.json` .. `batch_7.json`
     then validate and surgically patch ONLY `Elder Slang Cues` in each `.md` file:
     python main_board/scripts/corpus_cleanup_tool.py apply
"""

import argparse
from collections import defaultdict
import glob
import json
import os
import re
import sys
from typing import Dict, List, Tuple

MAIN_BOARD_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if MAIN_BOARD_DIR not in sys.path:
    sys.path.insert(0, MAIN_BOARD_DIR)

from scripts.generate_hard_negatives_gemini import extract_cues_from_md

DATA_DIR = os.path.join(MAIN_BOARD_DIR, "data")
CORPUS_DIR = os.path.join(DATA_DIR, "rag_corpus")
BATCH_DIR = os.path.join(DATA_DIR, "cleanup_batches")
PATCH_DIR = os.path.join(DATA_DIR, "cleanup_patches")

BANNED_CLICHES: Tuple[str, ...] = (
    "elephant sitting",
    "trapped bird",
    "blocks of ice",
    "block of ice",
    "like a lead weight",
    "right here on the rug",
    "don't even know what day it is",
    "wet tissue paper",
    "freight train",
    "for no good reason",
    "won't quit",
    "stuck pig",
)

# Deterministic semantic-confusion cluster rules (evaluated in priority order)
CLUSTER_RULES: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("batch_1_cardiopulmonary_chest", (
        "CHEST_PAIN", "SILENT_MI", "PULMONARY_EMBOLISM", "HEART_FAILURE",
        "HYPERTENSIVE_CRISIS", "ARRHYTHMIA", "SHORTNESS_OF_BREATH", "PNEUMONIA",
        "CHOKING", "ANAPHYLAXIS", "HEARTBURN", "HEART_FLUTTER", "HOME_BP_READING",
        "EXERTIONAL_TIREDNESS", "ACE_INHIBITOR", "INHALER", "HOARSE_VOICE",
        "RUNNY_NOSE", "HICCUP_COUGH", "PULSE_AWARENESS",
    )),
    ("batch_2_neuro_head_vision_vertigo", (
        "STROKE", "SYNCOPE", "DELIRIUM", "HEAD_TRAUMA", "SEIZURE", "VISION",
        "VERTIGO", "DIZZINESS", "HYPOTENSION", "HEADACHE", "EYE_", "BLURRY_GLASSES",
        "TINNITUS", "SLEEP_AID", "VIVID_DREAM", "EVENING_ANXIETY",
    )),
    ("batch_3_bleeding_trauma_burns_skin", (
        "SEVERE_BLEEDING", "HIP_FRACTURE", "SPINAL_NECK", "THERMAL_BURN", "PALATE_BURN",
        "HOUSEHOLD_CUT", "EPISTAXIS", "SKIN_TEAR", "BRUISE", "BRUISING", "PURPURA",
        "PINCHED_FINGER", "GLASS_SHARD", "STUBBED_TOE", "DROPPED_OBJECT", "BLISTER",
        "CRACKED_BLEEDING_HEEL", "FINGERNAIL", "SPLINTER", "INSECT_", "BEE_WASP",
        "SUNBURN", "DRY_ITCHY", "DRY_NASAL", "CHAPPED_BLEEDING",
    )),
    ("batch_4_meds_metabolic_thermal", (
        "HYPOGLYCEMIA", "HYPERGLYCEMIC", "OVERDOSE", "HEAT_STROKE", "HYPOTHERMIA",
        "MISSED_", "PILL_", "MEDICATION_", "NSAID_", "IRON_CALCIUM", "EXPIRED_MEDICATION",
        "DIURETIC", "HEAT_FATIGUE", "CHILLS_", "COLD_HANDS", "DEHYDRATION",
    )),
    ("batch_5_gi_oral_abdomen", (
        "ABDOMINAL_", "GI_BLEED", "CONSTIPATION", "DIARRHEA", "NAUSEA", "APPETITE",
        "PERSISTENT_HICCUPS", "HEMORRHOID", "DAIRY_LACTOSE", "CHEWING_FATIGUE",
        "BELCHING", "THROAT_DRYNESS", "BITTER_TASTE", "TONGUE_CHEEK", "DENTURE", "TMJ_",
    )),
    ("batch_6_msk_limbs_mobility", (
        "LIMB_ISCHEMIA", "ANKLE_", "WRIST_", "SHOULDER_", "ARTHRITIC", "BACK_",
        "NECK_STIFFNESS", "FINGER_ARTHRITIS", "PLANTAR_", "GOUT_", "SCIATICA",
        "KNEE_BUCKLING", "SHAKY_LEGS", "CRAMP", "RESTLESS_LEGS", "CALF_",
        "VARICOSE", "STOCKING", "CANE_", "NEAR_SLIP", "ELBOW_", "LOW_CHAIR",
    )),
)


def assign_cluster(cond_id: str) -> str:
    upper = cond_id.upper()
    for batch_name, tokens in CLUSTER_RULES:
        if any(tok in upper for tok in tokens):
            return batch_name
    return "batch_7_urinary_sleep_general"


def extract_first_step_summary(md_text: str) -> str:
    m = re.search(r"##\s+Immediate Practical Steps\s*\n(.*?)(?=\n##\s|\Z)", md_text, re.DOTALL)
    if not m:
        return ""
    lines = [re.sub(r"^\s*[-*•]+\s*", "", ln).strip() for ln in m.group(1).splitlines() if ln.strip()]
    return " ".join(lines)[:260]


def cmd_pack() -> None:
    os.makedirs(BATCH_DIR, exist_ok=True)
    os.makedirs(PATCH_DIR, exist_ok=True)

    md_files = sorted(glob.glob(os.path.join(CORPUS_DIR, "*.md")))
    batches: Dict[str, List[dict]] = defaultdict(list)
    seen_ids = set()
    skipped_info = 0

    for fpath in md_files:
        with open(fpath, "r", encoding="utf-8") as f:
            raw_md = f.read()
        cond_id, title, sev, sites, cues = extract_cues_from_md(raw_md)
        if sev == "INFO":
            skipped_info += 1
            continue
        assert cond_id not in seen_ids, f"Duplicate cond_id: {cond_id}"
        seen_ids.add(cond_id)

        sens_m = re.search(r"\*\*Sensation Character:\*\*\s*(.+)", raw_md)
        sensation = sens_m.group(1).strip() if sens_m else ""

        cluster = assign_cluster(cond_id)
        batches[cluster].append({
            "cond_id": cond_id,
            "severity_floor": sev,
            "condition_name": title,
            "anatomical_sites": sites,
            "sensation_character": sensation,
            "steps_summary": extract_first_step_summary(raw_md),
            "current_cues": cues,
        })

    # Sort CRITICAL first inside each batch so the editor sees emergency boundaries first
    total_packed = 0
    for b_name in sorted(batches.keys()):
        items = sorted(batches[b_name], key=lambda x: (0 if x["severity_floor"] == "CRITICAL" else 1, x["cond_id"]))
        out_path = os.path.join(BATCH_DIR, f"{b_name}.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(items, f, indent=2, ensure_ascii=False)
        n_crit = sum(1 for x in items if x["severity_floor"] == "CRITICAL")
        n_adv = len(items) - n_crit
        total_packed += len(items)
        print(f"  Wrote {out_path} -> {len(items):2d} docs ({n_crit} CRIT, {n_adv} ADV)")

    assert total_packed == len(seen_ids), "Pack coverage mismatch!"
    print(f"\n[PACK OK] Packed {total_packed} clinical docs across {len(batches)} batches (skipped {skipped_info} INFO).")
    print(f"Drop branch JSON responses into: {PATCH_DIR}")


def _parse_patch_file(path: str) -> Dict[str, List[str]]:
    with open(path, "r", encoding="utf-8") as f:
        raw = f.read().strip()
    raw = re.sub(r"^```(?:json)?\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw).strip()
    data = json.loads(raw)

    mapping: Dict[str, List[str]] = {}
    if isinstance(data, dict):
        if "conditions" in data and isinstance(data["conditions"], list):
            data = data["conditions"]
        else:
            for k, v in data.items():
                cues = v.get("elder_slang_cues", []) if isinstance(v, dict) else v
                mapping[str(k).strip()] = [str(c).strip().strip('"“”') for c in cues]
            return mapping

    if isinstance(data, list):
        for item in data:
            cid = str(item["cond_id"]).strip()
            cues = item.get("elder_slang_cues") or item.get("cues") or []
            mapping[cid] = [str(c).strip().strip('"“”') for c in cues]
        return mapping

    raise ValueError(f"Unsupported JSON structure in {path}")


def cmd_apply(dry_run: bool = False) -> None:
    patch_files = sorted(glob.glob(os.path.join(PATCH_DIR, "*.json")))
    if not patch_files:
        print(f"No patch JSON files found in {PATCH_DIR}")
        sys.exit(1)

    all_patches: Dict[str, List[str]] = {}
    for pf in patch_files:
        parsed = _parse_patch_file(pf)
        print(f"  Loaded {os.path.basename(pf)}: {len(parsed)} conditions")
        all_patches.update(parsed)

    updated = 0
    cliche_warnings = 0
    errors: List[str] = []

    for cid, cues in sorted(all_patches.items()):
        md_path = os.path.join(CORPUS_DIR, f"{cid}.md")
        if not os.path.exists(md_path):
            errors.append(f"Unknown cond_id (file missing): {cid}")
            continue
        if not (4 <= len(cues) <= 6):
            errors.append(f"{cid}: expected 4-6 cues, got {len(cues)}")
            continue

        clean_cues: List[str] = []
        for c in cues:
            c_clean = re.sub(r"\s+", " ", c).strip().replace('"', "'")
            if len(c_clean.split()) < 4:
                errors.append(f"{cid}: cue too short: {c_clean}")
                continue
            low = c_clean.lower()
            for cl in BANNED_CLICHES:
                if cl in low:
                    print(f"  [CLICHE WARN] {cid}: contains '{cl}' -> \"{c_clean}\"")
                    cliche_warnings += 1
            clean_cues.append(c_clean)

        if len(clean_cues) != len(cues):
            continue

        with open(md_path, "r", encoding="utf-8") as f:
            raw_md = f.read()

        replacement = "- **Elder Slang Cues:**\n" + "\n".join(f'  - "{c}"' for c in clean_cues) + "\n"
        new_md, n_subs = re.subn(
            r"-\s*\*\*Elder Slang Cues:\*\*.*?(?=\n##\s|\Z)",
            lambda _m: replacement,
            raw_md,
            count=1,
            flags=re.DOTALL | re.IGNORECASE,
        )
        if n_subs != 1:
            errors.append(f"{cid}: failed to locate `Elder Slang Cues:` section")
            continue

        if not dry_run:
            with open(md_path, "w", encoding="utf-8") as f:
                f.write(new_md)
        updated += 1

    print(f"\n[APPLY {'DRY-RUN' if dry_run else 'DONE'}] Patched: {updated}/{len(all_patches)} | Cliché warnings: {cliche_warnings} | Errors: {len(errors)}")
    for err in errors:
        print(f"  [ERROR] {err}")
    if not dry_run and not errors:
        print("Next: run `python main_board/scripts/audit_corpus_collisions.py` to measure the new R@1 / CRIT Sev R@1.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Pack/Patch MediBot RAG Corpus Batches")
    parser.add_argument("action", choices=("pack", "apply"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.action == "pack":
        cmd_pack()
    else:
        cmd_apply(dry_run=args.dry_run)


if __name__ == "__main__":
    main()