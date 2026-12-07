import json
import os
import sys
from collections import Counter
from pathlib import Path

# Fix relative path resolution to project root
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR

DATA_DIR = PROJECT_ROOT / "data" / "raw" / "AVerImaTeC_Shared_Task"
TRAIN_JSON = DATA_DIR / "train.json"
VAL_JSON = DATA_DIR / "val.json"

REPORT_DIR = PROJECT_ROOT / "data" / "processed" / "audit_reports"
REPORT_TXT = REPORT_DIR / "audit_01_json_report.txt"
REPORT_JSON = REPORT_DIR / "audit_01_json_summary.json"


def inspect_json_file(file_path):
    info = {
        "exists": False,
        "file_size_bytes": 0,
        "record_count": 0,
        "is_list": False,
        "schema_keys": set(),
        "key_frequency": Counter(),
        "labels": Counter(),
        "missing_claims": 0,
        "null_claim_ids": 0,
        "claim_ids": [],
        "duplicate_claim_ids": [],
        "duplicate_records_count": 0,
        "sample_record": None,
        "malformed_count": 0,
        "image_fields_found": set(),
        "question_counts": [],
    }

    if not file_path.exists():
        return info

    info["exists"] = True
    info["file_size_bytes"] = file_path.stat().st_size

    try:
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:
        info["error"] = str(e)
        return info

    if isinstance(data, list):
        info["is_list"] = True
        info["record_count"] = len(data)
    else:
        info["is_list"] = False
        info["error"] = f"Expected JSON array, got {type(data).__name__}"
        return info

    seen_records = set()
    claim_id_counts = Counter()

    for idx, item in enumerate(data):
        if not isinstance(item, dict):
            info["malformed_count"] += 1
            continue

        if info["sample_record"] is None:
            info["sample_record"] = item

        keys = set(item.keys())
        info["schema_keys"].update(keys)
        for k in keys:
            info["key_frequency"][k] += 1

        # Check claim content
        claim_val = item.get("claim")
        if (
            claim_val is None
            or (isinstance(claim_val, str) and not claim_val.strip())
        ):
            info["missing_claims"] += 1

        # Check claim ID / ID fields
        cid = item.get("claim_id") or item.get("id")
        if cid is None:
            info["null_claim_ids"] += 1
        else:
            claim_id_counts[str(cid)] += 1
            info["claim_ids"].append(str(cid))

        # Check labels
        lbl = item.get("label") or item.get("verdict")
        if lbl is not None:
            info["labels"][str(lbl)] += 1
        else:
            info["labels"]["[MISSING_LABEL]"] += 1

        # Check image keys present
        for k in keys:
            if "image" in k.lower() or "img" in k.lower() or k.lower() == "picture":
                info["image_fields_found"].add(k)

        # Check QA pairs length if present
        if "questions" in item and isinstance(item["questions"], list):
            info["question_counts"].append(len(item["questions"]))

        # Deduplication check via canonical json string
        item_str = json.dumps(item, sort_keys=True)
        if item_str in seen_records:
            info["duplicate_records_count"] += 1
        else:
            seen_records.add(item_str)

    info["duplicate_claim_ids"] = [
        cid for cid, cnt in claim_id_counts.items() if cnt > 1
    ]
    return info


def generate_report(train_info, val_info):
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    lines = []
    lines.append("==========================================================")
    lines.append("       AVerImaTeC DATASET AUDIT STEP 1: JSON FILES        ")
    lines.append("==========================================================\n")

    lines.append(f"Project Directory: {PROJECT_ROOT}")
    lines.append(f"Train File: {TRAIN_JSON} (Exists: {train_info['exists']})")
    lines.append(f"Val File:   {VAL_JSON} (Exists: {val_info['exists']})\n")

    lines.append("--- 1. RECORD COUNTS & FILE SIZES ---")
    lines.append(
        f"Train Records: {train_info['record_count']} ({train_info['file_size_bytes'] / (1024*1024):.2f} MB)"
    )
    lines.append(
        f"Val Records:   {val_info['record_count']} ({val_info['file_size_bytes'] / (1024*1024):.2f} MB)"
    )
    lines.append(
        f"Total Claims Evaluated: {train_info['record_count'] + val_info['record_count']}\n"
    )

    lines.append("--- 2. SCHEMA & FIELD CONSISTENCY ---")
    train_keys = sorted(list(train_info["schema_keys"]))
    val_keys = sorted(list(val_info["schema_keys"]))
    lines.append(f"Train Field Names ({len(train_keys)}): {train_keys}")
    lines.append(f"Val Field Names   ({len(val_keys)}): {val_keys}")

    keys_in_both = set(train_keys).intersection(set(val_keys))
    train_only = set(train_keys) - set(val_keys)
    val_only = set(val_keys) - set(train_keys)

    lines.append(f"Shared Fields: {sorted(list(keys_in_both))}")
    lines.append(
        f"Train Only: {sorted(list(train_only)) if train_only else 'None'}"
    )
    lines.append(f"Val Only:   {sorted(list(val_only)) if val_only else 'None'}")
    lines.append(
        f"Schema Mismatch Flag: {'YES (Schema difference detected!)' if (train_only or val_only) else 'NO (Schemas are 100% consistent)'}\n"
    )

    lines.append("--- 3. LABEL DISTRIBUTION ---")
    lines.append("Train Label Counts:")
    for lbl, cnt in train_info["labels"].items():
        pct = (
            (cnt / train_info["record_count"]) * 100
            if train_info["record_count"]
            else 0
        )
        lines.append(f"  - {lbl}: {cnt} ({pct:.2f}%)")

    lines.append("Val Label Counts:")
    for lbl, cnt in val_info["labels"].items():
        pct = (
            (cnt / val_info["record_count"]) * 100
            if val_info["record_count"]
            else 0
        )
        lines.append(f"  - {lbl}: {cnt} ({pct:.2f}%)")
    lines.append("")

    lines.append("--- 4. DATA INTEGRITY & QUALITY CHECKS ---")
    lines.append(
        f"Missing/Empty Claims (Train): {train_info['missing_claims']}"
    )
    lines.append(f"Missing/Empty Claims (Val):   {val_info['missing_claims']}")
    lines.append(f"Malformed Items (Train):      {train_info['malformed_count']}")
    lines.append(f"Malformed Items (Val):        {val_info['malformed_count']}")
    lines.append(
        f"Duplicate Records (Train):    {train_info['duplicate_records_count']}"
    )
    lines.append(
        f"Duplicate Records (Val):      {val_info['duplicate_records_count']}"
    )
    lines.append(
        f"Duplicate Claim IDs (Train):  {len(train_info['duplicate_claim_ids'])}"
    )
    lines.append(
        f"Duplicate Claim IDs (Val):    {len(val_info['duplicate_claim_ids'])}"
    )
    lines.append("")

    lines.append("--- 5. MULTIMEDIA & QA REFERENCE AUDIT ---")
    lines.append(
        f"Image Fields Identified (Train): {sorted(list(train_info['image_fields_found']))}"
    )
    lines.append(
        f"Image Fields Identified (Val):   {sorted(list(val_info['image_fields_found']))}"
    )
    if train_info["question_counts"]:
        avg_q_train = sum(train_info["question_counts"]) / len(
            train_info["question_counts"]
        )
        lines.append(
            f"Avg Questions/Claim (Train): {avg_q_train:.2f} (Max: {max(train_info['question_counts'])}, Min: {min(train_info['question_counts'])})"
        )
    if val_info["question_counts"]:
        avg_q_val = sum(val_info["question_counts"]) / len(
            val_info["question_counts"]
        )
        lines.append(
            f"Avg Questions/Claim (Val):   {avg_q_val:.2f} (Max: {max(val_info['question_counts'])}, Min: {min(val_info['question_counts'])})"
        )
    lines.append("\n==========================================================")

    report_content = "\n".join(lines)

    with open(REPORT_TXT, "w", encoding="utf-8") as f:
        f.write(report_content)

    summary_json_data = {
        "train": {
            "record_count": train_info["record_count"],
            "missing_claims": train_info["missing_claims"],
            "labels": dict(train_info["labels"]),
            "duplicate_ids": train_info["duplicate_claim_ids"],
            "fields": sorted(list(train_info["schema_keys"])),
        },
        "val": {
            "record_count": val_info["record_count"],
            "missing_claims": val_info["missing_claims"],
            "labels": dict(val_info["labels"]),
            "duplicate_ids": val_info["duplicate_claim_ids"],
            "fields": sorted(list(val_info["schema_keys"])),
        },
        "schema_consistent": train_only == val_only,
    }

    with open(REPORT_JSON, "w", encoding="utf-8") as f:
        json.dump(summary_json_data, f, indent=2)

    print(report_content)
    print(f"\n✅ Audit complete. Reports saved to:")
    print(f"   - Text Report: {REPORT_TXT}")
    print(f"   - JSON Summary: {REPORT_JSON}")


if __name__ == "__main__":
    if not TRAIN_JSON.exists():
        print(f"❌ Error: Cannot locate {TRAIN_JSON}")
        sys.exit(1)
    if not VAL_JSON.exists():
        print(f"❌ Error: Cannot locate {VAL_JSON}")
        sys.exit(1)

    print("Auditing train.json and val.json...")
    t_info = inspect_json_file(TRAIN_JSON)
    v_info = inspect_json_file(VAL_JSON)
    generate_report(t_info, v_info)