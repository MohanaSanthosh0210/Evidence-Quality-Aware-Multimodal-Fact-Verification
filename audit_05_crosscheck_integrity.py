import json
import os
import sys
import zipfile
from collections import Counter
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR

DATA_DIR = PROJECT_ROOT / "data" / "raw" / "AVerImaTeC_Shared_Task"
TRAIN_JSON = DATA_DIR / "train.json"
VAL_JSON = DATA_DIR / "val.json"
KS_DIR = DATA_DIR / "Knowledge_Store"

TRAIN_TEXT_ZIP = KS_DIR / "train" / "text_related.zip"
VAL_ZIP = KS_DIR / "val.zip"

REPORT_DIR = PROJECT_ROOT / "data" / "processed" / "audit_reports"
REPORT_TXT = REPORT_DIR / "audit_05_crosscheck_report.txt"
REPORT_JSON = REPORT_DIR / "audit_05_crosscheck_summary.json"


def inspect_evidence_archives():
    with open(TRAIN_JSON, "r", encoding="utf-8") as f:
        train_data = json.load(f)
    with open(VAL_JSON, "r", encoding="utf-8") as f:
        val_data = json.load(f)

    # AVerImaTeC claim IDs are indexed 0..N-1 or represented by string keys in knowledge store
    train_indices = set(range(len(train_data)))
    val_indices = set(range(len(val_data)))

    # Audit Train Text Archive
    train_ev_files = set()
    sample_train_doc = None
    if TRAIN_TEXT_ZIP.exists():
        with zipfile.ZipFile(TRAIN_TEXT_ZIP, "r") as z:
            for info in z.infolist():
                if not info.is_dir() and info.filename.endswith(".json"):
                    fname = Path(info.filename).name
                    train_ev_files.add(fname)
                    if sample_train_doc is None:
                        try:
                            sample_train_doc = json.loads(
                                z.read(info.filename).decode("utf-8")
                            )
                        except Exception:
                            pass

    # Audit Val Archive
    val_ev_files = set()
    sample_val_doc = None
    if VAL_ZIP.exists():
        with zipfile.ZipFile(VAL_ZIP, "r") as z:
            for info in z.infolist():
                if not info.is_dir() and info.filename.endswith(".json"):
                    fname = Path(info.filename).name
                    val_ev_files.add(fname)
                    if sample_val_doc is None:
                        try:
                            sample_val_doc = json.loads(
                                z.read(info.filename).decode("utf-8")
                            )
                        except Exception:
                            pass

    # Map evidence filenames to claims
    # Filenames in AVerImaTeC KS follow pattern: <claim_id>_... or <index>.json
    train_claims_with_evidence = set()
    for fname in train_ev_files:
        prefix = fname.split("_")[0].split(".")[0]
        if prefix.isdigit():
            train_claims_with_evidence.add(int(prefix))

    val_claims_with_evidence = set()
    for fname in val_ev_files:
        prefix = fname.split("_")[0].split(".")[0]
        if prefix.isdigit():
            val_claims_with_evidence.add(int(prefix))

    return {
        "train_claims_total": len(train_data),
        "train_ev_files_count": len(train_ev_files),
        "train_claims_covered": len(
            train_claims_with_evidence.intersection(train_indices)
        ),
        "sample_train_schema_keys": (
            list(sample_train_doc.keys()) if sample_train_doc else []
        ),
        "val_claims_total": len(val_data),
        "val_ev_files_count": len(val_ev_files),
        "val_claims_covered": len(
            val_claims_with_evidence.intersection(val_indices)
        ),
        "sample_val_schema_keys": (
            list(sample_val_doc.keys()) if sample_val_doc else []
        ),
    }


def generate_report(results):
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    lines = []
    lines.append("==========================================================")
    lines.append("   AVerImaTeC DATASET AUDIT STEP 5: INTEGRITY CROSSCHECK  ")
    lines.append("==========================================================\n")

    lines.append(f"Project Directory: {PROJECT_ROOT}\n")

    lines.append("--- 1. TRAINING SET EVIDENCE COVERAGE ---")
    lines.append(f"Total Train Claims: {results['train_claims_total']}")
    lines.append(
        f"Total Scraped Text Evidence JSONs: {results['train_ev_files_count']}"
    )
    lines.append(
        f"Train Claims with Direct Evidence Files: {results['train_claims_covered']} / {results['train_claims_total']}"
    )
    lines.append(
        f"Scraped Evidence JSON Keys: {results['sample_train_schema_keys']}\n"
    )

    lines.append("--- 2. VALIDATION SET EVIDENCE COVERAGE ---")
    lines.append(f"Total Val Claims: {results['val_claims_total']}")
    lines.append(
        f"Total Scraped Evidence JSONs in val.zip: {results['val_ev_files_count']}"
    )
    lines.append(
        f"Val Claims with Direct Evidence Files: {results['val_claims_covered']} / {results['val_claims_total']}"
    )
    lines.append(
        f"Scraped Evidence JSON Keys: {results['sample_val_schema_keys']}\n"
    )

    lines.append("==========================================================")

    report_content = "\n".join(lines)

    with open(REPORT_TXT, "w", encoding="utf-8") as f:
        f.write(report_content)

    with open(REPORT_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(report_content)
    print(f"\n✅ Audit Step 5 complete. Reports saved to:")
    print(f"   - Text Report: {REPORT_TXT}")
    print(f"   - JSON Summary: {REPORT_JSON}")


if __name__ == "__main__":
    if not TRAIN_JSON.exists() or not VAL_JSON.exists():
        print("❌ Error: JSON files missing.")
        sys.exit(1)

    print("Running cross-check integrity audit...")
    res = inspect_evidence_archives()
    generate_report(res)