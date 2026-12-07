
from pathlib import Path
import json
from collections import Counter

PROJECT = Path(__file__).resolve().parent
RAW = PROJECT / "data" / "raw" / "AVerImaTeC_Shared_Task"
REPORT = (
    PROJECT / "data" / "processed" /
    "dataset_mappings" / "mapping_validation_report.json"
)

with open(REPORT, "r", encoding="utf-8") as f:
    report = json.load(f)


# --------------------------------------------------
# 1. SHOW MISMATCH EXAMPLES
# --------------------------------------------------

for split in ["train", "val"]:

    print(f"\n========== {split.upper()} MISMATCHES ==========")

    mismatches = report[split]["text_claim_id_mismatches"]

    print("Total mismatches:", len(mismatches))

    for item in mismatches[:15]:
        print(item)


# --------------------------------------------------
# 2. INSPECT VALIDATION JSON FILE LOCATIONS
# --------------------------------------------------

print("\n========== VALIDATION JSON FILES ==========")

val_root = RAW / "Knowledge_Store" / "converted_datastore"

val_files = sorted(
    [
        p for p in val_root.rglob("*.json")
        if p.stem.isdigit()
    ],
    key=lambda p: (int(p.stem), str(p))
)

print("Total numeric JSON files:", len(val_files))

for path in val_files[:20]:
    print(path.relative_to(val_root))


# --------------------------------------------------
# 3. CHECK DUPLICATE FILENAMES
# --------------------------------------------------

stem_counts = Counter(p.stem for p in val_files)

duplicates = {
    stem: count
    for stem, count in stem_counts.items()
    if count > 1
}

print("\nDuplicate numeric filenames:", len(duplicates))
print("Examples:", list(duplicates.items())[:20])


# --------------------------------------------------
# 4. INSPECT A FEW VALIDATION FILES
# --------------------------------------------------

print("\n========== VALIDATION RECORD SAMPLES ==========")

for path in val_files[:5]:

    with open(path, "r", encoding="utf-8") as f:
        content = f.read()

    try:
        data = json.loads(content)

        records = (
            data if isinstance(data, list)
            else [data] if isinstance(data, dict)
            else []
        )

        print("\nFile:", path.relative_to(val_root))
        print("File stem:", path.stem)
        print("Records:", len(records))

        for record in records[:3]:
            if isinstance(record, dict):
                print(
                    "claim_id:", record.get("claim_id"),
                    "| URL:", str(record.get("url", ""))[:100]
                )

    except json.JSONDecodeError:
        print("Could not parse as one JSON document:", path)


# --------------------------------------------------
# 5. CHECK TRAINING TEXT FILE LOCATIONS
# --------------------------------------------------

print("\n========== TRAINING TEXT FILES ==========")

train_root = (
    RAW / "Knowledge_Store" / "train" / "text_related"
)

train_files = sorted(
    train_root.rglob("*.json"),
    key=lambda p: str(p)
)

print("Total training JSON files:", len(train_files))

for path in train_files[:15]:
    print(path.relative_to(train_root))


print("\n========== DIAGNOSTIC COMPLETED ==========")
