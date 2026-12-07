
from pathlib import Path
import json
from collections import Counter

PROJECT = Path(__file__).resolve().parent
RAW = PROJECT / "data" / "raw" / "AVerImaTeC_Shared_Task"

TRAIN_TEXT = (
    RAW / "Knowledge_Store" / "train" /
    "text_related" / "image_related_store_text_train"
)

VAL_ROOT = (
    RAW / "Knowledge_Store" / "converted_datastore" /
    "text_related"
)

COLLECTIONS = {
    "train_image_related_text": TRAIN_TEXT,
    "val_image_related_text": (
        VAL_ROOT / "image_related_store_text_val"
    ),
    "val_text_related_text": (
        VAL_ROOT / "text_related_store_text_val"
    )
}


def inspect_collection(name, folder):

    print(f"\n{'=' * 65}")
    print(name)
    print("=" * 65)

    if not folder.exists():
        print("MISSING DIRECTORY:", folder)
        return

    files = sorted(
        folder.glob("*.json"),
        key=lambda p: int(p.stem) if p.stem.isdigit() else -1
    )

    print("Directory:", folder)
    print("Number of JSON files:", len(files))

    total_records = 0
    empty_records = 0
    invalid_lines = 0
    missing_claim_ids = 0

    claim_ids = Counter()
    filename_mismatches = Counter()
    file_samples = []

    for path in files:

        file_record_count = 0
        first_ids = []

        with open(path, "r", encoding="utf-8-sig") as f:

            for line_number, line in enumerate(f, 1):

                if not line.strip():
                    continue

                try:
                    record = json.loads(line)

                except json.JSONDecodeError:
                    invalid_lines += 1
                    continue

                if not isinstance(record, dict):
                    continue

                file_record_count += 1
                total_records += 1

                claim_id = record.get("claim_id")

                if claim_id is None or str(claim_id).strip() == "":
                    missing_claim_ids += 1
                    continue

                claim_id = str(claim_id)
                claim_ids[claim_id] += 1

                if len(first_ids) < 5:
                    first_ids.append(claim_id)

                if path.stem != claim_id:
                    filename_mismatches[path.stem] += 1

                fragments = record.get("url2text") or []

                if not isinstance(fragments, list):
                    fragments = [str(fragments)]

                text = " ".join(
                    str(x) for x in fragments if x is not None
                )

                if not text.strip():
                    empty_records += 1

        if path.stem in {"0", "1", "41", "42", "43", "151"}:
            file_samples.append({
                "filename": path.name,
                "records": file_record_count,
                "first_claim_ids": first_ids
            })

    print("\nTOTAL RECORDS:", total_records)
    print("EMPTY TEXT RECORDS:", empty_records)
    print("INVALID JSON LINES:", invalid_lines)
    print("RECORDS WITHOUT CLAIM ID:", missing_claim_ids)

    print("\nUNIQUE CLAIM IDs:", len(claim_ids))
    print("CLAIM IDs with most records:")
    for claim_id, count in claim_ids.most_common(15):
        print(f"  {claim_id}: {count}")

    print("\nFILENAME / CLAIM ID MISMATCHES:")
    print("Files containing mismatched IDs:", len(filename_mismatches))
    print("Total mismatched records:", sum(filename_mismatches.values()))

    print("\nSAMPLE FILE DETAILS:")
    for sample in file_samples:
        print(sample)


for name, folder in COLLECTIONS.items():
    inspect_collection(name, folder)

print("\n" + "=" * 65)
print("OWNERSHIP INSPECTION COMPLETED")
print("=" * 65)
