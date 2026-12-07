
from pathlib import Path
import json
import csv
from collections import Counter, defaultdict

PROJECT = Path(__file__).resolve().parent
RAW = PROJECT / "data" / "raw" / "AVerImaTeC_Shared_Task"

OUTPUT = (
    PROJECT / "data" / "processed" /
    "dataset_mappings" / "cross_claim_diagnostics"
)
OUTPUT.mkdir(parents=True, exist_ok=True)

COLLECTIONS = {
    "train": (
        RAW / "Knowledge_Store" / "train" /
        "text_related" / "image_related_store_text_train",
        793
    ),
    "val": (
        RAW / "Knowledge_Store" / "converted_datastore" /
        "text_related" / "image_related_store_text_val",
        152
    )
}


def load_records(folder):

    records_by_file = {}
    all_records = []

    for path in sorted(
        folder.glob("*.json"),
        key=lambda p: int(p.stem)
    ):

        file_index = int(path.stem)
        records = []

        with open(path, "r", encoding="utf-8-sig") as f:

            for line_number, line in enumerate(f, 1):

                if not line.strip():
                    continue

                record = json.loads(line)

                if not isinstance(record, dict):
                    continue

                item = {
                    "file_index": file_index,
                    "line_number": line_number,
                    "claim_id": str(record.get("claim_id", "")),
                    "url": str(record.get("url", "")),
                    "url2text": record.get("url2text") or []
                }

                records.append(item)
                all_records.append(item)

        records_by_file[file_index] = records

    return records_by_file, all_records


def inspect_split(split, folder, expected_claims):

    print(f"\n========== {split.upper()} ==========")

    records_by_file, all_records = load_records(folder)

    file_owner_counts = Counter()
    foreign_records = []
    invalid_ids = []
    missing_own_ids = []
    duplicate_urls = defaultdict(set)

    for file_index, records in records_by_file.items():

        own_count = 0

        for record in records:

            claim_id = record["claim_id"]

            if not claim_id.isdigit():
                invalid_ids.append(record)
                continue

            claim_id_int = int(claim_id)

            if not 0 <= claim_id_int < expected_claims:
                invalid_ids.append(record)
                continue

            file_owner_counts[claim_id] += 1

            if claim_id_int == file_index:
                own_count += 1

            else:
                foreign_records.append(record)

            if record["url"]:
                duplicate_urls[record["url"]].add(file_index)

        if own_count == 0:
            missing_own_ids.append(file_index)

    # --------------------------------------------------
    # Check whether foreign records also exist in the
    # file corresponding to their record-level claim_id.
    # --------------------------------------------------

    counterpart_found = 0
    counterpart_not_found = 0

    details = []

    for record in foreign_records:

        claim_id = record["claim_id"]
        target_file = int(claim_id)

        target_records = records_by_file.get(target_file, [])

        same_url = bool(record["url"]) and any(
            item["url"] == record["url"]
            for item in target_records
        )

        if same_url:
            counterpart_found += 1
        else:
            counterpart_not_found += 1

        details.append({
            "split": split,
            "source_filename": f"{record['file_index']}.json",
            "line_number": record["line_number"],
            "record_claim_id": claim_id,
            "source_url": record["url"],
            "matching_url_in_claim_file": same_url
        })

    print("Total records:", len(all_records))
    print("Unique record claim IDs:", len(file_owner_counts))
    print("Foreign-claim records:", len(foreign_records))
    print("Invalid/out-of-range IDs:", len(invalid_ids))
    print("Files without own-claim records:", len(missing_own_ids))
    print("Foreign records also found in target file:", counterpart_found)
    print("Foreign records NOT found in target file:", counterpart_not_found)

    print("\nFiles without own-claim records (first 30):")
    print(missing_own_ids[:30])

    print("\nRecord counts by claim ID (first 20):")
    for claim_id, count in file_owner_counts.most_common(20):
        print(claim_id, count)

    print("\nForeign record examples:")
    for item in details[:10]:
        print(item)

    # Save detailed mismatch table
    csv_path = OUTPUT / f"{split}_cross_claim_records.csv"

    if details:
        with open(
            csv_path, "w", newline="", encoding="utf-8-sig"
        ) as f:

            writer = csv.DictWriter(
                f,
                fieldnames=list(details[0].keys())
            )

            writer.writeheader()
            writer.writerows(details)

    # Save summary
    summary = {
        "split": split,
        "total_records": len(all_records),
        "unique_record_claim_ids": len(file_owner_counts),
        "foreign_claim_records": len(foreign_records),
        "invalid_or_out_of_range_ids": len(invalid_ids),
        "files_without_own_claim_records": missing_own_ids,
        "foreign_records_found_in_target_file": counterpart_found,
        "foreign_records_not_found_in_target_file": counterpart_not_found
    }

    with open(
        OUTPUT / f"{split}_cross_claim_summary.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(summary, f, indent=4)


for split, (folder, expected_claims) in COLLECTIONS.items():
    inspect_split(split, folder, expected_claims)

print("\nCross-claim investigation completed.")
print("Reports saved to:", OUTPUT)
