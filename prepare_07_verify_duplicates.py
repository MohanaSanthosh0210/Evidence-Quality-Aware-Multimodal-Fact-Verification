
from pathlib import Path
import json
import hashlib
from collections import defaultdict

PROJECT = Path(__file__).resolve().parent
RAW = PROJECT / "data" / "raw" / "AVerImaTeC_Shared_Task"

COLLECTIONS = {
    "train": (
        RAW / "Knowledge_Store" / "train" /
        "text_related" / "image_related_store_text_train"
    ),
    "val_image_related": (
        RAW / "Knowledge_Store" / "converted_datastore" /
        "text_related" / "image_related_store_text_val"
    )
}


def canonical_hash(record):
    content = json.dumps(
        record,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":")
    )
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


for name, folder in COLLECTIONS.items():

    print(f"\n========== {name.upper()} ==========")

    url_locations = defaultdict(list)
    hash_locations = defaultdict(list)

    total_records = 0

    for path in sorted(folder.glob("*.json")):

        with open(path, "r", encoding="utf-8-sig") as f:

            for line_number, line in enumerate(f, 1):

                if not line.strip():
                    continue

                record = json.loads(line)
                total_records += 1

                claim_id = str(record.get("claim_id", ""))
                url = record.get("url", "")

                location = {
                    "file": path.name,
                    "line": line_number,
                    "claim_id": claim_id
                }

                if url:
                    url_locations[url].append(location)

                digest = canonical_hash(record)
                hash_locations[digest].append(location)

    exact_duplicate_groups = [
        locations for locations in hash_locations.values()
        if len(locations) > 1
    ]

    repeated_url_groups = [
        locations for locations in url_locations.values()
        if len(locations) > 1
    ]

    exact_extra_records = sum(
        len(group) - 1 for group in exact_duplicate_groups
    )

    repeated_url_extra_records = sum(
        len(group) - 1 for group in repeated_url_groups
    )

    print("Total records:", total_records)
    print("Unique exact record hashes:", len(hash_locations))
    print("Exact duplicate groups:", len(exact_duplicate_groups))
    print("Exact duplicate extra records:", exact_extra_records)
    print("Repeated URL groups:", len(repeated_url_groups))
    print("Repeated URL extra records:", repeated_url_extra_records)

    print("\nSample exact duplicate groups:")

    for group in exact_duplicate_groups[:5]:
        print(group)

print("\nDuplicate verification completed.")
