
#!/usr/bin/env python3
"""
AVerImaTeC Second-Pass Dataset Audit
Read-only verification of train.json, val.json and extracted validation evidence.

Run from any directory:
python audit_02_verify_report.py
"""

import json
import re
from pathlib import Path
from collections import Counter

# --------------------------------------------------
# PATHS
# --------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

DATASET = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "AVerImaTeC_Shared_Task"
)

VAL_EVIDENCE = (
    DATASET
    / "Knowledge_Store"
    / "val_extracted"
)

IMAGE_DIR = DATASET / "images"

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "audit_reports"
)

# --------------------------------------------------
# HELPERS
# --------------------------------------------------

def log(message, report):
    print(message, flush=True)
    report.append(message)


def load_json(path):
    with open(path, "r", encoding="utf-8-sig") as f:
        return json.load(f)


def normalize_key(key):
    return re.sub(r"[^a-z0-9]", "", str(key).lower())


def find_records(data):

    if isinstance(data, list):
        return data, "<root list>"

    if isinstance(data, dict):

        candidates = []

        for key, value in data.items():

            if (
                isinstance(value, list)
                and value
                and any(isinstance(x, dict) for x in value[:10])
            ):
                candidates.append((key, value))

        if len(candidates) == 1:
            return candidates[0][1], str(candidates[0][0])

        if candidates:

            preferred = [
                item for item in candidates
                if any(
                    word in str(item[0]).lower()
                    for word in ("claim", "data", "record", "sample")
                )
            ]

            if len(preferred) == 1:
                return preferred[0][1], str(preferred[0][0])

            return candidates[0][1], (
                str(candidates[0][0])
                + " (first plausible list; inspect schema)"
            )

    raise ValueError("Could not identify claim records.")


def walk(obj):

    if isinstance(obj, dict):

        for key, value in obj.items():

            yield key, value

            yield from walk(value)

    elif isinstance(obj, list):

        for value in obj:
            yield from walk(value)


def get_claim_id(record):

    id_keys = {"claimid", "id"}

    for key, value in walk(record):

        if (
            normalize_key(key) in id_keys
            and value is not None
            and not isinstance(value, (dict, list))
        ):
            return str(value).strip()

    return None


def collect_values(record, keywords):

    values = []

    for key, value in walk(record):

        key_lower = str(key).lower()

        if (
            any(word in key_lower for word in keywords)
            and value not in (None, "", [], {})
        ):
            values.append(value)

    return values


def flatten_references(values):

    references = []

    def add(value):

        if isinstance(value, str):

            value = value.strip()

            if value:
                references.append(value)

        elif isinstance(value, (int, float)):

            references.append(str(value))

        elif isinstance(value, list):

            for item in value:
                add(item)

        elif isinstance(value, dict):

            for key, item in value.items():

                if any(
                    word in str(key).lower()
                    for word in (
                        "path", "file", "image",
                        "url", "name", "id"
                    )
                ):
                    add(item)

    for value in values:
        add(value)

    return references


# --------------------------------------------------
# AUDIT
# --------------------------------------------------

def main():

    report = []

    print("\nAVerImaTeC SECOND-PASS AUDIT")
    print("=" * 55)

    if not DATASET.exists():

        print("ERROR: Dataset directory not found:")
        print(DATASET)

        return

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    split_results = {}

    # ----------------------------------------------
    # 1. TRAIN AND VALIDATION JSON
    # ----------------------------------------------

    for split in ("train", "val"):

        path = DATASET / f"{split}.json"

        log(f"\n[{split.upper()} JSON]", report)

        if not path.exists():

            log(f"FAIL: Missing {path}", report)
            continue

        try:

            data = load_json(path)

            records, collection_name = find_records(data)

            ids = [
                get_claim_id(record)
                for record in records
                if isinstance(record, dict)
            ]

            valid_ids = [x for x in ids if x is not None]

            unique_ids = set(valid_ids)

            duplicate_ids = [
                key
                for key, count in Counter(valid_ids).items()
                if count > 1
            ]

            image_refs = []

            claims_with_images = 0

            field_counts = Counter()

            for record in records:

                if not isinstance(record, dict):
                    continue

                for key, _ in walk(record):
                    field_counts[str(key)] += 1

                values = collect_values(
                    record,
                    ("image", "picture", "photo", "visual")
                )

                refs = flatten_references(values)

                if refs:

                    claims_with_images += 1

                    image_refs.extend(refs)

            split_results[split] = {
                "records": records,
                "ids": unique_ids,
                "duplicate_ids": duplicate_ids,
            }

            log(f"Record collection: {collection_name}", report)

            log(f"Total records: {len(records)}", report)

            log(f"Records with IDs: {len(valid_ids)}", report)

            log(f"Unique IDs: {len(unique_ids)}", report)

            log(f"Duplicate IDs: {len(duplicate_ids)}", report)

            log(
                f"Claims with image-like fields: {claims_with_images}",
                report
            )

            log(
                f"Values in image-like fields: {len(image_refs)}",
                report
            )

            log(
                f"Top fields: {field_counts.most_common(25)}",
                report
            )

            if duplicate_ids:

                log(
                    f"Duplicate ID examples: {duplicate_ids[:20]}",
                    report
                )

        except Exception as error:

            log(
                f"ERROR reading {split}.json: {error}",
                report
            )

    # ----------------------------------------------
    # 2. VALIDATION EVIDENCE JSON MAPPING
    # ----------------------------------------------

    log("\n[VALIDATION EVIDENCE AUDIT]", report)

    evidence_ids = []

    json_count = 0

    url2text_items = 0

    if VAL_EVIDENCE.exists():

        json_files = sorted(VAL_EVIDENCE.rglob("*.json"))

        json_count = len(json_files)

        log(f"JSON files found: {json_count}", report)

        for index, path in enumerate(json_files, start=1):

            try:

                data = load_json(path)

                if not isinstance(data, dict):
                    continue

                claim_id = get_claim_id(data)

                if claim_id is not None:
                    evidence_ids.append(claim_id)

                for key, value in walk(data):

                    if (
                        normalize_key(key) == "url2text"
                        and isinstance(value, list)
                    ):
                        url2text_items += len(value)

                if index % 5000 == 0:

                    print(
                        f"Parsed {index}/{json_count} JSON files...",
                        flush=True
                    )

            except Exception as error:

                log(
                    f"JSON parse error: {path} | {error}",
                    report
                )

        evidence_id_set = set(evidence_ids)

        evidence_counts = Counter(evidence_ids)

        duplicate_evidence_ids = sum(
            count - 1
            for count in evidence_counts.values()
            if count > 1
        )

        log(
            f"Files with explicit claim IDs: {len(evidence_ids)}",
            report
        )

        log(
            f"Unique evidence claim IDs: {len(evidence_id_set)}",
            report
        )

        log(
            f"Duplicate claim ID occurrences: {duplicate_evidence_ids}",
            report
        )

        log(
            f"Total url2text list items: {url2text_items}",
            report
        )

        if "val" in split_results:

            validation_ids = split_results["val"]["ids"]

            matched = validation_ids & evidence_id_set

            missing = validation_ids - evidence_id_set

            extra = evidence_id_set - validation_ids

            log(
                f"Validation claim IDs: {len(validation_ids)}",
                report
            )

            log(
                f"Matched validation IDs: {len(matched)}",
                report
            )

            log(
                f"Missing validation IDs: {len(missing)}",
                report
            )

            log(
                f"Extra evidence IDs: {len(extra)}",
                report
            )

            log(
                f"Missing ID examples: {sorted(missing)[:20]}",
                report
            )

            log(
                f"Extra ID examples: {sorted(extra)[:20]}",
                report
            )

    else:

        log(
            f"Validation evidence folder not found: {VAL_EVIDENCE}",
            report
        )

    # ----------------------------------------------
    # 3. EXTRACTED IMAGE INVENTORY
    # ----------------------------------------------

    log("\n[EXTRACTED IMAGE INVENTORY]", report)

    if IMAGE_DIR.exists():

        extensions = {
            ".jpg", ".jpeg", ".png",
            ".webp", ".bmp"
        }

        image_count = sum(
            1
            for path in IMAGE_DIR.rglob("*")
            if path.is_file()
            and path.suffix.lower() in extensions
        )

        log(
            f"Extracted image files: {image_count}",
            report
        )

    else:

        log("Images folder not found.", report)

    # ----------------------------------------------
    # 4. PREVIOUS REPORT ARITHMETIC
    # ----------------------------------------------

    log("\n[PREVIOUS REPORT ARITHMETIC]", report)

    calculations = {
        "210 / 793": 210 / 793,
        "1183 / 152": 1183 / 152,
        "1393 / 945": 1393 / 945,
    }

    for expression, result in calculations.items():

        log(
            f"{expression} = {result:.4f} ({result * 100:.2f}%)",
            report
        )

    # ----------------------------------------------
    # 5. INTERPRETATION WARNINGS
    # ----------------------------------------------

    log("\n[INTERPRETATION]", report)

    log(
        "Image-like field counts are preliminary schema counts, "
        "not certified image-reference totals.",
        report
    )

    log(
        "url2text list-item counts are not automatically QA-pair counts.",
        report
    )

    log(
        "Evidence coverage is assessed using explicit claim_id matching.",
        report
    )

    log(
        "No source JSON files or ZIP archives were modified.",
        report
    )

    log(
        "Blind test archive was not extracted or inspected.",
        report
    )

    # ----------------------------------------------
    # 6. SAVE REPORT
    # ----------------------------------------------

    report_path = (
        OUTPUT_DIR / "audit_02_verification_report.txt"
    )

    report_path.write_text(
        "\n".join(report) + "\n",
        encoding="utf-8"
    )

    print("\n" + "=" * 55)

    print("AUDIT FINISHED")

    print(f"Report saved at:\n{report_path}")

    print("=" * 55)


if __name__ == "__main__":
    main()
