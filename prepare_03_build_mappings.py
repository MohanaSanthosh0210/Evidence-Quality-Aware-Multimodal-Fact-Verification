
from pathlib import Path
import json
import csv

# ==================================================
# 1. PATHS
# ==================================================

PROJECT = Path(__file__).resolve().parent
RAW = PROJECT / "data" / "raw" / "AVerImaTeC_Shared_Task"

OUT = PROJECT / "data" / "processed" / "dataset_mappings"
OUT.mkdir(parents=True, exist_ok=True)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

image_rows = []
evidence_rows = []
validation_report = {}


# ==================================================
# 2. HELPER FUNCTIONS
# ==================================================

def write_csv(filename, rows):

    path = OUT / filename

    if not rows:
        print(f"No records to write: {filename}")
        return

    with open(path, "w", newline="", encoding="utf-8-sig") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)

    print(f"Created: {path}")


def read_evidence_records(path):

    """Read JSON or JSONL evidence files."""

    content = path.read_text(encoding="utf-8-sig")

    try:
        data = json.loads(content)

        if isinstance(data, dict):
            return [data]

        if isinstance(data, list):
            return data

    except json.JSONDecodeError:
        pass

    records = []

    for line_number, line in enumerate(content.splitlines(), 1):

        if not line.strip():
            continue

        try:
            records.append(json.loads(line))

        except json.JSONDecodeError as error:
            print(
                f"WARNING: Invalid JSON line "
                f"{line_number} in {path.name}: {error}"
            )

    return records


def find_image_store(parent, expected_name):

    matches = [
        p for p in parent.rglob(expected_name)
        if p.is_dir()
    ]

    if len(matches) != 1:
        raise RuntimeError(
            f"Expected exactly one {expected_name} directory; "
            f"found {len(matches)}: {matches}"
        )

    return matches[0]


def relative_path(path):

    return str(path.relative_to(PROJECT))


# ==================================================
# 3. PROCESS EACH DATASET SPLIT
# ==================================================

for split in ["train", "val"]:

    print(f"\n========== PROCESSING {split.upper()} ==========")

    json_path = RAW / f"{split}.json"

    with open(json_path, "r", encoding="utf-8") as f:
        claims = json.load(f)

    claim_count = len(claims)

    # Original shared claim images
    shared_images = RAW / "images"

    # Knowledge Store paths
    if split == "train":

        ks_root = RAW / "Knowledge_Store" / "train"

        image_store = find_image_store(
            ks_root / "image_related",
            "image_related_store_image_train"
        )

        text_store = (
            ks_root / "text_related" /
            "image_related_store_text_train"
        )

    else:

        ks_root = RAW / "Knowledge_Store" / "converted_datastore"

        image_store = find_image_store(
            ks_root / "image_related",
            "image_related_store_image_val"
        )

        text_candidates = [
            p for p in ks_root.rglob("*.json")
            if p.stem.isdigit()
        ]

        text_store = None

    if split == "train" and not text_store.exists():
        raise FileNotFoundError(text_store)

    if split == "val" and not text_candidates:
        raise FileNotFoundError(
            "No numeric validation text evidence JSON files found."
        )

    # --------------------------------------------------
    # 3A. ORIGINAL CLAIM IMAGE MAPPING
    # --------------------------------------------------

    missing_claim_images = 0
    missing_input_images = 0

    for claim_index, claim in enumerate(claims):

        for filename in claim.get("claim_images", []):

            path = shared_images / filename
            exists = path.is_file()

            if not exists:
                missing_claim_images += 1

            image_rows.append({
                "split": split,
                "claim_index": claim_index,
                "relationship": "claim_image",
                "question_index": "",
                "image_filename": filename,
                "image_path": (
                    relative_path(path) if exists else ""
                ),
                "exists": exists
            })

        for question_index, question in enumerate(
            claim.get("questions", [])
        ):

            for filename in question.get("input_images", []):

                path = shared_images / filename
                exists = path.is_file()

                if not exists:
                    missing_input_images += 1

                image_rows.append({
                    "split": split,
                    "claim_index": claim_index,
                    "relationship": "question_input_image",
                    "question_index": question_index,
                    "image_filename": filename,
                    "image_path": (
                        relative_path(path) if exists else ""
                    ),
                    "exists": exists
                })

    # --------------------------------------------------
    # 3B. KNOWLEDGE STORE IMAGE EVIDENCE
    # --------------------------------------------------

    image_evidence_count = 0
    missing_image_folders = []

    for claim_index in range(claim_count):

        folder = image_store / str(claim_index)

        if not folder.is_dir():
            missing_image_folders.append(claim_index)
            continue

        for path in folder.rglob("*"):

            if not path.is_file():
                continue

            if path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue

            image_evidence_count += 1

            evidence_rows.append({
                "split": split,
                "claim_index": claim_index,
                "evidence_type": "image",
                "evidence_filename": path.name,
                "evidence_path": relative_path(path),
                "record_index": "",
                "source_url": "",
                "text_fragment_count": "",
                "text_character_count": "",
                "empty_extraction": ""
            })

    # --------------------------------------------------
    # 3C. KNOWLEDGE STORE TEXT EVIDENCE
    # --------------------------------------------------

    if split == "train":

        text_files = sorted(
            text_store.glob("*.json"),
            key=lambda p: int(p.stem) if p.stem.isdigit() else -1
        )

    else:

        text_files = sorted(
            text_candidates,
            key=lambda p: int(p.stem)
        )

    text_record_count = 0
    empty_text_count = 0
    claim_id_mismatches = []
    missing_text_files = []

    available_text_ids = {
        int(path.stem)
        for path in text_files
        if path.stem.isdigit()
    }

    for claim_index in range(claim_count):

        if claim_index not in available_text_ids:
            missing_text_files.append(claim_index)

    for path in text_files:

        if not path.stem.isdigit():
            continue

        file_claim_index = int(path.stem)

        records = read_evidence_records(path)

        for record_index, record in enumerate(records):

            text_record_count += 1

            record_claim_id = str(record.get("claim_id", ""))

            if record_claim_id != str(file_claim_index):

                claim_id_mismatches.append({
                    "filename_index": file_claim_index,
                    "record_claim_id": record_claim_id
                })

            fragments = record.get("url2text") or []

            if not isinstance(fragments, list):
                fragments = [str(fragments)]

            extracted_text = "\n".join(
                str(fragment) for fragment in fragments
                if fragment is not None
            )

            is_empty = not extracted_text.strip()

            if is_empty:
                empty_text_count += 1

            evidence_rows.append({
                "split": split,
                "claim_index": file_claim_index,
                "evidence_type": "text",
                "evidence_filename": path.name,
                "evidence_path": relative_path(path),
                "record_index": record_index,
                "source_url": record.get("url", ""),
                "text_fragment_count": len(fragments),
                "text_character_count": len(extracted_text),
                "empty_extraction": is_empty
            })

    # --------------------------------------------------
    # 3D. VALIDATION REPORT
    # --------------------------------------------------

    validation_report[split] = {
        "claim_count": claim_count,
        "claim_image_references_missing": missing_claim_images,
        "question_input_image_references_missing": missing_input_images,
        "knowledge_store_image_evidence_count": image_evidence_count,
        "missing_image_evidence_folders": missing_image_folders,
        "text_evidence_file_count": len(text_files),
        "text_evidence_record_count": text_record_count,
        "empty_text_extractions": empty_text_count,
        "missing_text_evidence_files": missing_text_files,
        "text_claim_id_mismatches": claim_id_mismatches
    }

    print("Claims:", claim_count)
    print("Image evidence:", image_evidence_count)
    print("Text evidence records:", text_record_count)
    print("Empty text extractions:", empty_text_count)
    print("Missing claim images:", missing_claim_images)
    print("Missing question input images:", missing_input_images)
    print("Missing image folders:", len(missing_image_folders))
    print("Missing text files:", len(missing_text_files))
    print("Claim ID mismatches:", len(claim_id_mismatches))


# ==================================================
# 4. SAVE OUTPUTS
# ==================================================

write_csv(
    "claim_image_mapping.csv",
    image_rows
)

write_csv(
    "claim_evidence_mapping.csv",
    evidence_rows
)

report_path = OUT / "mapping_validation_report.json"

with open(report_path, "w", encoding="utf-8") as f:
    json.dump(validation_report, f, indent=4)

print("\n====================================")
print("CLAIM MAPPING COMPLETED")
print("====================================")
print("Total image mapping rows:", len(image_rows))
print("Total evidence mapping rows:", len(evidence_rows))
print("Output directory:", OUT)
print("Validation report:", report_path)
