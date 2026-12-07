
from pathlib import Path
import json
import csv
import zipfile

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent

RAW = PROJECT_ROOT / "data" / "raw" / "AVerImaTeC_Shared_Task"

OUTPUT = PROJECT_ROOT / "data" / "processed" / "dataset_manifest"

OUTPUT.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. DIRECTORIES TO INVENTORY
# --------------------------------------------------

DIRECTORIES = {
    "shared_images": RAW / "images",
    "training_image_evidence":
        RAW / "Knowledge_Store" / "train" / "image_related",
    "training_text_evidence":
        RAW / "Knowledge_Store" / "train" / "text_related",
    "validation_evidence":
        RAW / "Knowledge_Store" / "converted_datastore",
}


# --------------------------------------------------
# 3. INVENTORY EXTRACTED DIRECTORIES
# --------------------------------------------------

directory_records = []

for name, folder in DIRECTORIES.items():

    if not folder.exists():
        print(f"WARNING: Missing directory: {folder}")
        continue

    file_count = 0
    total_bytes = 0

    for file in folder.rglob("*"):
        if file.is_file():
            file_count += 1
            total_bytes += file.stat().st_size

    directory_records.append({
        "collection": name,
        "path": str(folder),
        "file_count": file_count,
        "total_bytes": total_bytes,
        "size_GiB": round(total_bytes / (1024 ** 3), 3)
    })

    print(f"{name}: {file_count} files")


# --------------------------------------------------
# 4. INSPECT JSON DATASETS
# --------------------------------------------------

json_records = []

for filename in ["train.json", "val.json"]:

    file_path = RAW / filename

    if not file_path.exists():
        print(f"WARNING: Missing {filename}")
        continue

    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    record = {
        "filename": filename,
        "claim_count": len(data) if isinstance(data, list) else None,
        "top_level_type": type(data).__name__,
        "first_record_keys": (
            list(data[0].keys())
            if isinstance(data, list) and data
            else []
        )
    }

    json_records.append(record)

    print(f"{filename}: {record['claim_count']} claims")


# --------------------------------------------------
# 5. INSPECT ZIP ARCHIVES
# --------------------------------------------------

ARCHIVES = [
    RAW / "images.zip",
    RAW / "Knowledge_Store" / "train" / "image_related.zip",
    RAW / "Knowledge_Store" / "train" / "text_related.zip",
    RAW / "Knowledge_Store" / "val.zip",
    RAW / "Knowledge_Store" / "test.zip",
]

archive_records = []

for archive in ARCHIVES:

    if not archive.exists():
        print(f"WARNING: Missing archive: {archive}")
        continue

    try:
        with zipfile.ZipFile(archive, "r") as zf:

            files = [
                item for item in zf.infolist()
                if not item.is_dir()
            ]

            total_bytes = sum(
                item.file_size for item in files
            )

            record = {
                "archive": archive.name,
                "path": str(archive),
                "file_count": len(files),
                "compressed_bytes": archive.stat().st_size,
                "uncompressed_bytes": total_bytes,
                "uncompressed_GiB": round(
                    total_bytes / (1024 ** 3), 3
                )
            }

            archive_records.append(record)

            print(
                f"{archive.name}: "
                f"{len(files)} files"
            )

    except zipfile.BadZipFile:
        print(f"ERROR: Invalid ZIP: {archive}")


# --------------------------------------------------
# 6. SAVE DIRECTORY INVENTORY
# --------------------------------------------------

csv_path = OUTPUT / "directory_inventory.csv"

with open(csv_path, "w", newline="", encoding="utf-8") as f:

    if directory_records:
        writer = csv.DictWriter(
            f,
            fieldnames=directory_records[0].keys()
        )

        writer.writeheader()
        writer.writerows(directory_records)


# --------------------------------------------------
# 7. SAVE COMPLETE MANIFEST
# --------------------------------------------------

manifest = {
    "dataset": "AVerImaTeC",
    "project": "Evidence-Quality-Aware Multimodal Fact Verification",
    "directories": directory_records,
    "json_datasets": json_records,
    "archives": archive_records,
    "notes": [
        "Inventory only; no dataset files were modified.",
        "Archive contents were inspected through ZIP metadata.",
        "Blind test archive remains compressed.",
        "No full-file hashing was performed."
    ]
}

manifest_path = OUTPUT / "manifest_summary.json"

with open(manifest_path, "w", encoding="utf-8") as f:
    json.dump(manifest, f, indent=4)

print("\n--------------------------------")
print("DATASET MANIFEST COMPLETED")
print("--------------------------------")
print(f"Output folder: {OUTPUT}")
print(f"Manifest: {manifest_path}")
print(f"Inventory: {csv_path}")
