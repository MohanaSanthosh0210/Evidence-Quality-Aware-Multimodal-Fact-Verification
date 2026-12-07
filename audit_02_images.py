import json
import os
import sys
from collections import Counter
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR

DATA_DIR = PROJECT_ROOT / "data" / "raw" / "AVerImaTeC_Shared_Task"
TRAIN_JSON = DATA_DIR / "train.json"
VAL_JSON = DATA_DIR / "val.json"

# Extracted validation images directory (or extracted images root if existing)
VAL_IMAGES_DIR = DATA_DIR / "val"
RAW_IMAGES_DIR = DATA_DIR / "images"

REPORT_DIR = PROJECT_ROOT / "data" / "processed" / "audit_reports"
REPORT_TXT = REPORT_DIR / "audit_02_images_report.txt"
REPORT_JSON = REPORT_DIR / "audit_02_images_summary.json"


def audit_image_references(json_path, split_name):
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    stats = {
        "split": split_name,
        "total_claims": len(data),
        "claims_with_images": 0,
        "claims_without_images": 0,
        "image_counts_per_claim": Counter(),
        "total_image_references": 0,
        "all_image_filenames": [],
        "file_extensions": Counter(),
        "missing_image_keys": 0,
        "invalid_image_types": 0,
    }

    for item in data:
        claim_images = item.get("claim_images")

        if claim_images is None:
            stats["missing_image_keys"] += 1
            stats["claims_without_images"] += 1
            stats["image_counts_per_claim"][0] += 1
            continue

        if not isinstance(claim_images, list):
            stats["invalid_image_types"] += 1
            # If string single path
            claim_images = [claim_images]

        img_count = len(claim_images)
        stats["image_counts_per_claim"][img_count] += 1

        if img_count > 0:
            stats["claims_with_images"] += 1
        else:
            stats["claims_without_images"] += 1

        stats["total_image_references"] += img_count

        for img in claim_images:
            if isinstance(img, str) and img.strip():
                stats["all_image_filenames"].append(img)
                ext = Path(img).suffix.lower()
                stats["file_extensions"][ext if ext else "[NO_EXT]"] += 1
            elif isinstance(img, dict):
                # Handle cases where image info is a dict
                img_name = img.get("image_path") or img.get("file_name") or str(img)
                stats["all_image_filenames"].append(img_name)
                ext = Path(img_name).suffix.lower()
                stats["file_extensions"][ext if ext else "[NO_EXT]"] += 1

    return stats


def check_disk_existence(image_filenames, search_dirs):
    existing_files = set()
    missing_files = []

    # Map existing files in directories
    scanned_files = set()
    for search_dir in search_dirs:
        if search_dir.exists():
            for p in search_dir.rglob("*"):
                if p.is_file():
                    scanned_files.add(p.name)
                    scanned_files.add(str(p.relative_to(search_dir)).replace("\\", "/"))

    for img in image_filenames:
        clean_name = Path(img).name
        if clean_name in scanned_files or img in scanned_files:
            existing_files.add(img)
        else:
            missing_files.append(img)

    return len(existing_files), missing_files, scanned_files


def generate_report(train_stats, val_stats):
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    # Check physical validation images present
    search_dirs = [VAL_IMAGES_DIR, RAW_IMAGES_DIR, DATA_DIR]
    val_exist_cnt, val_missing, scanned_val_files = check_disk_existence(
        val_stats["all_image_filenames"], search_dirs
    )

    lines = []
    lines.append("==========================================================")
    lines.append("   AVerImaTeC DATASET AUDIT STEP 2: IMAGE MAPPING         ")
    lines.append("==========================================================\n")

    lines.append(f"Project Directory: {PROJECT_ROOT}")
    lines.append(f"Scanned Directories for Images: {[str(d) for d in search_dirs if d.exists()]}\n")

    lines.append("--- 1. CLAIM IMAGE REFERENCE STATISTICS ---")
    lines.append(f"Train Total Claims: {train_stats['total_claims']}")
    lines.append(f"  - Claims with Images: {train_stats['claims_with_images']}")
    lines.append(f"  - Claims without Images: {train_stats['claims_without_images']}")
    lines.append(f"  - Total Image References: {train_stats['total_image_references']}")
    lines.append(f"  - Avg Images/Claim: {train_stats['total_image_references'] / train_stats['total_claims']:.2f}")

    lines.append(f"\nVal Total Claims: {val_stats['total_claims']}")
    lines.append(f"  - Claims with Images: {val_stats['claims_with_images']}")
    lines.append(f"  - Claims without Images: {val_stats['claims_without_images']}")
    lines.append(f"  - Total Image References: {val_stats['total_image_references']}")
    lines.append(f"  - Avg Images/Claim: {val_stats['total_image_references'] / val_stats['total_claims']:.2f}\n")

    lines.append("--- 2. IMAGES PER CLAIM DISTRIBUTION ---")
    lines.append("Train Distribution (Count: Frequency):")
    for k in sorted(train_stats["image_counts_per_claim"].keys()):
        lines.append(f"  - {k} image(s): {train_stats['image_counts_per_claim'][k]} claims")

    lines.append("Val Distribution (Count: Frequency):")
    for k in sorted(val_stats["image_counts_per_claim"].keys()):
        lines.append(f"  - {k} image(s): {val_stats['image_counts_per_claim'][k]} claims\n")

    lines.append("--- 3. FILE FORMAT EXTENSIONS ---")
    lines.append(f"Train Formats: {dict(train_stats['file_extensions'])}")
    lines.append(f"Val Formats:   {dict(val_stats['file_extensions'])}\n")

    lines.append("--- 4. DISK EXISTENCE AUDIT (VAL SET) ---")
    lines.append(f"Total Extracted Files Found On Disk: {len(scanned_val_files)}")
    lines.append(f"Val Referenced Images Found: {val_exist_cnt} / {len(val_stats['all_image_filenames'])}")
    lines.append(f"Val Missing Images: {len(val_missing)}")
    if val_missing:
        lines.append(f"Sample Missing Val Images (First 5): {val_missing[:5]}")
    lines.append("\n==========================================================")

    report_content = "\n".join(lines)

    with open(REPORT_TXT, "w", encoding="utf-8") as f:
        f.write(report_content)

    summary_json = {
        "train": {
            "total_claims": train_stats["total_claims"],
            "total_images": train_stats["total_image_references"],
            "distribution": dict(train_stats["image_counts_per_claim"]),
            "extensions": dict(train_stats["file_extensions"]),
        },
        "val": {
            "total_claims": val_stats["total_claims"],
            "total_images": val_stats["total_image_references"],
            "distribution": dict(val_stats["image_counts_per_claim"]),
            "extensions": dict(val_stats["file_extensions"]),
            "found_on_disk": val_exist_cnt,
            "missing_on_disk": len(val_missing),
        },
    }

    with open(REPORT_JSON, "w", encoding="utf-8") as f:
        json.dump(summary_json, f, indent=2)

    print(report_content)
    print(f"\n✅ Image Audit Step 2 complete. Reports saved to:")
    print(f"   - Text Report: {REPORT_TXT}")
    print(f"   - JSON Summary: {REPORT_JSON}")


if __name__ == "__main__":
    if not TRAIN_JSON.exists() or not VAL_JSON.exists():
        print("❌ Error: JSON files missing.")
        sys.exit(1)

    print("Auditing image references in train.json and val.json...")
    t_stats = audit_image_references(TRAIN_JSON, "train")
    v_stats = audit_image_references(VAL_JSON, "val")
    generate_report(t_stats, v_stats)