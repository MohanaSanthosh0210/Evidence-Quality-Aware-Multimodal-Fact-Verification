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

REPORT_DIR = PROJECT_ROOT / "data" / "processed" / "audit_reports"
REPORT_TXT = REPORT_DIR / "audit_04_train_ks_report.txt"
REPORT_JSON = REPORT_DIR / "audit_04_train_ks_summary.json"

ZIP_FILES_TO_CHECK = {
    "val_zip": KS_DIR / "val.zip",
    "test_zip": KS_DIR / "test.zip",
    "images_zip": DATA_DIR / "images.zip",
    "test_data_zip": DATA_DIR / "test_data.zip",
    "train_image_related": KS_DIR / "train" / "image_related.zip",
    "train_text_related": KS_DIR / "train" / "text_related.zip",
}


def audit_zip_contents():
    archive_stats = {}
    all_archived_files = {}

    for name, zip_path in ZIP_FILES_TO_CHECK.items():
        if not zip_path.exists():
            archive_stats[name] = {"exists": False}
            continue

        size_mb = zip_path.stat().st_size / (1024 * 1024)
        file_list = []
        ext_counter = Counter()

        try:
            with zipfile.ZipFile(zip_path, "r") as z:
                info_list = z.infolist()
                for info in info_list:
                    if not info.is_dir():
                        fname = Path(info.filename).name
                        file_list.append(fname)
                        ext = Path(fname).suffix.lower()
                        ext_counter[ext if ext else "[NO_EXT]"] += 1
                        all_archived_files[fname] = name

            archive_stats[name] = {
                "exists": True,
                "size_mb": round(size_mb, 2),
                "total_files": len(file_list),
                "extensions": dict(ext_counter),
            }
        except Exception as e:
            archive_stats[name] = {
                "exists": True,
                "size_mb": round(size_mb, 2),
                "error": str(e),
            }

    return archive_stats, all_archived_files


def verify_json_images_against_archives(json_path, all_archived_files):
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    total_refs = 0
    found_in_archive = 0
    missing_refs = []
    archive_location_counts = Counter()

    for item in data:
        claim_images = item.get("claim_images", [])
        for img in claim_images:
            total_refs += 1
            clean_name = Path(img).name
            if clean_name in all_archived_files:
                found_in_archive += 1
                loc = all_archived_files[clean_name]
                archive_location_counts[loc] += 1
            else:
                missing_refs.append(clean_name)

    return {
        "total_refs": total_refs,
        "found_in_archive": found_in_archive,
        "missing_count": len(missing_refs),
        "missing_samples": missing_refs[:5],
        "archive_locations": dict(archive_location_counts),
    }


def generate_report(archive_stats, train_img_audit, val_img_audit):
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    lines = []
    lines.append("==========================================================")
    lines.append("  AVerImaTeC DATASET AUDIT STEP 4: ARCHIVE INDEXING & KS  ")
    lines.append("==========================================================\n")

    lines.append(f"Project Directory: {PROJECT_ROOT}\n")

    lines.append("--- 1. ZIP ARCHIVE INDEXING SUMMARY ---")
    for name, stats in archive_stats.items():
        if not stats.get("exists"):
            lines.append(f"  - {name}: FILE NOT FOUND")
        elif "error" in stats:
            lines.append(f"  - {name}: CORRUPTED ARCHIVE ({stats['error']})")
        else:
            lines.append(
                f"  - {name}: {stats['total_files']} files ({stats['size_mb']} MB) | Extensions: {stats['extensions']}"
            )
    lines.append("")

    lines.append("--- 2. VALIDATION CLAIM IMAGES IN ARCHIVES ---")
    lines.append(f"Val Referenced Claim Images: {val_img_audit['total_refs']}")
    lines.append(
        f"Val Claim Images Found inside Archives: {val_img_audit['found_in_archive']} / {val_img_audit['total_refs']}"
    )
    lines.append(f"Val Missing Images: {val_img_audit['missing_count']}")
    lines.append(f"Archive Locations: {val_img_audit['archive_locations']}\n")

    lines.append("--- 3. TRAINING CLAIM IMAGES IN ARCHIVES ---")
    lines.append(f"Train Referenced Claim Images: {train_img_audit['total_refs']}")
    lines.append(
        f"Train Claim Images Found inside Archives: {train_img_audit['found_in_archive']} / {train_img_audit['total_refs']}"
    )
    lines.append(f"Train Missing Images: {train_img_audit['missing_count']}")
    lines.append(f"Archive Locations: {train_img_audit['archive_locations']}\n")

    lines.append("==========================================================")

    report_content = "\n".join(lines)

    with open(REPORT_TXT, "w", encoding="utf-8") as f:
        f.write(report_content)

    summary_json = {
        "archives": archive_stats,
        "val_image_matching": val_img_audit,
        "train_image_matching": train_img_audit,
    }

    with open(REPORT_JSON, "w", encoding="utf-8") as f:
        json.dump(summary_json, f, indent=2)

    print(report_content)
    print(f"\n✅ Audit Step 4 complete. Reports saved to:")
    print(f"   - Text Report: {REPORT_TXT}")
    print(f"   - JSON Summary: {REPORT_JSON}")


if __name__ == "__main__":
    if not TRAIN_JSON.exists() or not VAL_JSON.exists():
        print("❌ Error: JSON files missing.")
        sys.exit(1)

    print("Indexing archives and auditing Knowledge Store mapping...")
    arch_stats, all_files = audit_zip_contents()
    v_audit = verify_json_images_against_archives(VAL_JSON, all_files)
    t_audit = verify_json_images_against_archives(TRAIN_JSON, all_files)
    generate_report(arch_stats, v_audit, t_audit)