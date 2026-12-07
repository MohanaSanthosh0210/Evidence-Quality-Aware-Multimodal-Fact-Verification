import json
import os
import sys
from collections import Counter
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR

DATA_DIR = PROJECT_ROOT / "data" / "raw" / "AVerImaTeC_Shared_Task"
VAL_JSON = DATA_DIR / "val.json"
KNOWLEDGE_STORE_DIR = DATA_DIR / "Knowledge_Store"

REPORT_DIR = PROJECT_ROOT / "data" / "processed" / "audit_reports"
REPORT_TXT = REPORT_DIR / "audit_03_val_ks_report.txt"
REPORT_JSON = REPORT_DIR / "audit_03_val_ks_summary.json"


def locate_all_images(base_dir):
    """Finds all jpg/png files in base_dir and returns a mapping of filename -> full_path"""
    image_map = {}
    if not base_dir.exists():
        return image_map

    for p in base_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in [".jpg", ".jpeg", ".png"]:
            image_map[p.name] = p
    return image_map


def audit_val_qa_and_ks():
    with open(VAL_JSON, "r", encoding="utf-8") as f:
        val_data = json.load(f)

    image_map = locate_all_images(DATA_DIR)

    ks_stats = {
        "total_val_claims": len(val_data),
        "total_questions": 0,
        "questions_per_claim": [],
        "question_types": Counter(),
        "has_ans_text": 0,
        "has_ans_image": 0,
        "evidence_urls_count": 0,
        "referenced_claim_images": 0,
        "found_claim_images": 0,
        "missing_claim_images": [],
        "image_locations_found": set(),
    }

    for item in val_data:
        claim_images = item.get("claim_images", [])
        for img in claim_images:
            ks_stats["referenced_claim_images"] += 1
            clean_name = Path(img).name
            if clean_name in image_map:
                ks_stats["found_claim_images"] += 1
                ks_stats["image_locations_found"].add(
                    str(image_map[clean_name].parent.relative_to(PROJECT_ROOT))
                )
            else:
                ks_stats["missing_claim_images"].append(clean_name)

        questions = item.get("questions", [])
        ks_stats["questions_per_claim"].append(len(questions))
        ks_stats["total_questions"] += len(questions)

        for q in questions:
            q_type = q.get("question_type") or q.get("type") or "unspecified"
            ks_stats["question_types"][str(q_type)] += 1

            ans = q.get("answer") or q.get("answers")
            if ans:
                ks_stats["has_ans_text"] += 1

            # Check for image evidence in answer
            ans_imgs = (
                q.get("answer_images")
                or q.get("image_ids")
                or q.get("images")
            )
            if ans_imgs:
                ks_stats["has_ans_image"] += 1

            # Check URLs
            url = q.get("url") or q.get("evidence_url") or q.get("source")
            if url:
                ks_stats["evidence_urls_count"] += 1

    # Audit physical Knowledge Store directory for validation
    ks_val_folder = KNOWLEDGE_STORE_DIR / "val"
    ks_disk_files = []
    if ks_val_folder.exists():
        for p in ks_val_folder.rglob("*"):
            if p.is_file():
                ks_disk_files.append(
                    str(p.relative_to(KNOWLEDGE_STORE_DIR))
                )

    return ks_stats, ks_disk_files


def generate_report(ks_stats, ks_disk_files):
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    lines = []
    lines.append("==========================================================")
    lines.append("  AVerImaTeC DATASET AUDIT STEP 3: VAL KNOWLEDGE STORE    ")
    lines.append("==========================================================\n")

    lines.append(f"Project Directory: {PROJECT_ROOT}")
    lines.append(f"Validation JSON: {VAL_JSON}")
    lines.append(f"Knowledge Store Root: {KNOWLEDGE_STORE_DIR}\n")

    lines.append("--- 1. CLAIM IMAGE DISK RESOLUTION ---")
    lines.append(
        f"Total Claim Images Referenced: {ks_stats['referenced_claim_images']}"
    )
    lines.append(
        f"Claim Images Found on Disk:   {ks_stats['found_claim_images']} / {ks_stats['referenced_claim_images']}"
    )
    lines.append(
        f"Missing Images Count:          {len(ks_stats['missing_claim_images'])}"
    )
    lines.append(
        f"Image File Subdirectories Identified: {list(ks_stats['image_locations_found'])}\n"
    )

    lines.append("--- 2. QUESTION-ANSWER (QA) DECOMPOSITION AUDIT ---")
    lines.append(f"Total Validation Claims: {ks_stats['total_val_claims']}")
    lines.append(f"Total Annotated Sub-Questions: {ks_stats['total_questions']}")
    if ks_stats["questions_per_claim"]:
        avg_q = sum(ks_stats["questions_per_claim"]) / len(
            ks_stats["questions_per_claim"]
        )
        lines.append(
            f"Avg Sub-Questions / Claim: {avg_q:.2f} (Min: {min(ks_stats['questions_per_claim'])}, Max: {max(ks_stats['questions_per_claim'])})"
        )
    lines.append(
        f"Question Type Breakdown: {dict(ks_stats['question_types'])}"
    )
    lines.append(f"Questions with Text Answers: {ks_stats['has_ans_text']}")
    lines.append(f"Questions with Image Evidence: {ks_stats['has_ans_image']}")
    lines.append(f"Evidence Source URLs Recorded: {ks_stats['evidence_urls_count']}\n")

    lines.append("--- 3. EXTRACTED KNOWLEDGE STORE DISK AUDIT ---")
    lines.append(
        f"Total Extracted Files in Knowledge_Store/val/: {len(ks_disk_files)}"
    )
    if ks_disk_files:
        lines.append(
            f"Sample Files in Knowledge Store (First 5): {ks_disk_files[:5]}"
        )
    else:
        lines.append(
            "Note: Knowledge_Store/val directory empty or archive pending extraction."
        )

    lines.append("\n==========================================================")

    report_content = "\n".join(lines)

    with open(REPORT_TXT, "w", encoding="utf-8") as f:
        f.write(report_content)

    summary_json = {
        "val_claims": ks_stats["total_val_claims"],
        "total_questions": ks_stats["total_questions"],
        "found_images": ks_stats["found_claim_images"],
        "missing_images": len(ks_stats["missing_claim_images"]),
        "image_dirs": list(ks_stats["image_locations_found"]),
        "ks_files_on_disk": len(ks_disk_files),
    }

    with open(REPORT_JSON, "w", encoding="utf-8") as f:
        json.dump(summary_json, f, indent=2)

    print(report_content)
    print(f"\n✅ Audit Step 3 complete. Reports saved to:")
    print(f"   - Text Report: {REPORT_TXT}")
    print(f"   - JSON Summary: {REPORT_JSON}")


if __name__ == "__main__":
    if not VAL_JSON.exists():
        print(f"❌ Error: Cannot find {VAL_JSON}")
        sys.exit(1)

    print("Auditing validation QA pairs and Knowledge Store mapping...")
    stats, ks_files = audit_val_qa_and_ks()
    generate_report(stats, ks_files)