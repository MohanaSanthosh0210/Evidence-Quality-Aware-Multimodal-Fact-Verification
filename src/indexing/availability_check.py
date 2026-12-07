"""Stage 1: Multimodal Evidence Availability Check across Train and Val splits."""

from __future__ import annotations

import csv
import json
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

from src.config import CLAIM_IMAGES_DIR, IMAGE_EXTENSIONS, SPLIT_CONFIG, ensure_pipeline_dir


def _query_sqlite_counts(sqlite_path: Path) -> tuple[dict[str, dict], dict[str, int]]:
    """Aggregate raw, non-empty, and deduplicated text record counts per claim_id."""
    conn = sqlite3.connect(sqlite_path)
    cur = conn.cursor()

    raw_counts: dict[str, dict] = defaultdict(
        lambda: {"total_text_records": 0, "empty_text_records": 0, "nonempty_text_records": 0,
                 "image_related_text_nonempty": 0, "text_related_text_nonempty": 0}
    )

    for claim_id, collection, is_empty, cnt in cur.execute(
        """
        SELECT claim_id, collection, is_empty_text, COUNT(*)
        FROM records
        WHERE claim_id IS NOT NULL
        GROUP BY claim_id, collection, is_empty_text
        """
    ):
        cid = str(claim_id).strip()
        raw_counts[cid]["total_text_records"] += cnt
        if is_empty == 1:
            raw_counts[cid]["empty_text_records"] += cnt
        else:
            raw_counts[cid]["nonempty_text_records"] += cnt
            if collection == "image_related_text":
                raw_counts[cid]["image_related_text_nonempty"] += cnt
            elif collection == "text_related_text":
                raw_counts[cid]["text_related_text_nonempty"] += cnt

    dedup_counts: dict[str, int] = {}
    for claim_id, cnt in cur.execute(
        "SELECT claim_id, COUNT(*) FROM retrieval_evidence GROUP BY claim_id"
    ):
        dedup_counts[str(claim_id).strip()] = cnt

    conn.close()
    return raw_counts, dedup_counts


def _count_claim_images(image_names: list[str]) -> tuple[int, int]:
    """Return (referenced_count, existing_on_disk_count) for claim images."""
    existing = 0
    for name in image_names:
        if (CLAIM_IMAGES_DIR / name).is_file():
            existing += 1
    return len(image_names), existing


def _count_evidence_images(image_root: Path, claim_id: int) -> int:
    """Count valid image evidence files inside <image_root>/<claim_id>/."""
    folder = image_root / str(claim_id)
    if not folder.is_dir():
        return 0
    return sum(
        1 for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def run_availability_check(split: str) -> dict:
    """Execute Stage 1 Evidence Availability Check for one split."""
    cfg = SPLIT_CONFIG[split]
    out_dir = ensure_pipeline_dir()
    out_csv = out_dir / f"stage1_availability_{split}.csv"

    with cfg["json_path"].open("r", encoding="utf-8") as f:
        claims = json.load(f)

    raw_counts, dedup_counts = _query_sqlite_counts(cfg["sqlite_path"])
    image_root: Path = cfg["image_evidence_dir"]

    rows: list[dict] = []
    status_counter: Counter = Counter()

    for claim_id, item in enumerate(claims):
        cid_str = str(claim_id)
        claim_imgs = item.get("claim_images", []) or []
        ref_imgs, avail_claim_imgs = _count_claim_images(claim_imgs)
        ev_imgs = _count_evidence_images(image_root, claim_id)

        t_stats = raw_counts.get(cid_str, {})
        total_txt = t_stats.get("total_text_records", 0)
        empty_txt = t_stats.get("empty_text_records", 0)
        nonempty_txt = t_stats.get("nonempty_text_records", 0)
        dedup_txt = dedup_counts.get(cid_str, 0)

        has_text = dedup_txt > 0
        has_ev_img = ev_imgs > 0
        has_claim_img = avail_claim_imgs > 0

        if has_text and has_ev_img:
            status = "complete_multimodal"
        elif has_text:
            status = "text_only"
        elif has_ev_img:
            status = "image_only"
        else:
            status = "missing_all"

        status_counter[status] += 1
        rows.append({
            "split": split,
            "claim_id": claim_id,
            "label": item.get("label", ""),
            "claim_text": item.get("claim_text", ""),
            "claim_images_ref": ref_imgs,
            "claim_images_found": avail_claim_imgs,
            "has_claim_image": int(has_claim_img),
            "total_text_records": total_txt,
            "empty_text_records": empty_txt,
            "nonempty_text_records": nonempty_txt,
            "dedup_text_records": dedup_txt,
            "image_related_text_nonempty": t_stats.get("image_related_text_nonempty", 0),
            "text_related_text_nonempty": t_stats.get("text_related_text_nonempty", 0),
            "evidence_images_count": ev_imgs,
            "availability_status": status,
            "missing_evidence_flag": int(status == "missing_all"),
        })

    fieldnames = list(rows[0].keys())
    with out_csv.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "split": split,
        "claims_checked": len(rows),
        "availability_breakdown": dict(status_counter),
        "claims_with_claim_image": sum(r["has_claim_image"] for r in rows),
        "claims_with_text_evidence": sum(1 for r in rows if r["dedup_text_records"] > 0),
        "claims_with_visual_evidence": sum(1 for r in rows if r["evidence_images_count"] > 0),
        "total_dedup_text_records": sum(r["dedup_text_records"] for r in rows),
        "total_evidence_images": sum(r["evidence_images_count"] for r in rows),
        "output_csv": str(out_csv),
    }
    print(f"[Stage 1:{split}] {summary['availability_breakdown']} | visual_imgs={summary['total_evidence_images']}")
    return summary
