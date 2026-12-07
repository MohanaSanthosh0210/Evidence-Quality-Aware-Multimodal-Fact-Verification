"""Build the unified validation SQLite index and canonical 0-based gold URL tables."""

from __future__ import annotations

import csv
import hashlib
import json
import sqlite3
from collections import defaultdict
from pathlib import Path

from src.config import SPLIT_CONFIG, ensure_pipeline_dir, normalize_url


def _collect_strings(value):
    if isinstance(value, str):
        text = value.strip()
        if text:
            yield text
    elif isinstance(value, list):
        for item in value:
            yield from _collect_strings(item)
    elif isinstance(value, dict):
        for item in value.values():
            yield from _collect_strings(item)


def extract_text(value) -> str:
    """Convert url2text structure into deduplicated plain text."""
    seen: set[str] = set()
    parts: list[str] = []
    for s in _collect_strings(value):
        if s not in seen:
            seen.add(s)
            parts.append(s)
    return "\n".join(parts)


def calculate_hash(record: dict) -> str:
    """Compute canonical SHA-256 hash matching unified_training_evidence.sqlite3."""
    canonical = json.dumps(record, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def build_val_sqlite_index(force: bool = False) -> dict:
    """Stream val JSONL evidence into SQLite using the exact schema of train."""
    cfg = SPLIT_CONFIG["val"]
    db_path: Path = cfg["sqlite_path"]
    summary_path = db_path.parent / "index_summary.json"

    if db_path.exists() and summary_path.exists() and not force:
        with summary_path.open("r", encoding="utf-8") as f:
            existing = json.load(f)
        if existing.get("completed"):
            print(f"[Val Index] Existing completed database found: {db_path}")
            return existing

    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()

    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute("PRAGMA cache_size = -4096")
    cur.execute("PRAGMA temp_store = FILE")
    cur.execute("PRAGMA journal_mode = DELETE")
    cur.execute("PRAGMA synchronous = NORMAL")

    cur.execute(
        """
        CREATE TABLE records (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            claim_id TEXT,
            collection TEXT NOT NULL,
            source_file TEXT NOT NULL,
            line_number INTEGER NOT NULL,
            url TEXT,
            extracted_text TEXT,
            record_hash TEXT NOT NULL,
            is_empty_text INTEGER NOT NULL,
            text_char_count INTEGER NOT NULL
        )
        """
    )
    conn.commit()

    insert_sql = """
        INSERT INTO records (
            claim_id, collection, source_file, line_number,
            url, extracted_text, record_hash, is_empty_text, text_char_count
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """

    batch: list[tuple] = []
    batch_size = 500
    text_root: Path = cfg["text_root"]
    collection_stats = defaultdict(
        lambda: {"files": 0, "records": 0, "empty_text": 0, "invalid_lines": 0, "missing_claim_id": 0}
    )

    for collection_name, collection_dir in cfg["text_collections"].items():
        if not collection_dir.exists():
            raise FileNotFoundError(f"Missing validation collection directory: {collection_dir}")

        files = sorted(
            collection_dir.rglob("*.json"),
            key=lambda p: (0, int(p.stem)) if p.stem.isdigit() else (1, p.name),
        )
        for file_path in files:
            rel_file = str(file_path.relative_to(text_root))
            collection_stats[collection_name]["files"] += 1
            with file_path.open("r", encoding="utf-8-sig", errors="replace") as f:
                for line_number, line in enumerate(f, start=1):
                    if not line.strip():
                        continue
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError:
                        collection_stats[collection_name]["invalid_lines"] += 1
                        continue
                    if not isinstance(record, dict):
                        collection_stats[collection_name]["invalid_lines"] += 1
                        continue

                    claim_val = record.get("claim_id")
                    claim_id = str(claim_val).strip() if claim_val is not None else None
                    if not claim_id:
                        collection_stats[collection_name]["missing_claim_id"] += 1

                    url = record.get("url")
                    url = str(url).strip() if url is not None else None

                    extracted = extract_text(record.get("url2text"))
                    is_empty = int(not extracted.strip())
                    record_hash = calculate_hash(record)

                    batch.append((
                        claim_id,
                        collection_name,
                        rel_file,
                        line_number,
                        url,
                        extracted,
                        record_hash,
                        is_empty,
                        len(extracted),
                    ))
                    collection_stats[collection_name]["records"] += 1
                    collection_stats[collection_name]["empty_text"] += is_empty

                    if len(batch) >= batch_size:
                        cur.executemany(insert_sql, batch)
                        conn.commit()
                        batch.clear()

    if batch:
        cur.executemany(insert_sql, batch)
        conn.commit()
        batch.clear()

    for idx_sql in [
        "CREATE INDEX idx_claim_id ON records(claim_id)",
        "CREATE INDEX idx_collection ON records(collection)",
        "CREATE INDEX idx_record_hash ON records(record_hash)",
        "CREATE INDEX idx_url ON records(url)",
        "CREATE INDEX idx_empty_text ON records(is_empty_text)",
    ]:
        cur.execute(idx_sql)

    cur.execute(
        """
        CREATE VIEW retrieval_evidence AS
        SELECT r.*
        FROM records r
        INNER JOIN (
            SELECT claim_id, record_hash, MIN(id) AS retained_id
            FROM records
            WHERE is_empty_text = 0 AND claim_id IS NOT NULL
            GROUP BY claim_id, record_hash
        ) d ON r.id = d.retained_id
        """
    )
    conn.commit()

    total_records = cur.execute("SELECT COUNT(*) FROM records").fetchone()[0]
    unique_claim_ids = cur.execute(
        "SELECT COUNT(DISTINCT claim_id) FROM records WHERE claim_id IS NOT NULL"
    ).fetchone()[0]
    empty_records = cur.execute("SELECT COUNT(*) FROM records WHERE is_empty_text = 1").fetchone()[0]
    nonempty_records = cur.execute("SELECT COUNT(*) FROM records WHERE is_empty_text = 0").fetchone()[0]
    retrieval_view_records = cur.execute("SELECT COUNT(*) FROM retrieval_evidence").fetchone()[0]
    conn.close()

    summary = {
        "completed": True,
        "split": "val",
        "database": str(db_path),
        "total_records": total_records,
        "unique_claim_ids": unique_claim_ids,
        "empty_text_records": empty_records,
        "nonempty_text_records": nonempty_records,
        "retrieval_view_records": retrieval_view_records,
        "collections": dict(collection_stats),
    }
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(
        f"[Val Index] Built {db_path.name}: {total_records} total, "
        f"{retrieval_view_records} deduplicated non-empty across {unique_claim_ids} claims."
    )
    return summary


def build_canonical_gold_urls(split: str) -> dict:
    """Extract canonical 0-based claim_id gold evidence URLs for train or val."""
    cfg = SPLIT_CONFIG[split]
    out_dir = ensure_pipeline_dir()
    out_csv = out_dir / f"gold_evidence_urls_{split}.csv"

    with cfg["json_path"].open("r", encoding="utf-8") as f:
        claims = json.load(f)

    rows: list[dict] = []
    claims_with_urls: set[int] = set()
    skipped_metadata = 0
    skipped_invalid = 0

    for claim_id, item in enumerate(claims):
        claim_text = item.get("claim_text", "")
        label = item.get("label", "")
        for q_idx, q_item in enumerate(item.get("questions", [])):
            question = q_item.get("question", "")
            for ans in q_item.get("answers", []):
                raw_url = ans.get("source_url", "")
                if str(raw_url).strip().lower() == "metadata":
                    skipped_metadata += 1
                    continue
                norm_url = normalize_url(raw_url)
                if not norm_url:
                    if raw_url:
                        skipped_invalid += 1
                    continue
                claims_with_urls.add(claim_id)
                rows.append({
                    "claim_id": claim_id,
                    "claim_text": claim_text,
                    "label": label,
                    "question_idx": q_idx,
                    "question": question,
                    "answer_type": ans.get("answer_type", ""),
                    "answer_text": ans.get("answer_text", ""),
                    "raw_source_url": raw_url,
                    "normalized_url": norm_url,
                    "source_medium": ans.get("source_medium", ""),
                })

    fieldnames = [
        "claim_id", "claim_text", "label", "question_idx", "question",
        "answer_type", "answer_text", "raw_source_url", "normalized_url", "source_medium",
    ]
    with out_csv.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    stats = {
        "split": split,
        "total_claims": len(claims),
        "claims_with_gold_urls": len(claims_with_urls),
        "claims_without_gold_urls": sorted(set(range(len(claims))) - claims_with_urls),
        "gold_url_rows": len(rows),
        "unique_normalized_urls": len({r["normalized_url"] for r in rows}),
        "skipped_metadata": skipped_metadata,
        "skipped_invalid": skipped_invalid,
        "output_csv": str(out_csv),
    }
    print(
        f"[Gold URLs:{split}] {len(claims_with_urls)}/{len(claims)} claims have valid HTTP(S) URLs "
        f"({stats['unique_normalized_urls']} unique normalized URLs)."
    )
    return stats
