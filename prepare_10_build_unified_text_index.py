import json
import sqlite3
import hashlib
from pathlib import Path
from datetime import datetime
from collections import defaultdict

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent

TRAIN_ROOT = (
    ROOT / "data" / "raw" / "AVerImaTeC_Shared_Task"
    / "Knowledge_Store" / "train" / "text_related"
)

COLLECTIONS = {
    "image_related_text":
        TRAIN_ROOT / "image_related_store_text_train",

    "text_related_text":
        TRAIN_ROOT / "text_related_store_text_train",
}

OUTPUT_ROOT = (
    ROOT / "data" / "processed"
    / "unified_evidence_index"
)

RUN_NAME = "run_" + datetime.now().strftime("%Y%m%d_%H%M%S")
OUTPUT_DIR = OUTPUT_ROOT / RUN_NAME
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DB_PATH = OUTPUT_DIR / "unified_training_evidence.sqlite3"


# --------------------------------------------------
# 2. TEXT EXTRACTION
# --------------------------------------------------

def collect_strings(value):
    """Collect text values recursively from url2text."""

    if isinstance(value, str):
        if value.strip():
            yield value.strip()

    elif isinstance(value, list):
        for item in value:
            yield from collect_strings(item)

    elif isinstance(value, dict):
        for item in value.values():
            yield from collect_strings(item)


def extract_text(value):
    """Convert url2text into searchable plain text."""

    parts = list(collect_strings(value))

    # Remove repeated identical fragments while preserving order.
    seen = set()
    unique_parts = []

    for part in parts:
        if part not in seen:
            seen.add(part)
            unique_parts.append(part)

    return "\n".join(unique_parts)


def calculate_hash(record):
    """Create a stable hash of the complete original record."""

    canonical = json.dumps(
        record,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":")
    )

    return hashlib.sha256(
        canonical.encode("utf-8")
    ).hexdigest()


# --------------------------------------------------
# 3. DATABASE SETUP
# --------------------------------------------------

conn = sqlite3.connect(DB_PATH)
cur = conn.cursor()

cur.execute("PRAGMA cache_size = -4096")
cur.execute("PRAGMA temp_store = FILE")
cur.execute("PRAGMA journal_mode = DELETE")
cur.execute("PRAGMA synchronous = NORMAL")

cur.execute("""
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
""")

conn.commit()


# --------------------------------------------------
# 4. STREAM BOTH COLLECTIONS
# --------------------------------------------------

BATCH_SIZE = 500

batch = []
collection_stats = defaultdict(lambda: {
    "files": 0,
    "records": 0,
    "empty_text": 0,
    "invalid_lines": 0,
    "missing_claim_id": 0,
})

total_records = 0
total_invalid = 0
total_missing_claim_id = 0

insert_sql = """
INSERT INTO records (
    claim_id,
    collection,
    source_file,
    line_number,
    url,
    extracted_text,
    record_hash,
    is_empty_text,
    text_char_count
)
VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
"""

print("Starting unified evidence index construction...")
print("Output:", DB_PATH)
print()

for collection_name, collection_dir in COLLECTIONS.items():

    if not collection_dir.exists():
        raise FileNotFoundError(
            f"Collection directory not found: {collection_dir}"
        )

    files = sorted(collection_dir.rglob("*.json"))

    print(f"Collection: {collection_name}")
    print(f"Files found: {len(files)}")

    for file_path in files:

        relative_file = str(file_path.relative_to(TRAIN_ROOT))
        collection_stats[collection_name]["files"] += 1

        with file_path.open(
            "r",
            encoding="utf-8-sig",
            errors="replace"
        ) as file:

            for line_number, line in enumerate(file, start=1):

                if not line.strip():
                    continue

                try:
                    record = json.loads(line)

                    if not isinstance(record, dict):
                        collection_stats[collection_name][
                            "invalid_lines"
                        ] += 1
                        total_invalid += 1
                        continue

                except json.JSONDecodeError:
                    collection_stats[collection_name][
                        "invalid_lines"
                    ] += 1
                    total_invalid += 1
                    continue

                claim_value = record.get("claim_id")

                claim_id = (
                    str(claim_value).strip()
                    if claim_value is not None
                    else None
                )

                if not claim_id:
                    collection_stats[collection_name][
                        "missing_claim_id"
                    ] += 1
                    total_missing_claim_id += 1

                url = record.get("url")

                if url is not None:
                    url = str(url).strip()

                extracted_text = extract_text(
                    record.get("url2text")
                )

                is_empty = int(not extracted_text.strip())

                record_hash = calculate_hash(record)

                batch.append((
                    claim_id,
                    collection_name,
                    relative_file,
                    line_number,
                    url,
                    extracted_text,
                    record_hash,
                    is_empty,
                    len(extracted_text),
                ))

                collection_stats[collection_name][
                    "records"
                ] += 1

                collection_stats[collection_name][
                    "empty_text"
                ] += is_empty

                total_records += 1

                if len(batch) >= BATCH_SIZE:
                    cur.executemany(insert_sql, batch)
                    conn.commit()
                    batch.clear()

        print(
            f"Processed: {relative_file} | "
            f"Records so far: "
            f"{collection_stats[collection_name]['records']}"
        )

    print(f"Completed collection: {collection_name}")
    print()

# Insert remaining records.
if batch:
    cur.executemany(insert_sql, batch)
    conn.commit()
    batch.clear()


# --------------------------------------------------
# 5. CREATE INDEXES
# --------------------------------------------------

print("Creating database indexes...")

cur.execute("""
CREATE INDEX idx_claim_id
ON records(claim_id)
""")

cur.execute("""
CREATE INDEX idx_collection
ON records(collection)
""")

cur.execute("""
CREATE INDEX idx_record_hash
ON records(record_hash)
""")

cur.execute("""
CREATE INDEX idx_url
ON records(url)
""")

cur.execute("""
CREATE INDEX idx_empty_text
ON records(is_empty_text)
""")

conn.commit()


# --------------------------------------------------
# 6. CREATE RETRIEVAL VIEW
# --------------------------------------------------

# Keep one occurrence of an exact record per claim.
# The original records table remains unchanged.

cur.execute("""
CREATE VIEW retrieval_evidence AS
SELECT r.*
FROM records r
INNER JOIN (
    SELECT
        claim_id,
        record_hash,
        MIN(id) AS retained_id
    FROM records
    WHERE
        is_empty_text = 0
        AND claim_id IS NOT NULL
    GROUP BY claim_id, record_hash
) d
ON r.id = d.retained_id
""")

conn.commit()


# --------------------------------------------------
# 7. GENERATE SUMMARY
# --------------------------------------------------

cur.execute("SELECT COUNT(*) FROM records")
db_total = cur.fetchone()[0]

cur.execute("""
SELECT COUNT(DISTINCT claim_id)
FROM records
WHERE claim_id IS NOT NULL
""")
unique_claim_ids = cur.fetchone()[0]

cur.execute("""
SELECT COUNT(*)
FROM records
WHERE is_empty_text = 1
""")
empty_records = cur.fetchone()[0]

cur.execute("""
SELECT COUNT(*)
FROM records
WHERE is_empty_text = 0
""")
nonempty_records = cur.fetchone()[0]

cur.execute("""
SELECT COUNT(*)
FROM retrieval_evidence
""")
retrieval_records = cur.fetchone()[0]

cur.execute("""
SELECT COUNT(*) FROM (
    SELECT claim_id, record_hash
    FROM records
    GROUP BY claim_id, record_hash
    HAVING COUNT(*) > 1
)
""")
exact_duplicate_groups = cur.fetchone()[0]

cur.execute("""
SELECT COALESCE(SUM(n - 1), 0)
FROM (
    SELECT COUNT(*) AS n
    FROM records
    GROUP BY claim_id, record_hash
    HAVING COUNT(*) > 1
)
""")
exact_duplicate_extra_records = cur.fetchone()[0]

cur.execute("""
SELECT
    collection,
    COUNT(*),
    COUNT(DISTINCT claim_id),
    SUM(is_empty_text)
FROM records
GROUP BY collection
""")

collection_summary = {}

for row in cur.fetchall():
    name, count, claims, empty = row

    collection_summary[name] = {
        "records": count,
        "unique_claim_ids": claims,
        "empty_text_records": empty,
    }


summary = {
    "completed": True,
    "database": str(DB_PATH),
    "total_records": db_total,
    "unique_claim_ids": unique_claim_ids,
    "empty_text_records": empty_records,
    "nonempty_text_records": nonempty_records,
    "retrieval_view_records": retrieval_records,
    "exact_duplicate_groups_within_claim": exact_duplicate_groups,
    "exact_duplicate_extra_records_within_claim":
        exact_duplicate_extra_records,
    "invalid_lines": total_invalid,
    "records_without_claim_id": total_missing_claim_id,
    "collections": collection_summary,
    "file_statistics": dict(collection_stats),
}

summary_path = OUTPUT_DIR / "index_summary.json"

with summary_path.open("w", encoding="utf-8") as f:
    json.dump(summary, f, indent=4, ensure_ascii=False)


# --------------------------------------------------
# 8. EXPORT CLAIM-LEVEL COUNTS
# --------------------------------------------------

claim_csv = OUTPUT_DIR / "claim_evidence_counts.csv"

with claim_csv.open("w", encoding="utf-8", newline="") as f:

    import csv

    writer = csv.writer(f)

    writer.writerow([
        "claim_id",
        "collection",
        "total_records",
        "nonempty_records",
        "empty_records"
    ])

    cur.execute("""
    SELECT
        claim_id,
        collection,
        COUNT(*),
        SUM(CASE WHEN is_empty_text = 0 THEN 1 ELSE 0 END),
        SUM(is_empty_text)
    FROM records
    WHERE claim_id IS NOT NULL
    GROUP BY claim_id, collection
    ORDER BY CAST(claim_id AS INTEGER), collection
    """)

    while True:
        rows = cur.fetchmany(500)

        if not rows:
            break

        writer.writerows(rows)


# --------------------------------------------------
# 9. FINAL REPORT
# --------------------------------------------------

print()
print("========== UNIFIED EVIDENCE INDEX ==========")
print("Total records:", db_total)
print("Unique claim IDs:", unique_claim_ids)
print("Nonempty text records:", nonempty_records)
print("Empty text records:", empty_records)
print("Retrieval view records:", retrieval_records)
print("Exact duplicate groups:", exact_duplicate_groups)
print("Exact duplicate extra records:", exact_duplicate_extra_records)
print("Invalid lines:", total_invalid)
print("Records without claim ID:", total_missing_claim_id)
print("Completed:", True)

print()
print("Collection summary:")

for name, stats in collection_summary.items():
    print(name, stats)

print()
print("Database:", DB_PATH)
print("Summary:", summary_path)
print("Claim counts:", claim_csv)

conn.close()

print()
print("UNIFIED EVIDENCE INDEX COMPLETED.")
