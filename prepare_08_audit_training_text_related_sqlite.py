
import json
import csv
import hashlib
import sqlite3
from pathlib import Path
from datetime import datetime


# ==================================================
# 1. PATHS
# ==================================================

PROJECT_DIR = Path(__file__).resolve().parent

DATA_DIR = (
    PROJECT_DIR
    / "data"
    / "raw"
    / "AVerImaTeC_Shared_Task"
    / "Knowledge_Store"
    / "train"
    / "text_related"
)

BASE_OUTPUT_DIR = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "dataset_mappings"
    / "training_text_related_diagnostics_sqlite"
)

# A separate folder for every run.
# Existing audit results will never be overwritten.
RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S")
OUTPUT_DIR = BASE_OUTPUT_DIR / f"run_{RUN_ID}"
OUTPUT_DIR.mkdir(parents=True, exist_ok=False)

DB_PATH = OUTPUT_DIR / "training_text_related_audit.sqlite3"


# ==================================================
# 2. CHECK INPUT DIRECTORY
# ==================================================

if not DATA_DIR.exists():
    print("ERROR: Dataset directory not found:")
    print(DATA_DIR)
    raise SystemExit(1)

files = sorted(
    p for p in DATA_DIR.rglob("*")
    if p.is_file() and p.suffix.lower() in {".json", ".jsonl"}
)

print("Training text-related directory:")
print(DATA_DIR)
print("JSON/JSONL files found:", len(files))
print("Output directory:", OUTPUT_DIR)
print()


# ==================================================
# 3. HELPER FUNCTIONS
# ==================================================

def is_empty_text(value):
    """Check whether an extracted-text field is empty."""

    if value is None:
        return True

    if isinstance(value, str):
        return not value.strip()

    if isinstance(value, (list, dict, tuple, set)):
        return len(value) == 0

    return not bool(value)


def canonical_hash(item):
    """Calculate SHA-256 of a canonical JSON record."""

    canonical = json.dumps(
        item,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":")
    )

    return hashlib.sha256(
        canonical.encode("utf-8")
    ).hexdigest()


# ==================================================
# 4. CREATE DISK-BACKED SQLITE DATABASE
# ==================================================

connection = sqlite3.connect(str(DB_PATH))
cursor = connection.cursor()

# Keep SQLite's memory cache small.
cursor.execute("PRAGMA cache_size = -4096")
cursor.execute("PRAGMA temp_store = FILE")
cursor.execute("PRAGMA journal_mode = DELETE")
cursor.execute("PRAGMA synchronous = NORMAL")

cursor.execute("""
    CREATE TABLE records (
        id INTEGER PRIMARY KEY,
        record_hash TEXT NOT NULL,
        file TEXT NOT NULL,
        line INTEGER NOT NULL,
        claim_id TEXT,
        url TEXT,
        empty_text INTEGER NOT NULL
    )
""")

connection.commit()


# ==================================================
# 5. STREAM THROUGH FILES
# ==================================================

total_records = 0
invalid_lines = 0
empty_lines = 0
ignored_items = 0

BATCH_SIZE = 1000
batch = []

try:

    for file_number, file_path in enumerate(files, start=1):

        relative_path = str(file_path.relative_to(DATA_DIR))

        with file_path.open(
            "r",
            encoding="utf-8"
        ) as file:

            for line_number, line in enumerate(file, start=1):

                if not line.strip():
                    empty_lines += 1
                    continue

                try:
                    obj = json.loads(line)

                except json.JSONDecodeError:
                    invalid_lines += 1
                    continue

                # Supports one JSON object per line
                # and JSON arrays contained on one line.
                objects = obj if isinstance(obj, list) else [obj]

                for item in objects:

                    if not isinstance(item, dict):
                        ignored_items += 1
                        continue

                    record_hash = canonical_hash(item)

                    claim_id = str(
                        item.get("claim_id", "") or ""
                    ).strip()

                    url = str(
                        item.get("url", "") or ""
                    ).strip()

                    empty_text = int(
                        is_empty_text(item.get("url2text"))
                    )

                    batch.append((
                        record_hash,
                        relative_path,
                        line_number,
                        claim_id,
                        url,
                        empty_text
                    ))

                    total_records += 1

                    # Write small batches to disk.
                    if len(batch) >= BATCH_SIZE:

                        cursor.executemany("""
                            INSERT INTO records (
                                record_hash,
                                file,
                                line,
                                claim_id,
                                url,
                                empty_text
                            )
                            VALUES (?, ?, ?, ?, ?, ?)
                        """, batch)

                        connection.commit()
                        batch.clear()

                    # Periodic progress reporting.
                    if total_records % 5000 == 0:
                        print(
                            f"Records processed: {total_records:,}",
                            flush=True
                        )

        if file_number % 25 == 0 or file_number == len(files):
            print(
                f"Files completed: {file_number}/{len(files)}"
                f" | Records: {total_records:,}",
                flush=True
            )

    # Write remaining records.
    if batch:
        cursor.executemany("""
            INSERT INTO records (
                record_hash,
                file,
                line,
                claim_id,
                url,
                empty_text
            )
            VALUES (?, ?, ?, ?, ?, ?)
        """, batch)

        connection.commit()
        batch.clear()

except KeyboardInterrupt:
    connection.commit()
    connection.close()

    print("\nProcessing interrupted.")
    print("Partial database retained at:", DB_PATH)
    print("Do not treat this partial run as a completed audit.")
    raise SystemExit(1)

except Exception:
    connection.commit()
    connection.close()
    raise


# ==================================================
# 6. CREATE INDEXES AFTER INGESTION
# ==================================================

print("\nCreating database indexes...", flush=True)

cursor.execute("""
    CREATE INDEX idx_record_hash
    ON records(record_hash)
""")

cursor.execute("""
    CREATE INDEX idx_record_url
    ON records(url)
""")

cursor.execute("""
    CREATE INDEX idx_record_claim_id
    ON records(claim_id)
""")

connection.commit()


# ==================================================
# 7. CALCULATE SUMMARY STATISTICS
# ==================================================

cursor.execute("SELECT COUNT(*) FROM records")
total_records = cursor.fetchone()[0]

cursor.execute("""
    SELECT COUNT(DISTINCT record_hash)
    FROM records
""")
unique_hashes = cursor.fetchone()[0]

cursor.execute("""
    SELECT
        COUNT(*),
        COALESCE(SUM(record_count - 1), 0)
    FROM (
        SELECT COUNT(*) AS record_count
        FROM records
        GROUP BY record_hash
        HAVING COUNT(*) > 1
    )
""")
duplicate_groups, duplicate_extras = cursor.fetchone()

cursor.execute("""
    SELECT
        COUNT(*),
        COALESCE(SUM(record_count - 1), 0)
    FROM (
        SELECT COUNT(*) AS record_count
        FROM records
        WHERE url IS NOT NULL AND url <> ''
        GROUP BY url
        HAVING COUNT(*) > 1
    )
""")
repeated_url_groups, repeated_url_extras = cursor.fetchone()

cursor.execute("""
    SELECT COALESCE(SUM(empty_text), 0)
    FROM records
""")
empty_text_records = cursor.fetchone()[0]

cursor.execute("""
    SELECT COUNT(DISTINCT claim_id)
    FROM records
    WHERE claim_id IS NOT NULL AND claim_id <> ''
""")
unique_claim_ids = cursor.fetchone()[0]


# ==================================================
# 8. EXPORT EXACT DUPLICATE RECORDS
# ==================================================

duplicate_csv = OUTPUT_DIR / "exact_duplicate_records.csv"

with duplicate_csv.open(
    "w",
    newline="",
    encoding="utf-8-sig"
) as output_file:

    writer = csv.writer(output_file)

    writer.writerow([
        "duplicate_group",
        "record_hash",
        "file",
        "line",
        "claim_id",
        "url"
    ])

    cursor.execute("""
        SELECT
            record_hash,
            file,
            line,
            claim_id,
            url
        FROM records
        WHERE record_hash IN (
            SELECT record_hash
            FROM records
            GROUP BY record_hash
            HAVING COUNT(*) > 1
        )
        ORDER BY record_hash, file, line
    """)

    current_hash = None
    group_id = 0

    while True:

        rows = cursor.fetchmany(1000)

        if not rows:
            break

        for record_hash, file, line, claim_id, url in rows:

            if record_hash != current_hash:
                group_id += 1
                current_hash = record_hash

            writer.writerow([
                group_id,
                record_hash,
                file,
                line,
                claim_id,
                url
            ])


# ==================================================
# 9. EXPORT REPEATED URL RECORDS
# ==================================================

url_csv = OUTPUT_DIR / "repeated_url_records.csv"

with url_csv.open(
    "w",
    newline="",
    encoding="utf-8-sig"
) as output_file:

    writer = csv.writer(output_file)

    writer.writerow([
        "url_group",
        "url",
        "file",
        "line",
        "claim_id",
        "record_hash"
    ])

    cursor.execute("""
        SELECT
            url,
            file,
            line,
            claim_id,
            record_hash
        FROM records
        WHERE url IN (
            SELECT url
            FROM records
            WHERE url IS NOT NULL AND url <> ''
            GROUP BY url
            HAVING COUNT(*) > 1
        )
        ORDER BY url, file, line
    """)

    current_url = None
    group_id = 0

    while True:

        rows = cursor.fetchmany(1000)

        if not rows:
            break

        for url, file, line, claim_id, record_hash in rows:

            if url != current_url:
                group_id += 1
                current_url = url

            writer.writerow([
                group_id,
                url,
                file,
                line,
                claim_id,
                record_hash
            ])


# ==================================================
# 10. SAVE SUMMARY
# ==================================================

summary = {
    "collection": "Training text-related evidence",
    "directory": str(DATA_DIR),
    "json_files": len(files),
    "total_records": total_records,
    "unique_exact_record_hashes": unique_hashes,
    "exact_duplicate_groups": duplicate_groups,
    "exact_duplicate_extra_records": duplicate_extras,
    "repeated_url_groups": repeated_url_groups,
    "repeated_url_extra_records": repeated_url_extras,
    "empty_text_records": empty_text_records,
    "unique_claim_ids": unique_claim_ids,
    "invalid_lines": invalid_lines,
    "empty_lines": empty_lines,
    "ignored_non_object_items": ignored_items,
    "database": DB_PATH.name,
    "completed": True
}

summary_path = OUTPUT_DIR / "summary.json"

with summary_path.open(
    "w",
    encoding="utf-8"
) as output_file:

    json.dump(
        summary,
        output_file,
        indent=4,
        ensure_ascii=False
    )


# ==================================================
# 11. DISPLAY RESULTS
# ==================================================

print("\n========== TRAIN TEXT-RELATED AUDIT ==========")

for key, value in summary.items():
    print(f"{key}: {value}")

print("\nReports saved to:")
print(OUTPUT_DIR)

print("\nTraining text-related audit completed.")

connection.close()
