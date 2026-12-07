
import csv
import json
import sqlite3
from pathlib import Path
from datetime import datetime


# ==================================================
# 1. PATHS
# ==================================================

PROJECT_DIR = Path(__file__).resolve().parent

DB_ROOT = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "dataset_mappings"
    / "training_text_related_diagnostics_sqlite"
)

DB_FILES = sorted(DB_ROOT.glob("run_*/training_text_related_audit.sqlite3"))

if not DB_FILES:
    raise SystemExit("ERROR: Previous SQLite audit database not found.")

DB_PATH = DB_FILES[-1]

TRAIN_JSON = (
    PROJECT_DIR
    / "data"
    / "raw"
    / "AVerImaTeC_Shared_Task"
    / "train.json"
)

OUTPUT_DIR = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "dataset_mappings"
    / "training_text_related_ownership_analysis"
    / datetime.now().strftime("run_%Y%m%d_%H%M%S")
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=False)

print("Using database:", DB_PATH)
print("Output directory:", OUTPUT_DIR)


# ==================================================
# 2. CONNECT TO DATABASE
# ==================================================

con = sqlite3.connect(
    f"file:{DB_PATH.as_posix()}?mode=ro",
    uri=True
)

con.execute("PRAGMA cache_size = -4096")
con.execute("PRAGMA temp_store = FILE")

cur = con.cursor()


# ==================================================
# 3. LOAD EXPECTED CLAIM COUNT
# ==================================================

with TRAIN_JSON.open("r", encoding="utf-8") as f:
    train_data = json.load(f)

expected_claim_count = len(train_data)

# Dataset claim IDs are expected to use zero-based
# positions in train.json, as in our previous audits.
expected_ids = {str(i) for i in range(expected_claim_count)}

cur.execute("""
    SELECT DISTINCT claim_id
    FROM records
    WHERE claim_id IS NOT NULL AND claim_id <> ''
""")

observed_ids = {row[0] for row in cur.fetchall()}

missing_ids = sorted(
    expected_ids - observed_ids,
    key=int
)

unexpected_ids = sorted(
    observed_ids - expected_ids
)


# ==================================================
# 4. OVERALL STATISTICS
# ==================================================

cur.execute("""
    SELECT
        COUNT(*),
        COUNT(DISTINCT claim_id),
        SUM(empty_text),
        COUNT(DISTINCT url)
    FROM records
""")

total_records, unique_claims, empty_text, unique_urls = cur.fetchone()

cur.execute("""
    SELECT COUNT(*)
    FROM records
    WHERE claim_id IS NULL OR claim_id = ''
""")

missing_claim_id_records = cur.fetchone()[0]


# ==================================================
# 5. PER-CLAIM DISTRIBUTION
# ==================================================

claim_csv = OUTPUT_DIR / "per_claim_evidence_distribution.csv"

cur.execute("""
    SELECT
        claim_id,
        COUNT(*) AS total_records,
        SUM(empty_text) AS empty_text_records,
        SUM(CASE WHEN empty_text = 0 THEN 1 ELSE 0 END)
            AS nonempty_text_records,
        COUNT(DISTINCT url) AS unique_urls,
        COUNT(DISTINCT record_hash) AS unique_record_hashes
    FROM records
    WHERE claim_id IS NOT NULL AND claim_id <> ''
    GROUP BY claim_id
    ORDER BY CAST(claim_id AS INTEGER)
""")

with claim_csv.open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.writer(f)

    writer.writerow([
        "claim_id",
        "total_records",
        "empty_text_records",
        "nonempty_text_records",
        "unique_urls",
        "unique_record_hashes"
    ])

    while True:
        rows = cur.fetchmany(500)

        if not rows:
            break

        writer.writerows(rows)


# ==================================================
# 6. FILE-LEVEL DISTRIBUTION
# ==================================================

file_csv = OUTPUT_DIR / "per_file_evidence_distribution.csv"

cur.execute("""
    SELECT
        file,
        COUNT(*) AS total_records,
        COUNT(DISTINCT claim_id) AS distinct_claim_ids,
        SUM(empty_text) AS empty_text_records
    FROM records
    GROUP BY file
    ORDER BY file
""")

with file_csv.open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.writer(f)

    writer.writerow([
        "file",
        "total_records",
        "distinct_claim_ids",
        "empty_text_records"
    ])

    while True:
        rows = cur.fetchmany(500)

        if not rows:
            break

        writer.writerows(rows)


# ==================================================
# 7. FILES CONTAINING MULTIPLE CLAIM IDS
# ==================================================

mixed_files_csv = OUTPUT_DIR / "files_with_multiple_claim_ids.csv"

cur.execute("""
    SELECT
        file,
        COUNT(DISTINCT claim_id) AS distinct_claim_ids,
        COUNT(*) AS total_records
    FROM records
    WHERE claim_id IS NOT NULL AND claim_id <> ''
    GROUP BY file
    HAVING COUNT(DISTINCT claim_id) > 1
    ORDER BY file
""")

with mixed_files_csv.open(
    "w", newline="", encoding="utf-8-sig"
) as f:

    writer = csv.writer(f)
    writer.writerow(["file", "distinct_claim_ids", "total_records"])

    while True:
        rows = cur.fetchmany(500)

        if not rows:
            break

        writer.writerows(rows)


# ==================================================
# 8. URLS SHARED ACROSS DIFFERENT CLAIMS
# ==================================================

cross_claim_url_csv = OUTPUT_DIR / "urls_shared_across_claims.csv"

cur.execute("""
    SELECT
        url,
        COUNT(*) AS record_count,
        COUNT(DISTINCT claim_id) AS distinct_claims
    FROM records
    WHERE url IS NOT NULL AND url <> ''
      AND claim_id IS NOT NULL AND claim_id <> ''
    GROUP BY url
    HAVING COUNT(DISTINCT claim_id) > 1
    ORDER BY distinct_claims DESC, record_count DESC
""")

cross_url_groups = 0
cross_url_records = 0

with cross_claim_url_csv.open(
    "w", newline="", encoding="utf-8-sig"
) as f:

    writer = csv.writer(f)
    writer.writerow(["url", "record_count", "distinct_claims"])

    while True:
        rows = cur.fetchmany(500)

        if not rows:
            break

        writer.writerows(rows)

        cross_url_groups += len(rows)
        cross_url_records += sum(row[1] for row in rows)


# ==================================================
# 9. EXACT RECORDS SHARED ACROSS DIFFERENT CLAIMS
# ==================================================

cross_claim_hash_csv = OUTPUT_DIR / "exact_records_shared_across_claims.csv"

cur.execute("""
    SELECT
        record_hash,
        COUNT(*) AS record_count,
        COUNT(DISTINCT claim_id) AS distinct_claims
    FROM records
    WHERE claim_id IS NOT NULL AND claim_id <> ''
    GROUP BY record_hash
    HAVING COUNT(DISTINCT claim_id) > 1
    ORDER BY distinct_claims DESC, record_count DESC
""")

cross_hash_groups = 0
cross_hash_records = 0

with cross_claim_hash_csv.open(
    "w", newline="", encoding="utf-8-sig"
) as f:

    writer = csv.writer(f)
    writer.writerow([
        "record_hash",
        "record_count",
        "distinct_claims"
    ])

    while True:
        rows = cur.fetchmany(500)

        if not rows:
            break

        writer.writerows(rows)

        cross_hash_groups += len(rows)
        cross_hash_records += sum(row[1] for row in rows)


# ==================================================
# 10. SUMMARY
# ==================================================

summary = {
    "database": str(DB_PATH),
    "expected_train_claims": expected_claim_count,
    "observed_unique_claim_ids": unique_claims,
    "missing_claim_ids": missing_ids,
    "unexpected_claim_ids": unexpected_ids,
    "records_without_claim_id": missing_claim_id_records,
    "total_records": total_records,
    "unique_urls": unique_urls,
    "empty_text_records": empty_text,
    "nonempty_text_records": total_records - empty_text,
    "files_with_multiple_claim_ids": mixed_files_csv.name,
    "cross_claim_url_groups": cross_url_groups,
    "records_in_cross_claim_url_groups": cross_url_records,
    "cross_claim_exact_record_groups": cross_hash_groups,
    "records_in_cross_claim_exact_groups": cross_hash_records,
    "completed": True
}

with (OUTPUT_DIR / "ownership_analysis_summary.json").open(
    "w", encoding="utf-8"
) as f:
    json.dump(summary, f, indent=4, ensure_ascii=False)


# ==================================================
# 11. DISPLAY RESULTS
# ==================================================

print("\n========== TRAINING EVIDENCE OWNERSHIP ==========")

for key, value in summary.items():
    print(f"{key}: {value}")

print("\nReports saved to:")
print(OUTPUT_DIR)

con.close()

print("\nOwnership analysis completed.")
