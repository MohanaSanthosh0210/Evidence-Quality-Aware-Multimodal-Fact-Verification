
import sqlite3
from pathlib import Path

# ============================================================
# DATABASE PATH
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

DB = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "unified_evidence_index"
    / "run_20261106_211611"
    / "unified_training_evidence.sqlite3"
)

# ============================================================
# CHECK DATABASE
# ============================================================

if not DB.exists():
    raise FileNotFoundError(
        f"Database not found:\n{DB}"
    )

print("DATABASE:", DB)
print("DATABASE SIZE:", f"{DB.stat().st_size / (1024**3):.2f} GB")

# Open database in READ-ONLY mode
conn = sqlite3.connect(
    f"file:{DB.as_posix()}?mode=ro",
    uri=True
)

conn.row_factory = sqlite3.Row
cur = conn.cursor()

try:

    # ========================================================
    # 1. DATABASE TABLES AND VIEWS
    # ========================================================

    print("\nDATABASE TABLES AND VIEWS")
    print("=" * 60)

    objects = cur.execute("""
        SELECT name, type, sql
        FROM sqlite_master
        WHERE type IN ('table', 'view')
        ORDER BY type, name
    """).fetchall()

    for obj in objects:

        print(f"\n{obj['type'].upper()}: {obj['name']}")
        print("-" * 60)

        print(obj["sql"])

        columns = cur.execute(
            f"PRAGMA table_info('{obj['name']}')"
        ).fetchall()

        print("COLUMNS:")

        for column in columns:
            print(
                f"{column['name']} "
                f"{column['type']}"
            )

    # ========================================================
    # 2. RETRIEVAL EVIDENCE SAMPLE
    # ========================================================

    print("\nRETRIEVAL EVIDENCE SAMPLE")
    print("=" * 60)

    sample = cur.execute("""
        SELECT *
        FROM retrieval_evidence
        LIMIT 1
    """).fetchone()

    if sample:

        for key in sample.keys():

            value = sample[key]

            if key == "extracted_text" and value:
                value = value[:1000]
                value += "\n[Text truncated for display]"

            print(f"\n{key}:")
            print(value)

    else:
        print("No records found in retrieval_evidence.")

    # ========================================================
    # 3. FINAL DATABASE COUNTS
    # ========================================================

    print("\nFINAL DATABASE COUNTS")
    print("=" * 60)

    total_records = cur.execute("""
        SELECT COUNT(*)
        FROM records
    """).fetchone()[0]

    retrieval_count = cur.execute("""
        SELECT COUNT(*)
        FROM retrieval_evidence
    """).fetchone()[0]

    unique_claims = cur.execute("""
        SELECT COUNT(DISTINCT claim_id)
        FROM retrieval_evidence
    """).fetchone()[0]

    nonempty_records = cur.execute("""
        SELECT COUNT(*)
        FROM retrieval_evidence
        WHERE extracted_text IS NOT NULL
        AND TRIM(extracted_text) != ''
    """).fetchone()[0]

    max_characters = cur.execute("""
        SELECT MAX(text_char_count)
        FROM retrieval_evidence
    """).fetchone()[0]

    print(f"Total records in original table: {total_records:,}")
    print(f"Retrieval evidence records: {retrieval_count:,}")
    print(f"Unique claim IDs: {unique_claims:,}")
    print(f"Non-empty evidence records: {nonempty_records:,}")
    print(f"Maximum evidence characters: {max_characters:,}")

    # ========================================================
    # 4. RECORD COUNTS BY COLLECTION
    # ========================================================

    print("\nRECORD COUNTS BY COLLECTION")
    print("=" * 60)

    collection_counts = cur.execute("""
        SELECT collection, COUNT(*)
        FROM records
        GROUP BY collection
        ORDER BY collection
    """).fetchall()

    for row in collection_counts:
        print(f"{row[0]}: {row[1]:,}")

    # ========================================================
    # 5. CLAIM ID COVERAGE
    # ========================================================

    print("\nCLAIM ID COVERAGE")
    print("=" * 60)

    claim_counts = cur.execute("""
        SELECT
            COUNT(DISTINCT claim_id),
            COUNT(*)
        FROM retrieval_evidence
        WHERE claim_id IS NOT NULL
    """).fetchone()

    print(f"Unique claims: {claim_counts[0]:,}")
    print(f"Evidence records: {claim_counts[1]:,}")

    print("\nINSPECTION COMPLETED")
    print("Database was opened in READ-ONLY mode.")
    print("Original SQLite database was not modified.")

finally:
    conn.close()
