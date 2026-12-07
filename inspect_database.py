import sqlite3

db_path = r"data\processed\unified_evidence_index\run_20261106_211611\unified_training_evidence.sqlite3"

conn = sqlite3.connect(db_path)
cursor = conn.cursor()

print("RETRIEVAL VIEW SUMMARY")
print("=" * 65)

cursor.execute("""
    SELECT
        collection,
        COUNT(*),
        SUM(LENGTH(extracted_text)),
        MAX(LENGTH(extracted_text))
    FROM retrieval_evidence
    GROUP BY collection
""")

for collection, count, total_chars, max_chars in cursor.fetchall():
    size_mb = (total_chars or 0) / (1024 * 1024)

    print(f"\nCollection: {collection}")
    print(f"Records: {count:,}")
    print(f"Total text size: {size_mb:.2f} MB")
    print(f"Largest text record: {max_chars:,} characters")

conn.close()