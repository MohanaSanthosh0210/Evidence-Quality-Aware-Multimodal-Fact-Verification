
import sqlite3

db_path = r"data\processed\unified_evidence_index\run_20261106_211611\unified_training_evidence.sqlite3"

conn = sqlite3.connect(db_path)
cursor = conn.cursor()

# 1. Inspect table structure
print("TABLE STRUCTURE")
print("=" * 65)

cursor.execute("PRAGMA table_info(retrieval_evidence)")

for column in cursor.fetchall():
    print(column)

# 2. Inspect sample records from each collection
for collection in ["image_related_text", "text_related_text"]:

    print(f"\n\nSAMPLE RECORDS: {collection}")
    print("=" * 65)

    cursor.execute("""
        SELECT *
        FROM retrieval_evidence
        WHERE collection = ?
        LIMIT 2
    """, (collection,))

    rows = cursor.fetchall()
    column_names = [description[0] for description in cursor.description]

    for row in rows:
        print("\nRecord:")
        for name, value in zip(column_names, row):
            if isinstance(value, str) and len(value) > 500:
                value = value[:500] + "..."
            print(f"{name}: {value}")

conn.close()
