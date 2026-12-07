
import sqlite3

db_path = r"data\processed\unified_evidence_index\run_20261106_211611\unified_training_evidence.sqlite3"

conn = sqlite3.connect(db_path)
cursor = conn.cursor()

# 1. List all database tables
print("\nDATABASE TABLES")
print("=" * 70)

cursor.execute("""
    SELECT name
    FROM sqlite_master
    WHERE type = 'table'
    ORDER BY name
""")

tables = [row[0] for row in cursor.fetchall()]

for table in tables:
    print(table)

# 2. Inspect columns of every table
print("\nTABLE COLUMN DETAILS")
print("=" * 70)

for table in tables:
    print(f"\nTable: {table}")

    cursor.execute(f'PRAGMA table_info("{table}")')

    for column in cursor.fetchall():
        print(f"  {column[1]} : {column[2]}")

# 3. Check claim ID distribution
print("\nCLAIM ID DISTRIBUTION")
print("=" * 70)

cursor.execute("""
    SELECT
        collection,
        COUNT(*) AS total_records,
        COUNT(DISTINCT claim_id) AS distinct_claims,
        COUNT(DISTINCT CASE
            WHEN claim_id IS NULL THEN NULL
            ELSE claim_id
        END) AS non_null_claims
    FROM retrieval_evidence
    GROUP BY collection
""")

for row in cursor.fetchall():
    print(row)

# 4. Inspect most frequent claim IDs
print("\nMOST FREQUENT CLAIM IDs")
print("=" * 70)

cursor.execute("""
    SELECT collection, claim_id, COUNT(*)
    FROM retrieval_evidence
    GROUP BY collection, claim_id
    ORDER BY COUNT(*) DESC
    LIMIT 20
""")

for row in cursor.fetchall():
    print(row)

conn.close()
