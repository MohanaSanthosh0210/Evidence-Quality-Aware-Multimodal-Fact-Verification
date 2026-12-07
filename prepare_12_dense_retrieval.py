
import os
import re
import csv
import json
import math
import html
import sqlite3
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

EMBEDDING_DIM = 384
CHUNK_SIZE = 1000
OVERLAP = 150
MAX_CHUNKS_PER_RECORD = 8
BATCH_SIZE = 16
TOP_K = 10
MAX_SEQUENCE_LENGTH = 256

DB_RELATIVE = Path(
    "data/processed/unified_evidence_index/"
    "run_20261106_211611/unified_training_evidence.sqlite3"
)

OUTPUT_RELATIVE = Path(
    "data/processed/dense_retrieval/run_dense_training"
)

STEP = CHUNK_SIZE - OVERLAP

torch.set_num_threads(min(4, os.cpu_count() or 1))


# ============================================================
# PATH DISCOVERY
# ============================================================

def locate_database():

    cwd = Path.cwd()

    candidates = [
        cwd / DB_RELATIVE,
        cwd / "Evidence_Quality_Fact_Verification" / DB_RELATIVE,
        cwd.parent / DB_RELATIVE,
        cwd.parent / "Evidence_Quality_Fact_Verification" / DB_RELATIVE,
    ]

    for path in candidates:
        if path.exists():
            return path.resolve()

    raise FileNotFoundError(
        "Could not locate unified_training_evidence.sqlite3.\n"
        "Expected relative path:\n"
        f"{DB_RELATIVE}"
    )


def locate_train_json(project_root):

    candidates = [
        project_root / "train.json",
        project_root / "data" / "train.json",
        project_root / "data" / "raw" / "train.json",
        project_root / "dataset" / "train.json",
        project_root / "AVerImaTeC" / "train.json",
        project_root / "data" / "AVerImaTeC" / "train.json",
    ]

    for path in candidates:
        if path.is_file():
            return path.resolve()

    # Search remaining project folders without scanning
    # large evidence directories and archives.

    excluded = {
        ".git", "__pycache__", ".venv", "venv",
        "envs", "Knowledge_Store", "images",
        "image_related", "text_related",
        "processed", "node_modules"
    }

    matches = []

    for current, dirs, files in os.walk(project_root):

        dirs[:] = [
            d for d in dirs
            if d not in excluded
        ]

        if "train.json" in files:
            matches.append(Path(current) / "train.json")

    valid = []

    for path in matches:
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)

            if (
                isinstance(data, list)
                and len(data) == 793
                and all(isinstance(x, dict) for x in data)
                and all("claim_text" in x for x in data)
            ):
                valid.append(path.resolve())

        except Exception:
            continue

    if len(valid) == 1:
        return valid[0]

    if len(valid) == 0:
        raise FileNotFoundError(
            "Could not identify the correct training train.json "
            "containing 793 claims."
        )

    raise RuntimeError(
        "Multiple possible training JSON files were found:\n"
        + "\n".join(str(p) for p in valid)
    )


# ============================================================
# TEXT PROCESSING
# ============================================================

def clean_text(value):

    if value is None:
        return ""

    value = html.unescape(str(value))
    value = re.sub(r"\s+", " ", value)

    return value.strip()


def make_chunks(text):

    if not text:
        return []

    if len(text) <= CHUNK_SIZE:
        return [text]

    last_start = max(0, len(text) - CHUNK_SIZE)

    starts = list(
        range(0, last_start + 1, STEP)
    )

    if not starts or starts[-1] != last_start:
        starts.append(last_start)

    if len(starts) > MAX_CHUNKS_PER_RECORD:

        selected = np.linspace(
            0,
            len(starts) - 1,
            MAX_CHUNKS_PER_RECORD,
            dtype=int
        )

        starts = [starts[i] for i in selected]

    return [
        text[start:start + CHUNK_SIZE]
        for start in starts
    ]


# ============================================================
# DATABASE INITIALIZATION
# ============================================================

def initialize_chunk_database(path):

    conn = sqlite3.connect(path)

    conn.execute("PRAGMA journal_mode=DELETE")
    conn.execute("PRAGMA synchronous=NORMAL")

    conn.execute("""
        CREATE TABLE IF NOT EXISTS metadata (
            key TEXT PRIMARY KEY,
            value TEXT
        )
    """)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS chunks (
            chunk_id INTEGER PRIMARY KEY AUTOINCREMENT,
            claim_id INTEGER NOT NULL,
            record_id INTEGER NOT NULL,
            chunk_index INTEGER NOT NULL,
            chunk_text TEXT NOT NULL,
            url TEXT,
            source_file TEXT,
            line_number INTEGER,
            text_char_count INTEGER,
            collection TEXT,
            embedded INTEGER DEFAULT 0,
            UNIQUE(record_id, chunk_index)
        )
    """)

    conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_chunks_claim
        ON chunks(claim_id)
    """)

    conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_chunks_embedded
        ON chunks(embedded)
    """)

    conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_chunks_record
        ON chunks(record_id)
    """)

    conn.commit()

    return conn


def get_metadata(conn, key, default=None):

    row = conn.execute(
        "SELECT value FROM metadata WHERE key=?",
        (key,)
    ).fetchone()

    return row[0] if row else default


def set_metadata(conn, key, value):

    conn.execute("""
        INSERT OR REPLACE INTO metadata(key, value)
        VALUES (?, ?)
    """, (key, str(value)))


# ============================================================
# DISK SPACE PREFLIGHT
# ============================================================


def disk_space_preflight(source_conn, output_dir):

    import shutil

    print("\nChecking available disk space...", flush=True)

    # Calculate the estimated number of chunks directly
    # inside SQLite. No record-by-record Python iteration.

    row = source_conn.execute("""
        SELECT
            COUNT(*) AS record_count,

            COALESCE(
                SUM(
                    MIN(
                        ?,
                        1 + (
                            MAX(
                                COALESCE(text_char_count, 0) - ?,
                                0
                            ) + ? - 1
                        ) / ?
                    )
                ),
                0
            ) AS estimated_chunks

        FROM retrieval_evidence
    """, (
        MAX_CHUNKS_PER_RECORD,
        CHUNK_SIZE,
        STEP,
        STEP
    )).fetchone()

    record_count = int(row[0])
    estimated_chunks = int(row[1])

    embedding_bytes = (
        estimated_chunks * EMBEDDING_DIM * 4
    )

    # Conservative allowance for SQLite chunk storage,
    # indexes, temporary files and output files.
    chunk_db_estimate = estimated_chunks * 4500

    required_bytes = (
        embedding_bytes * 1.5
        + chunk_db_estimate
        + 5 * 1024**3
    )

    free_bytes = shutil.disk_usage(output_dir).free

    print(f"Source evidence records: {record_count:,}")
    print(f"Estimated chunks: {estimated_chunks:,}")

    print(
        "Estimated embedding file: "
        f"{embedding_bytes / 1024**3:.2f} GB"
    )

    print(
        "Conservative total space estimate: "
        f"{required_bytes / 1024**3:.2f} GB"
    )

    print(
        "Available disk space: "
        f"{free_bytes / 1024**3:.2f} GB"
    )

    if free_bytes < required_bytes:

        raise RuntimeError(
            "Insufficient disk space. "
            "Processing stopped before creating embeddings."
        )

    print("\nDisk-space preflight PASSED.", flush=True)

# ============================================================
# BUILD CHUNK DATABASE
# ============================================================

def build_chunks(source_conn, chunk_conn):

    print("\nBuilding evidence chunks...")

    last_id = int(
        get_metadata(chunk_conn, "last_record_id", "0")
    )

    completed = (
        get_metadata(chunk_conn, "build_complete", "0") == "1"
    )

    if completed:
        print("Chunk database already complete.")
        return

    cursor = source_conn.execute("""
        SELECT
            id,
            claim_id,
            collection,
            source_file,
            line_number,
            url,
            extracted_text,
            text_char_count
        FROM retrieval_evidence
        WHERE id > ?
        ORDER BY id
    """, (last_id,))

    processed = 0
    inserted = 0

    chunk_conn.execute("BEGIN")

    for row in cursor:

        (
            record_id,
            claim_id,
            collection,
            source_file,
            line_number,
            url,
            extracted_text,
            text_char_count
        ) = row

        text = clean_text(extracted_text)

        chunks = make_chunks(text)

        for index, chunk in enumerate(chunks):

            result = chunk_conn.execute("""
                INSERT OR IGNORE INTO chunks (
                    claim_id,
                    record_id,
                    chunk_index,
                    chunk_text,
                    url,
                    source_file,
                    line_number,
                    text_char_count,
                    collection,
                    embedded
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
            """, (
                int(claim_id),
                int(record_id),
                index,
                chunk,
                url,
                source_file,
                line_number,
                text_char_count,
                collection
            ))

            inserted += result.rowcount

        last_id = int(record_id)
        processed += 1

        if processed % 5000 == 0:

            set_metadata(
                chunk_conn,
                "last_record_id",
                last_id
            )

            chunk_conn.commit()
            chunk_conn.execute("BEGIN")

            print(
                f"Processed {processed:,} records "
                f"| Last record ID: {last_id:,} "
                f"| New chunks: {inserted:,}"
            )

    set_metadata(
        chunk_conn,
        "last_record_id",
        last_id
    )

    set_metadata(
        chunk_conn,
        "build_complete",
        "1"
    )

    chunk_conn.commit()

    print("\nChunk construction completed.")

    count = chunk_conn.execute("""
        SELECT COUNT(*) FROM chunks
    """).fetchone()[0]

    print(f"Total chunks: {count:,}")


# ============================================================
# EMBEDDING GENERATION
# ============================================================

def generate_embeddings(chunk_conn, embedding_path, model):

    print("\nChecking embedding storage...")

    row = chunk_conn.execute("""
        SELECT
            COUNT(*),
            MIN(chunk_id),
            MAX(chunk_id)
        FROM chunks
    """).fetchone()

    total_chunks, min_id, max_id = row

    if total_chunks == 0:
        raise RuntimeError("No evidence chunks were created.")

    if min_id != 1 or max_id != total_chunks:
        raise RuntimeError(
            "Chunk IDs are not contiguous. "
            "Cannot safely map chunk IDs to embedding rows."
        )

    expected_bytes = (
        total_chunks * EMBEDDING_DIM * 4
    )

    if embedding_path.exists():

        actual_bytes = embedding_path.stat().st_size

        if actual_bytes != expected_bytes:

            raise RuntimeError(
                "Existing embedding file has an unexpected size. "
                "Do not delete it automatically; investigate first."
            )

        embeddings = np.memmap(
            embedding_path,
            dtype="float32",
            mode="r+",
            shape=(total_chunks, EMBEDDING_DIM)
        )

        print("Existing embedding file found. Resuming.")

    else:

        embeddings = np.memmap(
            embedding_path,
            dtype="float32",
            mode="w+",
            shape=(total_chunks, EMBEDDING_DIM)
        )

        embeddings.flush()

        print(
            f"Created embedding file: "
            f"{expected_bytes / 1024**3:.2f} GB"
        )

    embedded_count = chunk_conn.execute("""
        SELECT COUNT(*) FROM chunks WHERE embedded=1
    """).fetchone()[0]

    print(
        f"Already embedded: {embedded_count:,}/{total_chunks:,}"
    )

    batch_number = 0

    while True:

        rows = chunk_conn.execute("""
            SELECT chunk_id, chunk_text
            FROM chunks
            WHERE embedded=0
            ORDER BY chunk_id
            LIMIT ?
        """, (BATCH_SIZE,)).fetchall()

        if not rows:
            break

        ids = [int(row[0]) for row in rows]
        texts = [row[1] for row in rows]

        vectors = model.encode(
            texts,
            batch_size=BATCH_SIZE,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False
        )

        vectors = np.asarray(
            vectors,
            dtype=np.float32
        )

        if vectors.shape != (len(ids), EMBEDDING_DIM):
            raise RuntimeError(
                f"Unexpected embedding shape: {vectors.shape}"
            )

        # Chunk IDs start at 1; memmap rows start at 0.
        embeddings[np.asarray(ids) - 1] = vectors

        # Flush vectors BEFORE marking the batch complete.
        embeddings.flush()

        chunk_conn.executemany("""
            UPDATE chunks
            SET embedded=1
            WHERE chunk_id=?
        """, [(chunk_id,) for chunk_id in ids])

        chunk_conn.commit()

        batch_number += 1

        if batch_number % 100 == 0:

            completed = chunk_conn.execute("""
                SELECT COUNT(*) FROM chunks WHERE embedded=1
            """).fetchone()[0]

            print(
                f"Embedded {completed:,}/{total_chunks:,} chunks "
                f"({completed / total_chunks * 100:.1f}%)"
            )

    embeddings.flush()

    print("\nAll evidence embeddings completed.")

    return embeddings


# ============================================================
# CLAIM LOADING
# ============================================================

def load_claims(train_json):

    with open(train_json, "r", encoding="utf-8") as f:
        data = json.load(f)

    if len(data) != 793:
        raise RuntimeError(
            f"Expected 793 training claims, found {len(data)}."
        )

    claims = []

    for claim_id, item in enumerate(data):

        claim_text = clean_text(item.get("claim_text", ""))

        if not claim_text:
            raise RuntimeError(
                f"Empty claim text at claim ID {claim_id}."
            )

        claims.append({
            "claim_id": claim_id,
            "claim_text": claim_text
        })

    return claims


# ============================================================
# CLAIM-RESTRICTED TOP-K RETRIEVAL
# ============================================================

def retrieve_top_k(
    chunk_conn,
    embeddings,
    model,
    claims,
    output_csv
):

    print("\nEncoding training claims...")

    claim_texts = [
        claim["claim_text"] for claim in claims
    ]

    claim_vectors = model.encode(
        claim_texts,
        batch_size=32,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    results_count = 0
    claims_with_results = 0

    fields = [
        "claim_id",
        "claim_text",
        "rank",
        "record_id",
        "chunk_id",
        "similarity",
        "collection",
        "url",
        "source_file",
        "line_number",
        "text_char_count",
        "retrieved_chunk"
    ]

    with open(
        output_csv,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fields
        )

        writer.writeheader()

        for claim, query_vector in zip(
            claims,
            claim_vectors
        ):

            claim_id = claim["claim_id"]

            rows = chunk_conn.execute("""
                SELECT
                    chunk_id,
                    record_id,
                    chunk_text,
                    collection,
                    url,
                    source_file,
                    line_number,
                    text_char_count
                FROM chunks
                WHERE claim_id=? AND embedded=1
                ORDER BY chunk_id
            """, (claim_id,)).fetchall()

            if not rows:
                continue

            chunk_ids = np.asarray(
                [r[0] for r in rows],
                dtype=np.int64
            )

            vectors = embeddings[chunk_ids - 1]

            scores = vectors @ query_vector

            # Keep only the highest-scoring chunk
            # for each original evidence record.
            best_by_record = {}

            for row, score in zip(rows, scores):

                chunk_id = int(row[0])
                record_id = int(row[1])
                score = float(score)

                previous = best_by_record.get(record_id)

                if previous is None or score > previous[0]:

                    best_by_record[record_id] = (
                        score,
                        row
                    )

            ranked = sorted(
                best_by_record.values(),
                key=lambda x: x[0],
                reverse=True
            )[:TOP_K]

            if ranked:
                claims_with_results += 1

            for rank, (score, row) in enumerate(
                ranked,
                start=1
            ):

                (
                    chunk_id,
                    record_id,
                    chunk_text,
                    collection,
                    url,
                    source_file,
                    line_number,
                    text_char_count
                ) = row

                writer.writerow({
                    "claim_id": claim_id,
                    "claim_text": claim["claim_text"],
                    "rank": rank,
                    "record_id": record_id,
                    "chunk_id": chunk_id,
                    "similarity": score,
                    "collection": collection,
                    "url": url,
                    "source_file": source_file,
                    "line_number": line_number,
                    "text_char_count": text_char_count,
                    "retrieved_chunk": chunk_text
                })

                results_count += 1

            if (claim_id + 1) % 50 == 0:

                print(
                    f"Retrieved claims: {claim_id + 1}/793"
                )

    print("\nDense retrieval completed.")

    print(f"Claims processed: {len(claims):,}")
    print(f"Claims with results: {claims_with_results:,}")
    print(f"Top-K records written: {results_count:,}")

    summary = {
        "model": MODEL_NAME,
        "embedding_dimension": EMBEDDING_DIM,
        "chunk_size": CHUNK_SIZE,
        "overlap": OVERLAP,
        "max_chunks_per_record": MAX_CHUNKS_PER_RECORD,
        "batch_size": BATCH_SIZE,
        "top_k": TOP_K,
        "claims_processed": len(claims),
        "claims_with_results": claims_with_results,
        "retrieval_records": results_count,
        "retrieval_scope": "claim_id restricted",
        "similarity": "cosine similarity",
        "status": "completed"
    }

    summary_path = output_csv.parent / "dense_summary.json"

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4)

    print(f"Results: {output_csv}")
    print(f"Summary: {summary_path}")


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 65)
    print("AVerImaTeC DENSE EVIDENCE RETRIEVAL")
    print("=" * 65)

    source_db = locate_database()

    project_root = source_db.parents[4]

    train_json = locate_train_json(project_root)

    output_dir = project_root / OUTPUT_RELATIVE
    output_dir.mkdir(parents=True, exist_ok=True)

    chunk_db_path = output_dir / "dense_chunks.sqlite3"
    embedding_path = output_dir / "dense_embeddings.dat"
    output_csv = output_dir / "dense_top10_results.csv"

    print(f"\nProject root: {project_root}")
    print(f"Source database: {source_db}")
    print(f"Training JSON: {train_json}")
    print(f"Output directory: {output_dir}")

    source_conn = sqlite3.connect(
        f"file:{source_db.as_posix()}?mode=ro",
        uri=True
    )

    source_conn.execute("PRAGMA query_only=ON")

    # Check source schema before processing.
    source_conn.execute("""
        SELECT id, claim_id, extracted_text
        FROM retrieval_evidence
        LIMIT 1
    """).fetchone()

    disk_space_preflight(source_conn, output_dir)

    chunk_conn = initialize_chunk_database(
        chunk_db_path
    )

    build_chunks(source_conn, chunk_conn)

    # Load the model only after chunk construction.
    print("\nLoading sentence-transformer model...")

    model = SentenceTransformer(
        MODEL_NAME,
        device="cpu"
    )

    model.max_seq_length = MAX_SEQUENCE_LENGTH

    print("Model loaded successfully.")

    embeddings = generate_embeddings(
        chunk_conn,
        embedding_path,
        model
    )

    claims = load_claims(train_json)

    retrieve_top_k(
        chunk_conn,
        embeddings,
        model,
        claims,
        output_csv
    )

    chunk_conn.close()
    source_conn.close()

    print("\n" + "=" * 65)
    print("DENSE RETRIEVAL PIPELINE FINISHED")
    print("=" * 65)


if __name__ == "__main__":
    main()
