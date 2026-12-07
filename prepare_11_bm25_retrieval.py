import csv
import json
import math
import re
import sqlite3
import time
from collections import Counter, OrderedDict
from datetime import datetime
from pathlib import Path


# ============================================================
# 1. PROJECT PATHS AND SETTINGS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

DB_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "unified_evidence_index"
    / "run_20261106_211611"
    / "unified_training_evidence.sqlite3"
)

TRAIN_JSON = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "AVerImaTeC_Shared_Task"
    / "train.json"
)

OUTPUT_ROOT = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "bm25_retrieval"
)

TOP_K = 10
FETCH_BATCH_SIZE = 500
MAX_OPEN_FILES = 24

BM25_K1 = 1.5
BM25_B = 0.75

PROGRESS_EVERY = 25000


# ============================================================
# 2. TEXT PREPROCESSING
# ============================================================

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been",
    "being", "but", "by", "for", "from", "had", "has",
    "have", "he", "her", "hers", "him", "his", "i",
    "if", "in", "into", "is", "it", "its", "me", "my",
    "of", "on", "or", "our", "ours", "she", "that",
    "the", "their", "theirs", "them", "there", "these",
    "they", "this", "those", "to", "was", "we", "were",
    "what", "when", "where", "which", "who", "will",
    "with", "you", "your", "yours"
}

TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


def tokenize(text):
    """
    Convert text into lowercase alphanumeric tokens
    and remove common English stopwords.
    """

    tokens = TOKEN_PATTERN.findall(
        (text or "").lower()
    )

    return [
        token for token in tokens
        if token not in STOPWORDS
    ]


# ============================================================
# 3. LOAD TRAINING CLAIMS
# ============================================================

def load_claims():

    with open(
        TRAIN_JSON,
        "r",
        encoding="utf-8"
    ) as file:

        claims = json.load(file)

    if not isinstance(claims, list):
        raise ValueError(
            "train.json must contain a JSON list."
        )

    # Evidence claim IDs correspond to zero-based
    # positions in train.json, as established in our
    # previous ownership analysis.

    claim_texts = {}

    for index, claim in enumerate(claims):

        claim_texts[str(index)] = (
            claim.get("claim_text", "") or ""
        )

    return claim_texts


# ============================================================
# 4. OPEN SQLITE DATABASE IN READ-ONLY MODE
# ============================================================

def open_database():

    database_uri = (
        DB_PATH.resolve().as_uri()
        + "?mode=ro"
    )

    connection = sqlite3.connect(
        database_uri,
        uri=True,
        timeout=60
    )

    connection.execute(
        "PRAGMA query_only = ON"
    )

    # Limit SQLite page cache to approximately 64 MB.
    connection.execute(
        "PRAGMA cache_size = -65536"
    )

    connection.execute(
        "PRAGMA temp_store = FILE"
    )

    connection.execute(
        "PRAGMA mmap_size = 0"
    )

    return connection


# ============================================================
# 5. TEMPORARY FILE MANAGEMENT
# ============================================================

def claim_filename(claim_id):

    cleaned = re.sub(
        r"[^A-Za-z0-9_.-]",
        "_",
        str(claim_id)
    )

    return cleaned + ".jsonl"


# ============================================================
# 6. STREAM EVIDENCE FROM SQLITE
# ============================================================

def spool_evidence(spool_dir, expected_claim_ids):

    connection = open_database()
    cursor = connection.cursor()

    cursor.execute("""
        SELECT
            claim_id,
            source_file,
            line_number,
            url,
            extracted_text,
            text_char_count

        FROM retrieval_evidence

        WHERE extracted_text IS NOT NULL
          AND length(trim(extracted_text)) > 0
    """)

    open_files = OrderedDict()

    total_records = 0
    observed_claim_ids = set()

    start_time = time.time()

    try:

        while True:

            rows = cursor.fetchmany(
                FETCH_BATCH_SIZE
            )

            if not rows:
                break

            for row in rows:

                (
                    claim_id,
                    source_file,
                    line_number,
                    url,
                    extracted_text,
                    text_char_count
                ) = row

                cid = str(claim_id)

                # Never guess claim ownership.
                if cid not in expected_claim_ids:

                    raise ValueError(
                        "Unexpected claim ID found: "
                        + cid
                    )

                observed_claim_ids.add(cid)

                filename = claim_filename(cid)

                handle = open_files.get(cid)

                if handle is None:

                    if len(open_files) >= MAX_OPEN_FILES:

                        _, old_handle = (
                            open_files.popitem(
                                last=False
                            )
                        )

                        old_handle.close()

                    file_path = spool_dir / filename

                    handle = file_path.open(
                        "a",
                        encoding="utf-8"
                    )

                    open_files[cid] = handle

                else:

                    open_files.move_to_end(cid)

                record = {
                    "claim_id": cid,
                    "source_file": source_file,
                    "line_number": line_number,
                    "url": url,
                    "text": extracted_text,
                    "text_char_count": text_char_count
                }

                handle.write(
                    json.dumps(
                        record,
                        ensure_ascii=False
                    ) + "\n"
                )

                total_records += 1

            if total_records % PROGRESS_EVERY < len(rows):

                elapsed = max(
                    time.time() - start_time,
                    0.001
                )

                print(
                    f"Evidence records processed: "
                    f"{total_records:,} | "
                    f"Claims found: "
                    f"{len(observed_claim_ids):,} | "
                    f"Speed: "
                    f"{total_records / elapsed:,.0f} records/sec",
                    flush=True
                )

    finally:

        for handle in open_files.values():
            handle.close()

        cursor.close()
        connection.close()

    missing = (
        expected_claim_ids - observed_claim_ids
    )

    if missing:

        raise ValueError(
            "Some training claims have no evidence records. "
            f"Examples: {sorted(missing)[:10]}"
        )

    return total_records, len(observed_claim_ids)


# ============================================================
# 7. BM25 RANKING
# ============================================================

def bm25_rank(query, documents, top_k=TOP_K):

    tokenized_documents = [
        tokenize(doc["text"])
        for doc in documents
    ]

    document_lengths = [
        len(tokens)
        for tokens in tokenized_documents
    ]

    total_documents = len(
        tokenized_documents
    )

    if total_documents == 0:
        return [], 0, 0

    average_length = (
        sum(document_lengths) / total_documents
    )

    if average_length == 0:
        return [], 0, 0

    # Term frequency for every document.
    term_frequencies = []

    # Document frequency.
    document_frequency = Counter()

    for tokens in tokenized_documents:

        frequencies = Counter(tokens)

        term_frequencies.append(
            frequencies
        )

        document_frequency.update(
            frequencies.keys()
        )

    query_tokens = tokenize(query)

    if not query_tokens:

        return (
            [],
            average_length,
            0
        )

    # BM25 inverse document frequency.
    idf = {}

    for term, df in document_frequency.items():

        idf[term] = math.log(
            1 + (
                total_documents - df + 0.5
            ) / (
                df + 0.5
            )
        )

    scored_documents = []

    # Calculate BM25 score for each document.
    for index, frequencies in enumerate(
        term_frequencies
    ):

        document_length = document_lengths[index]

        score = 0.0

        for term in query_tokens:

            frequency = frequencies.get(
                term,
                0
            )

            if frequency == 0:
                continue

            denominator = (
                frequency
                + BM25_K1 * (
                    1 - BM25_B
                    + BM25_B * (
                        document_length / average_length
                    )
                )
            )

            score += (
                idf[term]
                * (
                    frequency * (BM25_K1 + 1)
                    / denominator
                )
            )

        if score > 0:

            scored_documents.append(
                (
                    score,
                    documents[index]
                )
            )

    # Highest BM25 score first.
    scored_documents.sort(
        key=lambda item: item[0],
        reverse=True
    )

    return (
        scored_documents[:top_k],
        average_length,
        len(query_tokens)
    )


# ============================================================
# 8. PROCESS CLAIMS AND SAVE TOP-K EVIDENCE
# ============================================================

def rank_all_claims(
    claim_texts,
    claim_ids,
    spool_dir,
    output_dir
):

    topk_path = (
        output_dir / "bm25_topk.jsonl"
    )

    preview_path = (
        output_dir / "bm25_topk_preview.csv"
    )

    stats_path = (
        output_dir / "bm25_per_claim_stats.csv"
    )

    claims_with_results = 0
    claims_without_query_terms = 0
    claims_without_evidence = 0

    total_evidence = 0
    total_results = 0

    with (
        topk_path.open(
            "w",
            encoding="utf-8"
        ) as json_file,

        preview_path.open(
            "w",
            encoding="utf-8-sig",
            newline=""
        ) as csv_file,

        stats_path.open(
            "w",
            encoding="utf-8-sig",
            newline=""
        ) as stats_file
    ):

        preview_writer = csv.DictWriter(
            csv_file,
            fieldnames=[
                "claim_id",
                "rank",
                "bm25_score",
                "source_file",
                "line_number",
                "url",
                "text_char_count",
                "text_preview"
            ]
        )

        preview_writer.writeheader()

        stats_writer = csv.DictWriter(
            stats_file,
            fieldnames=[
                "claim_id",
                "claim_text_chars",
                "evidence_documents",
                "avg_document_tokens",
                "query_terms",
                "returned_top_k",
                "top_score"
            ]
        )

        stats_writer.writeheader()

        for position, cid in enumerate(
            claim_ids,
            start=1
        ):

            spool_path = (
                spool_dir / claim_filename(cid)
            )

            documents = []

            # Only one claim's evidence is loaded at a time.
            with spool_path.open(
                "r",
                encoding="utf-8"
            ) as file:

                for line in file:

                    if line.strip():

                        documents.append(
                            json.loads(line)
                        )

            query = claim_texts[cid]

            ranked, avg_length, query_terms = (
                bm25_rank(
                    query,
                    documents,
                    TOP_K
                )
            )

            total_evidence += len(documents)

            if not documents:
                claims_without_evidence += 1

            if query_terms == 0:
                claims_without_query_terms += 1

            if ranked:
                claims_with_results += 1

            # Save ranked evidence.
            for rank, (score, doc) in enumerate(
                ranked,
                start=1
            ):

                result = {
                    "claim_id": cid,
                    "rank": rank,
                    "bm25_score": score,
                    "claim_text": query,
                    "source_file": doc["source_file"],
                    "line_number": doc["line_number"],
                    "url": doc["url"],
                    "text_char_count": doc["text_char_count"],
                    "evidence_text": doc["text"]
                }

                json_file.write(
                    json.dumps(
                        result,
                        ensure_ascii=False
                    ) + "\n"
                )

                preview_writer.writerow({

                    "claim_id": cid,

                    "rank": rank,

                    "bm25_score": round(
                        score,
                        8
                    ),

                    "source_file": doc["source_file"],

                    "line_number": doc["line_number"],

                    "url": doc["url"],

                    "text_char_count": doc["text_char_count"],

                    "text_preview": (
                        doc["text"]
                        .replace("\n", " ")[:500]
                    )
                })

                total_results += 1

            stats_writer.writerow({

                "claim_id": cid,

                "claim_text_chars": len(query),

                "evidence_documents": len(documents),

                "avg_document_tokens": round(
                    avg_length,
                    2
                ),

                "query_terms": query_terms,

                "returned_top_k": len(ranked),

                "top_score": (
                    round(ranked[0][0], 8)
                    if ranked else ""
                )
            })

            # Delete temporary file after processing.
            spool_path.unlink()

            if (
                position % 100 == 0
                or position == len(claim_ids)
            ):

                print(
                    f"BM25 ranking: "
                    f"{position:,}/{len(claim_ids):,} claims",
                    flush=True
                )

    return {

        "claims_processed": len(claim_ids),

        "claims_with_results": claims_with_results,

        "claims_without_query_terms": claims_without_query_terms,

        "claims_without_evidence": claims_without_evidence,

        "evidence_documents_ranked": total_evidence,

        "top_k": TOP_K,

        "returned_evidence_rows": total_results,

        "bm25_k1": BM25_K1,

        "bm25_b": BM25_B
    }


# ============================================================
# 9. MAIN EXECUTION
# ============================================================

def main():

    print("=" * 65)
    print("AVerImaTeC BM25 RETRIEVAL BASELINE")
    print("=" * 65)

    if not DB_PATH.is_file():

        raise FileNotFoundError(
            f"SQLite database not found:\n{DB_PATH}"
        )

    if not TRAIN_JSON.is_file():

        raise FileNotFoundError(
            f"train.json not found:\n{TRAIN_JSON}"
        )

    print(
        f"Database size: "
        f"{DB_PATH.stat().st_size / (1024 ** 3):.2f} GiB"
    )

    # Load 793 claim texts.
    claim_texts = load_claims()

    expected_claim_ids = set(
        claim_texts.keys()
    )

    print(
        f"Training claims loaded: "
        f"{len(claim_texts):,}"
    )

    run_id = datetime.now().strftime(
        "run_%Y%m%d_%H%M%S"
    )

    output_dir = OUTPUT_ROOT / run_id

    spool_dir = (
        output_dir / "_temporary_claim_spool"
    )

    spool_dir.mkdir(
        parents=True,
        exist_ok=False
    )

    start_time = time.time()

    try:

        # ----------------------------------------------------
        # PHASE 1: STREAM EVIDENCE
        # ----------------------------------------------------

        print("\nPHASE 1: Streaming evidence from SQLite")

        total_records, unique_claims = (
            spool_evidence(
                spool_dir,
                expected_claim_ids
            )
        )

        print(
            f"\nEvidence records: {total_records:,}"
        )

        print(
            f"Claims represented: {unique_claims:,}"
        )

        # ----------------------------------------------------
        # PHASE 2: BM25 RANKING
        # ----------------------------------------------------

        print("\nPHASE 2: BM25 ranking")

        claim_ids = sorted(
            expected_claim_ids,
            key=lambda x: int(x)
        )

        summary = rank_all_claims(
            claim_texts,
            claim_ids,
            spool_dir,
            output_dir
        )

        summary.update({

            "completed": True,

            "run_id": run_id,

            "input_view": "retrieval_evidence",

            "input_records_spooled": total_records,

            "unique_claim_ids_spooled": unique_claims,

            "elapsed_seconds": round(
                time.time() - start_time,
                2
            ),

            "query_field": "claim_text",

            "retrieval_scope": (
                "Claim-ID-restricted evidence"
            ),

            "note": (
                "BM25 is a lexical retrieval baseline. "
                "BM25 scores are not probabilities "
                "or evidence-quality scores."
            )
        })

        summary_path = (
            output_dir / "bm25_run_summary.json"
        )

        with summary_path.open(
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                summary,
                file,
                indent=4,
                ensure_ascii=False
            )

        # Remove temporary directory.
        spool_dir.rmdir()

        print("\n" + "=" * 65)
        print("BM25 BASELINE COMPLETED")
        print("=" * 65)

        print(
            f"Claims processed: "
            f"{summary['claims_processed']:,}"
        )

        print(
            f"Evidence documents ranked: "
            f"{summary['evidence_documents_ranked']:,}"
        )

        print(
            f"Top-k results saved: "
            f"{summary['returned_evidence_rows']:,}"
        )

        print(
            f"Claims with results: "
            f"{summary['claims_with_results']:,}"
        )

        print(
            f"Elapsed time: "
            f"{summary['elapsed_seconds']:.2f} seconds"
        )

        print(
            f"\nResults saved in:\n{output_dir}"
        )

        print(
            "\nOriginal SQLite database was not modified."
        )

    except KeyboardInterrupt:

        print(
            "\nExecution interrupted. "
            "Original database remains unchanged."
        )

        print(
            f"Temporary files are in:\n{spool_dir}"
        )

        raise

    except Exception:

        print(
            "\nExecution failed. "
            "Original database remains unchanged."
        )

        print(
            f"Check temporary files in:\n{spool_dir}"
        )

        raise


if __name__ == "__main__":
    main()