"""Fast claim-ID-restricted BM25 retrieval for Train and Val splits.

Uses the exact tokenization, stopword list, and Okapi BM25 parameters (k1=1.5, b=0.75)
from prepare_11_bm25_retrieval.py, streaming per-claim from SQLite so both Val (152)
and Train (793) complete quickly with low memory footprint.
"""

from __future__ import annotations

import csv
import json
import math
import re
import sqlite3
from collections import Counter
from pathlib import Path

from src.config import SPLIT_CONFIG, ensure_pipeline_dir

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by",
    "for", "from", "had", "has", "have", "he", "her", "hers", "him", "his", "i",
    "if", "in", "into", "is", "it", "its", "me", "my", "of", "on", "or", "our",
    "ours", "she", "that", "the", "their", "theirs", "them", "there", "these",
    "they", "this", "those", "to", "was", "we", "were", "what", "when", "where",
    "which", "who", "will", "with", "you", "your", "yours",
}
TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


def tokenize(text: str | None) -> list[str]:
    """Lowercase alphanumeric tokenizer with English stopword removal."""
    tokens = TOKEN_PATTERN.findall((text or "").lower())
    return [t for t in tokens if len(t) > 1 and t not in STOPWORDS]


def _build_query_text(item: dict) -> str:
    """Build enriched retrieval query from claim text plus optional date/location context."""
    parts = [item.get("claim_text", "")]
    date_val = str(item.get("date") or "").strip()
    loc_val = str(item.get("location") or "").strip()
    if date_val:
        parts.append(date_val)
    if loc_val:
        parts.append(loc_val)
    return " ".join(p for p in parts if p)


def run_bm25_retrieval(
    split: str,
    top_k: int = 30,
    include_metadata_in_query: bool = False,
    force: bool = False,
) -> dict:
    """Run claim-ID-restricted BM25 over retrieval_evidence SQLite view for a split."""
    cfg = SPLIT_CONFIG[split]
    out_dir = ensure_pipeline_dir() / "retrieval"
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = "enriched" if include_metadata_in_query else "claim_only"
    out_jsonl = out_dir / f"bm25_{split}_{tag}_top{top_k}.jsonl"
    summary_path = out_dir / f"bm25_{split}_{tag}_summary.json"

    if out_jsonl.exists() and out_jsonl.stat().st_size > 0 and summary_path.exists() and not force:
        with summary_path.open("r", encoding="utf-8") as f:
            existing = json.load(f)
        if existing.get("completed"):
            print(f"[BM25:{split}:{tag}] Using cached output: {out_jsonl}")
            return existing

    # Optional question decomposition enrichment
    q_map: dict[int, list[str]] = {}
    q_path = ensure_pipeline_dir() / f"questions_{split}.jsonl"
    if q_path.is_file():
        with q_path.open("r", encoding="utf-8") as fq:
            for line in fq:
                q_rec = json.loads(line)
                q_map[int(q_rec["claim_id"])] = [q["question"] for q in q_rec.get("questions", [])]

    with cfg["json_path"].open("r", encoding="utf-8") as f:
        claims = json.load(f)

    conn = sqlite3.connect(cfg["sqlite_path"])
    cur = conn.cursor()

    k1 = 1.5
    b = 0.75
    claims_with_results = 0
    total_rows = 0
    docs_scored = 0
    tmp_jsonl = out_jsonl.with_suffix(".jsonl.tmp")

    with tmp_jsonl.open("w", encoding="utf-8") as f_out:
        for claim_id, item in enumerate(claims):
            claim_text = item.get("claim_text", "")
            query_str = _build_query_text(item) if include_metadata_in_query else claim_text
            if include_metadata_in_query and claim_id in q_map:
                query_str = query_str + " " + " ".join(q_map[claim_id])
            query_terms = list(dict.fromkeys(tokenize(query_str)))

            rows = cur.execute(
                """
                SELECT id, collection, source_file, line_number, url, extracted_text, text_char_count
                FROM retrieval_evidence
                WHERE claim_id = ?
                """,
                (str(claim_id),),
            ).fetchall()

            if not rows or not query_terms:
                continue

            doc_tfs: list[Counter] = []
            doc_lens: list[int] = []
            df: Counter = Counter()

            for row in rows:
                tokens = tokenize(row[5])
                tf = Counter(tokens)
                doc_tfs.append(tf)
                doc_lens.append(len(tokens))
                for term in query_terms:
                    if tf[term] > 0:
                        df[term] += 1

            n_docs = len(rows)
            docs_scored += n_docs
            avgdl = sum(doc_lens) / max(n_docs, 1)
            avgdl = avgdl if avgdl > 0 else 1.0

            scored: list[tuple[float, int]] = []
            for idx in range(n_docs):
                tf = doc_tfs[idx]
                dl = doc_lens[idx]
                score = 0.0
                for term in query_terms:
                    f_qt = tf.get(term, 0)
                    if f_qt == 0:
                        continue
                    n_qi = df[term]
                    idf = math.log((n_docs - n_qi + 0.5) / (n_qi + 0.5) + 1.0)
                    denom = f_qt + k1 * (1.0 - b + b * (dl / avgdl))
                    score += idf * (f_qt * (k1 + 1.0)) / denom
                if score > 0.0:
                    scored.append((score, idx))

            if not scored:
                # Fallback: keep top_k longest non-empty docs with 0 score if no lexical overlap
                scored = [(0.0, idx) for idx in range(min(top_k, n_docs))]
            else:
                scored.sort(key=lambda x: x[0], reverse=True)
                scored = scored[:top_k]

            claims_with_results += 1
            for rank, (score, idx) in enumerate(scored, start=1):
                rec_id, collection, source_file, line_no, url, ext_text, char_cnt = rows[idx]
                out_rec = {
                    "claim_id": claim_id,
                    "claim_text": claim_text,
                    "rank": rank,
                    "bm25_score": float(score),
                    "record_id": rec_id,
                    "collection": collection,
                    "source_file": source_file,
                    "line_number": line_no,
                    "url": url or "",
                    "text_char_count": char_cnt,
                    "evidence_text": ext_text or "",
                }
                f_out.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
                total_rows += 1

            if (claim_id + 1) % 50 == 0 or (claim_id + 1) == len(claims):
                print(f"[BM25:{split}:{tag}] Processed {claim_id + 1}/{len(claims)} claims")

    conn.close()
    tmp_jsonl.replace(out_jsonl)

    summary = {
        "completed": True,
        "split": split,
        "query_mode": tag,
        "top_k": top_k,
        "claims_total": len(claims),
        "claims_with_results": claims_with_results,
        "docs_scored": docs_scored,
        "returned_rows": total_rows,
        "output_jsonl": str(out_jsonl),
    }
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[BM25:{split}:{tag}] Scored {docs_scored} docs across {claims_with_results}/{len(claims)} claims -> {total_rows} rows.")
    return summary
