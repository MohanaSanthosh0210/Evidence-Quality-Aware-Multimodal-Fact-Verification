"""Dense text retrieval using all-MiniLM-L6-v2 for Train (reusing cached memmap) and Val.

Uses `sentence_transformers` when available, or falls back directly to HuggingFace
`transformers` mean-pooling + L2 normalization so it works identically across environments.
"""

from __future__ import annotations

import csv
import html
import json
import re
import sqlite3
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from src.config import PROCESSED_DIR, SPLIT_CONFIG, ensure_pipeline_dir

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIM = 384
CHUNK_SIZE = 1000
OVERLAP = 150
STEP = CHUNK_SIZE - OVERLAP
MAX_CHUNKS_PER_RECORD = 8
MAX_SEQ_LEN = 256
BATCH_SIZE = 128

TRAIN_DENSE_DIR = PROCESSED_DIR / "dense_retrieval" / "run_dense_training"


class MiniLMEncoder:
    """Lightweight L2-normalized mean-pooling encoder compatible with all-MiniLM-L6-v2."""

    def __init__(self, model_name: str = MODEL_NAME, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
            self.model = AutoModel.from_pretrained(model_name, local_files_only=True).to(self.device)
        except Exception:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()

    @torch.no_grad()
    def encode(self, texts: list[str], batch_size: int = BATCH_SIZE) -> np.ndarray:
        if not texts:
            return np.zeros((0, EMBEDDING_DIM), dtype=np.float32)
        all_vecs: list[np.ndarray] = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            enc = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=MAX_SEQ_LEN,
                return_tensors="pt",
            ).to(self.device)
            out = self.model(**enc)
            mask = enc["attention_mask"].unsqueeze(-1).expand(out.last_hidden_state.size()).float()
            summed = torch.sum(out.last_hidden_state * mask, dim=1)
            counts = torch.clamp(mask.sum(dim=1), min=1e-9)
            pooled = summed / counts
            normed = torch.nn.functional.normalize(pooled, p=2, dim=1)
            all_vecs.append(normed.cpu().numpy().astype(np.float32))
        return np.vstack(all_vecs)


def _clean_text(value: str | None) -> str:
    if value is None:
        return ""
    text = html.unescape(str(value))
    return re.sub(r"\s+", " ", text).strip()


def _make_chunks(text: str) -> list[str]:
    if not text:
        return []
    if len(text) <= CHUNK_SIZE:
        return [text]
    last_start = max(0, len(text) - CHUNK_SIZE)
    starts = list(range(0, last_start + 1, STEP))
    if not starts or starts[-1] != last_start:
        starts.append(last_start)
    if len(starts) > MAX_CHUNKS_PER_RECORD:
        indices = np.linspace(0, len(starts) - 1, MAX_CHUNKS_PER_RECORD, dtype=int)
        starts = [starts[i] for i in indices]
    return [text[s : s + CHUNK_SIZE] for s in starts]


def _ensure_val_dense_store(encoder: MiniLMEncoder) -> tuple[Path, Path]:
    """Build chunk SQLite + float32 memmap embeddings for val split (cached on disk)."""
    val_dir = PROCESSED_DIR / "dense_retrieval" / "run_dense_val"
    val_dir.mkdir(parents=True, exist_ok=True)
    chunk_db = val_dir / "dense_chunks.sqlite3"
    emb_path = val_dir / "dense_embeddings.dat"
    done_flag = val_dir / "embeddings_done.json"

    if chunk_db.exists() and emb_path.exists() and done_flag.exists():
        return chunk_db, emb_path

    src_conn = sqlite3.connect(SPLIT_CONFIG["val"]["sqlite_path"])
    conn = sqlite3.connect(chunk_db)
    conn.execute("PRAGMA journal_mode=DELETE")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute(
        """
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
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_chunks_claim ON chunks(claim_id)")
    conn.commit()

    existing_chunks = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    if existing_chunks == 0:
        batch: list[tuple] = []
        cursor = src_conn.execute(
            """
            SELECT id, claim_id, extracted_text, url, source_file, line_number, text_char_count, collection
            FROM retrieval_evidence
            ORDER BY id
            """
        )
        for rec_id, claim_id, ext_text, url, src_file, line_no, char_cnt, collection in cursor:
            cleaned = _clean_text(ext_text)
            for c_idx, chunk in enumerate(_make_chunks(cleaned)):
                batch.append((int(claim_id), int(rec_id), c_idx, chunk, url, src_file, line_no, char_cnt, collection))
                if len(batch) >= 2000:
                    conn.executemany(
                        """
                        INSERT OR IGNORE INTO chunks (
                            claim_id, record_id, chunk_index, chunk_text, url,
                            source_file, line_number, text_char_count, collection
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        batch,
                    )
                    conn.commit()
                    batch.clear()
        if batch:
            conn.executemany(
                """
                INSERT OR IGNORE INTO chunks (
                    claim_id, record_id, chunk_index, chunk_text, url,
                    source_file, line_number, text_char_count, collection
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                batch,
            )
            conn.commit()
    src_conn.close()

    total_chunks = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    mode = "r+" if emb_path.exists() else "w+"
    embeddings = np.memmap(emb_path, dtype=np.float32, mode=mode, shape=(total_chunks, EMBEDDING_DIM))

    embedded_so_far = conn.execute("SELECT COUNT(*) FROM chunks WHERE embedded=1").fetchone()[0]
    while True:
        rows = conn.execute(
            "SELECT chunk_id, chunk_text FROM chunks WHERE embedded=0 ORDER BY chunk_id LIMIT 2048"
        ).fetchall()
        if not rows:
            break
        ids = [int(r[0]) for r in rows]
        vecs = encoder.encode([r[1] for r in rows], batch_size=BATCH_SIZE)
        embeddings[np.asarray(ids) - 1] = vecs
        embeddings.flush()
        conn.executemany("UPDATE chunks SET embedded=1 WHERE chunk_id=?", [(cid,) for cid in ids])
        conn.commit()
        embedded_so_far += len(ids)
        print(f"[Dense:val] Embedded {embedded_so_far}/{total_chunks} chunks...")

    conn.close()
    with done_flag.open("w", encoding="utf-8") as f:
        json.dump({"total_chunks": total_chunks, "embedding_dim": EMBEDDING_DIM, "completed": True}, f, indent=2)
    return chunk_db, emb_path


def _prefiltered_val_dense(
    encoder: MiniLMEncoder,
    claims: list[dict],
    claim_vecs: np.ndarray,
    top_k: int,
    prefilter_top_n: int,
    bm25_jsonl: Path | None = None,
) -> tuple[list[dict], int, int]:
    """Two-stage BM25->Dense retrieval for Val when full Val memmap is not yet built."""
    from src.retrieval.bm25_text import tokenize

    src_conn = sqlite3.connect(f"file:{SPLIT_CONFIG['val']['sqlite_path'].as_posix()}?mode=ro", uri=True)
    val_dir = PROCESSED_DIR / "dense_retrieval" / "run_dense_val"
    chunk_db = val_dir / "dense_chunks.sqlite3"
    emb_path = val_dir / "dense_embeddings.dat"
    has_partial_memmap = chunk_db.is_file() and emb_path.is_file()
    chunk_conn = sqlite3.connect(f"file:{chunk_db.as_posix()}?mode=ro", uri=True) if has_partial_memmap else None
    embeddings = None
    if chunk_conn is not None:
        total_chunks = chunk_conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        embeddings = np.memmap(emb_path, dtype=np.float32, mode="r", shape=(total_chunks, EMBEDDING_DIM))

    bm25_seed_rids: dict[int, set[int]] = {}
    if bm25_jsonl and bm25_jsonl.is_file():
        with bm25_jsonl.open("r", encoding="utf-8") as fb:
            for line in fb:
                r = json.loads(line)
                bm25_seed_rids.setdefault(int(r["claim_id"]), set()).add(int(r["record_id"]))

    all_rows: list[dict] = []
    claims_with_results = 0
    total_scored_chunks = 0

    for claim_id, (item, q_vec) in enumerate(zip(claims, claim_vecs)):
        rows = src_conn.execute(
            """
            SELECT id, collection, source_file, line_number, url, extracted_text, text_char_count
            FROM retrieval_evidence
            WHERE claim_id = ?
            """,
            (str(claim_id),),
        ).fetchall()
        if not rows:
            continue

        q_terms = set(tokenize(f"{item.get('claim_text', '')} {item.get('date', '')} {item.get('location', '')}"))
        seed_set = bm25_seed_rids.get(claim_id, set())
        must_keep: list[tuple] = []
        scored_text: list[tuple[int, int, tuple]] = []
        for r in rows:
            if r[1] == "image_related_text" or int(r[0]) in seed_set:
                must_keep.append(r)
            else:
                toks = set(tokenize((r[5] or "")[:2000]))
                overlap = len(q_terms & toks)
                scored_text.append((overlap, int(r[6] or 0), r))
        scored_text.sort(key=lambda x: (x[0], x[1]), reverse=True)
        cand_records = must_keep + [x[2] for x in scored_text[:prefilter_top_n]]

        cand_rids = [int(r[0]) for r in cand_records]
        cached_best: dict[int, tuple[float, tuple]] = {}
        uncached_records: list[tuple] = []

        if chunk_conn is not None and embeddings is not None and cand_rids:
            cached_by_rec: dict[int, list[tuple]] = {}
            for start in range(0, len(cand_rids), 400):
                sub = cand_rids[start : start + 400]
                ph = ",".join("?" for _ in sub)
                c_rows = chunk_conn.execute(
                    f"SELECT chunk_id, record_id, chunk_text, collection, url, source_file, line_number, text_char_count "
                    f"FROM chunks WHERE claim_id=? AND embedded=1 AND record_id IN ({ph})",
                    [claim_id, *sub],
                ).fetchall()
                for cr in c_rows:
                    cached_by_rec.setdefault(int(cr[1]), []).append(cr)

            for r in cand_records:
                rid = int(r[0])
                c_rows = cached_by_rec.get(rid)
                if c_rows:
                    cids = np.asarray([int(cr[0]) for cr in c_rows], dtype=np.int64)
                    sims = embeddings[cids - 1] @ q_vec
                    best_i = int(np.argmax(sims))
                    cr = c_rows[best_i]
                    cached_best[rid] = (float(sims[best_i]), (cr[0], cr[1], cr[2], cr[3], cr[4], cr[5], cr[6], cr[7]))
                    total_scored_chunks += len(c_rows)
                else:
                    uncached_records.append(r)
        else:
            uncached_records = cand_records

        if uncached_records:
            chunk_texts: list[str] = []
            chunk_meta: list[tuple] = []
            for r in uncached_records:
                rid, coll, src_file, line_no, url, ext_text, char_cnt = r
                for c_idx, ch in enumerate(_make_chunks(_clean_text(ext_text))):
                    chunk_texts.append(ch)
                    chunk_meta.append((-(rid * 10 + c_idx + 1), rid, ch, coll, url, src_file, line_no, char_cnt))
            if chunk_texts:
                vecs = encoder.encode(chunk_texts, batch_size=BATCH_SIZE)
                sims = vecs @ q_vec
                total_scored_chunks += len(chunk_texts)
                for meta_row, sc in zip(chunk_meta, sims):
                    rid = int(meta_row[1])
                    sc_f = float(sc)
                    prev = cached_best.get(rid)
                    if prev is None or sc_f > prev[0]:
                        cached_best[rid] = (sc_f, meta_row)

        ranked = sorted(cached_best.values(), key=lambda x: x[0], reverse=True)[:top_k]
        if ranked:
            claims_with_results += 1
        for rank, (sc_f, row) in enumerate(ranked, start=1):
            chunk_id, rec_id, chunk_txt, collection, url, src_file, line_no, char_cnt = row
            all_rows.append({
                "claim_id": claim_id,
                "claim_text": item.get("claim_text", ""),
                "rank": rank,
                "record_id": rec_id,
                "chunk_id": chunk_id,
                "similarity": sc_f,
                "collection": collection,
                "url": url or "",
                "source_file": src_file or "",
                "line_number": line_no,
                "text_char_count": char_cnt,
                "retrieved_chunk": chunk_txt,
            })

        if (claim_id + 1) % 25 == 0 or (claim_id + 1) == len(claims):
            print(f"[Dense:val:prefilter] Processed {claim_id + 1}/{len(claims)} claims")

    if chunk_conn is not None:
        chunk_conn.close()
    src_conn.close()
    return all_rows, claims_with_results, total_scored_chunks


def run_dense_retrieval(
    split: str,
    top_k: int = 30,
    force: bool = False,
    prefilter_top_n: int | None = 150,
    bm25_jsonl: Path | None = None,
) -> dict:
    """Retrieve top-K dense text records per claim for train (cached memmap) or val."""
    cfg = SPLIT_CONFIG[split]
    out_dir = ensure_pipeline_dir() / "retrieval"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / f"dense_{split}_top{top_k}.csv"
    summary_path = out_dir / f"dense_{split}_summary.json"

    if out_csv.exists() and summary_path.exists() and not force:
        with summary_path.open("r", encoding="utf-8") as f:
            existing = json.load(f)
        if existing.get("completed"):
            print(f"[Dense:{split}] Using cached output: {out_csv}")
            return existing

    encoder = MiniLMEncoder()

    with cfg["json_path"].open("r", encoding="utf-8") as f:
        claims = json.load(f)

    claim_texts = [_clean_text(c.get("claim_text", "")) for c in claims]
    claim_vecs = encoder.encode(claim_texts, batch_size=32)

    fields = [
        "claim_id", "claim_text", "rank", "record_id", "chunk_id", "similarity",
        "collection", "url", "source_file", "line_number", "text_char_count", "retrieved_chunk",
    ]

    val_done_flag = PROCESSED_DIR / "dense_retrieval" / "run_dense_val" / "embeddings_done.json"
    if split == "val" and not val_done_flag.is_file() and prefilter_top_n is not None:
        out_rows, claims_with_results, total_chunks = _prefiltered_val_dense(
            encoder=encoder,
            claims=claims,
            claim_vecs=claim_vecs,
            top_k=top_k,
            prefilter_top_n=prefilter_top_n,
            bm25_jsonl=bm25_jsonl,
        )
        with out_csv.open("w", newline="", encoding="utf-8-sig") as f_out:
            writer = csv.DictWriter(f_out, fieldnames=fields)
            writer.writeheader()
            writer.writerows(out_rows)
        summary = {
            "completed": True,
            "split": split,
            "mode": f"two_stage_bm25_prefilter_top{prefilter_top_n}",
            "model": MODEL_NAME,
            "top_k": top_k,
            "total_chunks": total_chunks,
            "claims_total": len(claims),
            "claims_with_results": claims_with_results,
            "rows_written": len(out_rows),
            "output_csv": str(out_csv),
        }
        with summary_path.open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print(f"[Dense:{split}] Retrieved {len(out_rows)} rows across {claims_with_results}/{len(claims)} claims.")
        return summary

    if split == "train":
        chunk_db = TRAIN_DENSE_DIR / "dense_chunks.sqlite3"
        emb_path = TRAIN_DENSE_DIR / "dense_embeddings.dat"
    else:
        chunk_db, emb_path = _ensure_val_dense_store(encoder)

    chunk_conn = sqlite3.connect(f"file:{chunk_db.as_posix()}?mode=ro", uri=True)
    total_chunks = chunk_conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    embeddings = np.memmap(emb_path, dtype=np.float32, mode="r", shape=(total_chunks, EMBEDDING_DIM))
    rows_written = 0
    claims_with_results = 0

    with out_csv.open("w", newline="", encoding="utf-8-sig") as f_out:
        writer = csv.DictWriter(f_out, fieldnames=fields)
        writer.writeheader()

        for claim_id, (item, q_vec) in enumerate(zip(claims, claim_vecs)):
            rows = chunk_conn.execute(
                """
                SELECT chunk_id, record_id, chunk_text, collection, url, source_file, line_number, text_char_count
                FROM chunks
                WHERE claim_id=? AND embedded=1
                ORDER BY chunk_id
                """,
                (claim_id,),
            ).fetchall()
            if not rows:
                continue

            chunk_ids = np.asarray([int(r[0]) for r in rows], dtype=np.int64)
            vecs = embeddings[chunk_ids - 1]
            scores = vecs @ q_vec

            best_by_record: dict[int, tuple[float, tuple]] = {}
            for row, sc in zip(rows, scores):
                rec_id = int(row[1])
                sc_f = float(sc)
                prev = best_by_record.get(rec_id)
                if prev is None or sc_f > prev[0]:
                    best_by_record[rec_id] = (sc_f, row)

            ranked = sorted(best_by_record.values(), key=lambda x: x[0], reverse=True)[:top_k]
            if ranked:
                claims_with_results += 1

            for rank, (sc_f, row) in enumerate(ranked, start=1):
                chunk_id, rec_id, chunk_txt, collection, url, src_file, line_no, char_cnt = row
                writer.writerow({
                    "claim_id": claim_id,
                    "claim_text": item.get("claim_text", ""),
                    "rank": rank,
                    "record_id": rec_id,
                    "chunk_id": chunk_id,
                    "similarity": sc_f,
                    "collection": collection,
                    "url": url or "",
                    "source_file": src_file or "",
                    "line_number": line_no,
                    "text_char_count": char_cnt,
                    "retrieved_chunk": chunk_txt,
                })
                rows_written += 1

    chunk_conn.close()
    summary = {
        "completed": True,
        "split": split,
        "model": MODEL_NAME,
        "top_k": top_k,
        "total_chunks": total_chunks,
        "claims_total": len(claims),
        "claims_with_results": claims_with_results,
        "rows_written": rows_written,
        "output_csv": str(out_csv),
    }
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[Dense:{split}] Retrieved {rows_written} rows across {claims_with_results}/{len(claims)} claims.")
    return summary
