"""Stage 2: Hybrid Retrieval (BM25 + Dense + Image-Collection Prior via RRF) + Cross-Encoder Reranking."""

from __future__ import annotations

import csv
import json
import sqlite3
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.config import SPLIT_CONFIG, ensure_pipeline_dir, normalize_url

RERANK_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class CrossEncoderReranker:
    """Lightweight Cross-Encoder reranker with offline RRF fallback if model isn't cached."""

    def __init__(self, model_name: str = RERANK_MODEL_NAME, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.available = False
        try:
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
                self.model = AutoModelForSequenceClassification.from_pretrained(model_name, local_files_only=True).to(self.device)
            except Exception:
                self.tokenizer = AutoTokenizer.from_pretrained(model_name)
                self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(self.device)
            self.model.eval()
            self.available = True
        except Exception as exc:
            print(f"[Hybrid] Cross-encoder '{model_name}' unavailable ({exc}); using RRF+Dense fallback scoring.")
            self.tokenizer = None
            self.model = None

    @torch.no_grad()
    def score_pairs(self, queries: list[str], passages: list[str], batch_size: int = 32) -> list[float]:
        if not queries:
            return []
        if not self.available:
            return [0.0] * len(queries)
        scores: list[float] = []
        for i in range(0, len(queries), batch_size):
            q_batch = queries[i : i + batch_size]
            p_batch = passages[i : i + batch_size]
            enc = self.tokenizer(
                q_batch,
                p_batch,
                padding=True,
                truncation=True,
                max_length=384,
                return_tensors="pt",
            ).to(self.device)
            logits = self.model(**enc).logits.squeeze(-1)
            if logits.ndim == 0:
                scores.append(float(logits.item()))
            else:
                scores.extend(logits.cpu().numpy().astype(float).tolist())
        return scores


def _load_full_text_map(sqlite_path: Path, record_ids: set[int]) -> dict[int, tuple[str, str, str]]:
    """Fetch (url, collection, extracted_text) for candidate record IDs from SQLite."""
    if not record_ids:
        return {}
    conn = sqlite3.connect(f"file:{sqlite_path.as_posix()}?mode=ro", uri=True)
    result: dict[int, tuple[str, str, str]] = {}
    id_list = sorted(record_ids)
    for start in range(0, len(id_list), 500):
        chunk = id_list[start : start + 500]
        placeholders = ",".join("?" for _ in chunk)
        rows = conn.execute(
            f"SELECT id, url, collection, extracted_text FROM records WHERE id IN ({placeholders})",
            chunk,
        ).fetchall()
        for rec_id, url, coll, text in rows:
            result[int(rec_id)] = (url or "", coll or "", text or "")
    conn.close()
    return result


def run_hybrid_rerank(
    split: str,
    bm25_jsonl: Path,
    dense_csv: Path,
    top_k_rerank_pool: int = 30,
    top_k_out: int = 10,
    rrf_k: int = 60,
    force: bool = False,
) -> dict:
    """Fuse BM25 and Dense candidates via RRF, then rerank with MS-MARCO Cross-Encoder."""
    cfg = SPLIT_CONFIG[split]
    out_dir = ensure_pipeline_dir() / "retrieval"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = out_dir / f"hybrid_{split}_top{top_k_out}.jsonl"
    out_csv = out_dir / f"hybrid_{split}_top{top_k_out}.csv"
    summary_path = out_dir / f"hybrid_{split}_summary.json"

    if out_jsonl.exists() and out_csv.exists() and summary_path.exists() and not force:
        with summary_path.open("r", encoding="utf-8") as f:
            existing = json.load(f)
        if existing.get("completed"):
            print(f"[Hybrid:{split}] Using cached output: {out_jsonl}")
            return existing

    with cfg["json_path"].open("r", encoding="utf-8") as f:
        claims = json.load(f)

    # 1. Load BM25 results per claim
    bm25_by_claim: dict[int, dict[int, dict]] = defaultdict(dict)
    with bm25_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            cid = int(rec["claim_id"])
            rid = int(rec["record_id"])
            bm25_by_claim[cid][rid] = rec

    # 2. Load Dense results per claim
    dense_by_claim: dict[int, dict[int, dict]] = defaultdict(dict)
    with dense_csv.open("r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            cid = int(row["claim_id"])
            rid = int(row["record_id"])
            dense_by_claim[cid][rid] = {
                "rank": int(row["rank"]),
                "similarity": float(row["similarity"]),
                "collection": row.get("collection", ""),
                "url": row.get("url", ""),
                "retrieved_chunk": row.get("retrieved_chunk", ""),
            }

    # 3. Collect all candidate record_ids to fetch full text once
    all_rids: set[int] = set()
    for cid in range(len(claims)):
        all_rids.update(bm25_by_claim[cid].keys())
        all_rids.update(dense_by_claim[cid].keys())
    full_text_map = _load_full_text_map(cfg["sqlite_path"], all_rids)

    reranker = CrossEncoderReranker()

    csv_rows: list[dict] = []
    claims_with_results = 0

    with out_jsonl.open("w", encoding="utf-8") as f_out:
        for cid, item in enumerate(claims):
            claim_text = item.get("claim_text", "")
            date_str = str(item.get("date") or "").strip()
            loc_str = str(item.get("location") or "").strip()
            enriched_query = " ".join(p for p in [claim_text, date_str, loc_str] if p)

            b_map = bm25_by_claim[cid]
            d_map = dense_by_claim[cid]
            cand_ids = set(b_map.keys()) | set(d_map.keys())
            if not cand_ids:
                continue

            fused: list[dict] = []
            for rid in cand_ids:
                b_rec = b_map.get(rid)
                d_rec = d_map.get(rid)
                b_rank = int(b_rec["rank"]) if b_rec else None
                d_rank = int(d_rec["rank"]) if d_rec else None

                url, collection, full_txt = full_text_map.get(rid, ("", "", ""))
                if not url:
                    url = (b_rec or d_rec or {}).get("url", "")
                if not collection:
                    collection = (b_rec or d_rec or {}).get("collection", "")

                rrf = 0.0
                if b_rank is not None:
                    rrf += 0.45 / (rrf_k + b_rank)
                if d_rank is not None:
                    rrf += 0.55 / (rrf_k + d_rank)
                # Slight prior for reverse-image-search pages (image_related_text)
                if collection == "image_related_text":
                    rrf += 0.003

                snippet = (d_rec["retrieved_chunk"] if d_rec and d_rec.get("retrieved_chunk") else full_txt[:1500])
                fused.append({
                    "record_id": rid,
                    "url": url,
                    "normalized_url": normalize_url(url) or "",
                    "collection": collection,
                    "bm25_rank": b_rank or 0,
                    "bm25_score": float(b_rec["bm25_score"]) if b_rec else 0.0,
                    "dense_rank": d_rank or 0,
                    "dense_score": float(d_rec["similarity"]) if d_rec else 0.0,
                    "rrf_score": rrf,
                    "snippet": snippet,
                    "evidence_text": full_txt,
                })

            fused.sort(key=lambda x: x["rrf_score"], reverse=True)
            pool = fused[:top_k_rerank_pool]

            rerank_scores = reranker.score_pairs(
                [enriched_query] * len(pool),
                [c["snippet"][:1200] for c in pool],
                batch_size=32,
            )
            for c, r_score in zip(pool, rerank_scores):
                c["rerank_score"] = float(r_score)
                # Combine normalized rerank signal with RRF stability
                c["hybrid_score"] = float(1.0 / (1.0 + np.exp(-r_score))) * 0.75 + min(c["rrf_score"] * 30.0, 1.0) * 0.25

            pool.sort(key=lambda x: x["hybrid_score"], reverse=True)
            selected = pool[:top_k_out]
            if selected:
                claims_with_results += 1

            for rank, c in enumerate(selected, start=1):
                row_json = {
                    "claim_id": cid,
                    "claim_text": claim_text,
                    "rank": rank,
                    "record_id": c["record_id"],
                    "collection": c["collection"],
                    "url": c["url"],
                    "normalized_url": c["normalized_url"],
                    "bm25_rank": c["bm25_rank"],
                    "bm25_score": round(c["bm25_score"], 6),
                    "dense_rank": c["dense_rank"],
                    "dense_score": round(c["dense_score"], 6),
                    "rrf_score": round(c["rrf_score"], 6),
                    "rerank_score": round(c["rerank_score"], 6),
                    "hybrid_score": round(c["hybrid_score"], 6),
                    "evidence_text": c["evidence_text"],
                }
                f_out.write(json.dumps(row_json, ensure_ascii=False) + "\n")

                csv_rows.append({
                    "claim_id": cid,
                    "claim_text": claim_text,
                    "rank": rank,
                    "record_id": c["record_id"],
                    "collection": c["collection"],
                    "url": c["url"],
                    "bm25_score": round(c["bm25_score"], 6),
                    "dense_score": round(c["dense_score"], 6),
                    "rrf_score": round(c["rrf_score"], 6),
                    "rerank_score": round(c["rerank_score"], 6),
                    "hybrid_score": round(c["hybrid_score"], 6),
                    "evidence_preview": c["evidence_text"][:400],
                })

            if (cid + 1) % 50 == 0 or (cid + 1) == len(claims):
                print(f"[Hybrid:{split}] Reranked {cid + 1}/{len(claims)} claims")

    if csv_rows:
        with out_csv.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)

    summary = {
        "completed": True,
        "split": split,
        "reranker": RERANK_MODEL_NAME,
        "claims_total": len(claims),
        "claims_with_results": claims_with_results,
        "rows_written": len(csv_rows),
        "output_jsonl": str(out_jsonl),
        "output_csv": str(out_csv),
    }
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary
