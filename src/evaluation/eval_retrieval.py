"""Unified retrieval evaluation across Train & Val splits (Hit@K, MRR, Macro/Micro Recall@K)."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

from src.config import ensure_pipeline_dir, normalize_url


def _load_gold_urls(gold_csv: Path) -> dict[int, set[str]]:
    gold: dict[int, set[str]] = defaultdict(set)
    with gold_csv.open("r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            cid = int(row["claim_id"])
            norm = normalize_url(row.get("normalized_url") or row.get("raw_source_url"))
            if norm:
                gold[cid].add(norm)
    return dict(gold)


def _load_retrieval_urls(path: Path) -> dict[int, list[str]]:
    ranked: dict[int, list[tuple[int, str]]] = defaultdict(list)
    if path.suffix.lower() == ".jsonl":
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                ranked[int(rec["claim_id"])].append((int(rec["rank"]), rec.get("url", "")))
    else:
        with path.open("r", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                ranked[int(row["claim_id"])].append((int(row["rank"]), row.get("url", "")))

    out: dict[int, list[str]] = {}
    for cid, pairs in ranked.items():
        pairs.sort(key=lambda x: x[0])
        out[cid] = [u for _, u in pairs]
    return out


def evaluate_retrieval_file(
    method_name: str,
    split: str,
    retrieval_path: Path,
    cutoffs: tuple[int, ...] = (1, 5, 10),
) -> dict:
    """Compute MRR, Hit@K, Macro Recall@K, and Micro Recall@K against canonical gold URLs."""
    pipe_dir = ensure_pipeline_dir()
    gold_csv = pipe_dir / f"gold_evidence_urls_{split}.csv"
    gold = _load_gold_urls(gold_csv)
    retrieved = _load_retrieval_urls(retrieval_path)

    total_gold_claims = len(gold)
    total_gold_urls = sum(len(v) for v in gold.values())
    mrr_sum = 0.0

    cutoff_stats = {
        k: {"hits": 0, "matched_urls": 0, "recall_sum": 0.0}
        for k in cutoffs
    }

    for cid, gold_urls in gold.items():
        raw_urls = retrieved.get(cid, [])
        norm_urls = [normalize_url(u) for u in raw_urls]

        # Reciprocal rank (first rank matching any gold URL, up to max cutoff or list length)
        rr = 0.0
        for rank_idx, u in enumerate(norm_urls, start=1):
            if u and u in gold_urls:
                rr = 1.0 / rank_idx
                break
        mrr_sum += rr

        for k in cutoffs:
            top_set = {u for u in norm_urls[:k] if u}
            matched = top_set & gold_urls
            if matched:
                cutoff_stats[k]["hits"] += 1
            cutoff_stats[k]["matched_urls"] += len(matched)
            cutoff_stats[k]["recall_sum"] += len(matched) / len(gold_urls)

    metrics = {
        "method": method_name,
        "split": split,
        "gold_claims": total_gold_claims,
        "total_gold_urls": total_gold_urls,
        "MRR": round(mrr_sum / max(total_gold_claims, 1), 6),
        "cutoffs": {},
    }
    for k in cutoffs:
        st = cutoff_stats[k]
        metrics["cutoffs"][f"top_{k}"] = {
            "claims_with_hit": st["hits"],
            "hit_rate": round(st["hits"] / max(total_gold_claims, 1), 6),
            "macro_recall": round(st["recall_sum"] / max(total_gold_claims, 1), 6),
            "matched_gold_urls": st["matched_urls"],
            "micro_recall": round(st["matched_urls"] / max(total_gold_urls, 1), 6),
        }
    return metrics
