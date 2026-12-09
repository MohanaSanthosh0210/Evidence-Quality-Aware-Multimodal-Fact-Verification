"""Audit text evidence-pool coverage and visual retrieval result coverage."""

from __future__ import annotations

import csv
import json
import sqlite3
from collections import Counter, defaultdict

import pandas as pd

import evaluate_all_retrieval as evaluation
from src.config import PIPELINE_DIR, PROCESSED_DIR, SPLIT_CONFIG


INDEX_DB_FILE = (
    PROCESSED_DIR
    / "unified_evidence_index"
    / "run_20261106_211611"
    / "unified_training_evidence.sqlite3"
)
OUTPUT_DIR = evaluation.OUTPUT_BASE / "coverage_audit"
TOP_K = 10
VISUAL_RETRIEVAL_DIR = PIPELINE_DIR / "visual_retrieval"
VISUAL_MODEL_TAG = "siglip_base_patch16_384"


def _load_gold_records(stats: Counter) -> list[dict]:
    gold_df = pd.read_csv(evaluation.GOLD_FILE)
    records: dict[tuple[str, str], dict] = {}

    for row in gold_df.to_dict("records"):
        claim_id = evaluation.normalize_id(row["claim_id"])
        gold_url = evaluation.normalize_evidence_url(
            claim_id,
            row.get("source_url"),
            stats,
        )
        if not gold_url:
            continue

        records.setdefault(
            (claim_id, gold_url),
            {
                "gold_claim_id": claim_id,
                "claim_text": evaluation.normalize_claim_text(
                    row.get("claim_text")
                ),
                "gold_url": gold_url,
            },
        )

    return list(records.values())


def _load_claim_alignment(config: dict, claim_lookup: dict) -> tuple[pd.DataFrame, dict]:
    retrieval_df = evaluation.load_retrieval(config)
    retrieval_claims = (
        retrieval_df[["retrieval_claim_id", "normalized_claim"]]
        .drop_duplicates()
    )
    retrieval_claims["gold_claim_id"] = retrieval_claims[
        "normalized_claim"
    ].map(claim_lookup)
    matched = retrieval_claims.dropna(subset=["gold_claim_id"])

    if matched["retrieval_claim_id"].duplicated().any():
        raise ValueError("A retrieval claim ID maps to multiple claims.")
    if matched["gold_claim_id"].duplicated().any():
        raise ValueError("Multiple retrieval claim IDs map to one gold claim.")

    id_mapping = dict(
        zip(
            matched["retrieval_claim_id"],
            matched["gold_claim_id"].astype(str),
        )
    )
    retrieval_df["gold_claim_id"] = retrieval_df[
        "retrieval_claim_id"
    ].map(id_mapping)
    return retrieval_df, id_mapping


def _find_gold_urls_in_index(
    gold_by_claim: dict[str, set[str]],
    retrieval_id_to_gold_id: dict[str, str],
    stats: Counter,
) -> dict[tuple[str, str], str]:
    if not INDEX_DB_FILE.is_file():
        raise FileNotFoundError(INDEX_DB_FILE)

    matched_urls: dict[tuple[str, str], str] = {}
    connection = sqlite3.connect(
        f"file:{INDEX_DB_FILE.as_posix()}?mode=ro",
        uri=True,
    )
    try:
        connection.execute("PRAGMA query_only=ON")
        cursor = connection.execute(
            """
            SELECT claim_id, url
            FROM retrieval_evidence
            WHERE url IS NOT NULL AND length(trim(url)) > 0
            """
        )
        for retrieval_claim_id, indexed_url in cursor:
            gold_claim_id = retrieval_id_to_gold_id.get(
                evaluation.normalize_id(retrieval_claim_id)
            )
            if gold_claim_id is None:
                continue

            normalized_url = evaluation.normalize_evidence_url(
                gold_claim_id,
                indexed_url,
                stats,
            )
            if normalized_url in gold_by_claim.get(gold_claim_id, set()):
                matched_urls.setdefault(
                    (gold_claim_id, normalized_url),
                    indexed_url,
                )
    finally:
        connection.close()

    return matched_urls


def _rank_gold_urls(
    retrieval_df: pd.DataFrame,
    url_column: str,
    stats: Counter,
) -> tuple[dict[tuple[str, str], int], dict[tuple[str, str], str]]:
    ranks: dict[tuple[str, str], int] = {}
    retrieved_urls: dict[tuple[str, str], str] = {}

    for row in retrieval_df.to_dict("records"):
        claim_id = row.get("gold_claim_id")
        if pd.isna(claim_id):
            continue
        claim_id = str(claim_id)
        normalized_url = evaluation.normalize_evidence_url(
            claim_id,
            row.get(url_column),
            stats,
        )
        if not normalized_url:
            continue

        key = (claim_id, normalized_url)
        rank = int(row["rank"])
        if key not in ranks or rank < ranks[key]:
            ranks[key] = rank
            retrieved_urls[key] = str(row.get(url_column) or "")

    return ranks, retrieved_urls


def _audit_visual_retrieval(split: str) -> dict:
    config = SPLIT_CONFIG[split]
    with config["json_path"].open("r", encoding="utf-8") as file:
        claims = json.load(file)

    summary_path = VISUAL_RETRIEVAL_DIR / f"visual_{split}_{VISUAL_MODEL_TAG}_summary.json"
    claim_summary_path = (
        VISUAL_RETRIEVAL_DIR / f"visual_{split}_{VISUAL_MODEL_TAG}_claim_summary.csv"
    )
    results_path = VISUAL_RETRIEVAL_DIR / f"visual_{split}_{VISUAL_MODEL_TAG}_top{TOP_K}.csv"
    for path in (summary_path, claim_summary_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    with summary_path.open("r", encoding="utf-8") as file:
        retrieval_summary = json.load(file)
    if not retrieval_summary.get("completed"):
        raise ValueError(f"Visual retrieval is incomplete for {split}.")
    if retrieval_summary.get("claims_processed") != len(claims):
        raise ValueError(
            f"Visual retrieval claim count differs from {split} dataset."
        )
    if retrieval_summary.get("top_k") != TOP_K:
        raise ValueError(
            f"Visual retrieval top_k must be {TOP_K} for the coverage audit."
        )

    claim_stats = pd.read_csv(claim_summary_path)
    if claim_stats["claim_id"].duplicated().any():
        raise ValueError(f"Visual claim summary has duplicate IDs for {split}.")
    expected_ids = set(range(len(claims)))
    if set(claim_stats["claim_id"].astype(int)) != expected_ids:
        raise ValueError(f"Visual claim summary IDs do not match {split} dataset.")

    if results_path.is_file():
        results = pd.read_csv(results_path)
    elif retrieval_summary.get("visual_rows_written") == 0:
        results = pd.DataFrame(
            columns=["claim_id", "rank", "image_file", "combined_visual_score"]
        )
    else:
        raise FileNotFoundError(results_path)

    results_by_claim: dict[int, list[dict]] = defaultdict(list)
    for result in results.to_dict("records"):
        claim_id = int(result["claim_id"])
        if claim_id not in expected_ids:
            raise ValueError(
                f"Visual retrieval contains unknown {split} claim ID {claim_id}."
            )
        rank = int(result["rank"])
        if rank < 1 or rank > TOP_K:
            raise ValueError(
                f"Visual retrieval rank {rank} is outside 1..{TOP_K}."
            )
        image_file = str(result["image_file"])
        image_path = config["image_evidence_dir"] / str(claim_id) / image_file
        if not image_path.is_file():
            raise FileNotFoundError(
                f"Retrieved image does not exist for {split} claim {claim_id}: "
                f"{image_path}"
            )
        results_by_claim[claim_id].append(result)

    if int(sum(map(len, results_by_claim.values()))) != int(
        retrieval_summary.get("visual_rows_written", -1)
    ):
        raise ValueError(f"Visual result count differs from summary for {split}.")

    claim_stats_by_id = {
        int(row["claim_id"]): row for row in claim_stats.to_dict("records")
    }
    audit_rows = []
    claims_with_query_images = 0
    claims_with_candidates = 0
    claims_with_results = 0
    total_candidates = 0

    for claim_id, claim in enumerate(claims):
        stats = claim_stats_by_id[claim_id]
        claim_results = sorted(
            results_by_claim.get(claim_id, []),
            key=lambda row: int(row["rank"]),
        )
        ranks = [int(row["rank"]) for row in claim_results]
        if ranks != list(range(1, len(ranks) + 1)):
            raise ValueError(
                f"Visual result ranks are not contiguous for {split} claim {claim_id}."
            )

        query_images = int(stats["claim_images_encoded"])
        candidate_images = int(stats["ev_images_unique_encoded"])
        claims_with_query_images += int(query_images > 0)
        claims_with_candidates += int(candidate_images > 0)
        claims_with_results += int(bool(claim_results))
        total_candidates += candidate_images

        audit_rows.append({
            "split": split,
            "claim_id": claim_id,
            "claim_text": claim.get("claim_text", ""),
            "claim_images_encoded": query_images,
            "evidence_images_raw": int(stats["ev_images_raw"]),
            "evidence_images_encoded": candidate_images,
            "retrieved_images": len(claim_results),
            "has_retrieval_results": bool(claim_results),
            "top1_image_file": (
                str(claim_results[0]["image_file"]) if claim_results else ""
            ),
            "top1_visual_score": (
                float(claim_results[0]["combined_visual_score"])
                if claim_results
                else ""
            ),
        })

    audit_path = VISUAL_RETRIEVAL_DIR / f"visual_{split}_coverage.csv"
    with audit_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(audit_rows[0]))
        writer.writeheader()
        writer.writerows(audit_rows)

    return {
        "split": split,
        "claims": len(claims),
        "claims_with_query_images": claims_with_query_images,
        "claims_with_evidence_candidates": claims_with_candidates,
        "claims_with_retrieval_results": claims_with_results,
        "claims_without_retrieval_results": len(claims) - claims_with_results,
        "total_unique_evidence_images_encoded": total_candidates,
        "total_retrieved_images": int(sum(map(len, results_by_claim.values()))),
        "mean_retrieved_images_per_claim": (
            float(sum(map(len, results_by_claim.values()))) / max(len(claims), 1)
        ),
        "top_k": TOP_K,
        "model": retrieval_summary.get("model", ""),
        "encoder": retrieval_summary.get("encoder", "unknown"),
        "relevance_labels_available": False,
        "interpretation": (
            "Operational result coverage only; the dataset does not identify "
            "gold evidence-image IDs, so image precision/recall is not measured."
        ),
        "details_csv": str(audit_path),
    }


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    stats = Counter()
    gold_records = _load_gold_records(stats)
    gold_by_claim: dict[str, set[str]] = defaultdict(set)
    for record in gold_records:
        gold_by_claim[record["gold_claim_id"]].add(record["gold_url"])

    gold, claim_lookup, _ = evaluation.load_gold(stats)
    if {key: set(value) for key, value in gold.items()} != dict(gold_by_claim):
        raise ValueError("Gold URL loading differs between evaluation and audit.")

    methods_data = {}
    for method_name, config in evaluation.METHODS.items():
        if not config["file"].is_file():
            raise FileNotFoundError(config["file"])
        retrieval_df, id_mapping = _load_claim_alignment(config, claim_lookup)
        methods_data[method_name] = (config, retrieval_df, id_mapping)

    reference_mapping = next(iter(methods_data.values()))[2]
    for method_name, (_, _, id_mapping) in methods_data.items():
        if id_mapping != reference_mapping:
            raise ValueError(
                f"{method_name} claim alignment differs from the other methods."
            )

    in_index = _find_gold_urls_in_index(
        gold_by_claim,
        reference_mapping,
        stats,
    )

    summary = {
        "gold_claims": len(gold_by_claim),
        "gold_claim_url_pairs": len(gold_records),
        "top_k": TOP_K,
        "methods": {},
    }

    for method_name, (config, retrieval_df, _) in methods_data.items():
        ranks, retrieved_urls = _rank_gold_urls(
            retrieval_df,
            config["url_column"],
            stats,
        )
        rows = []
        top_k_count = 0
        in_index_count = 0
        available_not_top_k = 0
        absent_count = 0

        for record in gold_records:
            claim_id = record["gold_claim_id"]
            gold_url = record["gold_url"]
            key = (claim_id, gold_url)
            available = key in in_index
            rank = ranks.get(key)
            in_top_k = rank is not None and rank <= TOP_K

            in_index_count += int(available)
            top_k_count += int(in_top_k)
            available_not_top_k += int(available and not in_top_k)
            absent_count += int(not available)

            rows.append({
                "method": method_name,
                "gold_claim_id": claim_id,
                "claim_text": record["claim_text"],
                "gold_url": gold_url,
                "in_evidence_pool": available,
                "indexed_url": in_index.get(key, ""),
                "retrieved_rank": rank if rank is not None else "",
                "retrieved_in_top_k": in_top_k,
                "retrieved_url": retrieved_urls.get(key, ""),
                "status": (
                    "retrieved_top_k"
                    if in_top_k
                    else "available_not_top_k"
                    if available
                    else "not_in_evidence_pool"
                ),
            })

        total_pairs = len(gold_records)
        summary["methods"][method_name] = {
            "gold_claim_url_pairs": total_pairs,
            "gold_urls_in_evidence_pool": in_index_count,
            "evidence_pool_coverage": in_index_count / max(total_pairs, 1),
            f"gold_urls_retrieved_top_{TOP_K}": top_k_count,
            f"top_{TOP_K}_recall_over_all_gold": top_k_count / max(total_pairs, 1),
            f"top_{TOP_K}_recall_given_in_pool": (
                top_k_count / max(in_index_count, 1)
            ),
            "in_pool_but_not_top_k": available_not_top_k,
            "not_in_evidence_pool": absent_count,
            "max_returned_rank": int(retrieval_df["rank"].max()),
        }

        output_path = OUTPUT_DIR / f"{method_name.lower()}_gold_source_status.csv"
        with output_path.open("w", newline="", encoding="utf-8-sig") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    summary["claim_scoped_aliases_applied"] = sorted(
        {
            (claim_id, gold_url)
            for claim_id, gold_url in stats.get("url_aliases_applied", set())
        }
    )
    summary["visual_retrieval"] = {
        split: _audit_visual_retrieval(split)
        for split in ("val", "train")
    }
    summary_path = OUTPUT_DIR / "coverage_summary.json"
    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    print(json.dumps(summary, indent=2))
    print(f"\nDetailed reports: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
