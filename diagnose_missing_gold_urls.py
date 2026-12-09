"""Classify gold URLs missing from the claim-scoped text retrieval evidence pool."""

from __future__ import annotations

import csv
import json
import sqlite3
from collections import Counter, defaultdict
from urllib.parse import urlsplit, urlunsplit

import evaluate_all_retrieval as evaluation
from audit_retrieval_coverage import INDEX_DB_FILE, OUTPUT_DIR


ALIGNMENT_FILE = evaluation.OUTPUT_BASE / "bm25" / "claim_alignment.csv"
MISSING_URLS_FILE = OUTPUT_DIR / "bm25_gold_source_status.csv"
DETAILS_FILE = OUTPUT_DIR / "missing_gold_url_diagnosis.csv"
SUMMARY_FILE = OUTPUT_DIR / "missing_gold_url_diagnosis_summary.json"
SQLITE_PARAMETER_LIMIT = 900
MAX_CANDIDATE_URLS = 5


def _raw_url_variants(normalized_url: str) -> set[str]:
    parts = urlsplit(normalized_url)
    hosts = {parts.netloc}
    if not parts.netloc.startswith("www."):
        hosts.add(f"www.{parts.netloc}")

    paths = {parts.path}
    if parts.path != "/":
        paths.add(parts.path.rstrip("/") if parts.path.endswith("/") else f"{parts.path}/")

    return {
        urlunsplit((scheme, host, path, parts.query, ""))
        for scheme in ("http", "https")
        for host in hosts
        for path in paths
    }


def _load_missing_urls() -> list[dict]:
    if not MISSING_URLS_FILE.is_file():
        raise FileNotFoundError(MISSING_URLS_FILE)
    with MISSING_URLS_FILE.open("r", newline="", encoding="utf-8-sig") as file:
        rows = csv.DictReader(file)
        return [
            row
            for row in rows
            if row["status"] == "not_in_evidence_pool"
        ]


def _load_claim_alignment() -> tuple[dict[str, str], dict[str, str]]:
    if not ALIGNMENT_FILE.is_file():
        raise FileNotFoundError(ALIGNMENT_FILE)

    retrieval_to_gold: dict[str, str] = {}
    gold_to_retrieval: dict[str, str] = {}
    with ALIGNMENT_FILE.open("r", newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            retrieval_id = evaluation.normalize_id(row["retrieval_claim_id"])
            gold_id = evaluation.normalize_id(row["gold_claim_id"])
            if retrieval_id in retrieval_to_gold and retrieval_to_gold[retrieval_id] != gold_id:
                raise ValueError(f"Retrieval claim {retrieval_id} maps to multiple gold claims.")
            if gold_id in gold_to_retrieval and gold_to_retrieval[gold_id] != retrieval_id:
                raise ValueError(f"Gold claim {gold_id} maps to multiple retrieval claims.")
            retrieval_to_gold[retrieval_id] = gold_id
            gold_to_retrieval[gold_id] = retrieval_id
    return retrieval_to_gold, gold_to_retrieval


def _load_claim_records(
    retrieval_ids: set[str],
    retrieval_to_gold: dict[str, str],
    target_hosts_by_claim: dict[str, set[str]],
    missing_by_key: dict[tuple[str, str], dict],
) -> tuple[dict[tuple[str, str], list[dict]], dict[tuple[str, str], set[str]]]:
    records_by_claim_host: dict[tuple[str, str], list[dict]] = defaultdict(list)
    if not retrieval_ids:
        return records_by_claim_host, {}
    target_claim_hosts = {
        (claim_id, host)
        for claim_id, hosts in target_hosts_by_claim.items()
        for host in hosts
    }

    connection = sqlite3.connect(f"file:{INDEX_DB_FILE.as_posix()}?mode=ro", uri=True)
    try:
        connection.execute("PRAGMA query_only=ON")
        ids = sorted(retrieval_ids, key=lambda value: int(value))
        for start in range(0, len(ids), SQLITE_PARAMETER_LIMIT):
            batch = ids[start : start + SQLITE_PARAMETER_LIMIT]
            placeholders = ",".join("?" for _ in batch)
            query = (
                "SELECT claim_id, url, is_empty_text, collection, source_file "
                "FROM records WHERE claim_id IN ("
                + placeholders
                + ") AND url IS NOT NULL AND length(trim(url)) > 0"
            )
            for retrieval_id, raw_url, is_empty, collection, source_file in connection.execute(
                query,
                batch,
            ):
                retrieval_id = evaluation.normalize_id(retrieval_id)
                gold_id = retrieval_to_gold.get(retrieval_id)
                if gold_id is None:
                    continue
                normalized_url = evaluation.normalize_evidence_url(gold_id, raw_url)
                if not normalized_url:
                    continue

                key = (gold_id, normalized_url)
                host_key = (gold_id, urlsplit(normalized_url).netloc)
                if host_key in target_claim_hosts:
                    records_by_claim_host[host_key].append({
                        "url": normalized_url,
                        "raw_url": raw_url,
                        "has_text": not bool(is_empty),
                        "collection": collection,
                        "source_file": source_file,
                    })

        targets_by_variant: dict[str, set[tuple[str, str]]] = defaultdict(set)
        for key in missing_by_key:
            for variant in _raw_url_variants(key[1]):
                targets_by_variant[variant].add(key)

        exact_other_claims: dict[tuple[str, str], set[str]] = defaultdict(set)
        variants = sorted(targets_by_variant)
        for start in range(0, len(variants), SQLITE_PARAMETER_LIMIT):
            batch = variants[start : start + SQLITE_PARAMETER_LIMIT]
            placeholders = ",".join("?" for _ in batch)
            query = (
                "SELECT claim_id, url FROM records WHERE url IN ("
                + placeholders
                + ")"
            )
            for retrieval_id, raw_url in connection.execute(query, batch):
                retrieval_id = evaluation.normalize_id(retrieval_id)
                other_gold_id = retrieval_to_gold.get(retrieval_id)
                if other_gold_id is None:
                    continue

                plain_url = evaluation.normalize_url(raw_url)
                if not plain_url:
                    continue
                for key in targets_by_variant.get(raw_url, ()):
                    if (
                        other_gold_id != key[0]
                        and plain_url == evaluation.normalize_url(key[1])
                    ):
                        exact_other_claims[key].add(other_gold_id)
        return records_by_claim_host, exact_other_claims
    finally:
        connection.close()


def main() -> None:
    missing_rows = _load_missing_urls()
    retrieval_to_gold, gold_to_retrieval = _load_claim_alignment()

    missing_by_key = {
        (evaluation.normalize_id(row["gold_claim_id"]), row["gold_url"]): row
        for row in missing_rows
    }
    if len(missing_by_key) != len(missing_rows):
        raise ValueError("Missing URL report contains duplicate claim/URL pairs.")

    missing_gold_ids = {claim_id for claim_id, _ in missing_by_key}
    aligned_gold_ids = set(retrieval_to_gold.values())
    unaligned_gold_ids = missing_gold_ids - aligned_gold_ids
    aligned_retrieval_ids = {
        gold_to_retrieval[claim_id]
        for claim_id in missing_gold_ids
        if claim_id in gold_to_retrieval
    }
    target_hosts_by_claim: dict[str, set[str]] = defaultdict(set)
    for gold_id, gold_url in missing_by_key:
        target_hosts_by_claim[gold_id].add(urlsplit(gold_url).netloc)
    records_by_claim_host, exact_other_claims = _load_claim_records(
        aligned_retrieval_ids,
        retrieval_to_gold,
        target_hosts_by_claim,
        missing_by_key,
    )

    detail_rows = []
    category_counts: Counter[str] = Counter()
    domains: Counter[str] = Counter()
    claims: Counter[str] = Counter()

    for key, source_row in missing_by_key.items():
        gold_id, gold_url = key
        target_host = urlsplit(gold_url).netloc
        records = records_by_claim_host.get((gold_id, target_host), [])
        exact_records = [record for record in records if record["url"] == gold_url]
        exact_with_text = [record for record in exact_records if record["has_text"]]
        same_host_alternates = sorted({
            record["url"]
            for record in records
            if record["url"] != gold_url
            and urlsplit(record["url"]).netloc == target_host
        })
        other_claim_ids = sorted(
            exact_other_claims.get(key, set()),
            key=lambda value: int(value),
        )

        if gold_id in unaligned_gold_ids:
            category = "claim_not_aligned"
        elif exact_with_text:
            category = "exact_url_has_text_but_missing_from_retrieval_view"
        elif exact_records:
            category = "source_url_indexed_but_text_empty"
        elif other_claim_ids:
            category = "exact_url_only_under_other_claim"
        elif same_host_alternates:
            category = "same_host_alternate_urls_only"
        else:
            category = "no_same_host_record_for_claim"

        category_counts[category] += 1
        domains[target_host] += 1
        claims[gold_id] += 1
        detail_rows.append({
            "gold_claim_id": gold_id,
            "retrieval_claim_id": gold_to_retrieval.get(gold_id, ""),
            "claim_text": source_row["claim_text"],
            "gold_url": gold_url,
            "source_domain": target_host,
            "diagnosis": category,
            "matching_raw_records": len(exact_records),
            "matching_raw_records_with_text": len(exact_with_text),
            "matching_raw_records_without_text": sum(
                not record["has_text"] for record in exact_records
            ),
            "matching_source_files": json.dumps(sorted({
                record["source_file"] for record in exact_records
            })),
            "matching_collections": json.dumps(sorted({
                record["collection"] for record in exact_records
            })),
            "same_host_alternate_urls": json.dumps(
                same_host_alternates[:MAX_CANDIDATE_URLS],
                ensure_ascii=False,
            ),
            "other_claim_ids_with_exact_url": json.dumps(other_claim_ids),
        })

    if detail_rows:
        DETAILS_FILE.parent.mkdir(parents=True, exist_ok=True)
        with DETAILS_FILE.open("w", newline="", encoding="utf-8-sig") as file:
            writer = csv.DictWriter(file, fieldnames=list(detail_rows[0]))
            writer.writeheader()
            writer.writerows(detail_rows)

    summary = {
        "gold_url_pairs_missing_from_text_evidence_pool": len(missing_rows),
        "classification_counts": dict(category_counts),
        "gold_claim_ids_without_retrieval_alignment": sorted(
            unaligned_gold_ids,
            key=lambda value: int(value),
        ),
        "top_missing_source_domains": [
            {"domain": domain, "missing_pairs": count}
            for domain, count in domains.most_common(25)
        ],
        "claims_with_most_missing_pairs": [
            {"gold_claim_id": claim_id, "missing_pairs": count}
            for claim_id, count in claims.most_common(25)
        ],
        "interpretation": (
            "A source URL found in the raw index with empty extracted text is not "
            "usable by BM25/dense text retrieval. Same-host alternatives are not "
            "automatically treated as aliases; they require relevance validation."
        ),
        "details_csv": str(DETAILS_FILE),
    }
    with SUMMARY_FILE.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
