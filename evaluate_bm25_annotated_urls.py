import json
import csv
import re
import argparse
from pathlib import Path
from collections import defaultdict
from urllib.parse import urlsplit, urlunsplit, parse_qsl, urlencode


# --------------------------------------------------
# URL NORMALIZATION
# --------------------------------------------------

def normalize_url(url):
    if not isinstance(url, str) or not url.strip():
        return None

    url = url.strip()

    if url.startswith("//"):
        url = "https:" + url
    elif not re.match(r"^https?://", url, re.I):
        url = "https://" + url

    try:
        parsed = urlsplit(url)

        host = (parsed.hostname or "").lower()

        if not host:
            return None

        if host.startswith("www."):
            host = host[4:]

        path = re.sub(r"/+", "/", parsed.path or "/")

        if path != "/":
            path = path.rstrip("/")

        ignored = {"fbclid", "gclid", "dclid", "msclkid"}

        query = [
            (k, v)
            for k, v in parse_qsl(parsed.query)
            if k.lower() not in ignored
            and not k.lower().startswith("utm_")
        ]

        return urlunsplit((
            "https",
            host,
            path,
            urlencode(sorted(query)),
            ""
        ))

    except Exception:
        return None


# --------------------------------------------------
# EXTRACT ANNOTATED SOURCE URLS FROM TRAIN.JSON
# --------------------------------------------------

def extract_gold_urls(obj):

    urls = set()

    def walk(value):

        if isinstance(value, dict):

            for key, item in value.items():

                if key.lower() == "source_url":

                    values = item if isinstance(item, list) else [item]

                    for url in values:
                        normalized = normalize_url(url)

                        if normalized:
                            urls.add(normalized)

                else:
                    walk(item)

        elif isinstance(value, list):

            for item in value:
                walk(item)

    walk(obj)

    return urls


# --------------------------------------------------
# EXTRACT RETRIEVED URLS FROM BM25 RECORDS
# --------------------------------------------------

URL_FIELDS = {
    "url",
    "document_url",
    "source_url",
    "source_uri"
}


def extract_retrieved_urls(obj):

    results = []

    def walk(value):

        if isinstance(value, dict):

            for key, item in value.items():

                if key.lower() in URL_FIELDS:

                    if isinstance(item, str):
                        normalized = normalize_url(item)

                        if normalized:
                            results.append((item, normalized))

                    elif isinstance(item, list):

                        for url in item:

                            if isinstance(url, str):
                                normalized = normalize_url(url)

                                if normalized:
                                    results.append((url, normalized))

                else:
                    walk(item)

        elif isinstance(value, list):

            for item in value:
                walk(item)

    walk(obj)

    return results


# --------------------------------------------------
# LOAD TRAINING CLAIMS
# --------------------------------------------------

def load_training_claims(path):

    with open(path, "r", encoding="utf-8-sig") as f:
        data = json.load(f)

    if isinstance(data, dict):

        for key in ("claims", "data", "items", "train"):

            if isinstance(data.get(key), list):
                data = data[key]
                break

    if not isinstance(data, list):
        raise ValueError(
            "Could not identify the training claim list in train.json."
        )

    gold = {}

    for index, claim in enumerate(data):

        claim_id = str(
            claim.get("claim_id", claim.get("id", index))
        )

        gold[claim_id] = extract_gold_urls(claim)

    return gold


# --------------------------------------------------
# LOAD EXISTING BM25 RESULTS
# --------------------------------------------------

def load_bm25_results(path):

    results = defaultdict(list)

    with open(path, "r", encoding="utf-8-sig") as f:

        for line_number, line in enumerate(f, 1):

            if not line.strip():
                continue

            record = json.loads(line)

            if not isinstance(record, dict):
                continue

            claim_id = record.get(
                "claim_id",
                record.get("claimId", record.get("id"))
            )

            if claim_id is None:
                continue

            claim_id = str(claim_id)

            urls = extract_retrieved_urls(record)

            for original_url, normalized_url in urls:

                results[claim_id].append({
                    "original_url": original_url,
                    "normalized_url": normalized_url,
                    "rank": record.get("rank")
                })

    # Remove duplicate URLs, preserving retrieval order.
    for claim_id in results:

        seen = set()
        unique = []

        for item in results[claim_id]:

            url = item["normalized_url"]

            if url not in seen:
                seen.add(url)
                unique.append(item)

        # Sort by rank when rank is available.
        if any(item["rank"] is not None for item in unique):

            unique.sort(
                key=lambda x: (
                    x["rank"] is None,
                    x["rank"] if x["rank"] is not None else 999999
                )
            )

        results[claim_id] = unique

    return results


# --------------------------------------------------
# MAIN EVALUATION
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--train-json", required=True)
    parser.add_argument("--bm25-jsonl", required=True)
    parser.add_argument("--output-dir", default=None)

    args = parser.parse_args()

    train_path = Path(args.train_json)
    bm25_path = Path(args.bm25_jsonl)

    if not train_path.exists():
        raise FileNotFoundError(train_path)

    if not bm25_path.exists():
        raise FileNotFoundError(bm25_path)

    print("Loading annotated source URLs...")

    gold = load_training_claims(train_path)

    print("Loading existing BM25 retrieval results...")

    retrieved = load_bm25_results(bm25_path)

    # Normalize claim IDs, including numeric strings.
    gold = {
        str(int(k)) if str(k).isdigit() else str(k): v
        for k, v in gold.items()
    }

    retrieved = {
        str(int(k)) if str(k).isdigit() else str(k): v
        for k, v in retrieved.items()
    }

    claim_ids = sorted(
        gold.keys(),
        key=lambda x: int(x) if x.isdigit() else x
    )

    cutoffs = [1, 5, 10]

    per_claim = []
    match_details = []

    for claim_id in claim_ids:

        gold_urls = gold[claim_id]
        retrieved_docs = retrieved.get(claim_id, [])

        retrieved_urls = [
            doc["normalized_url"]
            for doc in retrieved_docs
        ]

        row = {
            "claim_id": claim_id,
            "annotated_source_count": len(gold_urls),
            "retrieved_document_count": len(retrieved_docs)
        }

        for k in cutoffs:

            top_urls = set(retrieved_urls[:k])

            matched = top_urls.intersection(gold_urls)

            row[f"hit_at_{k}"] = int(bool(matched))

            row[f"url_recall_at_{k}"] = (
                len(matched) / len(gold_urls)
                if gold_urls else ""
            )

        all_matches = set(retrieved_urls).intersection(gold_urls)

        row["matched_sources_anywhere"] = len(all_matches)

        per_claim.append(row)

        for rank, doc in enumerate(retrieved_docs, 1):

            match_details.append({
                "claim_id": claim_id,
                "rank": rank,
                "retrieved_url": doc["original_url"],
                "matches_annotated_source": int(
                    doc["normalized_url"] in gold_urls
                )
            })

    # --------------------------------------------------
    # SUMMARY METRICS
    # --------------------------------------------------

    eligible = [
        row for row in per_claim
        if row["annotated_source_count"] > 0
    ]

    claims_with_gold = len(eligible)

    summary = {
        "total_training_claims": len(claim_ids),
        "claims_with_annotated_sources": claims_with_gold,
        "claims_without_annotated_sources":
            len(claim_ids) - claims_with_gold,
        "cutoff_metrics": {}
    }

    for k in cutoffs:

        hit_count = sum(
            row[f"hit_at_{k}"]
            for row in eligible
        )

        total_matched = 0
        total_gold = 0

        for claim_id in claim_ids:

            gold_urls = gold[claim_id]

            top_urls = set(
                doc["normalized_url"]
                for doc in retrieved.get(claim_id, [])[:k]
            )

            total_matched += len(top_urls.intersection(gold_urls))
            total_gold += len(gold_urls)

        summary["cutoff_metrics"][f"top_{k}"] = {
            "claims_with_source_hit": hit_count,
            "claim_hit_rate": (
                hit_count / claims_with_gold
                if claims_with_gold else None
            ),
            "micro_annotated_url_recall": (
                total_matched / total_gold
                if total_gold else None
            )
        }

    # --------------------------------------------------
    # SAVE OUTPUTS
    # --------------------------------------------------

    output_dir = (
        Path(args.output_dir)
        if args.output_dir
        else bm25_path.parent
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    with open(
        output_dir / "annotated_url_metrics.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(summary, f, indent=4)

    with open(
        output_dir / "annotated_url_per_claim.csv",
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=per_claim[0].keys()
        )

        writer.writeheader()
        writer.writerows(per_claim)

    with open(
        output_dir / "annotated_url_matches.csv",
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        fields = [
            "claim_id",
            "rank",
            "retrieved_url",
            "matches_annotated_source"
        ]

        writer = csv.DictWriter(f, fieldnames=fields)

        writer.writeheader()
        writer.writerows(match_details)

    # --------------------------------------------------
    # DISPLAY RESULTS
    # --------------------------------------------------

    print("\n======================================")
    print("ANNOTATED SOURCE URL EVALUATION DONE")
    print("======================================")

    print("Total claims:", len(claim_ids))
    print("Claims with annotated sources:", claims_with_gold)

    for k in cutoffs:

        metrics = summary["cutoff_metrics"][f"top_{k}"]

        print(f"\nTOP-{k}")
        print("Claims with source hit:",
              metrics["claims_with_source_hit"])

        print("Claim hit rate:",
              metrics["claim_hit_rate"])

        print("Micro URL recall:",
              metrics["micro_annotated_url_recall"])

    print("\nOutput files:")
    print(output_dir / "annotated_url_metrics.json")
    print(output_dir / "annotated_url_per_claim.csv")
    print(output_dir / "annotated_url_matches.csv")

    print("\nNOTE:")
    print(
        "URL matching measures recovery of annotated sources, "
        "not complete semantic relevance."
    )


if __name__ == "__main__":
    main()