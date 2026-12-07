import json
import csv
import re
from pathlib import Path
from collections import defaultdict
from urllib.parse import urlsplit, urlunsplit, parse_qsl, urlencode, unquote


TRAIN = Path("data/raw/AVerImaTeC_Shared_Task/train.json")

BM25 = Path(
    "data/processed/bm25_retrieval/"
    "run_20261106_221514/bm25_topk.jsonl"
)

OUTPUT = BM25.parent / "url_evaluation_v2"

PLACEHOLDERS = {
    "metadata", "none", "null", "n/a", "na", "",
    "unknown", "not available"
}

TRACKING_KEYS = {
    "fbclid", "gclid", "dclid", "msclkid",
    "mc_cid", "mc_eid"
}


# --------------------------------------------------
# NORMALIZE URLS AND UNWRAP WAYBACK URLS
# --------------------------------------------------

def normalize_url(value):

    if not isinstance(value, str):
        return None

    value = value.strip()

    if value.lower() in PLACEHOLDERS:
        return None

    # Decode URL-encoded values.
    value = unquote(value)

    # Add scheme to URLs that are missing it.
    if value.startswith("//"):
        value = "https:" + value

    elif not re.match(r"^https?://", value, re.I):

        # Reject plain text that is not a domain.
        candidate = value.split("/")[0]

        if "." not in candidate:
            return None

        value = "https://" + value

    try:

        parsed = urlsplit(value)

        host = (parsed.hostname or "").lower()

        if not host:
            return None

        # Unwrap Internet Archive URLs.
        if host in {
            "web.archive.org",
            "www.web.archive.org"
        }:

            match = re.match(
                r"^/web/\d{1,14}(?:[a-z_]+)?/(https?://.+)$",
                parsed.path,
                re.I
            )

            if match:
                return normalize_url(match.group(1))

            return None

        if host.startswith("www."):
            host = host[4:]

        port = parsed.port

        if port and port not in (80, 443):
            netloc = f"{host}:{port}"
        else:
            netloc = host

        path = re.sub(r"/+", "/", parsed.path or "/")

        if path != "/":
            path = path.rstrip("/")

        query = []

        for key, val in parse_qsl(
            parsed.query,
            keep_blank_values=True
        ):

            key_lower = key.lower()

            if key_lower in TRACKING_KEYS:
                continue

            if key_lower.startswith("utm_"):
                continue

            query.append((key, val))

        query = urlencode(sorted(query))

        return urlunsplit((
            "https",
            netloc,
            path,
            query,
            ""
        ))

    except Exception:
        return None


# --------------------------------------------------
# EXTRACT ANNOTATED SOURCE URLS
# --------------------------------------------------

def extract_gold_urls(claim):

    urls = set()
    invalid_count = 0

    def walk(obj):

        nonlocal invalid_count

        if isinstance(obj, dict):

            for key, value in obj.items():

                if key.lower() == "source_url":

                    values = (
                        value if isinstance(value, list)
                        else [value]
                    )

                    for item in values:

                        normalized = normalize_url(item)

                        if normalized:
                            urls.add(normalized)

                        elif isinstance(item, str):
                            invalid_count += 1

                else:
                    walk(value)

        elif isinstance(obj, list):

            for item in obj:
                walk(item)

    walk(claim)

    return urls, invalid_count


# --------------------------------------------------
# LOAD TRAINING CLAIMS
# --------------------------------------------------

def load_gold():

    with open(TRAIN, encoding="utf-8-sig") as f:
        data = json.load(f)

    if isinstance(data, dict):

        for key in ("claims", "data", "items", "train"):

            if isinstance(data.get(key), list):
                data = data[key]
                break

    gold = {}
    invalid_total = 0

    for index, claim in enumerate(data):

        claim_id = str(
            claim.get("claim_id", claim.get("id", index))
        )

        urls, invalid = extract_gold_urls(claim)

        gold[claim_id] = urls
        invalid_total += invalid

    return gold, invalid_total


# --------------------------------------------------
# LOAD EXISTING BM25 RESULTS
# --------------------------------------------------

def load_bm25():

    retrieved = defaultdict(list)

    with open(BM25, encoding="utf-8-sig") as f:

        for line in f:

            if not line.strip():
                continue

            record = json.loads(line)

            claim_id = str(record["claim_id"])

            normalized = normalize_url(record.get("url"))

            if normalized:

                retrieved[claim_id].append({
                    "rank": int(record["rank"]),
                    "original_url": record["url"],
                    "normalized_url": normalized
                })

    for claim_id in retrieved:

        retrieved[claim_id].sort(
            key=lambda x: x["rank"]
        )

    return retrieved


# --------------------------------------------------
# EVALUATION
# --------------------------------------------------

def main():

    print("Loading annotated URLs...")

    gold, invalid_count = load_gold()

    print("Loading existing BM25 results...")

    retrieved = load_bm25()

    # Normalize numeric claim IDs.
    gold = {
        str(int(k)) if k.isdigit() else k: v
        for k, v in gold.items()
    }

    retrieved = {
        str(int(k)) if k.isdigit() else k: v
        for k, v in retrieved.items()
    }

    claim_ids = sorted(
        gold,
        key=lambda x: int(x) if x.isdigit() else x
    )

    cutoffs = [1, 5, 10]

    per_claim = []
    match_rows = []

    total_gold_urls = 0

    eligible_claims = 0

    for claim_id in claim_ids:

        gold_urls = gold[claim_id]

        docs = retrieved.get(claim_id, [])

        retrieved_urls = [
            doc["normalized_url"]
            for doc in docs
        ]

        if gold_urls:
            eligible_claims += 1
            total_gold_urls += len(gold_urls)

        row = {
            "claim_id": claim_id,
            "annotated_source_count": len(gold_urls),
            "retrieved_document_count": len(docs)
        }

        for k in cutoffs:

            top_urls = set(retrieved_urls[:k])

            matched = top_urls.intersection(gold_urls)

            row[f"hit_at_{k}"] = int(bool(matched))

            row[f"url_recall_at_{k}"] = (
                len(matched) / len(gold_urls)
                if gold_urls else ""
            )

        per_claim.append(row)

        for doc in docs:

            match_rows.append({
                "claim_id": claim_id,
                "rank": doc["rank"],
                "retrieved_url": doc["original_url"],
                "normalized_url": doc["normalized_url"],
                "annotated_source_match": int(
                    doc["normalized_url"] in gold_urls
                )
            })

    # --------------------------------------------------
    # SUMMARY
    # --------------------------------------------------

    summary = {
        "total_claims": len(claim_ids),
        "claims_with_annotated_sources": eligible_claims,
        "invalid_source_url_occurrences_excluded": invalid_count,
        "cutoff_metrics": {}
    }

    for k in cutoffs:

        eligible = [
            row for row in per_claim
            if row["annotated_source_count"] > 0
        ]

        claim_hits = sum(
            row[f"hit_at_{k}"]
            for row in eligible
        )

        matched_urls = 0

        for claim_id in claim_ids:

            gold_urls = gold[claim_id]

            top_urls = set(
                doc["normalized_url"]
                for doc in retrieved.get(claim_id, [])[:k]
            )

            matched_urls += len(
                top_urls.intersection(gold_urls)
            )

        summary["cutoff_metrics"][f"top_{k}"] = {

            "claims_with_source_hit": claim_hits,

            "claim_hit_rate": (
                claim_hits / eligible_claims
                if eligible_claims else None
            ),

            "micro_url_recall": (
                matched_urls / total_gold_urls
                if total_gold_urls else None
            )
        }

    # --------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------

    OUTPUT.mkdir(parents=True, exist_ok=True)

    with open(
        OUTPUT / "metrics.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(summary, f, indent=4)

    with open(
        OUTPUT / "per_claim.csv",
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
        OUTPUT / "retrieved_url_matches.csv",
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        fields = [
            "claim_id",
            "rank",
            "retrieved_url",
            "normalized_url",
            "annotated_source_match"
        ]

        writer = csv.DictWriter(
            f,
            fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(match_rows)

    # --------------------------------------------------
    # PRINT RESULTS
    # --------------------------------------------------

    print("\n====================================")
    print("CORRECTED BM25 URL EVALUATION")
    print("====================================")

    print("Total claims:", len(claim_ids))
    print("Claims with annotated sources:", eligible_claims)

    print(
        "Invalid source URL occurrences excluded:",
        invalid_count
    )

    for k in cutoffs:

        metrics = summary["cutoff_metrics"][f"top_{k}"]

        print(f"\nTOP-{k}")

        print(
            "Claims with source hit:",
            metrics["claims_with_source_hit"]
        )

        print(
            "Claim hit rate:",
            round(metrics["claim_hit_rate"], 4)
        )

        print(
            "Micro URL recall:",
            round(metrics["micro_url_recall"], 4)
        )

    print("\nOutput folder:", OUTPUT)

    print("\nBM25 retrieval results were not modified.")


if __name__ == "__main__":
    main()
    