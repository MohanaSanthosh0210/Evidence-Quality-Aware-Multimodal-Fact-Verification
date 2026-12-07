
import json
import csv
import re
from pathlib import Path
from collections import defaultdict, Counter
from urllib.parse import (
    urlsplit, urlunsplit, parse_qsl, urlencode, unquote
)


# ==================================================
# PATHS
# ==================================================

TRAIN = Path(
    "data/raw/AVerImaTeC_Shared_Task/train.json"
)

BM25 = Path(
    "data/processed/bm25_retrieval/"
    "run_20261106_221514/bm25_topk.jsonl"
)

OUTPUT = BM25.parent / "url_evaluation_v3"

CUTOFFS = [1, 5, 10]


# ==================================================
# URL CONFIGURATION
# ==================================================

PLACEHOLDERS = {
    "metadata", "none", "null", "n/a", "na", "",
    "unknown", "not available"
}

TRACKING_KEYS = {
    "fbclid", "gclid", "dclid", "msclkid",
    "mc_cid", "mc_eid"
}

WAYBACK_HOSTS = {
    "web.archive.org",
    "www.web.archive.org"
}


# ==================================================
# URL NORMALIZATION
# ==================================================

def normalize_url(value, stats=None):

    if not isinstance(value, str):
        return None

    value = value.strip()

    if not value or value.lower() in PLACEHOLDERS:
        return None

    value = unquote(value).strip()

    # Handle protocol-relative URLs.
    if value.startswith("//"):
        value = "https:" + value

    # Add scheme only when the string looks like a domain.
    elif not re.match(r"^https?://", value, re.I):

        candidate = value.split("/")[0].split("?")[0]

        if "." not in candidate:
            return None

        value = "https://" + value

    try:

        parsed = urlsplit(value)

        host = (parsed.hostname or "").lower()

        if not host:
            return None

        
        # ------------------------------------------
        # WAYBACK URL UNWRAPPING
        # ------------------------------------------

        if host in WAYBACK_HOSTS:

            # Accept both correctly formed and malformed
            # embedded schemes: https:// and https:/
            match = re.match(
                r"^/web/\d{1,14}(?:[a-z_]+)?/(https?:/{1,2}.+)$",
                parsed.path,
                re.I
            )

            if not match:

                if stats is not None:
                    stats["wayback_failed"] += 1

                return None

            target_url = match.group(1)

            # Repair malformed embedded scheme.
            target_url = re.sub(
                r"^(https?):/(?!/)",
                r"\1://",
                target_url,
                flags=re.I
            )

            if stats is not None:
                stats["wayback_unwrapped"] += 1

            # Recursive call also handles nested Wayback URLs.
            return normalize_url(target_url, stats)


        # ------------------------------------------
        # NORMALIZE HOST
        # ------------------------------------------

        if host.startswith("www."):
            host = host[4:]

        port = parsed.port

        if port and port not in (80, 443):
            netloc = f"{host}:{port}"
        else:
            netloc = host

        # ------------------------------------------
        # NORMALIZE PATH
        # ------------------------------------------

        path = re.sub(
            r"/+",
            "/",
            parsed.path or "/"
        )

        if path != "/":
            path = path.rstrip("/")

        # ------------------------------------------
        # REMOVE TRACKING PARAMETERS
        # ------------------------------------------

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

        # Normalize to HTTPS.
        return urlunsplit((
            "https",
            netloc,
            path,
            query,
            ""
        ))

    except (ValueError, TypeError):

        return None


# ==================================================
# EXTRACT ANNOTATED SOURCE URLS
# ==================================================

def extract_gold_urls(claim, stats):

    urls = set()
    raw_count = 0
    invalid_count = 0

    def walk(obj):

        nonlocal raw_count, invalid_count

        if isinstance(obj, dict):

            for key, value in obj.items():

                if key.lower() == "source_url":

                    values = (
                        value if isinstance(value, list)
                        else [value]
                    )

                    for item in values:

                        raw_count += 1

                        normalized = normalize_url(
                            item,
                            stats
                        )

                        if normalized:
                            urls.add(normalized)

                        else:
                            invalid_count += 1

                else:
                    walk(value)

        elif isinstance(obj, list):

            for item in obj:
                walk(item)

    walk(claim)

    duplicate_count = raw_count - invalid_count - len(urls)

    return urls, invalid_count, duplicate_count


# ==================================================
# LOAD GOLD URLS
# ==================================================

def load_gold():

    with open(TRAIN, encoding="utf-8-sig") as f:
        data = json.load(f)

    if isinstance(data, dict):

        for key in ("claims", "data", "items", "train"):

            if isinstance(data.get(key), list):
                data = data[key]
                break

    if not isinstance(data, list):
        raise ValueError(
            "Unexpected train.json structure."
        )

    gold = {}

    stats = Counter()

    invalid_total = 0
    duplicate_total = 0

    for index, claim in enumerate(data):

        claim_id = str(
            claim.get("claim_id", claim.get("id", index))
        )

        urls, invalid, duplicates = extract_gold_urls(
            claim,
            stats
        )

        if claim_id in gold:
            raise ValueError(
                f"Duplicate claim ID in training data: {claim_id}"
            )

        gold[claim_id] = urls

        invalid_total += invalid
        duplicate_total += duplicates

    return (
        gold,
        invalid_total,
        duplicate_total,
        stats
    )


# ==================================================
# LOAD EXISTING BM25 RESULTS
# ==================================================

def load_bm25(stats):

    retrieved = defaultdict(list)

    with open(BM25, encoding="utf-8-sig") as f:

        for line_number, line in enumerate(f, start=1):

            if not line.strip():
                continue

            record = json.loads(line)

            if "claim_id" not in record:
                raise ValueError(
                    f"Missing claim_id at BM25 line {line_number}"
                )

            if "rank" not in record:
                raise ValueError(
                    f"Missing rank at BM25 line {line_number}"
                )

            claim_id = str(record["claim_id"])

            normalized = normalize_url(
                record.get("url"),
                stats
            )

            if normalized:

                retrieved[claim_id].append({
                    "rank": int(record["rank"]),
                    "original_url": record.get("url", ""),
                    "normalized_url": normalized
                })

    for claim_id in retrieved:

        retrieved[claim_id].sort(
            key=lambda x: x["rank"]
        )

    return retrieved


# ==================================================
# MAIN EVALUATION
# ==================================================

def main():

    if not TRAIN.exists():
        raise FileNotFoundError(TRAIN)

    if not BM25.exists():
        raise FileNotFoundError(BM25)

    print("Loading annotated URLs...")

    (
        gold,
        invalid_count,
        duplicate_count,
        gold_stats
    ) = load_gold()

    print("Loading existing BM25 results...")

    retrieval_stats = Counter()

    retrieved = load_bm25(retrieval_stats)

    # ----------------------------------------------
    # NORMALIZE CLAIM IDS
    # ----------------------------------------------

    gold = {
        str(int(k)) if k.isdigit() else k: v
        for k, v in gold.items()
    }

    retrieved = {
        str(int(k)) if k.isdigit() else k: v
        for k, v in retrieved.items()
    }

    if len(gold) != len(set(gold)):
        raise ValueError(
            "Duplicate normalized claim IDs in gold data."
        )

    if len(retrieved) != len(set(retrieved)):
        raise ValueError(
            "Duplicate normalized claim IDs in BM25 data."
        )

    gold_ids = set(gold)
    retrieved_ids = set(retrieved)

    missing_retrieval_ids = sorted(
        gold_ids - retrieved_ids,
        key=lambda x: int(x) if x.isdigit() else x
    )

    extra_retrieval_ids = sorted(
        retrieved_ids - gold_ids,
        key=lambda x: int(x) if x.isdigit() else x
    )

    claim_ids = sorted(
        gold_ids,
        key=lambda x: int(x) if x.isdigit() else x
    )

    # ----------------------------------------------
    # EVALUATION
    # ----------------------------------------------

    per_claim = []
    match_rows = []
    unmatched_gold_rows = []

    eligible_claims = 0
    total_gold_urls = 0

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

        for k in CUTOFFS:

            top_urls = set(
                retrieved_urls[:k]
            )

            matched = top_urls.intersection(gold_urls)

            row[f"hit_at_{k}"] = int(bool(matched))

            row[f"url_recall_at_{k}"] = (
                len(matched) / len(gold_urls)
                if gold_urls else ""
            )

        per_claim.append(row)

        # ------------------------------------------
        # DOCUMENT-LEVEL MATCHES
        # ------------------------------------------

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

        # ------------------------------------------
        # UNMATCHED ANNOTATED URLS
        # ------------------------------------------

        retrieved_set = set(retrieved_urls)

        for url in sorted(gold_urls - retrieved_set):

            unmatched_gold_rows.append({

                "claim_id": claim_id,

                "unmatched_annotated_url": url

            })

    # ----------------------------------------------
    # SUMMARY METRICS
    # ----------------------------------------------

    summary = {

        "total_claims": len(claim_ids),

        "claims_with_annotated_sources": eligible_claims,

        "claims_without_annotated_sources": (
            len(claim_ids) - eligible_claims
        ),

        "invalid_source_url_occurrences_excluded": invalid_count,

        "duplicate_annotated_url_occurrences": duplicate_count,

        "unique_annotated_urls_total": total_gold_urls,

        "bm25_claim_ids_without_matching_gold_claim": (
            extra_retrieval_ids
        ),

        "gold_claim_ids_without_bm25_results": (
            missing_retrieval_ids
        ),

        "gold_wayback_urls_unwrapped": (
            gold_stats["wayback_unwrapped"]
        ),

        "gold_wayback_urls_failed": (
            gold_stats["wayback_failed"]
        ),

        "retrieved_wayback_urls_unwrapped": (
            retrieval_stats["wayback_unwrapped"]
        ),

        "retrieved_wayback_urls_failed": (
            retrieval_stats["wayback_failed"]
        ),

        "cutoff_metrics": {}

    }

    for k in CUTOFFS:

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

            "matched_unique_urls": matched_urls,

            "micro_url_recall": (
                matched_urls / total_gold_urls
                if total_gold_urls else None
            )

        }

    # ----------------------------------------------
    # SAVE OUTPUTS
    # ----------------------------------------------

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        OUTPUT / "metrics.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            summary,
            f,
            indent=4
        )

    if per_claim:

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

    with open(
        OUTPUT / "unmatched_annotated_urls.csv",
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        fields = [
            "claim_id",
            "unmatched_annotated_url"
        ]

        writer = csv.DictWriter(
            f,
            fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(unmatched_gold_rows)

    # ----------------------------------------------
    # PRINT RESULTS
    # ----------------------------------------------

    print("\n========================================")
    print("BM25 ANNOTATED URL EVALUATION V3")
    print("========================================")

    print("Total claims:", len(claim_ids))

    print(
        "Claims with annotated sources:",
        eligible_claims
    )

    print(
        "Claims without annotated sources:",
        len(claim_ids) - eligible_claims
    )

    print(
        "Invalid source URL occurrences:",
        invalid_count
    )

    print(
        "Duplicate annotated URL occurrences:",
        duplicate_count
    )

    print(
        "Unique annotated URLs:",
        total_gold_urls
    )

    print(
        "Gold Wayback URLs successfully unwrapped:",
        gold_stats["wayback_unwrapped"]
    )

    print(
        "Gold Wayback URLs failed:",
        gold_stats["wayback_failed"]
    )

    print(
        "Retrieved Wayback URLs successfully unwrapped:",
        retrieval_stats["wayback_unwrapped"]
    )

    print(
        "Retrieved Wayback URLs failed:",
        retrieval_stats["wayback_failed"]
    )

    print(
        "Gold claims without BM25 results:",
        len(missing_retrieval_ids)
    )

    print(
        "Extra BM25 claim IDs:",
        len(extra_retrieval_ids)
    )

    for k in CUTOFFS:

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
            "Matched unique URLs:",
            metrics["matched_unique_urls"]
        )

        print(
            "Micro URL recall:",
            round(metrics["micro_url_recall"], 4)
        )

    print("\nOutput folder:", OUTPUT)

    print("\nExisting BM25 retrieval results were not modified.")


if __name__ == "__main__":
    main()
