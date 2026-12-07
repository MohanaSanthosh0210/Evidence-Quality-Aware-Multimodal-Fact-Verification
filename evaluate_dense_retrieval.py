
import json
import re
import pandas as pd

from pathlib import Path
from collections import defaultdict, Counter
from urllib.parse import (
    urlsplit,
    urlunsplit,
    parse_qsl,
    urlencode,
    unquote
)

# ==================================================
# PATHS
# ==================================================

BASE = Path(
    r"C:\Users\mohan\Desktop\mtech\2nd yr\M3"
    r"\AverImatec\Evidence_Quality_Fact_Verification"
)

GOLD_FILE = BASE / "data/processed/gold_evidence_urls.csv"

DENSE_FILE = (
    BASE / "data/processed/dense_retrieval/"
    "run_dense_training/dense_top10_results.csv"
)

OUTPUT_DIR = (
    BASE / "data/processed/dense_retrieval/"
    "run_dense_training/url_evaluation_v2"
)

CUTOFFS = [1, 5, 10]

# ==================================================
# URL CONFIGURATION
# ==================================================

PLACEHOLDERS = {
    "", "none", "null", "metadata",
    "unknown", "n/a", "na", "not available"
}

TRACKING_KEYS = {
    "fbclid", "gclid", "dclid",
    "msclkid", "mc_cid", "mc_eid",
    "ref", "source"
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

    if value.lower() in PLACEHOLDERS:
        return None

    value = unquote(value).strip()

    if value.startswith("//"):
        value = "https:" + value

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

            match = re.match(
                r"^/web/\d{1,14}(?:[a-z_]+)?/(https?:/{1,2}.+)$",
                parsed.path,
                re.I
            )

            if not match:

                if stats is not None:
                    stats["wayback_failed"] += 1

                return None

            target = match.group(1)

            target = re.sub(
                r"^(https?):/(?!/)",
                r"\1://",
                target,
                flags=re.I
            )

            if stats is not None:
                stats["wayback_unwrapped"] += 1

            return normalize_url(target, stats)

        # ------------------------------------------
        # NORMALIZE HOST
        # ------------------------------------------

        if host.startswith("www."):
            host = host[4:]

        port = parsed.port

        netloc = host

        if port and port not in (80, 443):
            netloc += f":{port}"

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
# CLAIM ID NORMALIZATION
# ==================================================

def normalize_id(value):

    value = str(value).strip()

    if value.endswith(".0"):
        value = value[:-2]

    return value


# ==================================================
# LOAD GOLD DATA
# ==================================================

def load_gold(stats):

    gold_df = pd.read_csv(GOLD_FILE)

    required = {"claim_id", "source_url"}

    if not required.issubset(gold_df.columns):
        raise ValueError(
            f"Gold file must contain columns: {required}"
        )

    gold_df["claim_id"] = (
        gold_df["claim_id"].apply(normalize_id)
    )

    gold_df["normalized_url"] = (
        gold_df["source_url"].apply(
            lambda x: normalize_url(x, stats)
        )
    )

    invalid = gold_df["normalized_url"].isna().sum()

    gold_df = gold_df.dropna(
        subset=["normalized_url"]
    )

    gold = (
        gold_df.groupby("claim_id")["normalized_url"]
        .apply(set)
        .to_dict()
    )

    return gold, invalid


# ==================================================
# LOAD DENSE RESULTS
# ==================================================

def load_dense(stats):

    dense_df = pd.read_csv(DENSE_FILE)

    required = {"claim_id", "url", "rank"}

    if not required.issubset(dense_df.columns):
        raise ValueError(
            f"Dense file must contain columns: {required}"
        )

    dense_df["claim_id"] = (
        pd.to_numeric(
            dense_df["claim_id"],
            errors="raise"
        ).astype(int) + 1
    ).astype(str)

    dense_df["normalized_url"] = (
        dense_df["url"].apply(
            lambda x: normalize_url(x, stats)
        )
    )

    invalid = dense_df["normalized_url"].isna().sum()

    dense_df = dense_df.dropna(
        subset=["normalized_url"]
    )

    dense_df["rank"] = pd.to_numeric(
        dense_df["rank"],
        errors="raise"
    )

    return dense_df, invalid


# ==================================================
# MAIN EVALUATION
# ==================================================

def main():

    if not GOLD_FILE.exists():
        raise FileNotFoundError(GOLD_FILE)

    if not DENSE_FILE.exists():
        raise FileNotFoundError(DENSE_FILE)

    stats = Counter()

    print("Loading gold evidence...")

    gold, invalid_gold = load_gold(stats)

    print("Loading dense retrieval results...")

    dense, invalid_dense = load_dense(stats)

    # ----------------------------------------------
    # ALIGN CLAIM IDS
    # ----------------------------------------------

    gold_ids = set(gold)

    dense_ids = set(dense["claim_id"].unique())

    missing_ids = sorted(
        gold_ids - dense_ids,
        key=lambda x: int(x)
    )

    extra_ids = sorted(
        dense_ids - gold_ids,
        key=lambda x: int(x)
    )

    claim_ids = sorted(
        gold_ids,
        key=lambda x: int(x)
    )

    # ----------------------------------------------
    # EVALUATION
    # ----------------------------------------------

    per_claim = []
    match_rows = []
    unmatched_rows = []

    total_gold_urls = sum(
        len(urls) for urls in gold.values()
    )

    for claim_id in claim_ids:

        relevant_urls = gold[claim_id]

        retrieved = (
            dense[dense["claim_id"] == claim_id]
            .sort_values("rank")
        )

        retrieved_urls = (
            retrieved["normalized_url"].tolist()
        )

        # Avoid counting duplicate retrieved URLs
        unique_retrieved = list(
            dict.fromkeys(retrieved_urls)
        )

        row = {
            "claim_id": claim_id,
            "gold_url_count": len(relevant_urls),
            "retrieved_document_count": len(retrieved),
            "unique_retrieved_url_count": len(unique_retrieved)
        }

        first_rank = next(
            (
                rank
                for rank, url in enumerate(
                    unique_retrieved, start=1
                )
                if url in relevant_urls
            ),
            None
        )

        row["reciprocal_rank"] = (
            1 / first_rank if first_rank else 0
        )

        for k in CUTOFFS:

            top_urls = set(unique_retrieved[:k])

            matched = top_urls & relevant_urls

            row[f"hit@{k}"] = int(bool(matched))

            row[f"recall@{k}"] = (
                len(matched) / len(relevant_urls)
                if relevant_urls else 0
            )

        per_claim.append(row)

        # ------------------------------------------
        # MATCHED / UNMATCHED URL DETAILS
        # ------------------------------------------

        retrieved_set = set(unique_retrieved)

        for doc in retrieved.to_dict("records"):

            match_rows.append({

                "claim_id": claim_id,

                "rank": doc["rank"],

                "retrieved_url": doc["url"],

                "normalized_url": doc["normalized_url"],

                "annotated_source_match": int(
                    doc["normalized_url"] in relevant_urls
                )
            })

        for url in sorted(
            relevant_urls - retrieved_set
        ):

            unmatched_rows.append({

                "claim_id": claim_id,

                "unmatched_gold_url": url
            })

    # ==================================================
    # SUMMARY METRICS
    # ==================================================

    evaluation = pd.DataFrame(per_claim)

    eligible = evaluation[
        evaluation["gold_url_count"] > 0
    ]

    summary = {

        "total_gold_claims": len(gold_ids),

        "claims_with_gold_evidence": len(eligible),

        "claims_without_gold_evidence": (
            len(gold_ids) - len(eligible)
        ),

        "invalid_gold_urls": int(invalid_gold),

        "invalid_dense_urls": int(invalid_dense),

        "gold_claims_without_dense_results": missing_ids,

        "extra_dense_claim_ids": extra_ids,

        "gold_wayback_urls_unwrapped": (
            stats["wayback_unwrapped"]
        ),

        "gold_wayback_urls_failed": (
            stats["wayback_failed"]
        ),

        "total_unique_gold_urls": total_gold_urls,

        "cutoff_metrics": {}

    }

    # ----------------------------------------------
    # HIT RATE, MACRO RECALL, MICRO RECALL
    # ----------------------------------------------

    for k in CUTOFFS:

        hits = int(eligible[f"hit@{k}"].sum())

        matched_urls = sum(
            len(
                set(
                    dense[
                        dense["claim_id"] == cid
                    ]
                    .sort_values("rank")[
                        "normalized_url"
                    ].tolist()[:k]
                ) & gold[cid]
            )
            for cid in claim_ids
        )

        summary["cutoff_metrics"][f"top_{k}"] = {

            "claims_with_source_hit": hits,

            "hit_rate": (
                hits / len(eligible)
                if len(eligible) else 0
            ),

            "macro_recall": float(
                eligible[f"recall@{k}"].mean()
            ),

            "matched_gold_urls": matched_urls,

            "micro_recall": (
                matched_urls / total_gold_urls
                if total_gold_urls else 0
            )
        }

    summary["MRR"] = float(
        eligible["reciprocal_rank"].mean()
    )

    # ==================================================
    # SAVE OUTPUTS
    # ==================================================

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    evaluation.to_csv(
        OUTPUT_DIR / "per_claim.csv",
        index=False
    )

    pd.DataFrame(match_rows).to_csv(
        OUTPUT_DIR / "retrieved_url_matches.csv",
        index=False
    )

    pd.DataFrame(unmatched_rows).to_csv(
        OUTPUT_DIR / "unmatched_gold_urls.csv",
        index=False
    )

    with open(
        OUTPUT_DIR / "metrics.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            summary,
            f,
            indent=4
        )

    # ==================================================
    # PRINT RESULTS
    # ==================================================

    print("\n==========================================")
    print("DENSE RETRIEVAL EVALUATION V2")
    print("==========================================")

    print("Gold claims:", len(gold_ids))

    print("Claims with gold evidence:", len(eligible))

    print("Invalid gold URLs:", invalid_gold)

    print("Invalid dense URLs:", invalid_dense)

    print("Missing dense claim IDs:", len(missing_ids))

    print("Extra dense claim IDs:", len(extra_ids))

    print(
        "Wayback URLs unwrapped:",
        stats["wayback_unwrapped"]
    )

    for k in CUTOFFS:

        m = summary["cutoff_metrics"][f"top_{k}"]

        print(f"\nTOP-{k}")

        print("Claims with source hit:", m["claims_with_source_hit"])

        print(f"Hit Rate:      {m['hit_rate']:.4f}")

        print(f"Macro Recall:  {m['macro_recall']:.4f}")

        print(f"Micro Recall:  {m['micro_recall']:.4f}")

    print(f"\nMRR: {summary['MRR']:.4f}")

    print("\nOutput directory:", OUTPUT_DIR)

    print("\nOriginal dense retrieval results were not modified.")

    print("===========================================")


if __name__ == "__main__":
    main()
