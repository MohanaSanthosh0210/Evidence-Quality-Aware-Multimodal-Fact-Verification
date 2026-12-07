
import json
import re
import pandas as pd

from pathlib import Path
from collections import Counter
from urllib.parse import (
    urlsplit, urlunsplit, parse_qsl, urlencode, unquote
)

# ==================================================
# CONFIGURATION
# ==================================================

BASE = Path(
    r"C:\Users\mohan\Desktop\mtech\2nd yr\M3"
    r"\AverImatec\Evidence_Quality_Fact_Verification"
)

GOLD_FILE = BASE / "data/processed/gold_evidence_urls.csv"

CUTOFFS = [1, 5, 10]

METHODS = {
    "BM25": {
        "file": BASE / "data/processed/bm25_retrieval/"
                 "run_20261106_221514/bm25_topk.jsonl",
        "format": "jsonl",
        "url_column": "url",
    },

    "Dense": {
        "file": BASE / "data/processed/dense_retrieval/"
                 "run_dense_training/dense_top10_results.csv",
        "format": "csv",
        "url_column": "url",
    }
}

OUTPUT_BASE = BASE / "data/processed/retrieval_evaluation_alias_aware"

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
# CLAIM TEXT NORMALIZATION
# ==================================================

def normalize_claim_text(value):

    if pd.isna(value):
        return ""

    value = str(value)

    # Normalize whitespace and Unicode differences.
    value = value.replace("\u00a0", " ")
    value = re.sub(r"\s+", " ", value)

    return value.strip()


# ==================================================
# URL NORMALIZATION
# ==================================================

def normalize_url(value, stats=None):

    if not isinstance(value, str):
        return None

    value = unquote(value).strip()

    if value.lower() in PLACEHOLDERS:
        return None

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

        # Wayback URL unwrapping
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

        # Host normalization
        if host.startswith("www."):
            host = host[4:]

        port = parsed.port

        netloc = host

        if port and port not in (80, 443):
            netloc += f":{port}"

        # Path normalization
        path = re.sub(r"/+", "/", parsed.path or "/")

        if path != "/":
            path = path.rstrip("/")

        # Tracking parameter removal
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


# Claim-scoped URL variants verified against the indexed record URL/content.
VERIFIED_URL_ALIASES = {
    (
        "4",
        "https://liberation.fr/checknews/pass-sanitaire-une-photo-montre-t-elle-vraiment-les-champs-elysees-envahis-par-la-foule-lors-de-la-manif-du-24-juillet-20210726_KPOLZJEGDJEHZMUBMSKESKKO6A/fin-de-vie",
    ): "https://liberation.fr/checknews/pass-sanitaire-une-photo-montre-t-elle-vraiment-les-champs-elysees-envahis-par-la-foule-lors-de-la-manif-du-24-juillet-20210726_KPOLZJEGDJEHZMUBMSKESKKO6A",
    (
        "69",
        "https://healthmedia.blog.gov.uk/web/20230202184526/https:/healthmedia.blog.gov.uk/2022/11/30/nhs-industrial-action-media-fact-sheet-2",
    ): "https://healthmedia.blog.gov.uk/2022/11/30/nhs-industrial-action-media-fact-sheet-2",
    (
        "124",
        "https://congress.gov/congressional-record/volume-168/issue-105/house-section/article/H5720-5?q=%7B%22search%22%3A%5B%22blueprint+to+save+america%22%5D%7D&r=5&s=10",
    ): "https://congress.gov/congressional-record/volume-168/issue-105/house-section/article/H5720-5",
    (
        "128",
        "https://food.ndtv.com/news/at-ambanis-party-money-served-in-place-of-tissues-with-food-see-viral-tweet-3915640",
    ): "https://food.ndtv.com/news/this-dessert-decorated-with-fake-notes-caught-twitters-attention-see-pic-3915640",
    (
        "173",
        "https://x.com/SenFettermanPA/status/1623121710269575168",
    ): "https://x.com/SenFettermanPA/status/1623121710269575168?lang=en",
    (
        "228",
        "https://archive.is/web/20230303014427/https:/archive.is/web/20230303014427/https:/archive.is/bARnG",
    ): "https://archive.is/bARnG",
    (
        "352",
        "https://ghsa.net/sites/default/files/documents/Constitution/GHSA_CBL_2019-2020.pdf",
    ): "https://ghsa.net/jeremy-nelson-and-nick-blakely-sudden-cardiac-arrest-prevention-act-sb60",
    (
        "639",
        "https://whoi.edu/know-your-ocean/did-you-know/whats-the-difference-between-climate-and-weather",
    ): "https://whoi.edu/ocean-learning-hub/ocean-facts/whats-the-difference-between-climate-and-weather",
    (
        "693",
        "https://independent.co.uk/news/world/americas/guards-capture-drugs-dove-as-it-delivers-cocaine-to-inmates-in-costa-rican-prison-10456007.html",
    ): "https://independent.co.uk/news/world/americas/guards-capture-drugs-dove-as-it-delivers-cocaine-to-inmates-in-costa-rican-prison-a6069336.html",
    (
        "762",
        "https://thequint.com/web/20240910235650/https:/www.thequint.com/sports/wrestling/wrestlers-protest-bajrang-punia-says-delhi-police-cut-their-electricity-line",
    ): "https://thequint.com/sports/wrestling/wrestlers-protest-bajrang-punia-says-delhi-police-cut-their-electricity-line",
}


def normalize_evidence_url(claim_id, value, stats=None):
    normalized = normalize_url(value, stats)
    if normalized is None:
        return None

    alias_key = (str(claim_id), normalized)
    canonical_url = VERIFIED_URL_ALIASES.get(alias_key)
    if canonical_url:
        if stats is not None:
            stats.setdefault("url_aliases_applied", set()).add(alias_key)
        return canonical_url

    return normalized


# ==================================================
# CLAIM ID NORMALIZATION
# ==================================================

def normalize_id(value):

    value = str(value).strip()

    if value.endswith(".0"):
        value = value[:-2]

    return value


# ==================================================
# LOAD GOLD EVIDENCE AND CLAIM ALIGNMENT
# ==================================================

def load_gold(stats):

    df = pd.read_csv(GOLD_FILE)

    required = {
        "claim_id",
        "claim_text",
        "source_url"
    }

    if not required.issubset(df.columns):
        raise ValueError(
            f"Missing gold columns: {required - set(df.columns)}"
        )

    df["claim_id"] = df["claim_id"].apply(normalize_id)

    df["normalized_claim"] = df["claim_text"].apply(
        normalize_claim_text
    )

    df["normalized_url"] = [
        normalize_evidence_url(claim_id, url, stats)
        for claim_id, url in zip(df["claim_id"], df["source_url"])
    ]

    # Each gold claim must have one consistent claim text.
    claim_texts = (
        df.groupby("claim_id")["normalized_claim"]
        .nunique()
    )

    inconsistent = claim_texts[claim_texts > 1]

    if not inconsistent.empty:
        raise ValueError(
            f"Inconsistent gold claim text for IDs: "
            f"{inconsistent.index.tolist()}"
        )

    # Build gold claim text -> gold ID mapping.
    unique_claims = (
        df[["claim_id", "normalized_claim"]]
        .drop_duplicates()
    )

    duplicate_texts = unique_claims[
        unique_claims.duplicated(
            "normalized_claim",
            keep=False
        )
    ]

    if not duplicate_texts.empty:
        raise ValueError(
            "Ambiguous gold claim text detected. "
            "Resolve duplicate claim-text mappings before evaluation."
        )

    claim_lookup = dict(zip(
        unique_claims["normalized_claim"],
        unique_claims["claim_id"]
    ))

    invalid_gold = int(df["normalized_url"].isna().sum())

    valid_df = df.dropna(subset=["normalized_url"])

    gold = (
        valid_df.groupby("claim_id")["normalized_url"]
        .apply(set)
        .to_dict()
    )

    return gold, claim_lookup, invalid_gold


# ==================================================
# LOAD RETRIEVAL FILE
# ==================================================

def load_retrieval(config):

    file_path = config["file"]

    if config["format"] == "jsonl":

        df = pd.read_json(
            file_path,
            lines=True
        )

    elif config["format"] == "csv":

        df = pd.read_csv(file_path)

    else:

        raise ValueError("Unsupported retrieval format")

    required = {
        "claim_id",
        "claim_text",
        "rank",
        config["url_column"]
    }

    if not required.issubset(df.columns):
        raise ValueError(
            f"Missing retrieval columns: {required - set(df.columns)}"
        )

    df["retrieval_claim_id"] = df["claim_id"].apply(
        normalize_id
    )

    df["normalized_claim"] = df["claim_text"].apply(
        normalize_claim_text
    )

    df["rank"] = pd.to_numeric(
        df["rank"],
        errors="raise"
    )

    if df["rank"].isna().any() or (df["rank"] < 1).any():
        raise ValueError("Invalid retrieval ranks detected")

    return df


# ==================================================
# EVALUATE ONE METHOD
# ==================================================

def evaluate_method(name, config, gold, claim_lookup, stats):

    print(f"\nLoading {name}...")

    df = load_retrieval(config)

    url_column = config["url_column"]

    # ----------------------------------------------
    # CLAIM ALIGNMENT BY NORMALIZED TEXT
    # ----------------------------------------------

    retrieval_claims = (
        df[
            ["retrieval_claim_id", "normalized_claim"]
        ]
        .drop_duplicates()
    )

    # Each retrieval ID must represent one claim.
    if retrieval_claims["retrieval_claim_id"].duplicated().any():

        raise ValueError(
            f"{name}: A retrieval claim ID has multiple claim texts."
        )

    retrieval_claims["gold_claim_id"] = (
        retrieval_claims["normalized_claim"]
        .map(claim_lookup)
    )

    unmatched = retrieval_claims[
        retrieval_claims["gold_claim_id"].isna()
    ].copy()

    matched = retrieval_claims.dropna(
        subset=["gold_claim_id"]
    ).copy()

    # One-to-one alignment is essential.
    if matched["gold_claim_id"].duplicated().any():

        raise ValueError(
            f"{name}: Multiple retrieval IDs map to the same "
            "gold claim. Resolve alignment before evaluation."
        )

    # Map retrieval IDs to gold IDs.
    id_mapping = dict(zip(
        matched["retrieval_claim_id"],
        matched["gold_claim_id"]
    ))

    df["gold_claim_id"] = (
        df["retrieval_claim_id"].map(id_mapping)
    )

    invalid_urls = int(
        df[url_column].isna().sum()
    )

    df["normalized_url"] = [
        normalize_evidence_url(claim_id, url, stats)
        for claim_id, url in zip(df["gold_claim_id"], df[url_column])
    ]

    invalid_urls = int(df["normalized_url"].isna().sum())

    df = df.dropna(
        subset=["normalized_url", "gold_claim_id"]
    )

    df["gold_claim_id"] = df["gold_claim_id"].astype(str)

    gold_ids = set(gold.keys())

    matched_gold_ids = set(
        matched["gold_claim_id"].astype(str)
    )

    missing_ids = sorted(
        gold_ids - matched_gold_ids,
        key=int
    )

    # ----------------------------------------------
    # PER-CLAIM EVALUATION
    # ----------------------------------------------

    per_claim = []
    match_rows = []
    unmatched_gold_rows = []

    total_gold_urls = sum(
        len(urls) for urls in gold.values()
    )

    for claim_id in sorted(gold_ids, key=int):

        relevant_urls = gold[claim_id]

        retrieved = (
            df[df["gold_claim_id"] == claim_id]
            .sort_values("rank")
        )

        retrieved_urls = retrieved[
            "normalized_url"
        ].tolist()

        # Deduplicate while preserving ranking.
        unique_retrieved = list(
            dict.fromkeys(retrieved_urls)
        )

        row = {
            "gold_claim_id": claim_id,
            "gold_url_count": len(relevant_urls),
            "retrieved_document_count": len(retrieved),
            "unique_retrieved_url_count": len(unique_retrieved)
        }

        # ------------------------------------------
        # MRR
        # ------------------------------------------

        first_rank = next(
            (
                rank
                for rank, url in enumerate(
                    unique_retrieved,
                    start=1
                )
                if url in relevant_urls
            ),
            None
        )

        row["reciprocal_rank"] = (
            1 / first_rank if first_rank else 0
        )

        # ------------------------------------------
        # TOP-K METRICS
        # ------------------------------------------

        for k in CUTOFFS:

            top_urls = set(unique_retrieved[:k])

            matched_urls = top_urls & relevant_urls

            row[f"hit@{k}"] = int(
                bool(matched_urls)
            )

            row[f"recall@{k}"] = (
                len(matched_urls) / len(relevant_urls)
                if relevant_urls else 0
            )

            row[f"matched_urls@{k}"] = len(
                matched_urls
            )

        per_claim.append(row)

        # ------------------------------------------
        # RETRIEVED URL MATCH DETAILS
        # ------------------------------------------

        for doc in retrieved.to_dict("records"):

            match_rows.append({

                "retrieval_claim_id": doc["retrieval_claim_id"],

                "gold_claim_id": claim_id,

                "rank": doc["rank"],

                "retrieved_url": doc[url_column],

                "normalized_url": doc["normalized_url"],

                "annotated_source_match": int(
                    doc["normalized_url"] in relevant_urls
                )
            })

        # ------------------------------------------
        # UNRETRIEVED GOLD URLS
        # ------------------------------------------

        retrieved_set = set(unique_retrieved)

        for url in sorted(
            relevant_urls - retrieved_set
        ):

            unmatched_gold_rows.append({

                "gold_claim_id": claim_id,

                "unmatched_gold_url": url
            })

    # ==================================================
    # SUMMARY METRICS
    # ==================================================

    evaluation = pd.DataFrame(per_claim)

    summary = {

        "method": name,

        "url_aliases_applied": [
            {
                "gold_claim_id": claim_id,
                "gold_url": gold_url,
                "indexed_url": VERIFIED_URL_ALIASES[(claim_id, gold_url)]
            }
            for claim_id, gold_url in sorted(
                stats.get("url_aliases_applied", set())
            )
        ],

        "total_gold_claims": len(gold_ids),

        "aligned_retrieval_claims": len(matched),

        "unmatched_retrieval_claims": len(unmatched),

        "missing_gold_claims": len(missing_ids),

        "invalid_retrieved_urls": invalid_urls,

        "missing_claim_ids": missing_ids,

        "cutoff_metrics": {}
    }

    for k in CUTOFFS:

        hits = int(
            evaluation[f"hit@{k}"].sum()
        )

        matched_gold_urls = int(
            evaluation[f"matched_urls@{k}"].sum()
        )

        summary["cutoff_metrics"][f"top_{k}"] = {

            "claims_with_source_hit": hits,

            "hit_rate": (
                hits / len(evaluation)
                if len(evaluation) else 0
            ),

            "macro_recall": float(
                evaluation[f"recall@{k}"].mean()
            ),

            "matched_gold_urls": matched_gold_urls,

            "micro_recall": (
                matched_gold_urls / total_gold_urls
                if total_gold_urls else 0
            )
        }

    summary["MRR"] = float(
        evaluation["reciprocal_rank"].mean()
    )

    # ==================================================
    # SAVE OUTPUTS
    # ==================================================

    output_dir = OUTPUT_BASE / name.lower()

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    evaluation.to_csv(
        output_dir / "per_claim.csv",
        index=False
    )

    pd.DataFrame(match_rows).to_csv(
        output_dir / "retrieved_url_matches.csv",
        index=False
    )

    pd.DataFrame(unmatched_gold_rows).to_csv(
        output_dir / "unmatched_gold_urls.csv",
        index=False
    )

    matched.to_csv(
        output_dir / "claim_alignment.csv",
        index=False
    )

    unmatched.to_csv(
        output_dir / "unmatched_retrieval_claims.csv",
        index=False
    )

    with open(
        output_dir / "metrics.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(summary, f, indent=4)

    return summary


# ==================================================
# MAIN
# ==================================================

def main():

    if not GOLD_FILE.exists():
        raise FileNotFoundError(GOLD_FILE)

    stats = Counter()

    print("Loading gold evidence...")

    gold, claim_lookup, invalid_gold = load_gold(stats)

    print("\n==========================================")
    print("COMMON RETRIEVAL EVALUATION")
    print("==========================================")

    print("Gold claims:", len(gold))

    print("Invalid gold URLs:", invalid_gold)

    print("Gold Wayback URLs unwrapped:",
          stats["wayback_unwrapped"])

    summaries = []

    for name, config in METHODS.items():

        if not config["file"].exists():

            print(f"\nSkipping {name}: file not found.")
            continue

        summary = evaluate_method(
            name,
            config,
            gold,
            claim_lookup,
            stats
        )

        summaries.append(summary)

        print(f"\n========== {name.upper()} RESULTS ==========")

        print(
            "Aligned claims:",
            summary["aligned_retrieval_claims"]
        )

        print(
            "Unmatched retrieval claims:",
            summary["unmatched_retrieval_claims"]
        )

        for k in CUTOFFS:

            m = summary["cutoff_metrics"][f"top_{k}"]

            print(f"\nTOP-{k}")

            print(
                "Claims with source hit:",
                m["claims_with_source_hit"]
            )

            print(f"Hit Rate:     {m['hit_rate']:.4f}")

            print(f"Macro Recall: {m['macro_recall']:.4f}")

            print(f"Micro Recall: {m['micro_recall']:.4f}")

        print(f"\nMRR: {summary['MRR']:.4f}")

    # ==================================================
    # COMPARISON
    # ==================================================

    OUTPUT_BASE.mkdir(
        parents=True,
        exist_ok=True
    )

    comparison = {
        summary["method"]: summary
        for summary in summaries
    }

    with open(
        OUTPUT_BASE / "comparison_metrics.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(comparison, f, indent=4)

    # Compact comparison table
    comparison_rows = []

    for summary in summaries:

        row = {
            "Method": summary["method"],
            "Aligned Claims": summary["aligned_retrieval_claims"],
            "Unmatched Claims": summary["unmatched_retrieval_claims"],
            "MRR": summary["MRR"]
        }

        for k in CUTOFFS:

            metrics = summary["cutoff_metrics"][f"top_{k}"]

            row[f"Hit@{k}"] = metrics["hit_rate"]

            row[f"Macro Recall@{k}"] = metrics["macro_recall"]

            row[f"Micro Recall@{k}"] = metrics["micro_recall"]

        comparison_rows.append(row)

    pd.DataFrame(comparison_rows).to_csv(
        OUTPUT_BASE / "method_comparison.csv",
        index=False
    )

    print("\n==========================================")
    print("EVALUATION COMPLETED")
    print("==========================================")

    print("Output directory:", OUTPUT_BASE)

    print("Wayback unwrapped:", stats["wayback_unwrapped"])

    print("Wayback failed:", stats["wayback_failed"])

    print("\nOriginal retrieval files were not modified.")


if __name__ == "__main__":
    main()
