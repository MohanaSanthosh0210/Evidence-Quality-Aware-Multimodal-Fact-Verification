
import json
import re
from pathlib import Path
from urllib.parse import (
    urlsplit,
    urlunsplit,
    parse_qsl,
    urlencode,
    unquote
)

import pandas as pd


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

GOLD_FILE = (
    PROJECT_ROOT /
    "data/processed/gold_evidence_urls.csv"
)

BM25_FILE = (
    PROJECT_ROOT /
    "data/processed/bm25_retrieval/"
    "run_20261106_221514/bm25_topk.jsonl"
)

DENSE_FILE = (
    PROJECT_ROOT /
    "data/processed/dense_retrieval/"
    "run_dense_training/dense_top10_results.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT /
    "data/processed/retrieval_error_analysis"
)

TOP_K_VALUES = (1, 5, 10)

METHODS = ("BM25", "Dense")

TRACKING_KEYS = {
    "fbclid", "gclid", "dclid",
    "msclkid", "mc_cid", "mc_eid",
    "ref", "ref_src", "source", "campaign"
}

WAYBACK_HOSTS = {
    "web.archive.org",
    "www.web.archive.org"
}


# ============================================================
# 2. TEXT NORMALIZATION
# ============================================================

def norm_text(value):

    if pd.isna(value):
        return ""

    return re.sub(
        r"\s+",
        " ",
        str(value)
    ).strip().casefold()


# ============================================================
# 3. URL NORMALIZATION
# ============================================================

def unwrap_wayback(value):

    if not isinstance(value, str):
        return ""

    url = unquote(value.strip())

    if not url:
        return ""

    try:
        parsed = urlsplit(url)

        if (parsed.hostname or "").lower() not in WAYBACK_HOSTS:
            return url

        match = re.match(
            r"^/web/\d{1,14}(?:[a-z_]{0,8})?/(https?://.+)$",
            parsed.path,
            flags=re.IGNORECASE
        )

        if not match:
            return ""

        return match.group(1)

    except (ValueError, TypeError):
        return ""


def norm_url(value):

    if not isinstance(value, str):
        return ""

    url = unwrap_wayback(value).strip()

    if not url:
        return ""

    if url.startswith("//"):
        url = "https:" + url

    elif not re.match(
        r"^https?://",
        url,
        flags=re.IGNORECASE
    ):

        candidate = url.split("/")[0].split("?")[0]

        if "." not in candidate:
            return ""

        url = "https://" + url

    try:

        parsed = urlsplit(url)

        host = (parsed.hostname or "").lower()

        if not host:
            return ""

        if host.startswith("www."):
            host = host[4:]

        port = parsed.port

        netloc = host

        if port and port not in (80, 443):
            netloc += f":{port}"

        path = re.sub(
            r"/+",
            "/",
            parsed.path or "/"
        )

        if path != "/":
            path = path.rstrip("/")

        query_items = []

        for key, val in parse_qsl(
            parsed.query,
            keep_blank_values=True
        ):

            key_lower = key.lower()

            if key_lower in TRACKING_KEYS:
                continue

            if key_lower.startswith("utm_"):
                continue

            query_items.append((key, val))

        query = urlencode(
            sorted(query_items),
            doseq=True
        )

        return urlunsplit((
            "https",
            netloc,
            path,
            query,
            ""
        ))

    except (ValueError, TypeError):

        return ""


# ============================================================
# 4. LOAD GOLD EVIDENCE
# ============================================================

def load_gold():

    print("\nLoading gold evidence...")

    df = pd.read_csv(GOLD_FILE)

    required = {
        "claim_id",
        "claim_text",
        "source_url"
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Gold file missing columns: {sorted(missing)}"
        )

    df["claim_key"] = df["claim_text"].map(norm_text)

    df["gold_url_norm"] = df["source_url"].map(norm_url)

    invalid_urls = int(
        (df["gold_url_norm"] == "").sum()
    )

    df = df[
        (df["claim_key"] != "") &
        (df["gold_url_norm"] != "")
    ].copy()

    # Group gold evidence by normalized claim text.
    gold_by_claim = (
        df.groupby("claim_key")["gold_url_norm"]
        .apply(set)
        .to_dict()
    )

    # Preserve every gold ID associated with a claim.
    gold_ids_by_claim = (
        df.groupby("claim_key")["claim_id"]
        .apply(
            lambda x: sorted(
                set(str(v) for v in x),
                key=lambda v: int(float(v))
            )
        )
        .to_dict()
    )

    # Preserve original claim text for reporting.
    gold_text_by_claim = (
        df.groupby("claim_key")["claim_text"]
        .first()
        .to_dict()
    )

    return (
        gold_by_claim,
        gold_ids_by_claim,
        gold_text_by_claim,
        invalid_urls
    )


# ============================================================
# 5. LOAD BM25 RESULTS
# ============================================================

def load_bm25():

    print("\nLoading BM25 retrieval results...")

    rows = []

    with BM25_FILE.open(
        "r",
        encoding="utf-8"
    ) as f:

        for line_no, line in enumerate(f, start=1):

            line = line.strip()

            if not line:
                continue

            item = json.loads(line)

            try:
                rank = int(item.get("rank", 999999))
            except (ValueError, TypeError):
                rank = 999999

            rows.append({
                "method": "BM25",
                "claim_id": str(item.get("claim_id", "")),
                "claim_text": item.get("claim_text", ""),
                "rank": rank,
                "url": item.get("url", ""),
                "source_file": item.get("source_file", ""),
                "line_number": line_no
            })

    return pd.DataFrame(rows)


# ============================================================
# 6. LOAD DENSE RESULTS
# ============================================================

def load_dense():

    print("\nLoading Dense retrieval results...")

    df = pd.read_csv(DENSE_FILE)

    required = {
        "claim_id",
        "claim_text",
        "rank",
        "url"
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Dense file missing columns: {sorted(missing)}"
        )

    out = df[
        ["claim_id", "claim_text", "rank", "url"]
    ].copy()

    out["method"] = "Dense"

    out["claim_id"] = out["claim_id"].astype(str)

    out["rank"] = pd.to_numeric(
        out["rank"],
        errors="coerce"
    ).fillna(999999).astype(int)

    out["source_file"] = ""

    out["line_number"] = ""

    return out


# ============================================================
# 7. BUILD CLAIM ALIGNMENT AUDIT
# ============================================================

def build_alignment_audit(
    retrieval,
    gold_by_claim,
    gold_ids_by_claim
):

    unique_claims = (
        retrieval[
            [
                "method",
                "claim_id",
                "claim_text",
                "claim_key"
            ]
        ]
        .drop_duplicates(
            subset=["method", "claim_id", "claim_key"]
        )
    )

    audit_rows = []

    for row in unique_claims.to_dict("records"):

        key = row["claim_key"]

        aligned = key in gold_by_claim

        gold_ids = gold_ids_by_claim.get(key, [])

        audit_rows.append({

            "method": row["method"],

            "retrieval_claim_id": row["claim_id"],

            "gold_claim_ids": ",".join(gold_ids),

            "claim_text": row["claim_text"],

            "aligned": aligned,

            "alignment_status": (
                "ALIGNED_BY_NORMALIZED_TEXT"
                if aligned
                else "NO_GOLD_TEXT_MATCH"
            )

        })

    return pd.DataFrame(audit_rows)


# ============================================================
# 8. EVALUATE EACH CLAIM
# ============================================================

def evaluate_claims(
    retrieval,
    gold_by_claim,
    gold_ids_by_claim,
    gold_text_by_claim
):

    rows = []

    for method in METHODS:

        method_data = retrieval[
            retrieval["method"] == method
        ].copy()

        # Create a lookup using normalized claim text.
        retrieval_lookup = {
            key: group.copy()
            for key, group in method_data.groupby("claim_key")
        }

        # Iterate over ALL gold claims.
        # Missing retrieval claims are retained as failures.
        for claim_key, gold_urls in gold_by_claim.items():

            claim_rows = retrieval_lookup.get(
                claim_key,
                pd.DataFrame()
            )

            if claim_rows.empty:

                unique_results = pd.DataFrame(
                    columns=["rank", "url", "url_norm"]
                )

            else:

                claim_rows = claim_rows.copy()

                claim_rows["url_norm"] = (
                    claim_rows["url"].map(norm_url)
                )

                claim_rows = claim_rows[
                    claim_rows["url_norm"] != ""
                ].copy()

                claim_rows = claim_rows.sort_values(
                    "rank",
                    kind="stable"
                )

                # Retain the best-ranked occurrence of each URL.
                unique_results = (
                    claim_rows.drop_duplicates(
                        subset="url_norm",
                        keep="first"
                    )
                )

            retrieved_urls = (
                unique_results["url_norm"].tolist()
            )

            retrieved_set = set(retrieved_urls)

            row = {

                "method": method,

                "claim_key": claim_key,

                "gold_claim_ids": ",".join(
                    gold_ids_by_claim[claim_key]
                ),

                "claim_text": gold_text_by_claim[claim_key],

                "num_gold_urls": len(gold_urls),

                "retrieved_document_count": len(claim_rows),

                "unique_retrieved_url_count": len(
                    unique_results
                ),

                "unretrieved_gold_url_count": len(
                    gold_urls - retrieved_set
                )

            }

            # Rank of first relevant URL.
            first_relevant_rank = next(
                (
                    rank
                    for rank, url in enumerate(
                        retrieved_urls,
                        start=1
                    )
                    if url in gold_urls
                ),
                None
            )

            row["first_relevant_rank"] = (
                first_relevant_rank
                if first_relevant_rank is not None
                else ""
            )

            for k in TOP_K_VALUES:

                top_urls = set(
                    retrieved_urls[:k]
                )

                matched_urls = top_urls & gold_urls

                irrelevant_count = len(
                    top_urls - gold_urls
                )

                row[f"matched_gold_urls_top{k}"] = len(
                    matched_urls
                )

                row[f"hit_top{k}"] = int(
                    bool(matched_urls)
                )

                row[f"recall_top{k}"] = (
                    len(matched_urls) / len(gold_urls)
                    if gold_urls else 0
                )

                row[f"irrelevant_urls_top{k}"] = (
                    irrelevant_count
                )

            rows.append(row)

    return pd.DataFrame(rows)


# ============================================================
# 9. GENERATE BM25-DENSE COMPARISON
# ============================================================

def generate_comparison(per_claim):

    summary_rows = []

    paired_rows = []

    for k in TOP_K_VALUES:

        pivot = per_claim.pivot(
            index="claim_key",
            columns="method",
            values=f"hit_top{k}"
        )

        bm25 = pivot["BM25"].fillna(0).astype(int)

        dense = pivot["Dense"].fillna(0).astype(int)

        both = int(
            ((bm25 == 1) & (dense == 1)).sum()
        )

        bm25_only = int(
            ((bm25 == 1) & (dense == 0)).sum()
        )

        dense_only = int(
            ((bm25 == 0) & (dense == 1)).sum()
        )

        neither = int(
            ((bm25 == 0) & (dense == 0)).sum()
        )

        total = len(pivot)

        groups = {

            "Both succeed": both,

            "BM25 only": bm25_only,

            "Dense only": dense_only,

            "Neither succeeds": neither

        }

        for group, count in groups.items():

            summary_rows.append({

                "top_k": k,

                "group": group,

                "claims": count,

                "percentage": (
                    count / total
                    if total else 0
                )

            })

        summary_rows.append({

            "top_k": k,

            "group": "Total compared",

            "claims": total,

            "percentage": 1.0 if total else 0

        })

        # Claim-level paired comparison.
        for claim_key in pivot.index:

            bm25_hit = int(bm25.loc[claim_key])

            dense_hit = int(dense.loc[claim_key])

            if bm25_hit and dense_hit:
                group = "BOTH_SUCCEED"

            elif bm25_hit:
                group = "BM25_ONLY"

            elif dense_hit:
                group = "DENSE_ONLY"

            else:
                group = "NEITHER_SUCCEEDS"

            paired_rows.append({

                "claim_key": claim_key,

                "top_k": k,

                "bm25_hit": bm25_hit,

                "dense_hit": dense_hit,

                "group": group

            })

    return (
        pd.DataFrame(summary_rows),
        pd.DataFrame(paired_rows)
    )


# ============================================================
# 10. GENERATE ERROR ANALYSIS FILES
# ============================================================

def generate_error_files(per_claim, paired):

    # ----------------------------------------
    # Failed claims: neither method succeeds
    # ----------------------------------------

    failed_rows = []

    for k in TOP_K_VALUES:

        subset = paired[
            (paired["top_k"] == k) &
            (paired["group"] == "NEITHER_SUCCEEDS")
        ]

        for key in subset["claim_key"]:

            row = per_claim[
                (per_claim["claim_key"] == key) &
                (per_claim["method"] == "BM25")
            ].iloc[0]

            failed_rows.append({

                "claim_key": key,

                "top_k": k,

                "gold_claim_ids": row["gold_claim_ids"],

                "claim_text": row["claim_text"],

                "num_gold_urls": row["num_gold_urls"],

                "bm25_retrieved_count": row[
                    "unique_retrieved_url_count"
                ],

                "dense_retrieved_count": per_claim[
                    (per_claim["claim_key"] == key) &
                    (per_claim["method"] == "Dense")
                ].iloc[0]["unique_retrieved_url_count"]

            })

    failed_df = pd.DataFrame(failed_rows)

    # ----------------------------------------
    # Complementary claims
    # ----------------------------------------

    complementary_rows = []

    for k in TOP_K_VALUES:

        subset = paired[
            (paired["top_k"] == k) &
            (paired["group"].isin([
                "BM25_ONLY",
                "DENSE_ONLY"
            ]))
        ]

        for key in subset["claim_key"]:

            group = subset[
                subset["claim_key"] == key
            ].iloc[0]["group"]

            bm_row = per_claim[
                (per_claim["claim_key"] == key) &
                (per_claim["method"] == "BM25")
            ].iloc[0]

            dense_row = per_claim[
                (per_claim["claim_key"] == key) &
                (per_claim["method"] == "Dense")
            ].iloc[0]

            complementary_rows.append({

                "claim_key": key,

                "top_k": k,

                "group": group,

                "gold_claim_ids": bm_row["gold_claim_ids"],

                "claim_text": bm_row["claim_text"],

                "bm25_first_relevant_rank": (
                    bm_row["first_relevant_rank"]
                ),

                "dense_first_relevant_rank": (
                    dense_row["first_relevant_rank"]
                ),

                "bm25_hit": bm_row[f"hit_top{k}"],

                "dense_hit": dense_row[f"hit_top{k}"]

            })

    complementary_df = pd.DataFrame(
        complementary_rows
    )

    # ----------------------------------------
    # Save outputs
    # ----------------------------------------

    failed_df.to_csv(
        OUTPUT_DIR / "failed_claims.csv",
        index=False
    )

    complementary_df.to_csv(
        OUTPUT_DIR / "complementary_claims.csv",
        index=False
    )

    return failed_df, complementary_df


# ============================================================
# 11. GENERATE SUMMARY STATISTICS
# ============================================================

def generate_summary(
    per_claim,
    alignment_audit,
    failed_df,
    complementary_df,
    invalid_gold_urls
):

    summary = {

        "dataset": {

            "total_gold_claims": int(
                per_claim[
                    per_claim["method"] == "BM25"
                ]["claim_key"].nunique()
            ),

            "invalid_gold_urls": invalid_gold_urls

        },

        "alignment": {},

        "retrieval_performance": {},

        "error_analysis": {}

    }

    # ----------------------------------------
    # Alignment statistics
    # ----------------------------------------

    for method in METHODS:

        audit = alignment_audit[
            alignment_audit["method"] == method
        ]

        summary["alignment"][method] = {

            "aligned_retrieval_claims": int(
                audit["aligned"].sum()
            ),

            "unmatched_retrieval_claims": int(
                (~audit["aligned"]).sum()
            )

        }

    # ----------------------------------------
    # Retrieval statistics
    # ----------------------------------------

    for method in METHODS:

        method_df = per_claim[
            per_claim["method"] == method
        ]

        total = len(method_df)

        summary["retrieval_performance"][method] = {

            "total_evaluated_claims": total,

            "cutoff_metrics": {}

        }

        for k in TOP_K_VALUES:

            hits = int(
                method_df[f"hit_top{k}"].sum()
            )

            matched = int(
                method_df[f"matched_gold_urls_top{k}"].sum()
            )

            total_gold_urls = int(
                method_df["num_gold_urls"].sum()
            )

            summary["retrieval_performance"][
                method
            ]["cutoff_metrics"][f"top_{k}"] = {

                "claims_with_source_hit": hits,

                "hit_rate": (
                    hits / total if total else 0
                ),

                "macro_recall": float(
                    method_df[f"recall_top{k}"].mean()
                ) if total else 0,

                "matched_gold_urls": matched,

                "micro_recall": (
                    matched / total_gold_urls
                    if total_gold_urls else 0
                )

            }

    # ----------------------------------------
    # Error group statistics
    # ----------------------------------------

    for k in TOP_K_VALUES:

        subset = per_claim[
            per_claim["method"] == "BM25"
        ][["claim_key", "claim_text", "gold_claim_ids"]].copy()

        paired = per_claim.pivot(
            index="claim_key",
            columns="method",
            values=f"hit_top{k}"
        )

        total = len(paired)

        both = int(
            ((paired["BM25"] == 1) &
             (paired["Dense"] == 1)).sum()
        )

        bm25_only = int(
            ((paired["BM25"] == 1) &
             (paired["Dense"] == 0)).sum()
        )

        dense_only = int(
            ((paired["BM25"] == 0) &
             (paired["Dense"] == 1)).sum()
        )

        neither = int(
            ((paired["BM25"] == 0) &
             (paired["Dense"] == 0)).sum()
        )

        summary["error_analysis"][f"top_{k}"] = {

            "both_succeed": both,

            "bm25_only": bm25_only,

            "dense_only": dense_only,

            "neither_succeeds": neither,

            "total_compared": total,

            "failure_rate": (
                neither / total if total else 0
            ),

            "potential_hybrid_coverage": (
                (both + bm25_only + dense_only) / total
                if total else 0
            )

        }

    return summary


# ============================================================
# 12. MAIN EXECUTION
# ============================================================

def main():

    print("\n==============================================")
    print("RETRIEVAL ERROR ANALYSIS")
    print("==============================================")

    # ----------------------------------------
    # Check input files
    # ----------------------------------------

    required_files = [
        GOLD_FILE,
        BM25_FILE,
        DENSE_FILE
    ]

    for path in required_files:

        if not path.exists():

            raise FileNotFoundError(
                f"Required file not found: {path}"
            )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # ----------------------------------------
    # Load gold evidence
    # ----------------------------------------

    (
        gold_by_claim,
        gold_ids_by_claim,
        gold_text_by_claim,
        invalid_gold_urls
    ) = load_gold()

    print("\nGold claims:", len(gold_by_claim))

    print("Invalid gold URLs:", invalid_gold_urls)

    # ----------------------------------------
    # Load retrieval results
    # ----------------------------------------

    bm25 = load_bm25()

    dense = load_dense()

    retrieval = pd.concat(
        [bm25, dense],
        ignore_index=True
    )

    retrieval["claim_key"] = (
        retrieval["claim_text"].map(norm_text)
    )

    # ----------------------------------------
    # Claim alignment audit
    # ----------------------------------------

    print("\nBuilding claim alignment audit...")

    alignment_audit = build_alignment_audit(
        retrieval,
        gold_by_claim,
        gold_ids_by_claim
    )

    alignment_audit.to_csv(
        OUTPUT_DIR / "claim_alignment_audit.csv",
        index=False
    )

    # ----------------------------------------
    # Evaluate all gold claims
    # ----------------------------------------

    print("\nEvaluating BM25 and Dense...")

    per_claim = evaluate_claims(
        retrieval,
        gold_by_claim,
        gold_ids_by_claim,
        gold_text_by_claim
    )

    per_claim.to_csv(
        OUTPUT_DIR / "per_claim_error_analysis.csv",
        index=False
    )

    # ----------------------------------------
    # Compare both methods
    # ----------------------------------------

    print("\nComparing retrieval methods...")

    comparison, paired = generate_comparison(
        per_claim
    )

    comparison.to_csv(
        OUTPUT_DIR / "bm25_dense_error_groups.csv",
        index=False
    )

    paired.to_csv(
        OUTPUT_DIR / "paired_claim_comparison.csv",
        index=False
    )

    # ----------------------------------------
    # Generate failure and complementary cases
    # ----------------------------------------

    print("\nGenerating error groups...")

    failed_df, complementary_df = generate_error_files(
        per_claim,
        paired
    )

    # ----------------------------------------
    # Generate summary
    # ----------------------------------------

    summary = generate_summary(
        per_claim,
        alignment_audit,
        failed_df,
        complementary_df,
        invalid_gold_urls
    )

    with open(
        OUTPUT_DIR / "retrieval_error_summary.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            summary,
            f,
            indent=4,
            ensure_ascii=False
        )

    # ----------------------------------------
    # Print results
    # ----------------------------------------

    print("\n==============================================")
    print("CLAIM ALIGNMENT")
    print("==============================================")

    for method in METHODS:

        audit = alignment_audit[
            alignment_audit["method"] == method
        ]

        print(f"\n{method}")

        print(
            "Aligned:",
            int(audit["aligned"].sum())
        )

        print(
            "Unmatched:",
            int((~audit["aligned"]).sum())
        )

    print("\n==============================================")
    print("RETRIEVAL PERFORMANCE")
    print("==============================================")

    for method in METHODS:

        print(f"\n========== {method} ==========")

        method_df = per_claim[
            per_claim["method"] == method
        ]

        for k in TOP_K_VALUES:

            hits = int(
                method_df[f"hit_top{k}"].sum()
            )

            hit_rate = (
                hits / len(method_df)
                if len(method_df) else 0
            )

            macro_recall = (
                method_df[f"recall_top{k}"].mean()
                if len(method_df) else 0
            )

            print(f"\nTOP-{k}")

            print("Claims with source hit:", hits)

            print(f"Hit Rate: {hit_rate:.4f}")

            print(f"Macro Recall: {macro_recall:.4f}")

    print("\n==============================================")
    print("BM25-DENSE ERROR GROUPS")
    print("==============================================")

    print(
        comparison.to_string(index=False)
    )

    print("\n==============================================")
    print("GENERATED OUTPUT FILES")
    print("==============================================")

    output_files = [
        "claim_alignment_audit.csv",
        "per_claim_error_analysis.csv",
        "bm25_dense_error_groups.csv",
        "paired_claim_comparison.csv",
        "failed_claims.csv",
        "complementary_claims.csv",
        "retrieval_error_summary.json"
    ]

    for filename in output_files:

        print(" -", filename)

    print("\nOutput directory:")

    print(OUTPUT_DIR)

    print("\nOriginal retrieval files were not modified.")

    print("\n==============================================")
    print("ERROR ANALYSIS COMPLETED")
    print("==============================================")


if __name__ == "__main__":
    main()
