
from pathlib import Path
import pandas as pd

# --------------------------------------------------
# PATHS
# --------------------------------------------------

BASE_DIR = Path("data/processed/retrieval_error_analysis")

FAILED_FILE = BASE_DIR / "failed_claims.csv"
PAIRED_FILE = BASE_DIR / "paired_claim_comparison.csv"

OUTPUT_FILE = BASE_DIR / "top10_failed_claim_examples.csv"

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

print("Loading failed claims...")
failed = pd.read_csv(FAILED_FILE)

print("Loading paired comparison...")
paired = pd.read_csv(PAIRED_FILE)

# --------------------------------------------------
# NORMALIZE TOP-K VALUES
# --------------------------------------------------

failed["top_k"] = pd.to_numeric(failed["top_k"], errors="coerce")
paired["top_k"] = pd.to_numeric(paired["top_k"], errors="coerce")

# Normalize group names
paired["group"] = (
    paired["group"]
    .astype(str)
    .str.strip()
    .str.upper()
)

# --------------------------------------------------
# FILTER TOP-10 CLAIMS
# --------------------------------------------------

failed_top10 = failed[failed["top_k"] == 10].copy()

paired_top10 = paired[
    (paired["top_k"] == 10) &
    (paired["group"] == "NEITHER_SUCCEEDS")
].copy()

print("\nTop-10 failed claims:", len(failed_top10))
print("Top-10 neither-succeeds claims:", len(paired_top10))

# --------------------------------------------------
# MATCH CLAIMS
# --------------------------------------------------

# Use claim_key as the common identifier
failed_examples = failed_top10.merge(
    paired_top10[["claim_key", "group"]],
    on="claim_key",
    how="inner"
)

if failed_examples.empty:
    raise RuntimeError(
        "No matching Top-10 failed claims found. "
        "Check claim_key values in both CSV files."
    )

# --------------------------------------------------
# SELECT USEFUL COLUMNS
# --------------------------------------------------

columns = [
    "claim_key",
    "top_k",
    "gold_claim_ids",
    "claim_text",
    "num_gold_urls",
    "bm25_retrieved_count",
    "dense_retrieved_count",
    "group"
]

columns = [
    col for col in columns
    if col in failed_examples.columns
]

failed_examples = failed_examples[columns]

# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------

failed_examples.to_csv(OUTPUT_FILE, index=False)

print("\nSuccessfully extracted Top-10 failed examples.")
print("Number of examples:", len(failed_examples))
print("Saved to:", OUTPUT_FILE)

print("\nFirst 15 examples:")
print(
    failed_examples[
        ["claim_key", "claim_text", "num_gold_urls"]
    ].head(15).to_string(index=False)
)
