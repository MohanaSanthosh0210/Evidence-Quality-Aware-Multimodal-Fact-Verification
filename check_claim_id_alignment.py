
import pandas as pd

GOLD_FILE = "C:\\Users\\mohan\\Desktop\\mtech\\2nd yr\\M3\\AverImatec\\Evidence_Quality_Fact_Verification\\data\\processed\\gold_evidence_urls.csv"

DENSE_FILE = (
    "C:\\Users\\mohan\\Desktop\\mtech\\2nd yr\\M3\\AverImatec\\Evidence_Quality_Fact_Verification\\data\\processed\\dense_retrieval\\run_dense_training\\dense_top10_results.csv"
)
gold = pd.read_csv(GOLD_FILE)
dense = pd.read_csv(DENSE_FILE)

gold_ids = set(gold["claim_id"].dropna().astype(int))
dense_ids = set(dense["claim_id"].dropna().astype(int))

print("\n========== CLAIM ID ALIGNMENT ==========")

print("\nMissing IDs in gold evidence:")
print(sorted(set(range(1, 794)) - gold_ids))

print("\nMissing IDs in dense retrieval:")
print(sorted(set(range(0, 793)) - dense_ids))

print("\nChecking whether dense ID + 1 matches gold ID...")

shifted_dense_ids = {i + 1 for i in dense_ids}

print("Matching IDs after +1:", len(gold_ids & shifted_dense_ids))
print("Gold IDs without a dense match:",
      sorted(gold_ids - shifted_dense_ids))
print("Dense IDs without a gold match:",
      sorted(shifted_dense_ids - gold_ids))

print("\n========== CLAIM TEXT CHECK ==========")

for dense_id in [0, 1, 2, 315, 316, 332, 333]:
    rows = dense[dense["claim_id"] == dense_id]

    if not rows.empty:
        print(f"\nDense ID: {dense_id}")
        print("Claim:", rows.iloc[0]["claim_text"])

        gold_rows = gold[gold["claim_id"] == dense_id + 1]

        if not gold_rows.empty:
            print("Gold ID:", dense_id + 1)
            print("Gold claim:", gold_rows.iloc[0]["claim_text"])
        else:
            print("No corresponding gold claim.")

print("\n========== END ==========")
