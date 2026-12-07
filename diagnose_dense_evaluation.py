
import pandas as pd

GOLD_FILE = "C:\\Users\\mohan\\Desktop\\mtech\\2nd yr\\M3\\AverImatec\\Evidence_Quality_Fact_Verification\\data\\processed\\gold_evidence_urls.csv"

DENSE_FILE = (
    "C:\\Users\\mohan\\Desktop\\mtech\\2nd yr\\M3\\AverImatec\\Evidence_Quality_Fact_Verification\\data\\processed\\dense_retrieval\\run_dense_training\\dense_top10_results.csv"
)

gold = pd.read_csv(GOLD_FILE)
dense = pd.read_csv(DENSE_FILE)

print("\n========== DIAGNOSTIC ==========")

print("\nGold evidence:")
print("Rows:", len(gold))
print("Unique claims:", gold["claim_id"].nunique())
print("Unique URLs:", gold["source_url"].nunique())

print("\nDense retrieval:")
print("Rows:", len(dense))
print("Unique claims:", dense["claim_id"].nunique())
print("Unique URLs:", dense["url"].nunique())

print("\nGold claim ID sample:")
print(sorted(gold["claim_id"].unique())[:10])

print("\nDense claim ID sample:")
print(sorted(dense["claim_id"].unique())[:10])

print("\nGold URL sample:")
print(gold["source_url"].head(5).to_list())

print("\nDense URL sample:")
print(dense["url"].head(5).to_list())

gold_ids = set(gold["claim_id"])
dense_ids = set(dense["claim_id"])

print("\nCommon claim IDs:", len(gold_ids & dense_ids))
print("Gold-only IDs:", sorted(gold_ids - dense_ids)[:10])
print("Dense-only IDs:", sorted(dense_ids - gold_ids)[:10])

print("\n========== END ==========")
