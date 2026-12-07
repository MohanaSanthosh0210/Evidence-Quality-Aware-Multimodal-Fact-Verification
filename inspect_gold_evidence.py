import pandas as pd

FILE = "C:\\Users\\mohan\\Desktop\\mtech\\2nd yr\\M3\\AverImatec\\Evidence_Quality_Fact_Verification\\data\\processed\\gold_evidence_urls.csv"

df = pd.read_csv(FILE)

print("\n========== GOLD EVIDENCE INSPECTION ==========")

print("\nColumns:")
print(df.columns.tolist())

print("\nShape:")
print(df.shape)

print("\nFirst 5 records:")
print(df.head().to_string())

print("\nMissing values:")
print(df.isnull().sum())

print("\n========== INSPECTION COMPLETE ==========")