
from pathlib import Path
import pandas as pd

# Project output directory
PROJECT_DIR = Path(__file__).resolve().parent

OUTPUT_DIR = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "retrieval_error_analysis"
)

files_to_inspect = [
    "failed_claims.csv",
    "complementary_claims.csv",
    "paired_claim_comparison.csv",
    "per_claim_error_analysis.csv",
]

for filename in files_to_inspect:
    file_path = OUTPUT_DIR / filename

    print("\n" + "=" * 80)
    print(f"FILE: {filename}")
    print("=" * 80)

    if not file_path.exists():
        print("File not found:", file_path)
        continue

    df = pd.read_csv(file_path)

    print("\nTotal rows:", len(df))

    print("\nColumn names:")
    for column in df.columns:
        print(" -", column)

    print("\nFirst 5 rows:")
    print(df.head().to_string(index=False))

    print("\nMissing values:")
    print(df.isnull().sum().to_string())

print("\nInspection completed.")
