
import pandas as pd
from pathlib import Path
from collections import Counter

mapping_path = Path("data/processed/dataset_mappings/claim_evidence_mapping.csv")

df = pd.read_csv(mapping_path)

print("\nEVIDENCE TYPES")
print(df["evidence_type"].value_counts(dropna=False))

# Focus on text evidence, not image files.
text_df = df[
    df["evidence_type"].astype(str).str.contains(
        "text", case=False, na=False
    )
].copy()

print("\nTOTAL TEXT EVIDENCE MAPPINGS:", len(text_df))

# Check whether referenced files actually exist.
text_df["file_exists"] = text_df["evidence_path"].apply(
    lambda x: Path(str(x)).is_file()
)

print("\nFILE EXISTENCE")
print(text_df["file_exists"].value_counts(dropna=False))

print("\nTEXT EVIDENCE SAMPLE")
print(
    text_df[
        [
            "split",
            "claim_index",
            "evidence_type",
            "evidence_filename",
            "evidence_path",
            "source_url",
            "text_fragment_count",
            "text_character_count",
            "empty_extraction",
            "file_exists",
        ]
    ].head(10).to_string(index=False)
)

# Inspect up to five actual evidence files.
print("\n" + "=" * 75)
print("ACTUAL EVIDENCE FILE CONTENTS")
print("=" * 75)

sampled = text_df[text_df["file_exists"]].head(5)

for _, row in sampled.iterrows():
    path = Path(str(row["evidence_path"]))

    print("\nFILE:", path)
    print("SIZE:", round(path.stat().st_size / 1024, 2), "KB")
    print("SOURCE URL:", row.get("source_url"))

    try:
        with path.open("r", encoding="utf-8", errors="replace") as f:
            content = f.read(3000)

        print("CONTENT PREVIEW:")
        print(content[:2000])

    except Exception as e:
        print("Could not read:", e)

print("\nDIAGNOSTIC COMPLETED")
