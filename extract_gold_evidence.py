
import json
import csv
from pathlib import Path

TRAIN_FILE = Path("C:\\Users\\mohan\\Desktop\\mtech\\2nd yr\\M3\\AverImatec\\Evidence_Quality_Fact_Verification\\data\\raw\\AVerImaTeC_Shared_Task\\train.json")
OUTPUT_FILE = Path("C:\\Users\\mohan\\Desktop\\mtech\\2nd yr\\M3\\AverImatec\\Evidence_Quality_Fact_Verification\\data\\processed\\gold_evidence_urls.csv")

with open(TRAIN_FILE, "r", encoding="utf-8") as f:
    data = json.load(f)

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

rows = []
claims_with_urls = set()
metadata_sources = 0

for index, item in enumerate(data):

    claim_id = index + 1
    claim_text = item.get("claim_text", "")
    label = item.get("label", "")

    for question_item in item.get("questions", []):

        question = question_item.get("question", "")

        for answer in question_item.get("answers", []):

            source_url = answer.get("source_url", "")
            source_medium = answer.get("source_medium", "")

            if source_url == "Metadata":
                metadata_sources += 1
                continue

            if not source_url or not source_url.startswith(("http://", "https://")):
                continue

            claims_with_urls.add(claim_id)

            rows.append({
                "claim_id": claim_id,
                "claim_text": claim_text,
                "label": label,
                "question": question,
                "answer_text": answer.get("answer_text", ""),
                "source_url": source_url,
                "source_medium": source_medium
            })

fieldnames = [
    "claim_id",
    "claim_text",
    "label",
    "question",
    "answer_text",
    "source_url",
    "source_medium"
]

with open(OUTPUT_FILE, "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)

unique_urls = set(row["source_url"] for row in rows)

print("\n========== GOLD EVIDENCE EXTRACTION ==========")
print("Total training claims:", len(data))
print("Claims with evidence URLs:", len(claims_with_urls))
print("Total evidence URL records:", len(rows))
print("Unique evidence URLs:", len(unique_urls))
print("Metadata-only sources skipped:", metadata_sources)
print("Output file:", OUTPUT_FILE)
print("\n========== EXTRACTION COMPLETE ==========")
