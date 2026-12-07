
import json
from pathlib import Path

TRAIN_FILE = Path("C:/Users/mohan/Desktop/mtech/2nd yr/M3/AverImatec/Evidence_Quality_Fact_Verification/data/raw/AVerImaTeC_Shared_Task/train.json")

with open(TRAIN_FILE, "r", encoding="utf-8") as f:
    data = json.load(f)

print("\n========== TRAIN STRUCTURE INSPECTION ==========")

for i in [0, 1, 2]:
    item = data[i]

    print(f"\n\n========== CLAIM {i+1} ==========")

    for key in ["claim_text", "label", "article",
                "questions", "justification",
                "metadata", "claim_images"]:

        value = item.get(key)

        print(f"\n--- {key} ---")
        print("Type:", type(value).__name__)

        if isinstance(value, (dict, list)):
            print(json.dumps(value, indent=2, ensure_ascii=False)[:3000])
        else:
            print(str(value)[:3000])

print("\n========== INSPECTION COMPLETE ==========")
