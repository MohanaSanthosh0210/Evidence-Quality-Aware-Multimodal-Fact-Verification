
import json
from pathlib import Path

# Update this path if necessary
TRAIN_FILE = Path("C:\\Users\\mohan\\Desktop\\mtech\\2nd yr\\M3\\AverImatec\\Evidence_Quality_Fact_Verification\\data\\raw\\AVerImaTeC_Shared_Task\\train.json")

with open(TRAIN_FILE, "r", encoding="utf-8") as f:
    data = json.load(f)

print("\n========== TRAIN DATA INSPECTION ==========")

print("Dataset type:", type(data).__name__)

if isinstance(data, dict):
    print("Top-level keys:", list(data.keys()))

    # Find the main claim collection
    for key, value in data.items():
        if isinstance(value, list):
            print(f"\nCollection: {key}")
            print("Number of entries:", len(value))

            if value:
                print("First entry keys:",
                      list(value[0].keys())
                      if isinstance(value[0], dict)
                      else type(value[0]).__name__)

                if isinstance(value[0], dict):
                    print("\nField names and sample values:")
                    for field, val in value[0].items():
                        if isinstance(val, (str, int, float, bool)):
                            sample = str(val)[:150]
                        elif isinstance(val, list):
                            sample = f"List with {len(val)} items"
                        elif isinstance(val, dict):
                            sample = f"Dictionary with keys: {list(val.keys())}"
                        else:
                            sample = type(val).__name__

                        print(f"{field}: {sample}")

elif isinstance(data, list):
    print("Number of entries:", len(data))

    if data:
        print("First entry keys:", list(data[0].keys())
              if isinstance(data[0], dict)
              else type(data[0]).__name__)

print("\n========== INSPECTION COMPLETE ==========")
