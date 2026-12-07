
from pathlib import Path
import json
import os

PROJECT_ROOT = Path(__file__).resolve().parent
RAW = PROJECT_ROOT / "data" / "raw" / "AVerImaTeC_Shared_Task"

# --------------------------------------------------
# 1. INSPECT CLAIM JSON STRUCTURE
# --------------------------------------------------

print("\n========== CLAIM JSON STRUCTURE ==========")

for filename in ["train.json", "val.json"]:

    path = RAW / filename

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    print(f"\n{filename}")
    print("Number of claims:", len(data))

    if data:
        claim = data[0]

        print("Claim fields:", list(claim.keys()))
        print("Claim images:", claim.get("claim_images", []))

        questions = claim.get("questions", [])

        print("Number of questions in first claim:", len(questions))

        if questions:
            print("First question fields:", list(questions[0].keys()))

            answers = questions[0].get("answers", [])

            if answers:
                print("First answer fields:", list(answers[0].keys()))


# --------------------------------------------------
# 2. SAMPLE FILES WITHOUT LOADING EVERYTHING
# --------------------------------------------------

def show_sample_files(folder, label, limit=10):

    print(f"\n========== {label} ==========")
    print("Folder:", folder)

    if not folder.exists():
        print("DIRECTORY NOT FOUND")
        return

    count = 0

    for root, dirs, files in os.walk(folder):

        dirs.sort()
        files.sort()

        for filename in files:
            path = Path(root) / filename

            print(path.relative_to(folder))
            count += 1

            if count >= limit:
                return

    if count == 0:
        print("No files found.")


# --------------------------------------------------
# 3. TRAINING EVIDENCE STRUCTURE
# --------------------------------------------------

train_image = (
    RAW / "Knowledge_Store" / "train" / "image_related"
)

train_text = (
    RAW / "Knowledge_Store" / "train" / "text_related"
)

validation = RAW / "Knowledge_Store" / "converted_datastore"

show_sample_files(
    train_image,
    "TRAINING IMAGE EVIDENCE",
    10
)

show_sample_files(
    train_text,
    "TRAINING TEXT EVIDENCE",
    10
)

show_sample_files(
    validation,
    "VALIDATION EVIDENCE",
    10
)


# --------------------------------------------------
# 4. INSPECT SAMPLE TEXT EVIDENCE CONTENT
# --------------------------------------------------

print("\n========== TEXT EVIDENCE CONTENT ==========")

sample_files = []

for root, dirs, files in os.walk(train_text):

    dirs.sort()
    files.sort()

    for filename in files:
        sample_files.append(Path(root) / filename)

        if len(sample_files) >= 3:
            break

    if len(sample_files) >= 3:
        break


for path in sample_files:

    print("\nFile:", path.name)

    try:
        with open(path, "r", encoding="utf-8") as f:
            first_line = f.readline()

        if first_line.strip():
            try:
                record = json.loads(first_line)

                if isinstance(record, dict):
                    print("Record fields:", list(record.keys()))
                else:
                    print("Record type:", type(record).__name__)

                print("Sample record:", str(record)[:500])

            except json.JSONDecodeError:
                print("First line is not standalone JSON.")
                print(first_line[:500])

        else:
            print("First line is empty.")

    except Exception as e:
        print("Could not inspect:", e)


print("\n========== INSPECTION COMPLETED ==========")
