import json
from collections import Counter
from urllib.parse import urlsplit

path = "data/raw/AVerImaTeC_Shared_Task/train.json"

with open(path, encoding="utf-8-sig") as f:
    train = json.load(f)

source_values = Counter()

def collect(obj):
    if isinstance(obj, dict):
        for key, value in obj.items():
            if key.lower() == "source_url":
                values = value if isinstance(value, list) else [value]
                for item in values:
                    if isinstance(item, str):
                        source_values[item.strip()] += 1
            else:
                collect(value)

    elif isinstance(obj, list):
        for item in obj:
            collect(item)

for claim in train:
    collect(claim)

valid_urls = []
invalid_values = []
archive_urls = []

for value, count in source_values.items():

    try:
        parsed = urlsplit(value)

        if (
            parsed.scheme in ("http", "https")
            and parsed.hostname
            and "." in parsed.hostname
        ):
            valid_urls.append((value, count))

            if "web.archive.org" in parsed.hostname:
                archive_urls.append((value, count))
        else:
            invalid_values.append((value, count))

    except Exception:
        invalid_values.append((value, count))

print("\n========== ANNOTATED URL AUDIT ==========")
print("Unique source_url values:", len(source_values))
print("Total source_url occurrences:", sum(source_values.values()))
print("Valid URL occurrences:", sum(c for _, c in valid_urls))
print("Invalid/non-URL occurrences:", sum(c for _, c in invalid_values))
print("Wayback URL occurrences:", sum(c for _, c in archive_urls))

print("\nInvalid/non-URL examples:")
for value, count in invalid_values[:20]:
    print(repr(value), "=>", count)

print("\nWayback URL examples:")
for value, count in archive_urls[:10]:
    print(value, "=>", count)

print("\n=========================================")