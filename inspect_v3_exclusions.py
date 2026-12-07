
import json
from pathlib import Path
from collections import Counter

from evaluate_bm25_annotated_urls_v3 import (
    TRAIN,
    normalize_url
)

with open(TRAIN, encoding="utf-8-sig") as f:
    data = json.load(f)

if isinstance(data, dict):
    for key in ("claims", "data", "items", "train"):
        if isinstance(data.get(key), list):
            data = data[key]
            break

invalid = []
failed_wayback = []
missing_scheme_accepted = []

stats = Counter()

def walk(obj):

    if isinstance(obj, dict):

        for key, value in obj.items():

            if key.lower() == "source_url":

                values = value if isinstance(value, list) else [value]

                for item in values:

                    result = normalize_url(item, stats)

                    if result is None:
                        invalid.append(repr(item))

                        if isinstance(item, str) and "web.archive.org" in item:
                            failed_wayback.append(repr(item))

                    elif isinstance(item, str):
                        if not item.strip().lower().startswith(
                            ("http://", "https://", "//")
                        ):
                            missing_scheme_accepted.append(
                                (repr(item), result)
                            )

            else:
                walk(value)

    elif isinstance(obj, list):

        for item in obj:
            walk(item)


walk(data)

print("\nINVALID SOURCE URL VALUES:")
for item in sorted(set(invalid)):
    print(item)

print("\nFAILED WAYBACK URLS:")
for item in sorted(set(failed_wayback)):
    print(item)

print("\nACCEPTED URLS WITHOUT SCHEME:")
for item, normalized in sorted(set(missing_scheme_accepted)):
    print(item, "->", normalized)

print("\nCOUNTS")
print("Invalid occurrences:", len(invalid))
print("Unique invalid values:", len(set(invalid)))
print("Failed Wayback occurrences:", len(failed_wayback))
print("Accepted missing-scheme occurrences:", len(missing_scheme_accepted))
