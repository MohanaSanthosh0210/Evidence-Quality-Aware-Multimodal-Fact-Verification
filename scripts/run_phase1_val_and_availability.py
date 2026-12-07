"""Phase 1 Runner: Build Validation SQLite index, canonical gold URLs, and Stage 1 Availability Check."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ensure_pipeline_dir
from src.indexing.availability_check import run_availability_check
from src.indexing.build_val_index import build_canonical_gold_urls, build_val_sqlite_index


def main() -> None:
    out_dir = ensure_pipeline_dir()
    val_index_summary = build_val_sqlite_index(force=False)
    gold_train = build_canonical_gold_urls("train")
    gold_val = build_canonical_gold_urls("val")
    avail_train = run_availability_check("train")
    avail_val = run_availability_check("val")

    report = {
        "val_index": val_index_summary,
        "gold_urls": {"train": gold_train, "val": gold_val},
        "stage1_availability": {"train": avail_train, "val": avail_val},
    }
    report_path = out_dir / "phase1_summary.json"
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nPhase 1 completed successfully. Summary saved to: {report_path}")


if __name__ == "__main__":
    main()
