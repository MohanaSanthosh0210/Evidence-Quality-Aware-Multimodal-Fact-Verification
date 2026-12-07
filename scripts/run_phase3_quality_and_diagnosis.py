"""Phase 3 Runner: Stage 3 Quality Assessment, Stage 4 Issue Diagnosis, Stage 5 Aggregation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ensure_pipeline_dir
from src.quality.aggregator import run_quality_and_diagnosis_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 3 Evidence Quality & Diagnosis.")
    parser.add_argument("--splits", nargs="+", default=["val", "train"], choices=["val", "train"])
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    pipe_dir = ensure_pipeline_dir()
    results = {}
    for split in args.splits:
        hybrid_jsonl = pipe_dir / "retrieval" / f"hybrid_{split}_top10.jsonl"
        if not hybrid_jsonl.exists():
            raise FileNotFoundError(f"Missing Phase 2 hybrid retrieval output: {hybrid_jsonl}")
        results[split] = run_quality_and_diagnosis_pipeline(split=split, hybrid_jsonl=hybrid_jsonl, force=args.force)

    out_path = pipe_dir / "phase3_summary.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nPhase 3 completed. Summary saved to: {out_path}")


if __name__ == "__main__":
    main()
