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
    phase2_summary_path = pipe_dir / "phase2_summary.json"
    phase2_summary = {}
    if phase2_summary_path.is_file():
        with phase2_summary_path.open("r", encoding="utf-8") as file:
            phase2_summary = json.load(file)

    for split in args.splits:
        hybrid_jsonl = pipe_dir / "retrieval" / f"hybrid_{split}_top10.jsonl"
        if not hybrid_jsonl.exists():
            raise FileNotFoundError(f"Missing Phase 2 hybrid retrieval output: {hybrid_jsonl}")
        siglip_summary = (
            phase2_summary.get(split, {}).get("siglip_image_related")
        )
        siglip_image_related_csv = None
        if siglip_summary is not None:
            if not siglip_summary.get("completed"):
                raise ValueError(f"SigLIP image-related retrieval is incomplete for {split}.")
            siglip_image_related_csv = Path(siglip_summary["output_csv"])
            if not siglip_image_related_csv.is_file():
                raise FileNotFoundError(siglip_image_related_csv)
        results[split] = run_quality_and_diagnosis_pipeline(
            split=split,
            hybrid_jsonl=hybrid_jsonl,
            force=args.force,
            siglip_image_related_csv=siglip_image_related_csv,
        )

    out_path = pipe_dir / "phase3_summary.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nPhase 3 completed. Summary saved to: {out_path}")


if __name__ == "__main__":
    main()
