"""Phase 2 Runner: BM25, Dense, Visual CLIP Retrieval, Hybrid RRF + Reranking & Evaluation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ensure_pipeline_dir
from src.retrieval.bm25_text import run_bm25_retrieval
from src.retrieval.dense_text import run_dense_retrieval
from src.retrieval.hybrid_rerank import run_hybrid_rerank
from src.retrieval.visual_retrieval import run_visual_retrieval


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 2 Multimodal Evidence Retrieval.")
    parser.add_argument("--splits", nargs="+", default=["val", "train"], choices=["val", "train"])
    parser.add_argument("--skip-visual", action="store_true", help="Skip CLIP visual encoding step.")
    parser.add_argument("--max-visual-per-claim", type=int, default=None, help="Optional cap per claim for CPU speed.")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    out_dir = ensure_pipeline_dir()
    results: dict = {}

    for split in args.splits:
        bm25_sum = run_bm25_retrieval(split, top_k=30, include_metadata_in_query=True, force=args.force)
        dense_sum = run_dense_retrieval(split, top_k=30, force=args.force)
        hybrid_sum = run_hybrid_rerank(
            split=split,
            bm25_jsonl=Path(bm25_sum["output_jsonl"]),
            dense_csv=Path(dense_sum["output_csv"]),
            top_k_rerank_pool=30,
            top_k_out=10,
            force=args.force,
        )
        vis_sum = None
        if not args.skip_visual:
            vis_sum = run_visual_retrieval(
                split=split,
                top_k=10,
                max_evidence_images_per_claim=args.max_visual_per_claim,
                force=args.force,
            )
        results[split] = {
            "bm25": bm25_sum,
            "dense": dense_sum,
            "hybrid": hybrid_sum,
            "visual": vis_sum,
        }

    summary_path = out_dir / "phase2_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nPhase 2 completed. Summary saved to: {summary_path}")


if __name__ == "__main__":
    main()
