"""Phase 2 Runner: BM25, Dense, Visual SigLIP Retrieval, Hybrid RRF + Reranking & Evaluation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ensure_pipeline_dir
from src.quality.question_decomposer import run_claim_decomposition
from src.retrieval.bm25_text import run_bm25_retrieval
from src.retrieval.dense_text import run_dense_retrieval
from src.retrieval.hybrid_rerank import run_hybrid_rerank
from src.retrieval.siglip_image_related import run_siglip_image_related_retrieval
from src.retrieval.visual_retrieval import SigLIPEncoder, run_visual_retrieval


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 2 Multimodal Evidence Retrieval.")
    parser.add_argument("--splits", nargs="+", default=["val", "train"], choices=["val", "train"])
    parser.add_argument(
        "--skip-visual",
        action="store_true",
        help="Skip SigLIP visual and image-related-text retrieval.",
    )
    parser.add_argument(
        "--max-visual-per-claim",
        type=int,
        default=8,
        help="Cap SigLIP image encoding per claim after dHash pre-ranking (0 = encode all).",
    )
    parser.add_argument(
        "--dense-prefilter-n",
        type=int,
        default=150,
        help="Two-stage BM25->Dense candidate cap on Val when full Val memmap isn't built (0 = full memmap).",
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    max_vis = None if args.max_visual_per_claim <= 0 else args.max_visual_per_claim
    prefilter_n = None if args.dense_prefilter_n <= 0 else args.dense_prefilter_n

    siglip_encoder = None
    if not args.skip_visual:
        siglip_encoder = SigLIPEncoder()
        if not siglip_encoder.available:
            raise RuntimeError(
                "SigLIP weights are required for image retrieval. Download "
                "'google/siglip-base-patch16-384' or rerun with --skip-visual."
            )

    out_dir = ensure_pipeline_dir()
    results: dict = {}

    for split in args.splits:
        decomp_sum = run_claim_decomposition(split, force=args.force)
        bm25_sum = run_bm25_retrieval(split, top_k=30, include_metadata_in_query=True, force=args.force)
        dense_sum = run_dense_retrieval(
            split,
            top_k=30,
            force=args.force,
            prefilter_top_n=prefilter_n,
            bm25_jsonl=Path(bm25_sum["output_jsonl"]),
        )
        siglip_sum = None
        vis_sum = None
        if siglip_encoder is not None:
            siglip_sum = run_siglip_image_related_retrieval(
                split=split,
                encoder=siglip_encoder,
                force=args.force,
            )
            vis_sum = run_visual_retrieval(
                split=split,
                top_k=10,
                max_evidence_images_per_claim=max_vis,
                force=args.force,
                encoder=siglip_encoder,
            )
        hybrid_sum = run_hybrid_rerank(
            split=split,
            bm25_jsonl=Path(bm25_sum["output_jsonl"]),
            dense_csv=Path(dense_sum["output_csv"]),
            top_k_rerank_pool=30,
            top_k_out=10,
            force=args.force,
        )
        results[split] = {
            "decomposition": decomp_sum,
            "bm25": bm25_sum,
            "dense": dense_sum,
            "hybrid": hybrid_sum,
            "siglip_image_related": siglip_sum,
            "visual": vis_sum,
        }

    summary_path = out_dir / "phase2_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nPhase 2 completed. Summary saved to: {summary_path}")


if __name__ == "__main__":
    main()
