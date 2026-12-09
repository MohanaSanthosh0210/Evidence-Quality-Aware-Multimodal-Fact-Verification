"""Phase 5 Runner: Retrieval Evaluation + Verification Ablations & Error Analysis."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ensure_pipeline_dir
from src.evaluation.ablations import run_ablation_suite
from src.evaluation.eval_retrieval import evaluate_retrieval_file


def main() -> None:
    pipe_dir = ensure_pipeline_dir()
    eval_dir = pipe_dir / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)
    ret_dir = pipe_dir / "retrieval"

    retrieval_rows: list[dict] = []
    candidates = [
        ("BM25", "train", ret_dir / "bm25_train_enriched_top30.jsonl"),
        ("Dense", "train", ret_dir / "dense_train_top30.csv"),
        ("Hybrid_Rerank", "train", ret_dir / "hybrid_train_top10.jsonl"),
        ("BM25", "val", ret_dir / "bm25_val_enriched_top30.jsonl"),
        ("Dense", "val", ret_dir / "dense_val_top30.csv"),
        ("Hybrid_Rerank", "val", ret_dir / "hybrid_val_top10.jsonl"),
    ]
    for method, split, path in candidates:
        if not path.exists():
            continue
        m = evaluate_retrieval_file(method, split, path)
        retrieval_rows.append({
            "method": method,
            "split": split,
            "gold_claims": m["gold_claims"],
            "MRR": m["MRR"],
            "Hit@1": m["cutoffs"]["top_1"]["hit_rate"],
            "Hit@5": m["cutoffs"]["top_5"]["hit_rate"],
            "Hit@10": m["cutoffs"]["top_10"]["hit_rate"],
            "MacroRecall@10": m["cutoffs"]["top_10"]["macro_recall"],
            "MicroRecall@10": m["cutoffs"]["top_10"]["micro_recall"],
        })

    if retrieval_rows:
        ret_csv = eval_dir / "retrieval_comparison_train_val.csv"
        with ret_csv.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(retrieval_rows[0].keys()))
            writer.writeheader()
            writer.writerows(retrieval_rows)
        print(f"Saved retrieval comparison -> {ret_csv}")

    ablation_report = run_ablation_suite()
    print("\n=== ABLATION SUMMARY (VAL) ===")
    for row in ablation_report["ablations"]:
        print(
            f"{row['ablation']:32s} | Macro-F1={row['val_macro_f1']:.4f} | "
            f"Acc={row['val_accuracy']:.4f} | ECE={row['val_ece']:.4f} | "
            f"Sel-F1={row['val_selective_macro_f1']} | AURC={row['val_aurc']:.4f}"
        )

    print("\n=== CONTROLLED ROBUSTNESS / DEGRADATION SUITE (VAL) ===")
    for row in ablation_report.get("robustness_degradation", []):
        print(
            f"{row['scenario']:30s} | Acc={row['full_accuracy']:.4f} | "
            f"Conf={row['mean_confidence']:.4f} | Abstain={row['abstention_rate']:.4f} | "
            f"Sel-Acc={row['selective_accuracy']}"
        )

    bp_comp_json = eval_dir / "base_paper_comparison.json"
    if bp_comp_json.is_file():
        with bp_comp_json.open("r", encoding="utf-8") as f:
            bp_data = json.load(f)
        print("\n=== BASE PAPER BENCHMARK COMPARISON (AVerImaTeC VAL / DEV) ===")
        for row in bp_data.get("comparison", []):
            print(
                f"{row['system']:52s} | Q={row['question_score']:.4f} | "
                f"Ev={row['evidence_score']:.4f} | CondAcc={row['cond_verdict_accuracy']:.4f} | "
                f"Just={row['justification_score']:.4f}"
            )


if __name__ == "__main__":
    main()
