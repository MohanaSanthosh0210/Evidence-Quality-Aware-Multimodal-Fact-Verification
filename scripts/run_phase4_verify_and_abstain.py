"""Phase 4 Runner: Train 4-Class Multimodal Verifier & Stage 7 Uncertainty Abstention."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ensure_pipeline_dir
from src.evaluation.base_paper_metrics import (
    evaluate_base_paper_metrics,
    write_base_paper_comparison,
)
from src.verification.features import build_split_features
from src.verification.justification import build_split_justifications
from src.verification.uncertainty import (
    apply_abstention_decisions,
    compute_brier_score,
    compute_ece,
    compute_risk_coverage_curve,
    estimate_confidence,
    fit_temperature,
    softmax_np,
)
from src.verification.verifier import compute_macro_f1, train_and_predict_verifier


def main() -> None:
    pipe_dir = ensure_pipeline_dir()
    out_dir = pipe_dir / "verification"
    out_dir.mkdir(parents=True, exist_ok=True)

    train_data = build_split_features("train")
    val_data = build_split_features("val")

    res = train_and_predict_verifier(
        X_train=train_data["X"],
        y_train=train_data["y"],
        X_val=val_data["X"],
        feature_indices=None,
        n_splits=5,
        class_weight_power=0.65,
        seed=42,
    )

    _, train_oof_metrics = compute_macro_f1(train_data["y"], res["oof_preds"])
    _, val_full_metrics = compute_macro_f1(val_data["y"], res["val_preds"])

    # Stage 7 Calibration + Brier/ECE + Confidence + Selective Abstention
    raw_val_probs = softmax_np(res["val_logits"], temperature=1.0)
    val_brier_uncal = compute_brier_score(val_data["y"], raw_val_probs)
    val_ece_uncal = compute_ece(val_data["y"], raw_val_probs, n_bins=10)

    temperature = fit_temperature(res["oof_logits"], train_data["y"])
    oof_probs = softmax_np(res["oof_logits"], temperature=temperature)
    val_probs = softmax_np(res["val_logits"], temperature=temperature)

    val_brier_cal = compute_brier_score(val_data["y"], val_probs)
    val_ece_cal = compute_ece(val_data["y"], val_probs, n_bins=10)

    tr_q = np.asarray([m["mean_quality_weight"] for m in train_data["meta"]], dtype=np.float32)
    tr_miss = np.asarray([m["issue_missing_sev"] for m in train_data["meta"]], dtype=np.float32)
    tr_insuf = np.asarray([m["issue_insufficient_sev"] for m in train_data["meta"]], dtype=np.float32)
    tr_conf = estimate_confidence(oof_probs, tr_q, tr_miss, tr_insuf)

    va_q = np.asarray([m["mean_quality_weight"] for m in val_data["meta"]], dtype=np.float32)
    va_miss = np.asarray([m["issue_missing_sev"] for m in val_data["meta"]], dtype=np.float32)
    va_insuf = np.asarray([m["issue_insufficient_sev"] for m in val_data["meta"]], dtype=np.float32)
    va_conf = estimate_confidence(val_probs, va_q, va_miss, va_insuf)

    oof_rc = compute_risk_coverage_curve(train_data["y"], res["oof_preds"], tr_conf)
    tau = float(oof_rc["recommended_tau"])
    val_rc = compute_risk_coverage_curve(val_data["y"], res["val_preds"], va_conf)

    val_decisions = apply_abstention_decisions(
        claim_ids=val_data["claim_ids"],
        y_true=val_data["y"],
        probs=val_probs,
        confidence=va_conf,
        tau=tau,
        meta=val_data["meta"],
    )

    # Stage 6b: Evidence- and Quality-Grounded Justification Generation
    val_justifications = build_split_justifications("val", val_decisions)
    for row in val_decisions:
        row["generated_justification"] = val_justifications.get(int(row["claim_id"]), "")

    pred_csv = out_dir / "stage6_7_val_predictions.csv"
    with pred_csv.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(val_decisions[0].keys()))
        writer.writeheader()
        writer.writerows(val_decisions)

    # Base Paper (Tsoneva et al., FEVER 2026) Metrics on Val
    bp_eval = evaluate_base_paper_metrics("val", val_decisions, val_justifications, evidence_threshold=0.3)
    bp_comp_csv = write_base_paper_comparison(bp_eval["summary"], val_full_metrics["macro_f1"])

    summary = {
        "temperature": round(temperature, 6),
        "recommended_tau": tau,
        "train_oof_metrics": train_oof_metrics,
        "val_full_coverage_metrics": val_full_metrics,
        "calibration": {
            "val_brier_uncalibrated": val_brier_uncal,
            "val_brier_calibrated": val_brier_cal,
            "val_ece_uncalibrated": val_ece_uncal["ece"],
            "val_ece_calibrated": val_ece_cal["ece"],
            "ece_bins_calibrated": val_ece_cal["bins"],
        },
        "train_oof_risk_coverage": oof_rc,
        "val_risk_coverage": val_rc,
        "base_paper_metrics_val": bp_eval["summary"],
        "base_paper_comparison_csv": str(bp_comp_csv),
        "val_predictions_csv": str(pred_csv),
    }
    summary_path = out_dir / "phase4_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    bp = bp_eval["summary"]
    print(f"[Stage 6] Train OOF Macro-F1={train_oof_metrics['macro_f1']:.4f}, Acc={train_oof_metrics['accuracy']:.4f}")
    print(f"[Stage 6] Val Full  Macro-F1={val_full_metrics['macro_f1']:.4f}, Acc={val_full_metrics['accuracy']:.4f}")
    print(f"[Stage 7] Temp={temperature:.3f}, tau*={tau:.2f}, Val Brier={val_brier_cal:.4f}, Val ECE={val_ece_cal['ece']:.4f}, AURC={val_rc['aurc']:.4f}")
    print(
        f"[BasePaper Val] Q-Score={bp['question_score']:.4f}, Ev-Score={bp['evidence_score']:.4f}, "
        f"Cond-Acc(lambda=0.3)={bp['conditional_verdict_accuracy']:.4f}, Just-Score={bp['justification_score']:.4f}"
    )
    print(f"Phase 4 completed. Summary saved to: {summary_path}")


if __name__ == "__main__":
    main()
