"""Dissertation Ablation Suite comparing incrementally enabled pipeline stages."""

from __future__ import annotations

import csv
import json

import numpy as np

from src.config import ensure_pipeline_dir
from src.evaluation.eval_verification import build_confusion_matrix, summarize_errors_by_issue
from src.evaluation.robustness_and_stats import (
    bootstrap_ci,
    paired_bootstrap_test,
    run_controlled_robustness_suite,
)
from src.verification.features import build_split_features, get_feature_indices
from src.verification.uncertainty import (
    compute_brier_score,
    compute_ece,
    compute_risk_coverage_curve,
    estimate_confidence,
    fit_temperature,
    softmax_np,
)
from src.verification.verifier import compute_macro_f1, train_and_predict_verifier

ABLATION_CONFIGS = [
    ("1_Baseline_Retrieval_NLI_Only", ["retrieval_nli"]),
    ("2_Plus_Availability", ["retrieval_nli", "availability"]),
    ("3_Plus_Visual_CrossModal", ["retrieval_nli", "availability", "visual_cross_modal"]),
    ("4_Plus_Evidence_Quality", ["retrieval_nli", "availability", "visual_cross_modal", "quality_assessment"]),
    ("5_Full_Quality_Plus_Diagnosis", ["retrieval_nli", "availability", "visual_cross_modal", "quality_assessment", "issue_diagnosis"]),
]


def run_ablation_suite() -> dict:
    """Train and evaluate all 5 ablation configurations on Train (OOF) and Val."""
    pipe_dir = ensure_pipeline_dir()
    eval_dir = pipe_dir / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)

    train_data = build_split_features("train")
    val_data = build_split_features("val")

    tr_q = np.asarray([m["mean_quality_weight"] for m in train_data["meta"]], dtype=np.float32)
    tr_miss = np.asarray([m["issue_missing_sev"] for m in train_data["meta"]], dtype=np.float32)
    tr_insuf = np.asarray([m["issue_insufficient_sev"] for m in train_data["meta"]], dtype=np.float32)

    va_q = np.asarray([m["mean_quality_weight"] for m in val_data["meta"]], dtype=np.float32)
    va_miss = np.asarray([m["issue_missing_sev"] for m in val_data["meta"]], dtype=np.float32)
    va_insuf = np.asarray([m["issue_insufficient_sev"] for m in val_data["meta"]], dtype=np.float32)

    summary_rows: list[dict] = []
    detailed: dict = {}
    val_correct_by_ablation: dict[str, np.ndarray] = {}
    full_temp = 1.0
    full_tau = 0.5

    for name, groups in ABLATION_CONFIGS:
        idx = get_feature_indices(groups)
        res = train_and_predict_verifier(
            X_train=train_data["X"],
            y_train=train_data["y"],
            X_val=val_data["X"],
            feature_indices=idx,
            n_splits=5,
            class_weight_power=0.65,
            seed=42,
        )
        _, tr_m = compute_macro_f1(train_data["y"], res["oof_preds"])
        _, va_m = compute_macro_f1(val_data["y"], res["val_preds"])

        temp = fit_temperature(res["oof_logits"], train_data["y"])
        va_probs = softmax_np(res["val_logits"], temperature=temp)
        va_brier = compute_brier_score(val_data["y"], va_probs)
        va_ece = compute_ece(val_data["y"], va_probs, n_bins=10)["ece"]
        va_conf = estimate_confidence(va_probs, va_q, va_miss, va_insuf)
        va_rc = compute_risk_coverage_curve(val_data["y"], res["val_preds"], va_conf)

        val_correct_by_ablation[name] = (res["val_preds"] == val_data["y"]).astype(np.float64)
        if name == "5_Full_Quality_Plus_Diagnosis":
            full_temp = temp
            full_tau = float(va_rc["recommended_tau"])

        rec_pt = va_rc.get("recommended_point") or {}
        summary_rows.append({
            "ablation": name,
            "num_features": len(idx),
            "train_oof_macro_f1": tr_m["macro_f1"],
            "train_oof_accuracy": tr_m["accuracy"],
            "val_macro_f1": va_m["macro_f1"],
            "val_accuracy": va_m["accuracy"],
            "val_brier": va_brier,
            "val_ece": va_ece,
            "val_aurc": va_rc["aurc"],
            "val_tau_star": va_rc["recommended_tau"],
            "val_selective_acc": rec_pt.get("selective_accuracy"),
            "val_selective_macro_f1": rec_pt.get("selective_macro_f1"),
            "val_selective_coverage": rec_pt.get("coverage"),
        })
        detailed[name] = {
            "feature_groups": groups,
            "train_oof": tr_m,
            "val": va_m,
            "val_brier": va_brier,
            "val_ece": va_ece,
            "val_confusion_matrix": build_confusion_matrix(val_data["y"], res["val_preds"]),
            "val_risk_coverage": va_rc,
        }

    csv_path = eval_dir / "ablation_comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    pred_csv = pipe_dir / "verification" / "stage6_7_val_predictions.csv"
    issue_breakdown = summarize_errors_by_issue(pred_csv) if pred_csv.exists() else []
    if issue_breakdown:
        err_csv = eval_dir / "error_analysis_by_issue.csv"
        with err_csv.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(issue_breakdown[0].keys()))
            writer.writeheader()
            writer.writerows(issue_breakdown)

    # Statistical validation (Sec 7.10): 95% bootstrap CIs + paired baseline vs full test
    base_key = "1_Baseline_Retrieval_NLI_Only"
    full_key = "5_Full_Quality_Plus_Diagnosis"
    stats_summary = {
        "baseline_val_acc_ci95": bootstrap_ci(val_correct_by_ablation[base_key]),
        "full_val_acc_ci95": bootstrap_ci(val_correct_by_ablation[full_key]),
        "paired_baseline_vs_full": paired_bootstrap_test(
            val_correct_by_ablation[base_key],
            val_correct_by_ablation[full_key],
        ),
    }

    # Controlled evidence-degradation robustness suite (Sec 7.9)
    robustness_rows = run_controlled_robustness_suite(
        X_train=train_data["X"],
        y_train=train_data["y"],
        X_val=val_data["X"],
        y_val=val_data["y"],
        val_meta=val_data["meta"],
        temperature=full_temp,
        tau=full_tau,
        seed=42,
    )

    report = {
        "ablations": summary_rows,
        "detailed": detailed,
        "error_analysis_by_issue": issue_breakdown,
        "statistical_validation": stats_summary,
        "robustness_degradation": robustness_rows,
    }
    json_path = eval_dir / "ablation_report.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report
