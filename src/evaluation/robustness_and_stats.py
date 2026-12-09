"""Phase I Report Sec 7.9 & 7.10: Controlled Robustness Tests & Bootstrap Statistical Validation."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from src.config import LABELS, ensure_pipeline_dir
from src.verification.features import ALL_FEATURE_NAMES
from src.verification.uncertainty import estimate_confidence, softmax_np
from src.verification.verifier import compute_macro_f1, train_and_predict_verifier


def bootstrap_ci(
    values: np.ndarray,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict:
    """Compute 95% nonparametric bootstrap confidence interval."""
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) == 0:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    rng = np.random.default_rng(seed)
    n = len(arr)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = arr[idx].mean(axis=1)
    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    return {"mean": round(float(arr.mean()), 6), "ci_low": round(lo, 6), "ci_high": round(hi, 6)}


def paired_bootstrap_test(
    baseline_correct: np.ndarray,
    full_correct: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict:
    """Two-sided paired bootstrap test comparing Full vs. Baseline per-claim accuracy."""
    b = np.asarray(baseline_correct, dtype=np.float64)
    f = np.asarray(full_correct, dtype=np.float64)
    diff = f - b
    obs_diff = float(diff.mean())
    rng = np.random.default_rng(seed)
    n = len(diff)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_diffs = diff[idx].mean(axis=1)
    # Center under null hypothesis
    centered = boot_diffs - obs_diff
    p_val = float(np.mean(np.abs(centered) >= abs(obs_diff)))
    return {
        "baseline_mean": round(float(b.mean()), 6),
        "full_mean": round(float(f.mean()), 6),
        "observed_diff": round(obs_diff, 6),
        "p_value_two_sided": round(p_val, 6),
    }


def _col_idx(name: str) -> int:
    return ALL_FEATURE_NAMES.index(name)


def run_controlled_robustness_suite(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    val_meta: list[dict],
    temperature: float,
    tau: float,
    seed: int = 42,
) -> list[dict]:
    """Evaluate verifier & abstention stability under 4 controlled evidence degradations (Sec 7.9)."""
    res = train_and_predict_verifier(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        feature_indices=None,
        n_splits=5,
        class_weight_power=0.65,
        seed=seed,
    )

    scenarios: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    base_q = np.asarray([m["mean_quality_weight"] for m in val_meta], dtype=np.float32)
    base_miss = np.asarray([m["issue_missing_sev"] for m in val_meta], dtype=np.float32)
    base_insuf = np.asarray([m["issue_insufficient_sev"] for m in val_meta], dtype=np.float32)

    scenarios.append(("1_Clean_Val", X_val.copy(), base_q, base_miss, base_insuf))

    # Scenario 2: Missing evidence perturbation
    X_miss = X_val.copy()
    for name in (
        "max_nli_entail", "max_nli_contra", "top1_nli_entail", "top1_nli_contra",
        "mean_raw_nli_entail", "mean_raw_nli_contra", "raw_entail_minus_contra",
        "weighted_nli_entail", "weighted_nli_contra", "weighted_entail_minus_contra",
        "mean_q_rel", "max_q_rel", "min_q_rel", "mean_q_suf", "max_q_suf",
        "mean_quality_weight", "max_quality_weight", "num_selected",
    ):
        X_miss[:, _col_idx(name)] = 0.0
    for name in ("max_nli_neutral", "top1_nli_neutral", "mean_raw_nli_neutral"):
        X_miss[:, _col_idx(name)] = 1.0
    X_miss[:, _col_idx("issue_missing_sev")] = 1.0
    X_miss[:, _col_idx("flag_missing")] = 1.0
    X_miss[:, _col_idx("issue_insufficient_sev")] = 1.0
    X_miss[:, _col_idx("flag_insufficient")] = 1.0
    scenarios.append((
        "2_Missing_Evidence",
        X_miss,
        np.zeros_like(base_q),
        np.ones_like(base_miss),
        np.ones_like(base_insuf),
    ))

    # Scenario 3: Irrelevant / low-credibility evidence perturbation
    X_irr = X_val.copy()
    for name in ("mean_q_rel", "max_q_rel", "min_q_rel", "mean_q_cred", "max_q_cred", "mean_quality_weight"):
        X_irr[:, _col_idx(name)] = 0.15
    X_irr[:, _col_idx("high_trust_fraction")] = 0.0
    X_irr[:, _col_idx("social_ugc_fraction")] = 1.0
    X_irr[:, _col_idx("issue_irrelevant_sev")] = 0.90
    X_irr[:, _col_idx("flag_irrelevant")] = 1.0
    X_irr[:, _col_idx("issue_insufficient_sev")] = 0.85
    X_irr[:, _col_idx("flag_insufficient")] = 1.0
    scenarios.append((
        "3_Irrelevant_LowCred_Evidence",
        X_irr,
        np.full_like(base_q, 0.15),
        base_miss,
        np.full_like(base_insuf, 0.85),
    ))

    # Scenario 4: Contradictory evidence perturbation
    X_con = X_val.copy()
    X_con[:, _col_idx("max_nli_entail")] = 0.85
    X_con[:, _col_idx("max_nli_contra")] = 0.85
    X_con[:, _col_idx("stance_polarity_std")] = 0.70
    X_con[:, _col_idx("issue_contradictory_sev")] = 0.85
    X_con[:, _col_idx("flag_contradictory")] = 1.0
    scenarios.append(("4_Contradictory_Evidence", X_con, base_q, base_miss, base_insuf))

    # Scenario 5: Out-of-context / cross-modal mismatch perturbation
    X_cmm = X_val.copy()
    for name in ("claim_img_text_sim_max", "claim_img_text_sim_mean", "mean_q_cmc", "max_q_cmc"):
        X_cmm[:, _col_idx(name)] = 0.10
    X_cmm[:, _col_idx("issue_out_of_context_sev")] = 0.85
    X_cmm[:, _col_idx("flag_out_of_context")] = 1.0
    X_cmm[:, _col_idx("issue_cross_modal_mismatch_sev")] = 0.85
    X_cmm[:, _col_idx("flag_cross_modal_mismatch")] = 1.0
    scenarios.append(("5_CrossModal_OOC_Mismatch", X_cmm, np.clip(base_q - 0.25, 0.0, 1.0), base_miss, base_insuf))

    # Re-run ensemble predictions for each perturbed X using the trained folds
    from src.verification.verifier import _fit_one_fold, stratified_kfold_indices
    import torch

    splits = stratified_kfold_indices(y_train, n_splits=5, seed=seed)
    fold_models = []
    for f_idx, (tr_idx, va_idx) in enumerate(splits):
        model, mean, std, _ = _fit_one_fold(
            X_train[tr_idx], y_train[tr_idx], X_train[va_idx], y_train[va_idx],
            class_weight_power=0.65, seed=seed + f_idx,
        )
        fold_models.append((model, mean, std))

    rows: list[dict] = []
    for name, X_sc, q_sc, miss_sc, insuf_sc in scenarios:
        logits_folds = []
        for model, mean, std in fold_models:
            Xt = torch.tensor((X_sc - mean) / std, dtype=torch.float32)
            with torch.no_grad():
                logits_folds.append(model(Xt).numpy())
        logits = np.mean(logits_folds, axis=0)
        probs = softmax_np(logits, temperature=temperature)
        preds = np.argmax(probs, axis=-1)
        conf = estimate_confidence(probs, q_sc, miss_sc, insuf_sc)

        mf1, m = compute_macro_f1(y_val, preds, num_classes=len(LABELS))
        abstain_mask = conf < tau
        accept_mask = ~abstain_mask
        sel_acc = float(np.mean(y_val[accept_mask] == preds[accept_mask])) if np.any(accept_mask) else None
        nei_rate = float(np.mean(preds == LABELS.index("Not Enough Evidence")))
        con_rate = float(np.mean(preds == LABELS.index("Conflicting Evidence/Cherrypicking")))

        rows.append({
            "scenario": name,
            "full_accuracy": m["accuracy"],
            "full_macro_f1": mf1,
            "mean_confidence": round(float(np.mean(conf)), 4),
            "abstention_rate": round(float(np.mean(abstain_mask)), 4),
            "coverage": round(float(np.mean(accept_mask)), 4),
            "selective_accuracy": round(sel_acc, 4) if sel_acc is not None else None,
            "pred_nei_rate": round(nei_rate, 4),
            "pred_conflicting_rate": round(con_rate, 4),
        })

    eval_dir = ensure_pipeline_dir() / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)
    out_csv = eval_dir / "robustness_degradation_results.csv"
    with out_csv.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return rows
