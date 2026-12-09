"""Stage 7: Uncertainty-Aware Decision (Temperature Calibration + Confidence + Selective Abstention)."""

from __future__ import annotations

import math

import numpy as np
import torch

from src.config import ID_TO_LABEL
from src.verification.verifier import compute_macro_f1


def softmax_np(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = logits / max(temperature, 1e-4)
    shifted = scaled - np.max(scaled, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


def fit_temperature(oof_logits: np.ndarray, y_true: np.ndarray) -> float:
    """Fit scalar temperature T > 0 on OOF train logits to minimize negative log-likelihood."""
    logits_t = torch.tensor(oof_logits, dtype=torch.float32)
    targets_t = torch.tensor(y_true, dtype=torch.long)
    log_temp = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.LBFGS([log_temp], lr=0.05, max_iter=60)

    def closure():
        opt.zero_grad()
        temp = torch.exp(log_temp).clamp(0.2, 5.0)
        loss = torch.nn.functional.cross_entropy(logits_t / temp, targets_t)
        loss.backward()
        return loss

    opt.step(closure)
    return float(torch.exp(log_temp).clamp(0.2, 5.0).item())


def compute_brier_score(y_true: np.ndarray, probs: np.ndarray, num_classes: int = 4) -> float:
    """Compute multi-class Brier score (Eq. 7.1 of Phase I Report)."""
    if len(y_true) == 0:
        return 0.0
    one_hot = np.eye(num_classes, dtype=np.float64)[y_true]
    diff = probs.astype(np.float64) - one_hot
    return round(float(np.mean(np.sum(diff * diff, axis=1))), 6)


def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> dict:
    """Compute Expected Calibration Error (ECE) over uniform confidence bins."""
    if len(y_true) == 0:
        return {"ece": 0.0, "n_bins": n_bins, "bins": []}
    confidences = np.max(probs, axis=-1)
    preds = np.argmax(probs, axis=-1)
    accuracies = (preds == y_true).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bin_details: list[dict] = []
    n_total = len(y_true)
    for b_idx in range(n_bins):
        lo, hi = float(bin_edges[b_idx]), float(bin_edges[b_idx + 1])
        if b_idx == n_bins - 1:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences >= lo) & (confidences < hi)
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        avg_conf = float(np.mean(confidences[mask]))
        avg_acc = float(np.mean(accuracies[mask]))
        ece += (cnt / n_total) * abs(avg_acc - avg_conf)
        bin_details.append({
            "bin": f"[{lo:.1f}, {hi:.1f}]",
            "count": cnt,
            "avg_confidence": round(avg_conf, 4),
            "avg_accuracy": round(avg_acc, 4),
        })
    return {"ece": round(float(ece), 6), "n_bins": n_bins, "bins": bin_details}


def estimate_confidence(
    probs: np.ndarray,
    mean_quality_weights: np.ndarray,
    missing_sevs: np.ndarray,
    insufficient_sevs: np.ndarray,
) -> np.ndarray:
    """Combine calibrated probability, normalized entropy, and evidence-quality reliability."""
    max_p = np.max(probs, axis=-1)
    eps = 1e-9
    entropy = -np.sum(probs * np.log(np.clip(probs, eps, 1.0)), axis=-1)
    norm_entropy_conf = 1.0 - (entropy / math.log(probs.shape[-1]))

    # Evidence reliability penalty when evidence is missing or severely insufficient
    ev_reliability = np.clip(
        0.55 + 0.45 * mean_quality_weights - 0.35 * missing_sevs - 0.15 * insufficient_sevs,
        0.15,
        1.0,
    )
    confidence = (0.60 * max_p + 0.25 * norm_entropy_conf + 0.15 * ev_reliability)
    return np.clip(confidence, 0.0, 1.0)


def compute_risk_coverage_curve(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    confidence: np.ndarray,
    thresholds: list[float] | None = None,
) -> dict:
    """Evaluate selective accuracy, Macro-F1, coverage, and AURC across tau thresholds."""
    if thresholds is None:
        thresholds = [round(0.30 + 0.05 * i, 2) for i in range(14)]  # 0.30 .. 0.95

    curve: list[dict] = []
    n_total = len(y_true)
    for tau in thresholds:
        mask = confidence >= tau
        n_acc = int(np.sum(mask))
        coverage = n_acc / max(n_total, 1)
        if n_acc == 0:
            continue
        sel_acc = float(np.mean(y_true[mask] == y_pred[mask]))
        sel_mf1, _ = compute_macro_f1(y_true[mask], y_pred[mask], num_classes=4)
        risk = 1.0 - sel_acc
        curve.append({
            "tau": tau,
            "accepted": n_acc,
            "abstained": n_total - n_acc,
            "coverage": round(coverage, 4),
            "selective_accuracy": round(sel_acc, 6),
            "selective_macro_f1": round(sel_mf1, 6),
            "risk": round(risk, 6),
        })

    # Compute AURC sorted by increasing coverage
    sorted_pts = sorted(curve, key=lambda r: r["coverage"])
    aurc = 0.0
    if len(sorted_pts) >= 2:
        for i in range(1, len(sorted_pts)):
            dc = sorted_pts[i]["coverage"] - sorted_pts[i - 1]["coverage"]
            aurc += 0.5 * (sorted_pts[i]["risk"] + sorted_pts[i - 1]["risk"]) * dc

    # Select tau* giving best selective accuracy + macro_f1 tradeoff with coverage >= 0.70
    feasible = [p for p in curve if p["coverage"] >= 0.70] or curve
    best_pt = max(feasible, key=lambda p: 0.5 * p["selective_macro_f1"] + 0.5 * p["selective_accuracy"]) if feasible else None

    return {
        "curve": curve,
        "aurc": round(aurc, 6),
        "recommended_tau": best_pt["tau"] if best_pt else 0.5,
        "recommended_point": best_pt,
    }


def apply_abstention_decisions(
    claim_ids: np.ndarray,
    y_true: np.ndarray,
    probs: np.ndarray,
    confidence: np.ndarray,
    tau: float,
    meta: list[dict],
) -> list[dict]:
    """Produce final Stage 7 per-claim verification or abstention outputs."""
    rows: list[dict] = []
    preds = np.argmax(probs, axis=-1)
    for i in range(len(claim_ids)):
        conf = float(confidence[i])
        pred_id = int(preds[i])
        abstain = conf < tau
        rows.append({
            "claim_id": int(claim_ids[i]),
            "true_label": ID_TO_LABEL[int(y_true[i])],
            "predicted_label": ID_TO_LABEL[pred_id],
            "final_decision": "Abstention (Withhold Prediction)" if abstain else ID_TO_LABEL[pred_id],
            "abstained": int(abstain),
            "confidence": round(conf, 6),
            "prob_refuted": round(float(probs[i, 0]), 6),
            "prob_supported": round(float(probs[i, 1]), 6),
            "prob_nei": round(float(probs[i, 2]), 6),
            "prob_conflicting": round(float(probs[i, 3]), 6),
            "correct_if_predicted": int(pred_id == int(y_true[i])),
            "active_issues": meta[i].get("active_issues", ""),
            "mean_quality_weight": round(float(meta[i].get("mean_quality_weight", 0.0)), 6),
        })
    return rows
