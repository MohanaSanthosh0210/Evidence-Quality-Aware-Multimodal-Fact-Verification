"""Stage 8 (Feedback & Evaluation): Confusion Matrix, Selective Prediction & Error Analysis."""

from __future__ import annotations

import csv
from collections import Counter

import numpy as np

from src.config import ID_TO_LABEL, LABELS


def build_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, dict[str, int]]:
    """Build nested confusion matrix dict[true_label][pred_label] = count."""
    matrix: dict[str, dict[str, int]] = {lbl: {p: 0 for p in LABELS} for lbl in LABELS}
    for yt, yp in zip(y_true, y_pred):
        matrix[ID_TO_LABEL[int(yt)]][ID_TO_LABEL[int(yp)]] += 1
    return matrix


def summarize_errors_by_issue(val_predictions_csv) -> list[dict]:
    """Break down verification accuracy and abstention rate by Stage 4 active issues."""
    stats: dict[str, Counter] = {}
    with open(val_predictions_csv, "r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            issues = [i for i in (row.get("active_issues") or "").split("|") if i]
            if not issues:
                issues = ["No_Issue_Flagged"]
            abstained = int(row["abstained"])
            correct = int(row["correct_if_predicted"])
            for iss in issues:
                c = stats.setdefault(iss, Counter())
                c["total"] += 1
                c["abstained"] += abstained
                c["correct_all"] += correct
                if not abstained:
                    c["accepted"] += 1
                    c["correct_accepted"] += correct

    rows: list[dict] = []
    for iss, c in sorted(stats.items()):
        rows.append({
            "issue_category": iss,
            "total_claims": c["total"],
            "accepted": c["accepted"],
            "abstained": c["abstained"],
            "abstention_rate": round(c["abstained"] / max(c["total"], 1), 4),
            "full_accuracy": round(c["correct_all"] / max(c["total"], 1), 4),
            "selective_accuracy": round(c["correct_accepted"] / max(c["accepted"], 1), 4) if c["accepted"] > 0 else None,
        })
    return rows
