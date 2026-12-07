"""Stage 6: Imbalance-Aware 4-Class Multimodal Claim Verifier in pure PyTorch + NumPy."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from src.config import ID_TO_LABEL, LABELS


class ResidualTabularVerifier(nn.Module):
    """Compact residual MLP + direct linear skip for calibrated 4-class verification."""

    def __init__(self, in_dim: int, hidden_dim: int = 64, num_classes: int = 4, dropout: float = 0.25):
        super().__init__()
        self.linear_skip = nn.Linear(in_dim, num_classes)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.SiLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden_dim // 2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear_skip(x) + 0.5 * self.net(x)


def compute_macro_f1(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = 4) -> tuple[float, dict]:
    """Compute Macro-F1, Accuracy, and per-class precision/recall/F1 without sklearn."""
    per_class: dict[str, dict] = {}
    f1s: list[float] = []
    for c in range(num_classes):
        tp = int(np.sum((y_true == c) & (y_pred == c)))
        fp = int(np.sum((y_true != c) & (y_pred == c)))
        fn = int(np.sum((y_true == c) & (y_pred != c)))
        support = int(np.sum(y_true == c))
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class[ID_TO_LABEL[c]] = {
            "support": support,
            "precision": round(prec, 6),
            "recall": round(rec, 6),
            "f1": round(f1, 6),
        }
        if support > 0:
            f1s.append(f1)
    acc = float(np.mean(y_true == y_pred)) if len(y_true) > 0 else 0.0
    macro_f1 = float(np.mean(f1s)) if f1s else 0.0
    return round(macro_f1, 6), {"accuracy": round(acc, 6), "macro_f1": round(macro_f1, 6), "per_class": per_class}


def stratified_kfold_indices(y: np.ndarray, n_splits: int = 5, seed: int = 42) -> list[tuple[np.ndarray, np.ndarray]]:
    """Deterministic stratified K-fold splitter implemented in NumPy."""
    rng = np.random.default_rng(seed)
    folds: list[list[int]] = [[] for _ in range(n_splits)]
    for cls in np.unique(y):
        idx = np.where(y == cls)[0]
        rng.shuffle(idx)
        for i, item in enumerate(idx):
            folds[i % n_splits].append(int(item))

    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for k in range(n_splits):
        val_idx = np.asarray(sorted(folds[k]), dtype=np.int64)
        tr_idx = np.asarray(sorted(i for j in range(n_splits) if j != k for i in folds[j]), dtype=np.int64)
        splits.append((tr_idx, val_idx))
    return splits


def _compute_class_weights(y: np.ndarray, num_classes: int = 4, power: float = 0.65) -> torch.Tensor:
    counts = np.bincount(y, minlength=num_classes).astype(np.float32)
    counts = np.maximum(counts, 1.0)
    raw = (len(y) / (num_classes * counts)) ** power
    raw = raw / np.mean(raw)
    return torch.tensor(raw, dtype=torch.float32)


def _focal_ce_loss(logits: torch.Tensor, targets: torch.Tensor, weight: torch.Tensor, gamma: float = 1.5) -> torch.Tensor:
    log_probs = torch.nn.functional.log_softmax(logits, dim=-1)
    probs = torch.exp(log_probs)
    nll = -log_probs[torch.arange(len(targets)), targets]
    pt = probs[torch.arange(len(targets)), targets]
    w = weight[targets]
    loss = w * ((1.0 - pt) ** gamma) * nll
    return loss.mean()


def _fit_one_fold(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    class_weight_power: float = 0.65,
    epochs: int = 160,
    lr: float = 3e-3,
    seed: int = 42,
) -> tuple[ResidualTabularVerifier, np.ndarray, np.ndarray, np.ndarray]:
    """Fit one fold with Z-score standardization and early-stopped Macro-F1/loss checkpointing."""
    torch.manual_seed(seed)
    mean = X_tr.mean(axis=0, keepdims=True)
    std = np.where(X_tr.std(axis=0, keepdims=True) < 1e-6, 1.0, X_tr.std(axis=0, keepdims=True))

    X_tr_s = torch.tensor((X_tr - mean) / std, dtype=torch.float32)
    y_tr_t = torch.tensor(y_tr, dtype=torch.long)
    X_va_s = torch.tensor((X_va - mean) / std, dtype=torch.float32)

    model = ResidualTabularVerifier(in_dim=X_tr.shape[1], hidden_dim=64, num_classes=len(LABELS), dropout=0.25)
    weights = _compute_class_weights(y_tr, num_classes=len(LABELS), power=class_weight_power)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-2)

    best_score = -1.0
    best_state = {k: v.clone() for k, v in model.state_dict().items()}

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        logits = model(X_tr_s)
        loss = _focal_ce_loss(logits, y_tr_t, weights, gamma=1.25)
        loss.backward()
        optimizer.step()

        if (epoch + 1) >= 25 and (epoch + 1) % 5 == 0:
            model.eval()
            with torch.no_grad():
                va_logits = model(X_va_s).numpy()
                va_pred = np.argmax(va_logits, axis=-1)
                mf1, metrics = compute_macro_f1(y_va, va_pred, num_classes=len(LABELS))
                score = 0.70 * mf1 + 0.30 * metrics["accuracy"]
                if score > best_score:
                    best_score = score
                    best_state = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        va_logits = model(X_va_s).numpy()
    return model, mean, std, va_logits


def train_and_predict_verifier(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    feature_indices: list[int] | None = None,
    n_splits: int = 5,
    class_weight_power: float = 0.65,
    seed: int = 42,
) -> dict:
    """Train 5-fold stratified ensemble on Train and return OOF train + averaged Val logits."""
    if feature_indices is not None:
        X_tr_sub = X_train[:, feature_indices]
        X_va_sub = X_val[:, feature_indices]
    else:
        X_tr_sub = X_train
        X_va_sub = X_val

    oof_logits = np.zeros((len(X_tr_sub), len(LABELS)), dtype=np.float32)
    val_logits_folds: list[np.ndarray] = []

    splits = stratified_kfold_indices(y_train, n_splits=n_splits, seed=seed)
    for fold_idx, (tr_idx, va_idx) in enumerate(splits):
        model, mean, std, va_fold_logits = _fit_one_fold(
            X_tr_sub[tr_idx],
            y_train[tr_idx],
            X_tr_sub[va_idx],
            y_train[va_idx],
            class_weight_power=class_weight_power,
            seed=seed + fold_idx,
        )
        oof_logits[va_idx] = va_fold_logits

        X_eval_s = torch.tensor((X_va_sub - mean) / std, dtype=torch.float32)
        with torch.no_grad():
            val_logits_folds.append(model(X_eval_s).numpy())

    val_logits = np.mean(val_logits_folds, axis=0)
    return {
        "oof_logits": oof_logits,
        "val_logits": val_logits,
        "oof_preds": np.argmax(oof_logits, axis=-1),
        "val_preds": np.argmax(val_logits, axis=-1),
    }
