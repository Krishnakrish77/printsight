from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)


def _safe_metric(value: float) -> float:
    return float(value) if math.isfinite(float(value)) else float("nan")


def expected_calibration_error(
    y_true: NDArray[np.integer],
    probabilities: NDArray[np.floating],
    *,
    n_bins: int = 10,
) -> float:
    y = np.asarray(y_true, dtype=float).reshape(-1)
    probs = np.asarray(probabilities, dtype=float).reshape(-1)
    if y.size == 0 or y.shape != probs.shape:
        raise ValueError("y_true and probabilities must be non-empty and the same length")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.digitize(probs, edges[1:-1], right=False)
    ece = 0.0
    for bin_id in range(n_bins):
        mask = bin_ids == bin_id
        if not np.any(mask):
            continue
        confidence = float(np.mean(probs[mask]))
        accuracy = float(np.mean(y[mask]))
        ece += float(np.mean(mask)) * abs(confidence - accuracy)
    return float(ece)


def compute_metrics(
    y_true: NDArray[np.integer],
    probabilities: NDArray[np.floating],
    *,
    threshold: float,
) -> dict[str, float]:
    y = np.asarray(y_true, dtype=int).reshape(-1)
    probs = np.asarray(probabilities, dtype=float).reshape(-1)
    if y.size == 0 or y.shape != probs.shape:
        raise ValueError("y_true and probabilities must be non-empty and the same length")
    preds = (probs >= threshold).astype(int)

    if np.unique(y).size == 2:
        roc_auc = _safe_metric(roc_auc_score(y, probs))
        pr_auc = _safe_metric(average_precision_score(y, probs))
        brier = _safe_metric(brier_score_loss(y, probs))
        try:
            nll = _safe_metric(log_loss(y, probs, labels=[0, 1]))
        except ValueError:
            nll = float("nan")
    else:
        roc_auc = pr_auc = brier = nll = float("nan")

    negatives = y == 0
    positives = y == 1
    false_safe_rate = float(np.mean(preds[negatives] == 1)) if np.any(negatives) else float("nan")
    false_alarm_rate = float(np.mean(preds[positives] == 0)) if np.any(positives) else float("nan")

    return {
        "n": float(y.size),
        "prevalence_readable": float(np.mean(y)),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "brier": brier,
        "log_loss": nll,
        "ece": _safe_metric(expected_calibration_error(y, probs)),
        "accuracy": _safe_metric(accuracy_score(y, preds)),
        "precision": _safe_metric(precision_score(y, preds, zero_division=0)),
        "recall": _safe_metric(recall_score(y, preds, zero_division=0)),
        "f1": _safe_metric(f1_score(y, preds, zero_division=0)),
        "false_safe_rate": false_safe_rate,
        "false_alarm_rate": false_alarm_rate,
        "predicted_readable_rate": float(np.mean(preds)),
    }


def select_threshold(
    y_true: NDArray[np.integer],
    probabilities: NDArray[np.floating],
    *,
    metric: str = "f1",
) -> float:
    y = np.asarray(y_true, dtype=int).reshape(-1)
    probs = np.asarray(probabilities, dtype=float).reshape(-1)
    if y.size == 0 or np.unique(y).size < 2:
        return 0.5
    if metric not in {"f1", "balanced_accuracy"}:
        raise ValueError(f"Unsupported threshold selection metric: {metric}")
    candidates = np.linspace(0.05, 0.95, 91)
    best_threshold = 0.5
    best_key: tuple[float, float, float] = (-math.inf, -math.inf, -math.inf)
    for threshold in candidates:
        preds = (probs >= threshold).astype(int)
        f1 = float(f1_score(y, preds, zero_division=0))
        positives = y == 1
        negatives = y == 0
        recall_pos = float(np.mean(preds[positives] == 1))
        recall_neg = float(np.mean(preds[negatives] == 0))
        balanced = 0.5 * (recall_pos + recall_neg)
        primary, secondary = (f1, balanced) if metric == "f1" else (balanced, f1)
        key = (round(primary, 12), round(secondary, 12), -abs(float(threshold) - 0.5))
        if key > best_key:
            best_key = key
            best_threshold = float(threshold)
    return best_threshold
