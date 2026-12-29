"""分类、校准和选择性预测指标。"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score


def softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable row-wise softmax."""
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def one_hot(labels: np.ndarray, n_classes: int) -> np.ndarray:
    """Return an ``(n, K)`` float one-hot matrix."""
    out = np.zeros((len(labels), n_classes), dtype=np.float64)
    out[np.arange(len(labels)), labels] = 1.0
    return out


def accuracy(labels: np.ndarray, preds: np.ndarray) -> float:
    """Top-1 accuracy."""
    return float(np.mean(labels == preds))


def negative_log_likelihood(probs: np.ndarray, labels: np.ndarray) -> float:
    """Mean negative log likelihood of the true class."""
    eps = 1e-12
    picked = probs[np.arange(len(labels)), labels]
    return float(-np.mean(np.log(np.clip(picked, eps, 1.0))))


def brier_score(probs: np.ndarray, labels: np.ndarray) -> float:
    """Multi-class Brier score, averaged over samples."""
    target = one_hot(labels, probs.shape[1])
    return float(np.mean(np.sum((probs - target) ** 2, axis=1)))


def macro_auroc(probs: np.ndarray, labels: np.ndarray) -> float:
    """AUROC. Binary tasks use the positive-class score, others one-vs-rest."""
    if probs.shape[1] == 2:
        return float(roc_auc_score(labels, probs[:, 1]))
    return float(roc_auc_score(labels, probs, multi_class="ovr", average="macro"))


def macro_f1(labels: np.ndarray, preds: np.ndarray) -> float:
    """Macro-averaged F1 over the classes present in the data."""
    return float(f1_score(labels, preds, average="macro", zero_division=0))


def expected_calibration_error(
    probs: np.ndarray, labels: np.ndarray, n_bins: int = 15
) -> tuple[float, list[dict[str, Any]]]:
    """Equal-width ECE with per-bin statistics.

    Args:
        probs: ``(n, K)`` predicted probabilities.
        labels: ``(n,)`` integer labels.
        n_bins: Number of equal-width confidence bins.

    Returns:
        ``(ece, bins)`` where ``bins`` carries the reliability-diagram data
        (bin bounds, count, mean confidence, accuracy).
    """
    confidence = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    correct = (preds == labels).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins: list[dict[str, Any]] = []
    for index in range(n_bins):
        lower, upper = edges[index], edges[index + 1]
        # The last bin is closed on the right so that p == 1.0 is counted.
        if index == n_bins - 1:
            mask = (confidence >= lower) & (confidence <= upper)
        else:
            mask = (confidence >= lower) & (confidence < upper)
        count = int(mask.sum())
        if count:
            mean_conf = float(confidence[mask].mean())
            bin_acc = float(correct[mask].mean())
            ece += count / len(labels) * abs(mean_conf - bin_acc)
        else:
            mean_conf, bin_acc = float("nan"), float("nan")
        bins.append(
            {
                "lower": float(lower),
                "upper": float(upper),
                "count": count,
                "share": count / len(labels),
                "mean_confidence": mean_conf,
                "accuracy": bin_acc,
                "gap": mean_conf - bin_acc if count else float("nan"),
            }
        )
    return float(ece), bins


def adaptive_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """Equal-mass ECE: bins hold the same number of samples."""
    confidence = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    correct = (preds == labels).astype(np.float64)
    order = np.argsort(confidence)
    chunks = np.array_split(order, n_bins)
    ece = 0.0
    for chunk in chunks:
        if len(chunk) == 0:
            continue
        ece += (
            len(chunk)
            / len(labels)
            * abs(confidence[chunk].mean() - correct[chunk].mean())
        )
    return float(ece)


def maximum_calibration_error(
    probs: np.ndarray, labels: np.ndarray, n_bins: int = 15
) -> float:
    """Largest confidence-accuracy gap among non-empty equal-width bins."""
    _, bins = expected_calibration_error(probs, labels, n_bins=n_bins)
    gaps = [abs(item["gap"]) for item in bins if item["count"] > 0]
    return float(max(gaps)) if gaps else 0.0


def class_report(
    labels: np.ndarray, preds: np.ndarray, n_classes: int
) -> dict[str, Any]:
    """Per-class support, recall and binary sensitivity/specificity."""
    confusion = np.zeros((n_classes, n_classes), dtype=int)
    for truth, pred in zip(labels, preds, strict=True):
        confusion[int(truth), int(pred)] += 1
    support = confusion.sum(axis=1)
    recall = [
        float(confusion[c, c] / support[c]) if support[c] else float("nan")
        for c in range(n_classes)
    ]
    out: dict[str, Any] = {
        "confusion_matrix": confusion.tolist(),
        "support": support.tolist(),
        "per_class_recall": recall,
    }
    if n_classes == 2:
        tn, fp = int(confusion[0, 0]), int(confusion[0, 1])
        fn, tp = int(confusion[1, 0]), int(confusion[1, 1])
        out["sensitivity"] = float(tp / (tp + fn)) if (tp + fn) else float("nan")
        out["specificity"] = float(tn / (tn + fp)) if (tn + fp) else float("nan")
    return out


def classification_metrics(logits: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    """All task-performance metrics for one set of logits."""
    probs = softmax(logits)
    preds = probs.argmax(axis=1)
    report = class_report(labels, preds, probs.shape[1])
    return {
        "accuracy": accuracy(labels, preds),
        "macro_f1": macro_f1(labels, preds),
        "auroc": macro_auroc(probs, labels),
        "nll": negative_log_likelihood(probs, labels),
        "brier": brier_score(probs, labels),
        **report,
    }


def calibration_metrics(
    logits: np.ndarray, labels: np.ndarray, n_bins: int = 15
) -> dict[str, Any]:
    """Calibration metrics plus reliability-diagram bins."""
    probs = softmax(logits)
    ece, bins = expected_calibration_error(probs, labels, n_bins=n_bins)
    return {
        "ece": ece,
        "ece_adaptive": adaptive_ece(probs, labels, n_bins=n_bins),
        "mce": maximum_calibration_error(probs, labels, n_bins=n_bins),
        "reliability_bins": bins,
    }


def full_metrics(
    logits: np.ndarray, labels: np.ndarray, n_bins: int = 15
) -> dict[str, Any]:
    """Task metrics and calibration metrics in one dictionary."""
    return {
        **classification_metrics(logits, labels),
        **calibration_metrics(logits, labels, n_bins=n_bins),
    }
