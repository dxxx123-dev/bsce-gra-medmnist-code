"""选择性预测的风险—覆盖曲线及汇总指标。"""

from __future__ import annotations

from typing import Any

import numpy as np


def risk_coverage_curve(
    confidence: np.ndarray, correct: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Build the empirical risk-coverage curve.

    Args:
        confidence: ``(n,)`` scores; larger means more reliable.
        correct: ``(n,)`` boolean correctness indicators.

    Returns:
        ``(coverage, risk)`` arrays starting at coverage ``1/n``.
    """
    order = np.argsort(-confidence, kind="stable")
    sorted_correct = correct[order].astype(np.float64)
    cumulative_errors = np.cumsum(1.0 - sorted_correct)
    index = np.arange(1, len(sorted_correct) + 1)
    coverage = index / len(sorted_correct)
    risk = cumulative_errors / index
    return coverage, risk


def aurc(coverage: np.ndarray, risk: np.ndarray) -> float:
    """Area under the risk-coverage curve (trapezoidal, coverage in [0, 1])."""
    cov = np.concatenate(([0.0], coverage))
    rsk = np.concatenate(([0.0], risk))
    return float(np.trapezoid(rsk, cov))


def augrc(coverage: np.ndarray, risk: np.ndarray) -> float:
    """Generalised area: ``aurc`` measured against the overall error rate."""
    overall = float(risk[-1])
    return float(overall - aurc(coverage, risk))


def risk_at_coverage(coverage: np.ndarray, risk: np.ndarray, target: float) -> float:
    """Risk at the smallest coverage that reaches ``target``."""
    idx = int(np.searchsorted(coverage, target, side="left"))
    idx = min(idx, len(risk) - 1)
    return float(risk[idx])


def coverage_at_risk(coverage: np.ndarray, risk: np.ndarray, budget: float) -> float:
    """Largest coverage whose risk stays at or below ``budget``."""
    feasible = np.flatnonzero(risk <= budget)
    if feasible.size == 0:
        return 0.0
    return float(coverage[feasible[-1]])


def selective_report(
    confidence: np.ndarray,
    labels: np.ndarray,
    preds: np.ndarray,
    risk_budget: float = 0.05,
) -> dict[str, Any]:
    """Summarise selective behaviour for one confidence score.

    Args:
        confidence: ``(n,)`` confidence scores.
        labels: ``(n,)`` ground-truth labels.
        preds: ``(n,)`` predicted labels.
        risk_budget: Error budget used for the ``coverage@risk`` operating point.
    """
    correct = (preds == labels).astype(np.float64)
    coverage, risk = risk_coverage_curve(confidence, correct)
    return {
        "aurc": aurc(coverage, risk),
        "augrc": augrc(coverage, risk),
        "risk@coverage_0.80": risk_at_coverage(coverage, risk, 0.80),
        "risk@coverage_0.90": risk_at_coverage(coverage, risk, 0.90),
        "risk@coverage_1.00": risk_at_coverage(coverage, risk, 1.00),
        f"coverage@risk_{risk_budget:.2f}": coverage_at_risk(
            coverage, risk, risk_budget
        ),
        "overall_error": float(1.0 - correct.mean()),
        "curve": {
            "coverage": coverage[:: max(1, len(coverage) // 200)].round(5).tolist(),
            "risk": risk[:: max(1, len(risk) // 200)].round(5).tolist(),
        },
    }
