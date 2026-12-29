"""Unit tests for the risk-coverage machinery."""

from __future__ import annotations

import numpy as np
import pytest

from bsce_gra.selective import (
    augrc,
    aurc,
    coverage_at_risk,
    risk_at_coverage,
    risk_coverage_curve,
    selective_report,
)


def test_perfect_ranking_has_zero_aurc() -> None:
    confidence = np.array([0.9, 0.8, 0.7, 0.6, 0.5])
    correct = np.array([1, 1, 1, 1, 1], dtype=float)
    coverage, risk = risk_coverage_curve(confidence, correct)
    assert aurc(coverage, risk) == pytest.approx(0.0)
    assert augrc(coverage, risk) == pytest.approx(0.0)


def test_worst_ranking_has_highest_aurc() -> None:
    confidence = np.array([0.9, 0.8, 0.7])
    correct_good = np.array([1, 0, 0], dtype=float)
    correct_bad = np.array([0, 0, 1], dtype=float)
    cov, risk_good = risk_coverage_curve(confidence, correct_good)
    _, risk_bad = risk_coverage_curve(confidence, correct_bad)
    assert aurc(cov, risk_good) < aurc(cov, risk_bad)


def test_coverage_is_monotone_and_ends_at_one() -> None:
    rng = np.random.default_rng(0)
    confidence = rng.random(50)
    correct = rng.integers(0, 2, 50).astype(float)
    coverage, risk = risk_coverage_curve(confidence, correct)
    assert np.all(np.diff(coverage) > 0)
    assert coverage[-1] == pytest.approx(1.0)
    assert np.all((risk >= 0.0) & (risk <= 1.0))


def test_risk_at_coverage_is_never_worse_than_overall() -> None:
    rng = np.random.default_rng(1)
    confidence = rng.random(200)
    correct = (rng.random(200) > 0.3).astype(float)
    coverage, risk = risk_coverage_curve(confidence, correct)
    assert risk_at_coverage(coverage, risk, 1.0) == pytest.approx(1.0 - correct.mean())


def test_coverage_at_risk_budget_is_bounded() -> None:
    confidence = np.array([0.95, 0.9, 0.85, 0.8, 0.75, 0.7])
    correct = np.array([1, 1, 1, 0, 0, 0], dtype=float)
    coverage, risk = risk_coverage_curve(confidence, correct)
    coverage_5 = coverage_at_risk(coverage, risk, 0.05)
    assert 0.0 <= coverage_5 <= 0.5


def test_selective_report_contains_required_keys() -> None:
    rng = np.random.default_rng(2)
    confidence = rng.random(100)
    labels = rng.integers(0, 2, 100)
    preds = rng.integers(0, 2, 100)
    report = selective_report(confidence, labels, preds)
    for key in ("aurc", "augrc", "risk@coverage_0.80", "coverage@risk_0.05"):
        assert key in report
    assert 0.0 <= report["aurc"] <= 1.0
