"""Unit tests for task and calibration metrics."""

from __future__ import annotations

import numpy as np
import pytest

from bsce_gra.metrics import (
    adaptive_ece,
    brier_score,
    expected_calibration_error,
    full_metrics,
    macro_auroc,
    negative_log_likelihood,
    one_hot,
    softmax,
)


def test_softmax_rows_sum_to_one() -> None:
    logits = np.array([[1.0, 2.0, 3.0], [-1.0, 0.0, 1.0]])
    probs = softmax(logits)
    assert probs.shape == logits.shape
    np.testing.assert_allclose(probs.sum(axis=1), 1.0)


def test_one_hot_matches_labels() -> None:
    matrix = one_hot(np.array([0, 2]), 3)
    np.testing.assert_allclose(matrix, np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]))


def test_perfectly_calibrated_predictions_have_zero_ece() -> None:
    # Confidence 0.8 with 80% accuracy in the bin: the gap is exactly zero.
    probs = np.array([[0.8, 0.2]] * 10)
    labels = np.array([0] * 8 + [1] * 2)
    ece, bins = expected_calibration_error(probs, labels, n_bins=15)
    assert ece == pytest.approx(0.0, abs=0.02)
    assert sum(item["count"] for item in bins) == 10


def test_overconfident_predictions_have_positive_ece() -> None:
    probs = np.array([[0.99, 0.01]] * 10)
    labels = np.array([0] * 6 + [1] * 4)
    ece, _ = expected_calibration_error(probs, labels, n_bins=15)
    assert ece == pytest.approx(0.39, abs=0.02)


def test_ece_bin_counts_cover_every_sample() -> None:
    rng = np.random.default_rng(0)
    logits = rng.normal(size=(123, 4))
    labels = rng.integers(0, 4, size=123)
    _, bins = expected_calibration_error(softmax(logits), labels, n_bins=15)
    assert sum(item["count"] for item in bins) == 123


def test_adaptive_ece_is_small_for_calibrated_uniform_scores() -> None:
    # 1000 samples in 10 equal-mass bins: sampling noise per bin is ~0.016, so a
    # calibrated predictor must stay well below 0.05.
    probs = np.tile(np.array([[0.5, 0.5]]), (1000, 1))
    rng = np.random.default_rng(0)
    labels = np.array([0] * 500 + [1] * 500)
    rng.shuffle(labels)
    assert adaptive_ece(probs, labels, n_bins=10) < 0.05


def test_brier_score_of_uniform_two_class_prediction() -> None:
    probs = np.tile(np.array([[0.5, 0.5]]), (4, 1))
    labels = np.array([0, 1, 0, 1])
    # Per sample: 0.25 + 0.25 = 0.5
    assert brier_score(probs, labels) == pytest.approx(0.5)


def test_nll_prefers_confident_correct_predictions() -> None:
    confident = np.array([[0.99, 0.01], [0.99, 0.01]])
    unsure = np.array([[0.6, 0.4], [0.6, 0.4]])
    labels = np.array([0, 0])
    assert negative_log_likelihood(confident, labels) < negative_log_likelihood(
        unsure, labels
    )


def test_macro_auroc_binary_matches_sklearn() -> None:
    probs = np.array([[0.8, 0.2], [0.3, 0.7], [0.6, 0.4], [0.1, 0.9]])
    labels = np.array([0, 1, 0, 1])
    assert macro_auroc(probs, labels) == pytest.approx(1.0)


def test_full_metrics_reports_confusion_matrix() -> None:
    rng = np.random.default_rng(1)
    logits = rng.normal(size=(20, 3))
    labels = rng.integers(0, 3, size=20)
    metrics = full_metrics(logits, labels, n_bins=10)
    confusion = np.asarray(metrics["confusion_matrix"])
    assert confusion.shape == (3, 3)
    assert confusion.sum() == 20
    assert 0.0 <= metrics["accuracy"] <= 1.0
