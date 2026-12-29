"""Unit tests for the calibration split and the temperature scaler."""

from __future__ import annotations

import numpy as np
import pytest

from bsce_gra.calibration import TemperatureScaler
from bsce_gra.data import _stratified_split
from bsce_gra.metrics import negative_log_likelihood, softmax


def test_stratified_split_keeps_classes_balanced() -> None:
    labels = np.array([0] * 100 + [1] * 20)
    first, second = _stratified_split(labels, 0.5, seed=0)
    assert len(first) + len(second) == 120
    assert set(first).isdisjoint(set(second))
    share_first = (labels[first] == 1).mean()
    share_second = (labels[second] == 1).mean()
    assert share_first == pytest.approx(share_second, abs=0.06)


def test_stratified_split_is_seed_dependent() -> None:
    labels = np.array([0, 1] * 50)
    first_a, _ = _stratified_split(labels, 0.5, seed=1)
    first_b, _ = _stratified_split(labels, 0.5, seed=2)
    assert not np.array_equal(first_a, first_b)


def test_stratified_split_never_returns_empty_side() -> None:
    labels = np.array([0] * 3 + [1] * 3)
    first, second = _stratified_split(labels, 0.9, seed=0)
    assert len(first) >= 1 and len(second) >= 1


def test_temperature_scaling_reduces_nll_of_overconfident_logits() -> None:
    rng = np.random.default_rng(0)
    n = 2000
    labels = rng.integers(0, 2, n)
    # Overconfident: correct logit pushed to +6, wrong direction to -6.
    logits = np.where(labels[:, None] == 0, [[6.0, -6.0]], [[-6.0, 6.0]])
    logits = logits + rng.normal(scale=4.0, size=(n, 2))
    scaler = TemperatureScaler().fit(logits, labels)
    before = negative_log_likelihood(softmax(logits), labels)
    after = negative_log_likelihood(softmax(scaler.transform(logits)), labels)
    assert scaler.temperature > 1.0
    assert after < before
