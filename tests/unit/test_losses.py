"""Unit tests for the calibration losses, including the stop-gradient contract."""

from __future__ import annotations

import pytest
import torch

from bsce_gra.config import LossConfig
from bsce_gra.losses import (
    BSCELoss,
    CrossEntropyLoss,
    FocalLoss,
    GeneralisedBrierUncertainty,
    build_loss,
)


def _batch(seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(seed)
    logits = torch.randn(6, 4)
    targets = torch.tensor([0, 1, 2, 3, 0, 3])
    return logits, targets


def test_gra_weight_has_no_gradient_path() -> None:
    logits, targets = _batch()
    scale = torch.ones(1, requires_grad=True)
    loss = BSCELoss(gamma=2.0, norm=2.0, detach=True)(logits * scale, targets)
    loss.backward()
    assert scale.grad is not None
    # With a detached weight only the CE term contributes.
    reference = torch.nn.functional.cross_entropy(
        logits * 1.0, targets, reduction="none"
    )
    weight = GeneralisedBrierUncertainty(2.0, 2.0, detach=True)(logits, targets)
    expected = (weight * reference).mean()
    assert loss.item() == pytest.approx(expected.item())


def test_loss_weighting_differs_from_gradient_weighting() -> None:
    logits, targets = _batch(1)
    grads = {}
    for detach in (True, False):
        param = torch.ones(1, requires_grad=True)
        loss = BSCELoss(gamma=2.0, norm=2.0, detach=detach)(logits * param, targets)
        loss.backward()
        grads[detach] = param.grad.clone()
    assert not torch.allclose(grads[True], grads[False])


def test_gra_gradient_equals_weight_times_ce_gradient() -> None:
    logits, targets = _batch(2)
    weight = GeneralisedBrierUncertainty(2.0, 2.0, detach=True)(logits, targets)

    a = torch.ones(1, requires_grad=True)
    BSCELoss(gamma=2.0, norm=2.0, detach=True)(logits * a, targets).backward()
    grad_gra = a.grad.clone()

    b = torch.ones(1, requires_grad=True)
    per_sample = torch.nn.functional.cross_entropy(
        logits * b, targets, reduction="none"
    )
    (weight * per_sample).mean().backward()
    grad_ce = b.grad.clone()

    assert grad_gra.item() == pytest.approx(grad_ce.item(), rel=1e-5)


def test_brier_special_case_matches_squared_error_sum() -> None:
    logits, targets = _batch(3)
    probs = torch.softmax(logits, dim=1)
    one_hot = torch.nn.functional.one_hot(targets, 4).double()
    expected = ((probs.double() - one_hot) ** 2).sum(dim=1)
    measured = GeneralisedBrierUncertainty(2.0, 2.0, detach=True)(logits, targets)
    assert torch.allclose(measured.double(), expected, atol=1e-6)


def test_uncertainty_is_bounded_and_grows_with_entropy() -> None:
    confident = torch.tensor([[6.0, 0.0, 0.0]])
    unsure = torch.tensor([[0.0, 0.0, 0.0]])
    targets = torch.tensor([0])
    weight = GeneralisedBrierUncertainty(2.0, 2.0, detach=True)
    assert weight(confident, targets).item() < weight(unsure, targets).item()
    # Uniform over 3 classes: sum_c (p - y)^2 = 4/9 + 1/9 + 1/9 = 6/9
    assert weight(unsure, targets).item() == pytest.approx(6.0 / 9.0, abs=1e-6)


def test_focal_with_zero_gamma_equals_cross_entropy() -> None:
    logits, targets = _batch(4)
    focal = FocalLoss(gamma=0.0)(logits, targets)
    ce = CrossEntropyLoss()(logits, targets)
    assert focal.item() == pytest.approx(ce.item(), rel=1e-6)


def test_build_loss_maps_names() -> None:
    assert isinstance(build_loss(LossConfig(name="ce")), CrossEntropyLoss)
    assert isinstance(build_loss(LossConfig(name="focal", gamma=1.0)), FocalLoss)
    assert isinstance(build_loss(LossConfig(name="bsce")), BSCELoss)
    assert isinstance(build_loss(LossConfig(name="bsce_gra")), BSCELoss)


def test_build_loss_rejects_unknown_name() -> None:
    with pytest.raises(ValueError, match="Unknown loss"):
        build_loss(LossConfig(name="nope"))
