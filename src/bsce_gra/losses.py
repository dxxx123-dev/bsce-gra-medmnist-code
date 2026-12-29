"""CE、Focal、BSCE 和 BSCE-GRA 四种损失。"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional

from bsce_gra.config import LossConfig


class GeneralisedBrierUncertainty(nn.Module):
    """Per-sample generalised Brier uncertainty ``ugBS``.

    Args:
        norm: Norm order ``beta``; ``2`` gives the Euclidean norm.
        alpha: Outer exponent. ``alpha = beta = 2`` matches the Brier score.
        detach: Stop the gradient through the uncertainty weight.
    """

    def __init__(
        self, norm: float = 2.0, alpha: float = 2.0, detach: bool = True
    ) -> None:
        super().__init__()
        self.norm = float(norm)
        self.alpha = float(alpha)
        self.detach = detach

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Return ``ugBS`` of shape ``(B,)``.

        Args:
            logits: ``(B, K)`` unnormalised scores.
            targets: ``(B,)`` integer class indices.
        """
        probs = functional.softmax(logits, dim=1)
        one_hot = functional.one_hot(targets, num_classes=probs.shape[1]).to(
            probs.dtype
        )
        diff = (probs - one_hot).abs()
        weight = diff.pow(self.norm).sum(dim=1).pow(self.alpha / self.norm)
        return weight.detach() if self.detach else weight


class CrossEntropyLoss(nn.Module):
    """Plain categorical cross entropy."""

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Return the mean negative log likelihood."""
        return functional.cross_entropy(logits, targets)


class FocalLoss(nn.Module):
    """Focal loss of Lin et al. (2017).

    Args:
        gamma: Focusing parameter; ``0`` degenerates to cross entropy.
    """

    def __init__(self, gamma: float = 2.0) -> None:
        super().__init__()
        self.gamma = float(gamma)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Return the mean focal loss."""
        log_prob = functional.log_softmax(logits, dim=1)
        log_pt = log_prob.gather(1, targets[:, None]).squeeze(1)
        pt = log_pt.exp()
        return (-(1.0 - pt).pow(self.gamma) * log_pt).mean()


class BSCELoss(nn.Module):
    """Weighted cross entropy with a generalised Brier weight.

    Args:
        gamma: Outer exponent ``alpha``.
        norm: Norm order ``beta``.
        detach: ``True`` gives BSCE-GRA (gradient weighting), ``False`` gives
            the loss-weighting variant.
    """

    def __init__(
        self, gamma: float = 2.0, norm: float = 2.0, detach: bool = True
    ) -> None:
        super().__init__()
        self.weight = GeneralisedBrierUncertainty(norm=norm, alpha=gamma, detach=detach)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Return the mean weighted negative log likelihood."""
        nll = functional.cross_entropy(logits, targets, reduction="none")
        return (self.weight(logits, targets) * nll).mean()


class FocalGRA(nn.Module):
    """Focal weighting applied to the gradient (``stopgrad(w) * CE``)."""

    def __init__(self, gamma: float = 2.0) -> None:
        super().__init__()
        self.gamma = float(gamma)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Return the mean gradient-weighted focal objective."""
        log_prob = functional.log_softmax(logits, dim=1)
        log_pt = log_prob.gather(1, targets[:, None]).squeeze(1)
        pt = log_pt.exp()
        weight = (1.0 - pt).pow(self.gamma).detach()
        return (-weight * log_pt).mean()


def build_loss(cfg: LossConfig) -> nn.Module:
    """Instantiate the loss described by ``cfg``."""
    if cfg.name == "ce":
        return CrossEntropyLoss()
    if cfg.name == "focal":
        return FocalLoss(gamma=cfg.gamma)
    if cfg.name == "bsce":
        return BSCELoss(gamma=cfg.gamma, norm=cfg.norm, detach=False)
    if cfg.name == "bsce_gra":
        return BSCELoss(gamma=cfg.gamma, norm=cfg.norm, detach=True)
    raise ValueError(f"Unknown loss {cfg.name!r}")
