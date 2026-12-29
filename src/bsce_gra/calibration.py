"""温度缩放：在独立校准集上拟合单一温度 T。"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional


class TemperatureScaler:
    """Scalar temperature fitted on held-out logits.

    Args:
        max_iter: LBFGS iterations.
        lr: LBFGS learning rate.
    """

    def __init__(self, max_iter: int = 200, lr: float = 0.01) -> None:
        self.max_iter = max_iter
        self.lr = lr
        self.temperature: float = 1.0
        self.nll_before: float = float("nan")

    def fit(self, logits: np.ndarray, labels: np.ndarray) -> TemperatureScaler:
        """Fit ``T`` by minimising NLL on the given (calibration) logits."""
        z = torch.as_tensor(logits, dtype=torch.float64)
        y = torch.as_tensor(labels, dtype=torch.long)
        log_temperature = nn.Parameter(torch.zeros(1, dtype=torch.float64))
        optimizer = torch.optim.LBFGS(
            [log_temperature], lr=self.lr, max_iter=self.max_iter
        )
        self.nll_before = float(functional.cross_entropy(z, y).item())

        def closure() -> torch.Tensor:
            optimizer.zero_grad()
            temperature = log_temperature.exp().clamp(1e-3, 1e3)
            loss = functional.cross_entropy(z / temperature, y)
            loss.backward()
            return loss

        optimizer.step(closure)
        self.temperature = float(log_temperature.exp().clamp(1e-3, 1e3).item())
        return self

    def transform(self, logits: np.ndarray) -> np.ndarray:
        """Divide logits by the fitted temperature."""
        return np.asarray(logits, dtype=np.float64) / self.temperature
