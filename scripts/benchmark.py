"""粗测每个 epoch 的耗时，用于估计实验时间。"""

from __future__ import annotations

import time

import torch
from torch import nn

from bsce_gra.config import DataConfig, ModelConfig
from bsce_gra.data import build_datasets
from bsce_gra.models import build_model


def epoch_time(size: int, width: int, epochs: int = 1) -> float:
    bundle = build_datasets(
        DataConfig(size=size, batch_size=128, num_workers=0), seed=1
    )
    model = build_model(ModelConfig(width=width), 3, bundle.n_classes)
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)
    loader = bundle.loaders["train"]
    start = time.perf_counter()
    for _ in range(epochs):
        for images, targets in loader:
            targets = torch.as_tensor(targets).reshape(-1)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(images), targets)
            loss.backward()
            opt.step()
    return (time.perf_counter() - start) / epochs


if __name__ == "__main__":
    for size, width in ((28, 32), (28, 24), (64, 32)):
        seconds = epoch_time(size, width)
        print(f"size={size} width={width}: {seconds:.2f} s/epoch", flush=True)
