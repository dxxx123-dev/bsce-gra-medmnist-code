"""End-to-end smoke test on synthetic data (no download, no long training)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from bsce_gra.config import ExperimentConfig, ModelConfig, OptimConfig
from bsce_gra.data import DataBundle
from bsce_gra.evaluate import collect_logits
from bsce_gra.losses import build_loss
from bsce_gra.models import build_model
from bsce_gra.train import Trainer


def _fake_bundle(n_train: int = 32, n_eval: int = 16, n_classes: int = 3) -> DataBundle:
    """Tiny in-memory bundle with the same interface as the MedMNIST bundle."""
    generator = torch.Generator().manual_seed(0)

    def split(n: int) -> TensorDataset:
        images = torch.rand(n, 3, 28, 28, generator=generator)
        labels = torch.randint(0, n_classes, (n, 1), generator=generator)
        return TensorDataset(images, labels)

    train, val, test = split(n_train), split(n_eval), split(n_eval)
    loaders = {
        "train": DataLoader(train, batch_size=8, shuffle=True),
        "val_sel": DataLoader(val, batch_size=8),
        "val_cal": DataLoader(val, batch_size=8),
        "test": DataLoader(test, batch_size=8),
    }
    return DataBundle(
        datasets={"train": train, "val_sel": val, "val_cal": val, "test": test},
        loaders=loaders,
        n_channels=3,
        n_classes=n_classes,
        class_names=[f"c{i}" for i in range(n_classes)],
        task="multi-class",
        info={"size": 28, "label": {str(i): f"c{i}" for i in range(n_classes)}},
    )


@pytest.mark.slow
def test_trainer_and_evaluator_run_end_to_end(tmp_path: Path) -> None:
    cfg = ExperimentConfig(
        name="smoke",
        seed=0,
        output_dir=str(tmp_path),
        optim=OptimConfig(
            epochs=1, amp=False, scheduler="cosine", early_stop_patience=0
        ),
    )
    cfg.model.width = 4
    bundle = _fake_bundle()
    model = build_model(cfg.model, bundle.n_channels, bundle.n_classes)
    loss_fn = build_loss(cfg.loss)

    trainer = Trainer(cfg, model, bundle, loss_fn, torch.device("cpu"), cfg.run_dir)
    summary = trainer.fit()

    assert (cfg.run_dir / "model.pt").exists()
    assert (cfg.run_dir / "history.jsonl").exists()
    assert summary["epochs_run"] == 1
    assert summary["parameters"] > 0

    logits, labels = collect_logits(model, bundle.loaders["test"], torch.device("cpu"))
    assert logits.shape == (16, bundle.n_classes)
    assert labels.shape == (16,)


def test_model_output_shapes() -> None:
    for width in (4, 8):
        model = build_model(ModelConfig(width=width), 3, 5)
        out = model(torch.randn(2, 3, 28, 28))
        assert out.shape == (2, 5)


def test_resnet_control_model_shapes() -> None:
    model = build_model(ModelConfig(name="resnet18s"), 3, 2)
    out = model(torch.randn(1, 3, 28, 28))
    assert out.shape == (1, 2)
