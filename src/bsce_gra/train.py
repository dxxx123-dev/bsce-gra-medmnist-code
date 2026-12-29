"""单次实验的训练循环。"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.optim.lr_scheduler import LambdaLR
from torchvision.transforms.v2 import functional as tv_functional
from tqdm import tqdm

from bsce_gra.config import ExperimentConfig
from bsce_gra.data import DataBundle
from bsce_gra.utils import (
    Timer,
    append_jsonl,
    count_parameters,
    get_logger,
    peak_gpu_memory_mb,
    reset_gpu_memory_stats,
    write_json,
)

logger = get_logger(__name__)


@dataclass
class EpochRecord:
    """One row of the training history."""

    epoch: int
    train_loss: float
    val_loss: float
    val_nll: float
    val_accuracy: float
    learning_rate: float
    seconds: float


def _warmup_cosine(step: int, total: int, warmup: int) -> float:
    """Linear warmup followed by cosine decay, as a multiplicative factor."""
    if warmup > 0 and step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    progress = min(max(progress, 0.0), 1.0)
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def _build_optimizer(model: nn.Module, cfg: ExperimentConfig) -> torch.optim.Optimizer:
    """Create the optimiser declared by the configuration."""
    if cfg.optim.name == "sgd":
        return torch.optim.SGD(
            model.parameters(),
            lr=cfg.optim.lr,
            momentum=cfg.optim.momentum,
            weight_decay=cfg.optim.weight_decay,
            nesterov=True,
        )
    if cfg.optim.name == "adamw":
        return torch.optim.AdamW(
            model.parameters(), lr=cfg.optim.lr, weight_decay=cfg.optim.weight_decay
        )
    raise ValueError(f"Unknown optimiser {cfg.optim.name!r}")


def _build_scheduler(
    optimizer: torch.optim.Optimizer, cfg: ExperimentConfig
) -> torch.optim.lr_scheduler.LRScheduler | None:
    """Create the learning-rate schedule declared by the configuration."""
    total = cfg.optim.epochs
    if cfg.optim.scheduler == "cosine":
        warmup = cfg.optim.warmup_epochs
        return LambdaLR(optimizer, lambda step: _warmup_cosine(step, total, warmup))
    if cfg.optim.scheduler == "multistep":
        milestones = [int(total * 0.6), int(total * 0.85)]
        return torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones, gamma=0.1)
    return None


@torch.no_grad()
def collect_logits(
    model: nn.Module, loader: torch.utils.data.DataLoader, device: torch.device
) -> tuple[np.ndarray, np.ndarray]:
    """Run the model in eval mode and return ``(logits, labels)`` as numpy arrays."""
    model.eval()
    logits_all: list[np.ndarray] = []
    labels_all: list[np.ndarray] = []
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        logits = model(images)
        logits_all.append(logits.float().cpu().numpy())
        labels_all.append(np.asarray(targets).reshape(-1))
    return np.concatenate(logits_all), np.concatenate(labels_all)


def _augment_batch(
    images: torch.Tensor, generator: torch.Generator, enabled: bool
) -> torch.Tensor:
    """Apply mild geometric augmentation to a whole mini-batch.

    A single rotation/translation is drawn per batch and applied to every image
    in it. This is deliberately simple: it removes the per-sample PIL cost that
    dominated CPU training, and it is identical for all four losses, which is
    what the comparison requires. Horizontal flipping is not used because
    left/right is clinically meaningful in chest radiographs.

    Args:
        images: ``(B, C, H, W)`` normalised batch.
        generator: Torch generator for reproducible draws.
        enabled: Whether augmentation is active.

    Returns:
        Possibly transformed batch (same shape).
    """
    if not enabled:
        return images
    angle = float(torch.empty(1).uniform_(-10.0, 10.0, generator=generator))
    translate = [
        float(torch.empty(1).uniform_(-0.05, 0.05, generator=generator)),
        float(torch.empty(1).uniform_(-0.05, 0.05, generator=generator)),
    ]
    out = tv_functional.affine(
        images, angle=angle, translate=translate, scale=1.0, shear=0.0
    )
    if float(torch.rand(1, generator=generator)) < 0.2:
        out = tv_functional.gaussian_blur(out, kernel_size=[3, 3], sigma=[0.1, 0.6])
    return out


class Trainer:
    """Train one model with one loss on one seed.

    Args:
        cfg: Resolved experiment configuration.
        model: Classifier to train (moved to ``device`` internally).
        bundle: Data bundle produced by :func:`bsce_gra.data.build_datasets`.
        loss_fn: Training objective.
        device: Torch device.
        run_dir: Directory that receives checkpoints and logs.
    """

    def __init__(
        self,
        cfg: ExperimentConfig,
        model: nn.Module,
        bundle: DataBundle,
        loss_fn: nn.Module,
        device: torch.device,
        run_dir: Path,
    ) -> None:
        self.cfg = cfg
        self.model = model.to(device)
        self.bundle = bundle
        self.loss_fn = loss_fn
        self.device = device
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)

        self.optimizer = _build_optimizer(self.model, cfg)
        self.scheduler = _build_scheduler(self.optimizer, cfg)
        self.use_amp = bool(cfg.optim.amp and device.type == "cuda")
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        self.best_nll = float("inf")
        self.best_epoch = -1
        self.history: list[EpochRecord] = []
        self._augment_generator = torch.Generator()
        self._augment_generator.manual_seed(cfg.seed)

    def _train_epoch(self, epoch: int) -> float:
        """Run one pass over the training split and return the mean loss."""
        self.model.train()
        running, seen = 0.0, 0
        progress = tqdm(
            self.bundle.loaders["train"],
            desc=f"epoch {epoch + 1}/{self.cfg.optim.epochs}",
            leave=False,
        )
        for images, targets in progress:
            images = _augment_batch(
                images, self._augment_generator, self.cfg.data.augmentation
            )
            images = images.to(self.device, non_blocking=True)
            targets = torch.as_tensor(targets).reshape(-1).to(self.device)
            self.optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=self.use_amp):
                logits = self.model(images)
                loss = self.loss_fn(logits, targets)
            self.scaler.scale(loss).backward()
            if self.cfg.optim.grad_clip > 0:
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.cfg.optim.grad_clip
                )
            self.scaler.step(self.optimizer)
            self.scaler.update()
            running += float(loss.item()) * len(targets)
            seen += len(targets)
            progress.set_postfix(loss=f"{running / max(seen, 1):.4f}")
        return running / max(seen, 1)

    @torch.no_grad()
    def _validate(self) -> tuple[float, float, float]:
        """Return ``(loss, nll, accuracy)`` on the model-selection split."""
        self.model.eval()
        total_loss, total_nll, correct, seen = 0.0, 0.0, 0, 0
        for images, targets in self.bundle.loaders["val_sel"]:
            images = images.to(self.device, non_blocking=True)
            targets_t = torch.as_tensor(targets).reshape(-1).to(self.device)
            logits = self.model(images)
            total_loss += float(self.loss_fn(logits, targets_t).item()) * len(targets_t)
            total_nll += float(
                nn.functional.cross_entropy(logits.float(), targets_t, reduction="sum")
            )
            correct += int((logits.argmax(dim=1) == targets_t).sum())
            seen += len(targets_t)
        seen = max(seen, 1)
        return total_loss / seen, total_nll / seen, correct / seen

    def _save_checkpoint(self, epoch: int, val_nll: float) -> None:
        """Write the weights that evaluation will load."""
        torch.save(
            {
                "model": self.model.state_dict(),
                "config": self.cfg.to_dict(),
                "epoch": epoch,
                "val_nll": val_nll,
            },
            self.run_dir / "model.pt",
        )

    def fit(self) -> dict[str, Any]:
        """Train until the epoch budget or early stopping, returning a summary."""
        reset_gpu_memory_stats(self.device)
        history_path = self.run_dir / "history.jsonl"
        if history_path.exists():
            history_path.unlink()
        patience = self.cfg.optim.early_stop_patience
        stale = 0
        with Timer() as timer:
            for epoch in range(self.cfg.optim.epochs):
                with Timer() as epoch_timer:
                    train_loss = self._train_epoch(epoch)
                    val_loss, val_nll, val_acc = self._validate()
                lr = float(self.optimizer.param_groups[0]["lr"])
                record = EpochRecord(
                    epoch=epoch,
                    train_loss=train_loss,
                    val_loss=val_loss,
                    val_nll=val_nll,
                    val_accuracy=val_acc,
                    learning_rate=lr,
                    seconds=epoch_timer.seconds,
                )
                self.history.append(record)
                append_jsonl(history_path, asdict(record))
                logger.info(
                    "epoch %02d | train %.4f | val %.4f | nll %.4f | acc %.4f",
                    epoch + 1,
                    train_loss,
                    val_loss,
                    val_nll,
                    val_acc,
                )
                if self.scheduler is not None:
                    self.scheduler.step()

                if val_nll < self.best_nll - 1e-6:
                    self.best_nll = val_nll
                    self.best_epoch = epoch
                    stale = 0
                    if self.cfg.optim.select == "best":
                        self._save_checkpoint(epoch, val_nll)
                else:
                    stale += 1
                    if patience > 0 and stale >= patience:
                        logger.info("early stopping at epoch %d", epoch + 1)
                        break

        if self.cfg.optim.select == "final":
            self._save_checkpoint(len(self.history) - 1, self.history[-1].val_nll)

        summary = {
            "run_id": self.cfg.run_id,
            "select": self.cfg.optim.select,
            "best_epoch": self.best_epoch,
            "best_val_nll": self.best_nll,
            "epochs_run": len(self.history),
            "train_seconds": timer.seconds,
            "seconds_per_epoch": timer.seconds / max(len(self.history), 1),
            "peak_gpu_memory_mb": peak_gpu_memory_mb(self.device),
            "parameters": count_parameters(self.model),
            "device": str(self.device),
            "amp": self.use_amp,
            "torch": torch.__version__,
        }
        write_json(self.run_dir / "timing.json", summary)
        return summary
