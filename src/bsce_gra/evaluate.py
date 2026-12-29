"""加载检查点并计算测试集指标、温度缩放和选择性预测结果。"""

from __future__ import annotations

import copy
import time
from typing import Any

import numpy as np
import torch
from torch import nn

from bsce_gra.calibration import TemperatureScaler
from bsce_gra.config import ExperimentConfig
from bsce_gra.data import DataBundle, build_datasets, dataset_statistics
from bsce_gra.metrics import calibration_metrics, full_metrics, softmax
from bsce_gra.models import build_model
from bsce_gra.selective import selective_report
from bsce_gra.utils import count_parameters, get_logger, read_json, write_json

logger = get_logger(__name__)


def load_trained_model(
    cfg: ExperimentConfig, bundle: DataBundle, device: torch.device
) -> nn.Module:
    """Rebuild the architecture and restore the best checkpoint of a run."""
    model = build_model(cfg.model, bundle.n_channels, bundle.n_classes)
    checkpoint_path = cfg.run_dir / "model.pt"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint missing: {checkpoint_path}")
    payload = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(payload["model"])
    model.to(device).eval()
    return model


@torch.no_grad()
def collect_logits(
    model: nn.Module, loader: torch.utils.data.DataLoader, device: torch.device
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(logits, labels)`` numpy arrays for a loader."""
    model.eval()
    logits_all: list[np.ndarray] = []
    labels_all: list[np.ndarray] = []
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        logits_all.append(model(images).float().cpu().numpy())
        labels_all.append(np.asarray(targets).reshape(-1))
    return np.concatenate(logits_all), np.concatenate(labels_all)


def measure_latency(
    model: nn.Module,
    device: torch.device,
    input_shape: tuple[int, int, int],
    batch_size: int,
    warmup: int = 20,
    repeats: int = 50,
) -> dict[str, float]:
    """Measure inference latency and throughput for one batch size.

    Args:
        model: Evaluation-mode model.
        device: Torch device.
        input_shape: ``(C, H, W)``.
        batch_size: Batch size used for the measurement.
        warmup: Warm-up iterations excluded from the timing.
        repeats: Timed iterations.

    Returns:
        Dictionary with ``ms_per_batch``, ``ms_per_image`` and ``images_per_s``.
    """
    model.eval()
    dummy = torch.randn(batch_size, *input_shape, device=device)
    with torch.no_grad():
        for _ in range(warmup):
            model(dummy)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        for _ in range(repeats):
            model(dummy)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - start
    per_batch = elapsed / repeats
    return {
        "ms_per_batch": per_batch * 1e3,
        "ms_per_image": per_batch * 1e3 / batch_size,
        "images_per_s": batch_size / per_batch,
    }


def evaluate_run(
    cfg: ExperimentConfig, device: torch.device, n_bins: int = 15
) -> dict[str, Any]:
    """Evaluate one run and write ``metrics.json`` and ``predictions.npz``."""
    bundle = build_datasets(cfg.data, cfg.seed)
    model = load_trained_model(cfg, bundle, device)
    run_dir = cfg.run_dir

    test_logits, test_labels = collect_logits(model, bundle.loaders["test"], device)
    cal_logits, cal_labels = collect_logits(model, bundle.loaders["val_cal"], device)

    scaler = TemperatureScaler().fit(cal_logits, cal_labels)
    test_logits_ts = scaler.transform(test_logits)

    base = full_metrics(test_logits, test_labels, n_bins=n_bins)
    scaled = full_metrics(test_logits_ts, test_labels, n_bins=n_bins)

    probs = softmax(test_logits)
    preds = probs.argmax(axis=1)
    confidence = probs.max(axis=1)
    selective = selective_report(confidence, test_labels, preds)
    scaled_selective = selective_report(
        softmax(test_logits_ts).max(axis=1), test_labels, preds
    )

    cal_ece_before = calibration_metrics(cal_logits, cal_labels, n_bins=n_bins)["ece"]
    cal_ece_after = calibration_metrics(
        scaler.transform(cal_logits), cal_labels, n_bins=n_bins
    )["ece"]

    timing = read_json(run_dir / "timing.json")
    latency = {
        f"batch{batch}": measure_latency(model, device, bundle.input_shape, batch)
        for batch in (1, 32, 128)
    }

    payload: dict[str, Any] = {
        "run_id": cfg.run_id,
        "experiment": cfg.name,
        "seed": cfg.seed,
        "dataset": cfg.data.name,
        "image_size": cfg.data.size,
        "model": cfg.model.name,
        "model_width": cfg.model.width,
        "loss": cfg.loss.name,
        "loss_gamma": cfg.loss.gamma,
        "loss_norm": cfg.loss.norm,
        "parameters": count_parameters(model),
        "n_test": int(len(test_labels)),
        "n_calibration": int(len(cal_labels)),
        "test": base,
        "test_temperature_scaled": scaled,
        "selective": selective,
        "selective_temperature_scaled": scaled_selective,
        "calibration": {
            "temperature": scaler.temperature,
            "ece_before": cal_ece_before,
            "ece_after": cal_ece_after,
            "nll_before": scaler.nll_before,
        },
        "efficiency": {
            "train_seconds": timing.get("train_seconds"),
            "seconds_per_epoch": timing.get("seconds_per_epoch"),
            "peak_gpu_memory_mb": timing.get("peak_gpu_memory_mb"),
            "epochs_run": timing.get("epochs_run"),
            "best_epoch": timing.get("best_epoch"),
            "latency": latency,
        },
        "data_stats": dataset_statistics(bundle),
        "environment": {
            "device": str(device),
            "device_name": (
                torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
            ),
            "torch": torch.__version__,
            "numpy": np.__version__,
        },
    }
    write_json(run_dir / "metrics.json", payload)
    np.savez_compressed(
        run_dir / "predictions.npz",
        test_logits=test_logits.astype(np.float32),
        test_labels=test_labels.astype(np.int64),
        cal_logits=cal_logits.astype(np.float32),
        cal_labels=cal_labels.astype(np.int64),
    )
    logger.info(
        "%s | acc %.4f | ece %.4f | ece+TS %.4f | aurc %.4f",
        cfg.run_id,
        base["accuracy"],
        base["ece"],
        scaled["ece"],
        selective["aurc"],
    )
    return payload


def compare_detach_effect(
    cfg: ExperimentConfig, device: torch.device, batch_size: int = 8
) -> dict[str, float]:
    """Numerically compare GRA and loss-weighting gradients.

    Builds one batch, computes the gradient of :class:`BSCELoss` with and
    without the stop-gradient, and reports the relative distance. This is the
    automatic-differentiation check the course brief asks for.

    Args:
        cfg: Configuration providing the loss exponents.
        device: Torch device.
        batch_size: Synthetic batch size.

    Returns:
        Relative L2 distance plus the two gradient norms.
    """
    from bsce_gra.losses import BSCELoss

    torch.manual_seed(cfg.seed)
    base_logits = torch.randn(batch_size, 4, device=device)
    targets = torch.randint(0, 4, (batch_size,), device=device)

    grads = {}
    for detach in (True, False):
        scale = torch.ones(1, device=device, requires_grad=True)
        loss = BSCELoss(gamma=cfg.loss.gamma, norm=cfg.loss.norm, detach=detach)
        value = loss(base_logits * scale, targets)
        value.backward()
        grads[detach] = scale.grad.detach().clone()

    delta = (grads[True] - grads[False]).norm()
    scale = grads[False].norm().clamp_min(1e-12)
    return {
        "grad_norm_gra": float(grads[True].norm()),
        "grad_norm_loss_weighted": float(grads[False].norm()),
        "relative_difference": float(delta / scale),
    }


def clone_config(cfg: ExperimentConfig) -> ExperimentConfig:
    """Deep copy of a configuration (used by the matrix runner)."""
    return copy.deepcopy(cfg)
