"""MedMNIST 数据加载、划分和类别统计。"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from medmnist import INFO
from torch.utils.data import DataLoader, Dataset, Subset

from bsce_gra.config import DataConfig

logger = logging.getLogger(__name__)


@dataclass
class DataBundle:
    """Datasets, loaders and metadata for one experiment."""

    datasets: dict[str, Dataset]
    loaders: dict[str, DataLoader]
    n_channels: int
    n_classes: int
    class_names: list[str]
    task: str
    info: dict[str, Any]

    @property
    def input_shape(self) -> tuple[int, int, int]:
        """Channel/height/width of a single sample."""
        size = int(self.info.get("size", 28))
        return (self.n_channels, size, size)


class MedMNISTTensor(Dataset):
    """In-memory view of one MedMNIST split.

    Args:
        images: ``(N, C, H, W)`` float tensor already scaled to ``[-1, 1]``.
        labels: ``(N,)`` int64 tensor.
    """

    def __init__(self, images: torch.Tensor, labels: torch.Tensor) -> None:
        if images.shape[0] != labels.shape[0]:
            raise ValueError("images and labels must have the same length")
        self.images = images
        self.labels = labels

    def __len__(self) -> int:
        """Number of samples."""
        return int(self.labels.shape[0])

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return one ``(image, label)`` pair."""
        return self.images[index], self.labels[index]


def _to_tensor(split: Any) -> MedMNISTTensor:
    """Convert a MedMNIST split (uint8 NHWC) into a normalised tensor dataset."""
    images = np.asarray(split.imgs, dtype=np.float32) / 255.0
    if images.ndim == 3:  # single channel -> replicate to RGB
        images = np.repeat(images[..., None], 3, axis=-1)
    tensor = torch.from_numpy(images).permute(0, 3, 1, 2).contiguous()
    tensor = (tensor - 0.5) / 0.5
    labels = torch.as_tensor(np.asarray(split.labels).reshape(-1).astype(np.int64))
    return MedMNISTTensor(tensor, labels)


def _stratified_split(
    labels: np.ndarray, fraction: float, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Split indices into two class-stratified parts.

    Args:
        labels: Integer labels of shape ``(n,)``.
        fraction: Share of samples assigned to the first part.
        seed: Seed of the local ``numpy`` generator.

    Returns:
        Tuple ``(first, second)`` of index arrays.
    """
    rng = np.random.default_rng(seed)
    first: list[int] = []
    second: list[int] = []
    for cls in np.unique(labels):
        idx = np.flatnonzero(labels == cls)
        rng.shuffle(idx)
        cut = int(round(len(idx) * fraction))
        cut = max(1, min(cut, len(idx) - 1))
        first.extend(idx[:cut].tolist())
        second.extend(idx[cut:].tolist())
    return np.array(sorted(first)), np.array(sorted(second))


def build_datasets(cfg: DataConfig, seed: int) -> DataBundle:
    """Download (if needed) and prepare the MedMNIST splits.

    Args:
        cfg: Data configuration.
        seed: Seed used for the ``val_sel``/``val_cal`` cut.

    Returns:
        A :class:`DataBundle` with ``train``, ``val_sel``, ``val_cal`` and
        ``test`` datasets plus their loaders.
    """
    flag = cfg.name
    if flag not in INFO:
        raise ValueError(f"Unknown MedMNIST flag {flag!r}")
    info = INFO[flag]
    dataset_cls = _resolve_dataset_class(info["python_class"])
    root = Path(cfg.root)
    root.mkdir(parents=True, exist_ok=True)

    raw = {
        split: dataset_cls(
            split=split,
            download=cfg.download,
            as_rgb=True,
            size=cfg.size,
            root=str(root),
        )
        for split in ("train", "val", "test")
    }
    tensors = {name: _to_tensor(split) for name, split in raw.items()}

    val_labels = tensors["val"].labels.numpy()
    sel_idx, cal_idx = _stratified_split(val_labels, cfg.val_cal_fraction, seed)

    datasets: dict[str, Dataset] = {
        "train": tensors["train"],
        "val_sel": Subset(tensors["val"], sel_idx.tolist()),
        "val_cal": Subset(tensors["val"], cal_idx.tolist()),
        "test": tensors["test"],
    }

    generator = torch.Generator()
    generator.manual_seed(seed)
    loaders = {
        "train": DataLoader(
            datasets["train"],
            batch_size=cfg.batch_size,
            shuffle=True,
            num_workers=cfg.num_workers,
            drop_last=False,
            generator=generator,
        ),
        "val_sel": DataLoader(
            datasets["val_sel"], batch_size=cfg.batch_size, shuffle=False
        ),
        "val_cal": DataLoader(
            datasets["val_cal"], batch_size=cfg.batch_size, shuffle=False
        ),
        "test": DataLoader(tensors["test"], batch_size=cfg.batch_size, shuffle=False),
    }

    n_classes = len(info["label"])
    class_names = [info["label"][str(i)] for i in range(n_classes)]
    logger.info(
        "loaded %s: train=%d val_sel=%d val_cal=%d test=%d classes=%d",
        flag,
        len(datasets["train"]),
        len(sel_idx),
        len(cal_idx),
        len(datasets["test"]),
        n_classes,
    )
    return DataBundle(
        datasets=datasets,
        loaders=loaders,
        n_channels=3,
        n_classes=n_classes,
        class_names=class_names,
        task=str(info.get("task", "multi-class")),
        info=dict(info),
    )


def _resolve_dataset_class(name: str) -> Any:
    """Resolve ``medmnist.<ClassName>`` by name."""
    import medmnist

    if not hasattr(medmnist, name):
        raise AttributeError(f"medmnist has no dataset class {name!r}")
    return getattr(medmnist, name)


def dataset_statistics(bundle: DataBundle) -> dict[str, Any]:
    """Class counts per split, used for leakage and imbalance checks."""
    stats: dict[str, Any] = {}
    for split in ("train", "val_sel", "val_cal", "test"):
        labels = _labels_of(bundle.datasets[split])
        counts = np.bincount(labels, minlength=bundle.n_classes)
        stats[split] = {
            "n": int(len(labels)),
            "class_counts": counts.tolist(),
            "class_share": (counts / max(len(labels), 1)).round(4).tolist(),
        }
    return stats


def _labels_of(dataset: Dataset) -> np.ndarray:
    """Integer labels of a tensor dataset or a subset of one."""
    if isinstance(dataset, Subset):
        base = dataset.dataset.labels.numpy()
        return base[np.asarray(dataset.indices)]
    return dataset.labels.numpy()
