"""实验配置的定义、YAML 读取和基本校验。"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

from bsce_gra.utils import write_json

VALID_LOSSES = ("ce", "focal", "bsce", "bsce_gra")
VALID_MODELS = ("smallcnn", "resnet18s")
VALID_OPTIMIZERS = ("sgd", "adamw")
VALID_SCHEDULERS = ("cosine", "multistep", "none")


@dataclass
class DataConfig:
    """Dataset and dataloader settings."""

    name: str = "pneumoniamnist"
    size: int = 64
    root: str = "data/medmnist"
    batch_size: int = 128
    num_workers: int = 0
    val_cal_fraction: float = 0.5
    augmentation: bool = True
    download: bool = True

    def validate(self) -> None:
        if self.size not in (28, 64, 128):
            raise ValueError(f"MedMNIST size must be 28/64/128, got {self.size}")
        if not 0.0 < self.val_cal_fraction < 1.0:
            raise ValueError("val_cal_fraction must lie in (0, 1)")


@dataclass
class ModelConfig:
    """Classifier backbone settings."""

    name: str = "smallcnn"
    width: int = 32
    dropout: float = 0.1

    def validate(self) -> None:
        if self.name not in VALID_MODELS:
            raise ValueError(f"Unknown model {self.name!r}; expected {VALID_MODELS}")
        if self.width <= 0:
            raise ValueError("width must be positive")


@dataclass
class OptimConfig:
    """Optimisation schedule shared by every loss function.

    Attributes:
        select: Which checkpoint is evaluated. ``final`` keeps the weights of
            the last epoch (fixed-budget comparison); ``best`` keeps the epoch
            with the lowest ``val_sel`` NLL. ``final`` is the default because
            the selection split is small and picking an epoch on it adds noise
            that differs between losses.
        early_stop_patience: Epochs without improvement before stopping;
            ``0`` disables early stopping.
    """

    name: str = "sgd"
    lr: float = 0.05
    momentum: float = 0.9
    weight_decay: float = 5e-4
    epochs: int = 30
    scheduler: str = "cosine"
    warmup_epochs: int = 0
    amp: bool = True
    grad_clip: float = 0.0
    early_stop_patience: int = 0
    select: str = "final"

    def validate(self) -> None:
        if self.name not in VALID_OPTIMIZERS:
            raise ValueError(f"Unknown optimiser {self.name!r}")
        if self.scheduler not in VALID_SCHEDULERS:
            raise ValueError(f"Unknown scheduler {self.scheduler!r}")
        if self.select not in ("final", "best"):
            raise ValueError(f"Unknown checkpoint selection {self.select!r}")
        if self.epochs <= 0:
            raise ValueError("epochs must be positive")


@dataclass
class LossConfig:
    """Loss settings.

    Attributes:
        name: One of ``ce``, ``focal``, ``bsce`` (weighted loss, no detach) and
            ``bsce_gra`` (gradient-level weighting, detached weight).
        gamma: Focal focusing parameter, or the outer exponent alpha of the
            generalised Brier score for the BSCE variants.
        norm: Norm order beta of the generalised Brier score. ``norm=2`` with
            ``gamma=2`` reduces to the classical Brier score.
    """

    name: str = "ce"
    gamma: float = 2.0
    norm: float = 2.0

    def validate(self) -> None:
        if self.name not in VALID_LOSSES:
            raise ValueError(f"Unknown loss {self.name!r}; expected {VALID_LOSSES}")
        if self.gamma <= 0 or self.norm <= 0:
            raise ValueError("gamma and norm must be positive")


@dataclass
class ExperimentConfig:
    """Full experiment specification."""

    name: str
    seed: int = 1
    output_dir: str = "results/raw"
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    tags: list[str] = field(default_factory=list)
    notes: str = ""

    def validate(self) -> None:
        for part in (self.data, self.model, self.optim, self.loss):
            part.validate()
        if self.seed < 0:
            raise ValueError("seed must be non-negative")

    @property
    def run_id(self) -> str:
        """Directory-safe identifier of one (experiment, seed) run."""
        return f"{self.name}_seed{self.seed}"

    @property
    def run_dir(self) -> Path:
        """Directory holding every artefact of this run."""
        return Path(self.output_dir) / self.run_id

    def to_dict(self) -> dict[str, Any]:
        """Serialise to plain dictionaries."""
        return asdict(self)

    def save(self, path: Path) -> None:
        """Persist the resolved configuration next to the run artefacts."""
        write_json(Path(path), self.to_dict())

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ExperimentConfig:
        """Build a configuration from a nested dictionary."""
        return cls(
            name=str(payload["name"]),
            seed=int(payload.get("seed", 1)),
            output_dir=str(payload.get("output_dir", "results/raw")),
            data=_build(DataConfig, payload.get("data", {})),
            model=_build(ModelConfig, payload.get("model", {})),
            optim=_build(OptimConfig, payload.get("optim", {})),
            loss=_build(LossConfig, payload.get("loss", {})),
            tags=list(payload.get("tags", [])),
            notes=str(payload.get("notes", "")),
        )

    @classmethod
    def from_yaml(cls, path: Path | str) -> ExperimentConfig:
        """Load and validate a YAML configuration file."""
        text = Path(path).read_text(encoding="utf-8")
        payload = yaml.safe_load(text)
        if not isinstance(payload, dict):
            raise ValueError(f"Config {path} must be a mapping at top level")
        config = cls.from_dict(payload)
        config.validate()
        return config


def _build(cls: type, payload: dict[str, Any]) -> Any:
    """Instantiate a nested dataclass, rejecting unknown keys."""
    allowed = {item.name for item in fields(cls)}
    unknown = set(payload) - allowed
    if unknown:
        raise ValueError(f"Unknown keys for {cls.__name__}: {sorted(unknown)}")
    return cls(**payload)
