"""Unit tests for configuration parsing and validation."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from bsce_gra.config import ExperimentConfig, LossConfig


def test_config_roundtrip(tmp_path: Path) -> None:
    cfg = ExperimentConfig(name="unit", seed=7)
    path = tmp_path / "exp.yaml"
    path.write_text(yaml.safe_dump(cfg.to_dict()), encoding="utf-8")
    loaded = ExperimentConfig.from_yaml(path)
    assert loaded.seed == 7
    assert loaded.to_dict() == cfg.to_dict()


def test_run_dir_is_unique_per_seed(tmp_path: Path) -> None:
    cfg = ExperimentConfig(name="unit", output_dir=str(tmp_path), seed=3)
    assert cfg.run_id == "unit_seed3"
    assert cfg.run_dir == tmp_path / "unit_seed3"


def test_unknown_key_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text("name: x\ndata:\n  batchsize: 4\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown keys"):
        ExperimentConfig.from_yaml(path)


def test_invalid_loss_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown loss"):
        LossConfig(name="softmaxce").validate()


def test_invalid_resolution_is_rejected() -> None:
    cfg = ExperimentConfig(name="x")
    cfg.data.size = 32
    with pytest.raises(ValueError, match="size"):
        cfg.validate()


def test_calibration_fraction_bounds() -> None:
    cfg = ExperimentConfig(name="x")
    cfg.data.val_cal_fraction = 1.0
    with pytest.raises(ValueError, match="val_cal_fraction"):
        cfg.validate()


def test_committed_configs_are_valid() -> None:
    configs = sorted(Path("configs").glob("*.yaml"))
    assert configs, "no configuration files found"
    for path in configs:
        if path.name == "matrix.yaml":
            continue
        ExperimentConfig.from_yaml(path)
