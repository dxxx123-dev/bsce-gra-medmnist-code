"""BSCE-GRA 复现项目的公共接口。"""

from bsce_gra.config import ExperimentConfig
from bsce_gra.losses import BSCELoss, CrossEntropyLoss, FocalLoss, build_loss
from bsce_gra.metrics import expected_calibration_error, full_metrics
from bsce_gra.models import SmallCNN, build_model
from bsce_gra.selective import aurc, selective_report

__all__ = [
    "BSCELoss",
    "CrossEntropyLoss",
    "ExperimentConfig",
    "FocalLoss",
    "SmallCNN",
    "aurc",
    "build_loss",
    "build_model",
    "expected_calibration_error",
    "full_metrics",
    "selective_report",
]

__version__ = "0.1.0"
