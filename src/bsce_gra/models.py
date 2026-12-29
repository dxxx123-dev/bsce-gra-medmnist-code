"""SmallCNN 和 ResNet-18 两个分类模型。"""

from __future__ import annotations

import torch
from torch import nn
from torchvision.models import resnet18

from bsce_gra.config import ModelConfig


class ConvBlock(nn.Module):
    """Two 3x3 convolutions followed by batch norm, ReLU and 2x downsampling."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the block."""
        return self.layers(x)


class SmallCNN(nn.Module):
    """Compact VGG-style classifier for 28-128 px medical images.

    Args:
        in_channels: Number of input channels.
        num_classes: Number of output logits.
        width: Base channel width; stages use ``width``, ``2*width``, ``4*width``.
        dropout: Dropout probability before the linear head.
    """

    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        width: int = 32,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(in_channels, width),
            ConvBlock(width, width * 2),
            ConvBlock(width * 2, width * 4),
            nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(width * 4, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map ``(B, C, H, W)`` images to ``(B, num_classes)`` logits."""
        return self.head(self.features(x))


class ResNet18Small(nn.Module):
    """ResNet-18 with a small-image stem (3x3/stride 1, no max pooling)."""

    def __init__(
        self, in_channels: int, num_classes: int, dropout: float = 0.0
    ) -> None:
        super().__init__()
        net = resnet18(weights=None)
        net.conv1 = nn.Conv2d(in_channels, 64, 3, stride=1, padding=1, bias=False)
        net.maxpool = nn.Identity()
        net.fc = nn.Linear(net.fc.in_features, num_classes)
        if dropout > 0:
            net.fc = nn.Sequential(nn.Dropout(dropout), net.fc)
        self.net = net

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map ``(B, C, H, W)`` images to ``(B, num_classes)`` logits."""
        return self.net(x)


def build_model(cfg: ModelConfig, in_channels: int, num_classes: int) -> nn.Module:
    """Instantiate a backbone from configuration."""
    if cfg.name == "smallcnn":
        return SmallCNN(in_channels, num_classes, width=cfg.width, dropout=cfg.dropout)
    if cfg.name == "resnet18s":
        return ResNet18Small(in_channels, num_classes, dropout=cfg.dropout)
    raise ValueError(f"Unknown model {cfg.name!r}")
