"""Frequency-domain CNN classifier for deepfake detection using FFT and DCT-II features."""

from __future__ import annotations

from typing import Any, Mapping, Sequence, cast

import torch
from torch import nn

from src.data.frequency import FrequencyMode, FrequencyTransform

SUPPORTED_FREQUENCY_ARCHITECTURES: dict[str, FrequencyMode] = {
    "fft_cnn": "fft",
    "dct_cnn": "dct",
    "frequency_cnn": "both",
}


class ConvBlock(nn.Module):
    """Convolution, batch normalization, ReLU, and 2x2 spatial downsampling."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=False)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return self.pool(x)


class FrequencyCNNClassifier(nn.Module):
    """Lightweight CNN over differentiable FFT and/or DCT-II magnitude maps.

    Converts normalized or ``[0, 1]`` RGB batches ``(B, 3, H, W)`` through
    ``FrequencyTransform`` and extracts a reusable ``embedding_dim`` representation
    and two-class raw logits ``(B, 2)`` (``Real = 0``, ``Fake = 1``).
    """

    def __init__(
        self,
        frequency_mode: str = "both",
        num_classes: int = 2,
        embedding_dim: int = 256,
        dropout: float = 0.4,
        input_mean: Sequence[float] | None = None,
        input_std: Sequence[float] | None = None,
        input_normalization: str | None = None,
    ) -> None:
        super().__init__()
        normalized_mode = str(frequency_mode).strip().lower()
        if normalized_mode not in {"fft", "dct", "both"}:
            raise ValueError(
                f"Unsupported frequency_mode '{frequency_mode}'. Expected 'fft', 'dct', or 'both'."
            )
        if int(num_classes) != 2:
            raise ValueError(
                f"Expected num_classes=2 (Real=0, Fake=1), got {num_classes}."
            )
        if int(embedding_dim) < 1:
            raise ValueError(f"embedding_dim must be >= 1, got {embedding_dim}.")
        if not 0.0 <= float(dropout) < 1.0:
            raise ValueError(f"dropout must be in [0.0, 1.0), got {dropout}.")

        self.frequency_mode: FrequencyMode = cast(FrequencyMode, normalized_mode)
        self.num_classes = int(num_classes)
        self.embedding_dim = int(embedding_dim)
        self.dropout_prob = float(dropout)

        self.frequency_transform = FrequencyTransform(
            mode=self.frequency_mode,
            input_normalization=input_normalization,
            mean=input_mean,
            std=input_std,
        )
        in_channels = self.frequency_transform.out_channels

        channels = (32, 64, 128, 256)
        blocks: list[nn.Module] = []
        prev_ch = in_channels
        for out_ch in channels:
            blocks.append(ConvBlock(prev_ch, out_ch))
            prev_ch = out_ch
        self.features = nn.Sequential(*blocks)

        self.pool = nn.AdaptiveAvgPool2d((4, 4))
        self.flatten = nn.Flatten(start_dim=1)
        pooled_dim = channels[-1] * 4 * 4  # 4096

        self.embedding_proj = nn.Sequential(
            nn.Linear(pooled_dim, self.embedding_dim),
            nn.ReLU(inplace=False),
        )
        self.dropout = nn.Dropout(p=self.dropout_prob)
        self.classifier = nn.Linear(self.embedding_dim, self.num_classes)

    def extract_frequency_features(self, x: torch.Tensor) -> torch.Tensor:
        """Compute spectral map once and return final convolutional feature maps ``(B, 256, H', W')``."""
        spectral = self.frequency_transform(x)
        return self.features(spectral)

    def extract_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """Return post-projection frequency embedding of shape ``(B, embedding_dim)``."""
        feature_maps = self.extract_frequency_features(x)
        pooled = self.flatten(self.pool(feature_maps))
        return self.embedding_proj(pooled)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return raw two-class classification logits of shape ``(B, 2)``."""
        embedding = self.extract_embedding(x)
        return self.classifier(self.dropout(embedding))

    def get_target_layers(self) -> list[nn.Module]:
        """Return final convolutional layer for frequency-domain Grad-CAM attribution."""
        last_block = cast(ConvBlock, self.features[-1])
        return [last_block.conv]

    def count_parameters(self) -> dict[str, int]:
        """Return total, trainable, and frozen parameter counts."""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {
            "total": int(total),
            "trainable": int(trainable),
            "frozen": int(total - trainable),
        }


def build_frequency_cnn_model(
    config: Mapping[str, Any] | None = None,
    **overrides: Any,
) -> FrequencyCNNClassifier:
    """Instantiate ``FrequencyCNNClassifier`` from a model or full project config mapping."""
    if config is not None and not isinstance(config, Mapping):
        raise TypeError(
            f"build_frequency_cnn_model expects a config mapping or None, got {type(config).__name__}"
        )

    cfg = dict(config or {})
    if isinstance(cfg.get("model"), Mapping):
        model_cfg = dict(cfg["model"])
        data_cfg = dict(cfg.get("data", {})) if isinstance(cfg.get("data"), Mapping) else {}
    else:
        model_cfg = dict(cfg)
        data_cfg = {}
    model_cfg.update(overrides)

    arch = str(model_cfg.get("architecture", "frequency_cnn")).strip().lower()
    if arch in {"fft_cnn", "dct_cnn"}:
        frequency_mode = SUPPORTED_FREQUENCY_ARCHITECTURES[arch]
    else:
        frequency_mode = str(model_cfg.get("frequency_mode", "both")).strip().lower()

    input_mean = model_cfg.get("input_mean", data_cfg.get("mean"))
    input_std = model_cfg.get("input_std", data_cfg.get("std"))
    input_norm = model_cfg.get("input_normalization")

    return FrequencyCNNClassifier(
        frequency_mode=frequency_mode,
        num_classes=int(model_cfg.get("num_classes", 2)),
        embedding_dim=int(model_cfg.get("embedding_dim", 256)),
        dropout=float(model_cfg.get("dropout", 0.4)),
        input_mean=input_mean,
        input_std=input_std,
        input_normalization=input_norm,
    )
