"""XceptionNet spatial baseline classifier for two-class deepfake detection (Real=0, Fake=1)."""

from __future__ import annotations

import pickle
from typing import Any, Mapping

import timm
import torch
from torch import nn

SUPPORTED_XCEPTION_BACKBONES: dict[str, str] = {
    "xception": "legacy_xception",
    "legacy_xception": "legacy_xception",
    "xception41": "xception41",
    "xception41p": "xception41p",
    "xception65": "xception65",
    "xception65p": "xception65p",
    "xception71": "xception71",
}

SAFETENSORS_XCEPTION_BACKBONES: tuple[str, ...] = (
    "xception41",
    "xception41p",
    "xception65",
    "xception65p",
    "xception71",
)


class XceptionDeepfakeClassifier(nn.Module):
    """XceptionNet spatial classifier outputting two-class logits ``[batch_size, 2]``.

    Supports both ``xception41``/``xception41p``/``xception65``/``xception71`` (which load
    verified ImageNet weights via Hugging Face Hub ``model.safetensors`` without pickle
    deserialization) and ``legacy_xception`` (alias ``xception``) for offline/local evaluation.
    """

    def __init__(
        self,
        backbone_name: str = "xception41",
        pretrained: bool = True,
        num_classes: int = 2,
        dropout: float = 0.3,
        freeze_backbone: bool = False,
    ) -> None:
        super().__init__()
        if int(num_classes) != 2:
            raise ValueError(
                f"DeepGuard-AI is standardized around two-class classification (Real=0, Fake=1); "
                f"expected num_classes=2, got {num_classes}"
            )
        if not 0.0 <= float(dropout) < 1.0:
            raise ValueError(f"dropout must be in [0.0, 1.0), got {dropout}")

        normalized_name = str(backbone_name).strip().lower()
        if normalized_name not in SUPPORTED_XCEPTION_BACKBONES:
            raise ValueError(
                f"Unsupported Xception backbone '{backbone_name}'. "
                f"Supported options: {sorted(SUPPORTED_XCEPTION_BACKBONES.keys())}"
            )

        self.backbone_name = SUPPORTED_XCEPTION_BACKBONES[normalized_name]
        self.pretrained = bool(pretrained)
        self.num_classes = int(num_classes)
        self.dropout_prob = float(dropout)

        try:
            self.backbone = timm.create_model(
                self.backbone_name,
                pretrained=self.pretrained,
                num_classes=0,
                global_pool="avg",
            )
        except (RuntimeError, pickle.UnpicklingError) as exc:
            if self.pretrained and self.backbone_name == "legacy_xception":
                raise RuntimeError(
                    "Unable to safely load 'legacy_xception' pretrained weights under PyTorch "
                    "weights_only=True because its upstream Cadene .pth checkpoint uses legacy "
                    "pickle serialization. Use a safetensors-backed Xception architecture such as "
                    f"{list(SAFETENSORS_XCEPTION_BACKBONES)} (recommended: 'xception41') for "
                    "pretrained training, or set pretrained=False."
                ) from exc
            raise

        self.feature_dim: int = int(self.backbone.num_features)
        self.classifier = nn.Sequential(
            nn.Dropout(p=self.dropout_prob),
            nn.Linear(self.feature_dim, self.num_classes),
        )

        if freeze_backbone:
            self.set_backbone_trainable(False)

    def extract_spatial_features(self, x: torch.Tensor) -> torch.Tensor:
        """Return pre-pooling spatial feature maps of shape ``(B, C, H', W')``."""
        self._validate_input(x)
        return self.backbone.forward_features(x)

    def extract_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """Return global-pooled feature embedding of shape ``(B, feature_dim)``."""
        self._validate_input(x)
        return self.backbone(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute raw two-class classification logits of shape ``(B, 2)``."""
        embedding = self.extract_embedding(x)
        return self.classifier(embedding)

    def get_target_layers(self) -> list[nn.Module]:
        """Return a verified spatial convolutional layer for Grad-CAM attribution."""
        if hasattr(self.backbone, "conv4"):
            return [self.backbone.conv4]

        if hasattr(self.backbone, "blocks") and len(self.backbone.blocks) > 0:
            last_block = self.backbone.blocks[-1]
            stack = getattr(last_block, "stack", None)
            conv3 = getattr(stack, "conv3", None) if stack is not None else None
            conv_pw = getattr(conv3, "conv_pw", None) if conv3 is not None else None
            if isinstance(conv_pw, nn.Conv2d):
                return [conv_pw]

        last_conv: nn.Module | None = None
        for module in self.backbone.modules():
            if isinstance(module, nn.Conv2d):
                last_conv = module
        if last_conv is None:
            raise RuntimeError("No convolutional layer found in Xception backbone.")
        return [last_conv]

    def set_backbone_trainable(self, trainable: bool) -> None:
        """Freeze or unfreeze backbone parameters while keeping the classifier head trainable."""
        for param in self.backbone.parameters():
            param.requires_grad = bool(trainable)
        for param in self.classifier.parameters():
            param.requires_grad = True

    def count_parameters(self) -> dict[str, int]:
        """Return total, trainable, and frozen parameter counts."""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {
            "total": int(total),
            "trainable": int(trainable),
            "frozen": int(total - trainable),
        }

    @staticmethod
    def _validate_input(x: torch.Tensor) -> None:
        if x.ndim != 4:
            raise ValueError(f"Expected 4D input tensor (B, C, H, W), got shape {tuple(x.shape)}")
        if x.shape[1] != 3:
            raise ValueError(f"Expected 3-channel RGB input, got {x.shape[1]} channels")


def build_xception_model(
    model_cfg: Mapping[str, Any] | None = None,
    **overrides: Any,
) -> XceptionDeepfakeClassifier:
    """Instantiate ``XceptionDeepfakeClassifier`` from a model config mapping and overrides."""
    if model_cfg is not None and not isinstance(model_cfg, Mapping):
        raise TypeError(
            f"build_xception_model expects a configuration mapping or None, got {type(model_cfg).__name__}"
        )

    cfg = dict(model_cfg or {})
    if "model" in cfg and isinstance(cfg["model"], Mapping) and "architecture" not in cfg:
        cfg = dict(cfg["model"])
    cfg.update(overrides)

    return XceptionDeepfakeClassifier(
        backbone_name=str(cfg.get("backbone_name", "xception41")),
        pretrained=bool(cfg.get("pretrained", True)),
        num_classes=int(cfg.get("num_classes", 2)),
        dropout=float(cfg.get("dropout", 0.3)),
        freeze_backbone=bool(cfg.get("freeze_backbone", False)),
    )


# Backward compatibility alias
XceptionClassifier = XceptionDeepfakeClassifier


if __name__ == "__main__":
    demo_model = build_xception_model(pretrained=False)
    demo_model.eval()
    sample = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        out = demo_model(sample)
    print("Input shape:", tuple(sample.shape))
    print("Output shape:", tuple(out.shape))
