"""Spatial-frequency fusion classifier (concatenation and branch attention) for DeepGuard-AI."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import torch
from torch import nn

from src.models.frequency_cnn import FrequencyCNNClassifier
from src.models.xception import XceptionDeepfakeClassifier

SUPPORTED_FUSION_MODES: tuple[str, ...] = ("concat", "attention")


class HybridFusionClassifier(nn.Module):
    """Hybrid classifier fusing spatial Xception and frequency CNN embeddings.

    Supports feature concatenation (``fusion_mode="concat"``) and lightweight scalar
    branch attention (``fusion_mode="attention"``). Both branches consume the same
    normalized RGB input tensor ``(B, 3, H, W)``: the spatial branch operates directly
    on the standardized image, while the frequency branch inverts normalization inside
    ``FrequencyTransform`` before computing FFT/DCT features.
    """

    def __init__(
        self,
        spatial_backbone: str = "xception41",
        pretrained: bool = True,
        frequency_mode: str = "both",
        fusion_mode: str = "concat",
        embedding_dim: int = 256,
        attention_hidden_dim: int = 128,
        dropout: float = 0.4,
        num_classes: int = 2,
        freeze_backbone: bool = False,
        input_mean: Sequence[float] | None = None,
        input_std: Sequence[float] | None = None,
        input_normalization: str | None = None,
    ) -> None:
        super().__init__()
        normalized_fusion = str(fusion_mode).strip().lower()
        if normalized_fusion not in SUPPORTED_FUSION_MODES:
            raise ValueError(
                f"Unsupported fusion_mode '{fusion_mode}'. "
                f"Supported modes: {list(SUPPORTED_FUSION_MODES)}."
            )
        if int(num_classes) != 2:
            raise ValueError(f"Expected num_classes=2 (Real=0, Fake=1), got {num_classes}.")
        if int(embedding_dim) < 1:
            raise ValueError(f"embedding_dim must be >= 1, got {embedding_dim}.")
        if int(attention_hidden_dim) < 1:
            raise ValueError(f"attention_hidden_dim must be >= 1, got {attention_hidden_dim}.")
        if not 0.0 <= float(dropout) < 1.0:
            raise ValueError(f"dropout must be in [0.0, 1.0), got {dropout}.")

        self.fusion_mode = normalized_fusion
        self.embedding_dim = int(embedding_dim)
        self.attention_hidden_dim = int(attention_hidden_dim)
        self.dropout_prob = float(dropout)
        self.num_classes = int(num_classes)

        self.spatial_branch = XceptionDeepfakeClassifier(
            backbone_name=spatial_backbone,
            pretrained=pretrained,
            num_classes=self.num_classes,
            dropout=self.dropout_prob,
            freeze_backbone=freeze_backbone,
        )
        self.frequency_branch = FrequencyCNNClassifier(
            frequency_mode=frequency_mode,
            num_classes=self.num_classes,
            embedding_dim=self.embedding_dim,
            dropout=self.dropout_prob,
            input_mean=input_mean,
            input_std=input_std,
            input_normalization=input_normalization,
        )

        # Strip unused standalone classification heads so no dead trainable params remain.
        self.spatial_branch.classifier = nn.Identity()
        self.frequency_branch.classifier = nn.Identity()

        self.spatial_embedding_dim = self._infer_spatial_embedding_dim()
        self.frequency_embedding_dim = self._infer_frequency_embedding_dim()
        self.fused_embedding_dim = self.spatial_embedding_dim + self.frequency_embedding_dim

        # Avoid registering attention submodules in concat mode to preserve existing checkpoints.
        if self.fusion_mode == "attention":
            self.spatial_attn_norm: nn.LayerNorm | None = nn.LayerNorm(self.spatial_embedding_dim)
            self.freq_attn_norm: nn.LayerNorm | None = nn.LayerNorm(self.frequency_embedding_dim)
            attn_output_layer = nn.Linear(self.attention_hidden_dim, 2)
            # Zero-init final projection so softmax yields [0.5, 0.5] and 2 * alpha == 1 at step 0.
            nn.init.zeros_(attn_output_layer.weight)
            nn.init.zeros_(attn_output_layer.bias)
            self.attention_scorer: nn.Sequential | None = nn.Sequential(
                nn.Linear(self.fused_embedding_dim, self.attention_hidden_dim),
                nn.ReLU(inplace=False),
                attn_output_layer,
                nn.Softmax(dim=1),
            )
        else:
            self.spatial_attn_norm = None
            self.freq_attn_norm = None
            self.attention_scorer = None

        self.fusion_classifier = nn.Sequential(
            nn.Linear(self.fused_embedding_dim, self.embedding_dim),
            nn.ReLU(inplace=False),
            nn.Dropout(p=self.dropout_prob),
            nn.Linear(self.embedding_dim, self.num_classes),
        )

        if freeze_backbone:
            self.set_backbone_trainable(False)

    def _infer_spatial_embedding_dim(self) -> int:
        feature_dim = getattr(self.spatial_branch, "feature_dim", None)
        if isinstance(feature_dim, int) and feature_dim > 0:
            return feature_dim
        was_training = self.spatial_branch.training
        self.spatial_branch.eval()
        with torch.no_grad():
            probe = torch.zeros(1, 3, 224, 224)
            out = self.spatial_branch.extract_embedding(probe)
        self.spatial_branch.train(was_training)
        return int(out.shape[1])

    def _infer_frequency_embedding_dim(self) -> int:
        emb_dim = getattr(self.frequency_branch, "embedding_dim", None)
        if isinstance(emb_dim, int) and emb_dim > 0:
            return emb_dim
        was_training = self.frequency_branch.training
        self.frequency_branch.eval()
        with torch.no_grad():
            probe = torch.zeros(1, 3, 64, 64)
            out = self.frequency_branch.extract_embedding(probe)
        self.frequency_branch.train(was_training)
        return int(out.shape[1])

    def extract_spatial_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """Return spatial backbone embedding of shape ``(B, spatial_embedding_dim)``."""
        return self.spatial_branch.extract_embedding(x)

    def extract_frequency_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """Return frequency CNN embedding of shape ``(B, frequency_embedding_dim)``."""
        return self.frequency_branch.extract_embedding(x)

    def _compute_attention_weights(
        self,
        spatial_emb: torch.Tensor,
        freq_emb: torch.Tensor,
    ) -> torch.Tensor:
        if (
            self.spatial_attn_norm is None
            or self.freq_attn_norm is None
            or self.attention_scorer is None
        ):
            raise RuntimeError(
                "Attention modules are only initialized when fusion_mode='attention'."
            )
        norm_spatial = self.spatial_attn_norm(spatial_emb)
        norm_freq = self.freq_attn_norm(freq_emb)
        attn_input = torch.cat((norm_spatial, norm_freq), dim=1)
        return self.attention_scorer(attn_input)

    def _fuse_branch_embeddings(
        self,
        spatial_emb: torch.Tensor,
        freq_emb: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.fusion_mode == "concat":
            return torch.cat((spatial_emb, freq_emb), dim=1), None

        attention_weights = self._compute_attention_weights(spatial_emb, freq_emb)
        alpha_spatial = attention_weights[:, 0:1]
        alpha_frequency = attention_weights[:, 1:2]
        weighted_spatial = 2.0 * alpha_spatial * spatial_emb
        weighted_frequency = 2.0 * alpha_frequency * freq_emb
        fused = torch.cat((weighted_spatial, weighted_frequency), dim=1)
        return fused, attention_weights

    def extract_fused_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """Compute fused spatial-frequency embedding of shape ``(B, fused_embedding_dim)``."""
        spatial_emb = self.extract_spatial_embedding(x)
        freq_emb = self.extract_frequency_embedding(x)
        fused, _ = self._fuse_branch_embeddings(spatial_emb, freq_emb)
        return fused

    def forward_with_attention(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(logits, attention_weights)`` in one pass without detaching tensors.

        Only supported when ``fusion_mode='attention'``. Branch attention weights reflect
        sample-level weighting between spatial and frequency embeddings and do not provide
        causal explanations or pixel-level localization.
        """
        if self.fusion_mode != "attention":
            raise ValueError(
                "forward_with_attention() requires fusion_mode='attention', "
                f"got fusion_mode='{self.fusion_mode}'."
            )
        spatial_emb = self.extract_spatial_embedding(x)
        freq_emb = self.extract_frequency_embedding(x)
        fused, attention_weights = self._fuse_branch_embeddings(spatial_emb, freq_emb)
        assert attention_weights is not None
        logits = self.fusion_classifier(fused)
        return logits, attention_weights

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return raw two-class classification logits of shape ``(B, 2)``."""
        fused = self.extract_fused_embedding(x)
        return self.fusion_classifier(fused)

    def set_backbone_trainable(self, trainable: bool) -> None:
        """Freeze or unfreeze only the spatial backbone; frequency, attention, and head stay trainable."""
        self.spatial_branch.set_backbone_trainable(trainable)
        for param in self.frequency_branch.parameters():
            param.requires_grad = True
        for module in (self.spatial_attn_norm, self.freq_attn_norm, self.attention_scorer):
            if module is not None:
                for param in module.parameters():
                    param.requires_grad = True
        for param in self.fusion_classifier.parameters():
            param.requires_grad = True

    def get_target_layers(self) -> list[nn.Module]:
        """Return spatial convolutional layer(s) for image-space Grad-CAM attribution."""
        return self.spatial_branch.get_target_layers()

    def get_frequency_target_layers(self) -> list[nn.Module]:
        """Return frequency CNN convolutional layer(s) for spectral-domain attribution.

        Note: Activation maps produced from these layers correspond to spatial locations
        in the 2D FFT/DCT magnitude spectra, not pixel coordinates in the original image.
        """
        return self.frequency_branch.get_target_layers()

    def count_parameters(self) -> dict[str, int]:
        """Return total, trainable, and frozen parameter counts across the hybrid model."""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {
            "total": int(total),
            "trainable": int(trainable),
            "frozen": int(total - trainable),
        }


def build_hybrid_fusion_model(
    config: Mapping[str, Any] | None = None,
    **overrides: Any,
) -> HybridFusionClassifier:
    """Instantiate ``HybridFusionClassifier`` from a model or full project config mapping."""
    if config is not None and not isinstance(config, Mapping):
        raise TypeError(
            f"build_hybrid_fusion_model expects a config mapping or None, got {type(config).__name__}"
        )

    cfg = dict(config or {})
    if isinstance(cfg.get("model"), Mapping):
        model_cfg = dict(cfg["model"])
        data_cfg = dict(cfg.get("data", {})) if isinstance(cfg.get("data"), Mapping) else {}
    else:
        model_cfg = dict(cfg)
        data_cfg = {}
    model_cfg.update(overrides)

    spatial_backbone = str(
        model_cfg.get("spatial_backbone", model_cfg.get("backbone_name", "xception41"))
    )
    input_mean = model_cfg.get("input_mean", data_cfg.get("mean"))
    input_std = model_cfg.get("input_std", data_cfg.get("std"))
    input_norm = model_cfg.get("input_normalization")

    return HybridFusionClassifier(
        spatial_backbone=spatial_backbone,
        pretrained=bool(model_cfg.get("pretrained", True)),
        frequency_mode=str(model_cfg.get("frequency_mode", "both")),
        fusion_mode=str(model_cfg.get("fusion_mode", "concat")),
        embedding_dim=int(model_cfg.get("embedding_dim", 256)),
        attention_hidden_dim=int(model_cfg.get("attention_hidden_dim", 128)),
        dropout=float(model_cfg.get("dropout", 0.4)),
        num_classes=int(model_cfg.get("num_classes", 2)),
        freeze_backbone=bool(model_cfg.get("freeze_backbone", False)),
        input_mean=input_mean,
        input_std=input_std,
        input_normalization=input_norm,
    )
