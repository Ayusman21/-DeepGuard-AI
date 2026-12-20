"""Unit tests for XceptionNet spatial baseline model and factory."""

from __future__ import annotations

import pytest
import torch
from pytorch_grad_cam import GradCAM

from src.models import XceptionClassifier, XceptionDeepfakeClassifier, build_model, build_xception_model
from src.training.train import load_layered_config


def test_xception_forward_features_and_grad_flow() -> None:
    model = XceptionDeepfakeClassifier(
        backbone_name="xception",
        pretrained=False,
        num_classes=2,
        dropout=0.3,
    )
    assert model.backbone_name == "legacy_xception"
    assert model.feature_dim == 2048

    x = torch.randn(2, 3, 224, 224, requires_grad=True)
    spatial_map = model.extract_spatial_features(x)
    embedding = model.extract_embedding(x)
    logits = model(x)

    assert tuple(spatial_map.shape) == (2, 2048, 7, 7)
    assert tuple(embedding.shape) == (2, 2048)
    assert tuple(logits.shape) == (2, 2)

    loss = logits.sum()
    loss.backward()
    assert x.grad is not None
    assert model.classifier[1].weight.grad is not None


def test_xception_freeze_unfreeze_and_param_counts() -> None:
    model = XceptionDeepfakeClassifier(pretrained=False, freeze_backbone=True)
    counts_frozen = model.count_parameters()
    assert counts_frozen["frozen"] > 0
    assert counts_frozen["trainable"] == (2048 * 2 + 2)

    model.set_backbone_trainable(True)
    counts_unfrozen = model.count_parameters()
    assert counts_unfrozen["frozen"] == 0
    assert counts_unfrozen["trainable"] == counts_unfrozen["total"]


def test_xception_gradcam_target_layer_compatibility() -> None:
    model = XceptionDeepfakeClassifier(pretrained=False)
    model.eval()
    target_layers = model.get_target_layers()
    assert len(target_layers) == 1

    cam = GradCAM(model=model, target_layers=target_layers)
    heatmaps = cam(input_tensor=torch.randn(1, 3, 224, 224), targets=None)
    assert heatmaps.shape == (1, 224, 224)


def test_build_model_from_xception_config_and_validation() -> None:
    cfg = load_layered_config(
        "configs/default.yaml",
        override_configs=["configs/xception.yaml"],
        cli_overrides=["model.pretrained=false"],
    )
    model = build_model(cfg)
    assert isinstance(model, XceptionDeepfakeClassifier)

    with pytest.raises(ValueError):
        model(torch.randn(2, 1, 224, 224))
    with pytest.raises(ValueError):
        model(torch.randn(3, 224, 224))
    with pytest.raises(ValueError):
        XceptionDeepfakeClassifier(backbone_name="unknown_xception", pretrained=False)
    with pytest.raises(ValueError):
        build_model({"model": {"architecture": "nonexistent_arch"}})


def test_xception41_safetensors_architecture_and_factory_safety(monkeypatch) -> None:
    cfg = load_layered_config(
        "configs/default.yaml",
        override_configs=["configs/xception.yaml"],
        cli_overrides=["model.pretrained=false"],
    )
    assert cfg["model"]["backbone_name"] == "xception41"
    assert cfg["model"]["num_classes"] == 2

    model = build_model(cfg)
    assert model.backbone_name == "xception41"
    assert XceptionClassifier is XceptionDeepfakeClassifier

    x = torch.randn(2, 3, 224, 224)
    assert tuple(model.extract_spatial_features(x).shape) == (2, 2048, 7, 7)
    assert tuple(model(x).shape) == (2, 2)

    model.eval()
    cam = GradCAM(model=model, target_layers=model.get_target_layers())
    heatmaps = cam(input_tensor=x[:1], targets=None)
    assert heatmaps.shape == (1, 224, 224)

    # Guard against accidental positional bool passed as config mapping
    with pytest.raises(TypeError):
        build_xception_model(False)  # type: ignore[arg-type]

    # Guard against enforcing non-binary classes
    with pytest.raises(ValueError):
        XceptionDeepfakeClassifier(pretrained=False, num_classes=1)

    # Verify legacy_xception weights_only=True failure raises explicit error without silent fallback
    import timm

    def _raise_weights_only_error(*args, **kwargs):
        raise RuntimeError("weights_only=True blocked loading this checkpoint")

    monkeypatch.setattr(timm, "create_model", _raise_weights_only_error)
    with pytest.raises(RuntimeError, match="safetensors"):
        XceptionDeepfakeClassifier(backbone_name="legacy_xception", pretrained=True)
