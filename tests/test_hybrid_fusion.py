"""Unit tests for HybridFusionClassifier, config loading, Grad-CAM layers, and CPU smoke training."""

from __future__ import annotations

import pytest
import torch
from pytorch_grad_cam import GradCAM
from torch.utils.data import DataLoader, TensorDataset

from src.data import XCEPTION41_MEAN, XCEPTION41_STD, normalize_rgb_tensor
from src.models import (
    FrequencyCNNClassifier,
    HybridFusionClassifier,
    XceptionDeepfakeClassifier,
    build_hybrid_fusion_model,
    build_model,
)
from src.training.train import load_layered_config
from src.training.trainer import Trainer, load_model_weights_safe, load_trusted_checkpoint


def test_hybrid_fusion_embeddings_logits_and_modes() -> None:
    x_norm = normalize_rgb_tensor(torch.rand(2, 3, 299, 299), preset="xception41")

    expected_channels = {"fft": 3, "dct": 3, "both": 6}
    for mode, in_ch in expected_channels.items():
        model = HybridFusionClassifier(
            spatial_backbone="xception41",
            pretrained=False,
            frequency_mode=mode,
            fusion_mode="concat",
            embedding_dim=256,
            dropout=0.4,
            input_mean=XCEPTION41_MEAN,
            input_std=XCEPTION41_STD,
        )
        assert model.spatial_embedding_dim == 2048
        assert model.frequency_embedding_dim == 256
        assert model.fused_embedding_dim == 2304
        assert model.frequency_branch.features[0].conv.in_channels == in_ch

        # Unused standalone heads must not remain as trainable parameters
        assert list(model.spatial_branch.classifier.parameters()) == []
        assert list(model.frequency_branch.classifier.parameters()) == []

        model.eval()
        with torch.no_grad():
            spatial_emb = model.extract_spatial_embedding(x_norm)
            freq_emb = model.extract_frequency_embedding(x_norm)
            fused_emb = model.extract_fused_embedding(x_norm)
            logits = model(x_norm)

        assert tuple(spatial_emb.shape) == (2, 2048)
        assert tuple(freq_emb.shape) == (2, 256)
        assert tuple(fused_emb.shape) == (2, 2304)
        assert torch.allclose(fused_emb, torch.cat((spatial_emb, freq_emb), dim=1))
        assert tuple(logits.shape) == (2, 2)
        assert torch.isfinite(logits).all()
        assert not torch.allclose(torch.softmax(logits, dim=-1), logits)


def test_hybrid_fusion_validation_and_unsupported_modes() -> None:
    with pytest.raises(ValueError, match="Unsupported fusion_mode"):
        HybridFusionClassifier(pretrained=False, fusion_mode="attention")
    with pytest.raises(ValueError):
        HybridFusionClassifier(pretrained=False, frequency_mode="wavelet")
    with pytest.raises(ValueError):
        HybridFusionClassifier(pretrained=False, num_classes=1)
    with pytest.raises(ValueError):
        HybridFusionClassifier(pretrained=False, embedding_dim=0)
    with pytest.raises(ValueError):
        HybridFusionClassifier(pretrained=False, dropout=1.0)
    with pytest.raises(TypeError):
        build_hybrid_fusion_model("invalid")  # type: ignore[arg-type]


def test_hybrid_fusion_gradient_flow_across_all_components() -> None:
    model = HybridFusionClassifier(
        spatial_backbone="xception41",
        pretrained=False,
        frequency_mode="both",
        fusion_mode="concat",
        input_mean=XCEPTION41_MEAN,
        input_std=XCEPTION41_STD,
    )
    x = normalize_rgb_tensor(torch.rand(2, 3, 64, 64), preset="xception41").requires_grad_(True)
    logits = model(x)
    loss = logits.sum()
    loss.backward()

    assert x.grad is not None and torch.isfinite(x.grad).all()

    spatial_param = next(model.spatial_branch.backbone.parameters())
    freq_conv_param = model.frequency_branch.features[0].conv.weight
    fusion_first_weight = model.fusion_classifier[0].weight
    fusion_last_weight = model.fusion_classifier[-1].weight

    for param in (spatial_param, freq_conv_param, fusion_first_weight, fusion_last_weight):
        assert param.grad is not None
        assert torch.isfinite(param.grad).all()
        assert float(param.grad.abs().sum()) > 0.0


def test_hybrid_fusion_spatial_backbone_freezing_and_param_counts() -> None:
    model = HybridFusionClassifier(
        spatial_backbone="xception41",
        pretrained=False,
        frequency_mode="both",
        freeze_backbone=True,
        input_mean=XCEPTION41_MEAN,
        input_std=XCEPTION41_STD,
    )

    frozen_counts = model.count_parameters()
    assert frozen_counts["frozen"] > 0
    assert frozen_counts["trainable"] > 0

    assert all(not p.requires_grad for p in model.spatial_branch.backbone.parameters())
    assert all(p.requires_grad for p in model.frequency_branch.parameters())
    assert all(p.requires_grad for p in model.fusion_classifier.parameters())

    model.set_backbone_trainable(True)
    unfrozen_counts = model.count_parameters()
    assert unfrozen_counts["frozen"] == 0
    assert unfrozen_counts["trainable"] == unfrozen_counts["total"]


def test_hybrid_fusion_gradcam_target_layers() -> None:
    model = HybridFusionClassifier(
        spatial_backbone="xception41",
        pretrained=False,
        frequency_mode="both",
        input_mean=XCEPTION41_MEAN,
        input_std=XCEPTION41_STD,
    )
    model.eval()

    spatial_layers = model.get_target_layers()
    freq_layers = model.get_frequency_target_layers()
    assert len(spatial_layers) == 1
    assert len(freq_layers) == 1
    assert isinstance(spatial_layers[0], torch.nn.Conv2d)
    assert isinstance(freq_layers[0], torch.nn.Conv2d)
    assert spatial_layers[0] is not freq_layers[0]

    x = normalize_rgb_tensor(torch.rand(1, 3, 64, 64), preset="xception41")
    spatial_cam = GradCAM(model=model, target_layers=spatial_layers)
    freq_cam = GradCAM(model=model, target_layers=freq_layers)

    spatial_map = spatial_cam(input_tensor=x, targets=None)
    freq_map = freq_cam(input_tensor=x, targets=None)
    assert spatial_map.shape == (1, 64, 64)
    assert freq_map.shape == (1, 64, 64)
    assert not torch.isnan(torch.from_numpy(spatial_map)).any()
    assert not torch.isnan(torch.from_numpy(freq_map)).any()


def test_hybrid_fusion_config_factory_and_path_isolation() -> None:
    default_cfg = load_layered_config("configs/default.yaml")
    hybrid_cfg = load_layered_config(
        "configs/default.yaml",
        override_configs=["configs/hybrid_fusion.yaml"],
        cli_overrides=["model.pretrained=false"],
    )

    assert hybrid_cfg["project"]["seed"] == 42
    assert hybrid_cfg["data"]["image_size"] == 299
    assert hybrid_cfg["data"]["mean"] == [0.5, 0.5, 0.5]
    assert hybrid_cfg["data"]["std"] == [0.5, 0.5, 0.5]
    assert hybrid_cfg["augmentation"] == default_cfg["augmentation"]

    assert hybrid_cfg["model"]["architecture"] == "hybrid_fusion"
    assert hybrid_cfg["model"]["spatial_backbone"] == "xception41"
    assert hybrid_cfg["model"]["frequency_mode"] == "both"
    assert hybrid_cfg["model"]["fusion_mode"] == "concat"
    assert hybrid_cfg["model"]["embedding_dim"] == 256
    assert hybrid_cfg["model"]["dropout"] == pytest.approx(0.4)
    assert hybrid_cfg["model"]["num_classes"] == 2
    assert hybrid_cfg["model"]["freeze_backbone"] is False

    assert hybrid_cfg["training"]["epochs"] == 6
    assert hybrid_cfg["training"]["batch_size"] == 16
    assert hybrid_cfg["training"]["eval_batch_size"] == 32
    assert hybrid_cfg["training"]["grad_accum_steps"] == 2
    assert hybrid_cfg["training"]["learning_rate"] == pytest.approx(0.00002)
    assert hybrid_cfg["training"]["weight_decay"] == pytest.approx(0.0005)
    assert hybrid_cfg["training"]["early_stopping_patience"] == 2
    assert hybrid_cfg["training"]["early_stopping_min_delta"] == pytest.approx(0.001)
    assert hybrid_cfg["training"]["monitor_metric"] == "val_loss"
    assert hybrid_cfg["training"]["monitor_mode"] == "min"

    for key in ("checkpoint_dir", "results_dir", "logs_dir"):
        assert "hybrid_fusion" in hybrid_cfg["paths"][key]
        assert "/content/drive" not in hybrid_cfg["paths"][key]

    model = build_model(hybrid_cfg)
    assert isinstance(model, HybridFusionClassifier)
    assert model.frequency_branch.frequency_transform.input_mean == XCEPTION41_MEAN
    assert model.frequency_branch.frequency_transform.input_std == XCEPTION41_STD

    # Verify independent models remain compatible
    assert isinstance(
        build_model(load_layered_config("configs/default.yaml", ["configs/xception.yaml"], ["model.pretrained=false"])),
        XceptionDeepfakeClassifier,
    )
    assert isinstance(
        build_model(load_layered_config("configs/default.yaml", ["configs/fft_cnn.yaml"])),
        FrequencyCNNClassifier,
    )


def test_pretrained_flag_applies_only_to_spatial_branch(monkeypatch) -> None:
    import timm

    calls: list[dict[str, object]] = []
    real_create_model = timm.create_model

    def _recording_create_model(model_name, pretrained=False, **kwargs):
        calls.append({"model_name": model_name, "pretrained": pretrained})
        # Force pretrained=False locally so no network call occurs during test
        return real_create_model(model_name, pretrained=False, **kwargs)

    monkeypatch.setattr(timm, "create_model", _recording_create_model)
    cfg = load_layered_config("configs/default.yaml", override_configs=["configs/hybrid_fusion.yaml"])
    assert cfg["model"]["pretrained"] is True

    model = build_model(cfg)
    assert isinstance(model, HybridFusionClassifier)
    assert calls == [{"model_name": "xception41", "pretrained": True}]


def test_hybrid_fusion_checkpoint_and_cpu_smoke_training(tmp_path) -> None:
    cfg = load_layered_config(
        "configs/default.yaml",
        override_configs=["configs/hybrid_fusion.yaml"],
        cli_overrides=[
            f"paths.checkpoint_dir={(tmp_path / 'ckpts').as_posix()}",
            f"paths.results_dir={(tmp_path / 'res').as_posix()}",
            f"paths.logs_dir={(tmp_path / 'logs').as_posix()}",
            "compute.device=cpu",
            "compute.amp=false",
            "model.pretrained=false",
            "training.epochs=1",
            "training.batch_size=4",
            "training.grad_accum_steps=1",
            "training.learning_rate=0.001",
        ],
    )

    model = build_model(cfg)
    assert isinstance(model, HybridFusionClassifier)

    spatial_init = next(model.spatial_branch.backbone.parameters()).detach().clone()
    freq_init = model.frequency_branch.features[0].conv.weight.detach().clone()
    fusion_init = model.fusion_classifier[0].weight.detach().clone()

    x_norm = normalize_rgb_tensor(torch.rand(8, 3, 64, 64), preset="xception41")
    y = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1], dtype=torch.long)
    loader = DataLoader(TensorDataset(x_norm, y), batch_size=4, shuffle=False)

    trainer = Trainer(model=model, config=cfg)
    result = trainer.fit(train_loader=loader, val_loader=loader, test_loader=loader)

    assert result.epochs_completed == 1
    assert result.test_metrics is not None
    assert (tmp_path / "ckpts" / "best.pth").is_file()
    assert (tmp_path / "ckpts" / "last.pth").is_file()

    # Confirm optimizer updated both branches and the fusion classifier
    assert not torch.equal(next(model.spatial_branch.backbone.parameters()).detach(), spatial_init)
    assert not torch.equal(model.frequency_branch.features[0].conv.weight.detach(), freq_init)
    assert not torch.equal(model.fusion_classifier[0].weight.detach(), fusion_init)

    # Verify checkpoint recovery & safe inference weight loading
    ckpt = load_trusted_checkpoint(tmp_path / "ckpts" / "last.pth", map_location="cpu")
    assert ckpt["epoch"] == 1

    reloaded = build_model(cfg)
    load_model_weights_safe(reloaded, tmp_path / "ckpts" / "best.pth", device="cpu")
    reloaded.eval()
    model.eval()
    with torch.no_grad():
        assert torch.allclose(model(x_norm[:2]), reloaded(x_norm[:2]))
