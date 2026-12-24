"""Unit tests for adaptive branch-attention spatial-frequency fusion."""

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
    build_model,
)
from src.training.train import load_layered_config
from src.training.trainer import Trainer, load_model_weights_safe, load_trusted_checkpoint


def _sample_normalized_batch(
    batch_size: int = 2,
    size: int = 64,
    seed: int = 0,
) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    rgb = torch.rand(batch_size, 3, size, size, generator=generator)
    return normalize_rgb_tensor(rgb, preset="xception41")


def test_attention_model_initialization_and_validation() -> None:
    model = HybridFusionClassifier(
        pretrained=False,
        frequency_mode="both",
        fusion_mode="attention",
        attention_hidden_dim=128,
        dropout=0.4,
    )

    assert model.fusion_mode == "attention"
    assert model.attention_hidden_dim == 128
    assert isinstance(model.spatial_attn_norm, torch.nn.LayerNorm)
    assert isinstance(model.freq_attn_norm, torch.nn.LayerNorm)
    assert isinstance(model.attention_scorer, torch.nn.Sequential)
    assert model.spatial_attn_norm.normalized_shape == (2048,)
    assert model.freq_attn_norm.normalized_shape == (256,)
    assert isinstance(model.attention_scorer[0], torch.nn.Linear)
    assert model.attention_scorer[0].in_features == 2304
    assert model.attention_scorer[0].out_features == 128
    assert isinstance(model.attention_scorer[2], torch.nn.Linear)
    assert model.attention_scorer[2].in_features == 128
    assert model.attention_scorer[2].out_features == 2
    assert isinstance(model.attention_scorer[3], torch.nn.Softmax)

    # Concat mode must not register any attention parameters
    concat_model = HybridFusionClassifier(pretrained=False, fusion_mode="concat")
    assert concat_model.spatial_attn_norm is None
    assert concat_model.freq_attn_norm is None
    assert concat_model.attention_scorer is None
    assert all("attn" not in name for name in concat_model.state_dict())

    with pytest.raises(ValueError, match="attention_hidden_dim"):
        HybridFusionClassifier(
            pretrained=False,
            fusion_mode="attention",
            attention_hidden_dim=0,
        )


def test_attention_weights_properties_and_initial_equivalence_to_concat() -> None:
    torch.manual_seed(42)
    concat_model = HybridFusionClassifier(
        pretrained=False,
        frequency_mode="both",
        fusion_mode="concat",
        dropout=0.0,
        input_normalization="xception41",
    )
    attn_model = HybridFusionClassifier(
        pretrained=False,
        frequency_mode="both",
        fusion_mode="attention",
        attention_hidden_dim=128,
        dropout=0.0,
        input_normalization="xception41",
    )

    # Copy branch and fusion head weights from concat into attention
    missing, unexpected = attn_model.load_state_dict(concat_model.state_dict(), strict=False)
    assert unexpected == []
    assert all("attn" in key or "attention_scorer" in key for key in missing)

    concat_model.eval()
    attn_model.eval()

    x = _sample_normalized_batch(batch_size=3, size=64, seed=7)
    with torch.no_grad():
        logits, weights = attn_model.forward_with_attention(x)
        forward_logits = attn_model(x)
        concat_logits = concat_model(x)
        attn_fused = attn_model.extract_fused_embedding(x)
        concat_fused = concat_model.extract_fused_embedding(x)

    assert logits.shape == (3, 2)
    assert weights.shape == (3, 2)
    assert torch.isfinite(logits).all()
    assert torch.isfinite(weights).all()
    assert (weights >= 0.0).all()
    assert torch.allclose(weights.sum(dim=1), torch.ones(3), atol=1e-6)
    assert torch.allclose(weights, torch.full((3, 2), 0.5), atol=1e-6)
    assert torch.allclose(logits, forward_logits, atol=1e-6)
    assert torch.allclose(attn_fused, concat_fused, atol=1e-6)
    assert torch.allclose(logits, concat_logits, atol=1e-6)

    with pytest.raises(ValueError, match="fusion_mode='attention'"):
        concat_model.forward_with_attention(x)


@pytest.mark.parametrize("frequency_mode", ["fft", "dct", "both"])
def test_attention_fusion_across_frequency_modes(frequency_mode: str) -> None:
    model = HybridFusionClassifier(
        pretrained=False,
        frequency_mode=frequency_mode,
        fusion_mode="attention",
        attention_hidden_dim=128,
        input_normalization="xception41",
    )
    model.eval()
    x = _sample_normalized_batch(batch_size=2, size=64, seed=11)
    with torch.no_grad():
        logits, weights = model.forward_with_attention(x)

    assert logits.shape == (2, 2)
    assert weights.shape == (2, 2)
    assert torch.isfinite(logits).all()
    assert torch.isfinite(weights).all()
    assert (weights >= 0.0).all()
    assert torch.allclose(weights.sum(dim=1), torch.ones(2), atol=1e-6)
    assert torch.allclose(weights, torch.full((2, 2), 0.5), atol=1e-6)


def test_attention_fusion_299_resolution_and_parameter_overhead() -> None:
    concat_model = HybridFusionClassifier(
        pretrained=False,
        frequency_mode="both",
        fusion_mode="concat",
        embedding_dim=256,
    )
    attn_model = HybridFusionClassifier(
        pretrained=False,
        frequency_mode="both",
        fusion_mode="attention",
        embedding_dim=256,
        attention_hidden_dim=128,
        input_normalization="xception41",
    )

    concat_counts = concat_model.count_parameters()
    attn_counts = attn_model.count_parameters()
    # Expected attention params:
    # LayerNorm(2048): 4096; LayerNorm(256): 512; Linear(2304, 128): 295040; Linear(128, 2): 258
    expected_extra = (2048 * 2) + (256 * 2) + (2304 * 128 + 128) + (128 * 2 + 2)
    assert attn_counts["total"] - concat_counts["total"] == expected_extra
    assert attn_counts["trainable"] == attn_counts["total"]

    attn_model.eval()
    x_299 = _sample_normalized_batch(batch_size=2, size=299, seed=3)
    with torch.no_grad():
        logits, weights = attn_model.forward_with_attention(x_299)
    assert logits.shape == (2, 2)
    assert weights.shape == (2, 2)
    assert torch.allclose(weights.sum(dim=1), torch.ones(2), atol=1e-6)


def test_attention_gradient_flow_and_backbone_freezing() -> None:
    torch.manual_seed(0)
    model = HybridFusionClassifier(
        pretrained=False,
        frequency_mode="both",
        fusion_mode="attention",
        attention_hidden_dim=128,
        dropout=0.0,
        input_normalization="xception41",
    )
    model.train()

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
    criterion = torch.nn.CrossEntropyLoss()
    x = _sample_normalized_batch(batch_size=2, size=64, seed=5)
    targets = torch.tensor([0, 1], dtype=torch.long)

    # Step 1 moves the zero-initialized attention output linear layer off zero
    optimizer.zero_grad(set_to_none=True)
    logits_1, weights_1 = model.forward_with_attention(x)
    assert logits_1.requires_grad and weights_1.requires_grad
    loss_1 = criterion(logits_1, targets)
    loss_1.backward()
    assert model.attention_scorer[2].weight.grad is not None
    assert torch.count_nonzero(model.attention_scorer[2].weight.grad) > 0
    optimizer.step()

    # Step 2 must yield non-zero finite gradients through all branches and attention layers
    optimizer.zero_grad(set_to_none=True)
    logits_2, weights_2 = model.forward_with_attention(x)
    loss_2 = criterion(logits_2, targets)
    loss_2.backward()

    spatial_grads = [
        p.grad for p in model.spatial_branch.backbone.parameters() if p.grad is not None
    ]
    freq_grads = [p.grad for p in model.frequency_branch.parameters() if p.grad is not None]
    assert len(spatial_grads) > 0 and all(torch.isfinite(g).all() for g in spatial_grads)
    assert any(torch.count_nonzero(g) > 0 for g in spatial_grads)
    assert len(freq_grads) > 0 and all(torch.isfinite(g).all() for g in freq_grads)
    assert any(torch.count_nonzero(g) > 0 for g in freq_grads)

    for param in (
        model.spatial_attn_norm.weight,
        model.freq_attn_norm.weight,
        model.attention_scorer[0].weight,
        model.attention_scorer[2].weight,
        model.fusion_classifier[0].weight,
    ):
        assert param.grad is not None
        assert torch.isfinite(param.grad).all()
        assert torch.count_nonzero(param.grad) > 0

    assert not torch.allclose(weights_2.detach(), torch.full((2, 2), 0.5), atol=1e-7)

    # Freezing spatial backbone must leave frequency, attention, and fusion head trainable
    model.set_backbone_trainable(False)
    assert all(not p.requires_grad for p in model.spatial_branch.backbone.parameters())
    assert all(p.requires_grad for p in model.frequency_branch.parameters())
    assert all(p.requires_grad for p in model.spatial_attn_norm.parameters())
    assert all(p.requires_grad for p in model.freq_attn_norm.parameters())
    assert all(p.requires_grad for p in model.attention_scorer.parameters())
    assert all(p.requires_grad for p in model.fusion_classifier.parameters())


def test_attention_config_isolation_factory_and_gradcam_targets() -> None:
    concat_cfg = load_layered_config(
        "configs/default.yaml",
        override_configs=["configs/hybrid_fusion.yaml"],
        cli_overrides=["model.pretrained=false"],
    )
    attn_cfg = load_layered_config(
        "configs/default.yaml",
        override_configs=["configs/hybrid_attention.yaml"],
        cli_overrides=["model.pretrained=false"],
    )

    assert attn_cfg["project"]["seed"] == 42
    assert attn_cfg["data"]["image_size"] == 299
    assert attn_cfg["data"]["mean"] == [0.5, 0.5, 0.5]
    assert attn_cfg["data"]["std"] == [0.5, 0.5, 0.5]

    assert attn_cfg["model"]["architecture"] == "hybrid_fusion"
    assert attn_cfg["model"]["spatial_backbone"] == "xception41"
    assert attn_cfg["model"]["frequency_mode"] == "both"
    assert attn_cfg["model"]["fusion_mode"] == "attention"
    assert attn_cfg["model"]["attention_hidden_dim"] == 128
    assert attn_cfg["model"]["embedding_dim"] == 256
    assert attn_cfg["model"]["dropout"] == pytest.approx(0.4)
    assert attn_cfg["model"]["num_classes"] == 2
    assert attn_cfg["model"]["freeze_backbone"] is False

    # Controlled training hyperparameter parity with concat fusion config
    for key in (
        "epochs",
        "batch_size",
        "eval_batch_size",
        "grad_accum_steps",
        "learning_rate",
        "weight_decay",
        "optimizer",
        "scheduler",
        "early_stopping_patience",
        "early_stopping_min_delta",
        "monitor_metric",
        "monitor_mode",
    ):
        assert attn_cfg["training"][key] == concat_cfg["training"][key]

    for key in ("checkpoint_dir", "results_dir", "logs_dir"):
        assert "hybrid_attention" in attn_cfg["paths"][key]
        assert attn_cfg["paths"][key] != concat_cfg["paths"][key]
        assert "/content/drive" not in attn_cfg["paths"][key]

    attn_model = build_model(attn_cfg)
    assert isinstance(attn_model, HybridFusionClassifier)
    assert attn_model.fusion_mode == "attention"
    assert attn_model.attention_hidden_dim == 128
    assert attn_model.frequency_branch.frequency_transform.input_mean == XCEPTION41_MEAN
    assert attn_model.frequency_branch.frequency_transform.input_std == XCEPTION41_STD

    # GradCAM targets remain valid in attention mode
    x = _sample_normalized_batch(batch_size=1, size=64, seed=2)
    spatial_cam = GradCAM(model=attn_model, target_layers=attn_model.get_target_layers())
    freq_cam = GradCAM(model=attn_model, target_layers=attn_model.get_frequency_target_layers())
    assert spatial_cam(input_tensor=x, targets=None).shape == (1, 64, 64)
    assert freq_cam(input_tensor=x, targets=None).shape == (1, 64, 64)

    # Preserve existing model factory behavior
    assert build_model(concat_cfg).fusion_mode == "concat"
    assert isinstance(
        build_model(load_layered_config("configs/default.yaml", ["configs/xception.yaml"], ["model.pretrained=false"])),
        XceptionDeepfakeClassifier,
    )
    assert isinstance(
        build_model(load_layered_config("configs/default.yaml", ["configs/fft_cnn.yaml"])),
        FrequencyCNNClassifier,
    )


def test_attention_cpu_smoke_training_and_checkpoint_compatibility(tmp_path) -> None:
    cfg = load_layered_config(
        "configs/default.yaml",
        override_configs=["configs/hybrid_attention.yaml"],
        cli_overrides=[
            f"paths.checkpoint_dir={(tmp_path / 'ckpts').as_posix()}",
            f"paths.results_dir={(tmp_path / 'res').as_posix()}",
            f"paths.logs_dir={(tmp_path / 'logs').as_posix()}",
            "compute.device=cpu",
            "compute.amp=false",
            "model.pretrained=false",
            "training.epochs=2",
            "training.batch_size=4",
            "training.grad_accum_steps=1",
            "training.learning_rate=0.001",
            "training.early_stopping_patience=5",
        ],
    )

    model = build_model(cfg)
    assert isinstance(model, HybridFusionClassifier)

    spatial_init = next(model.spatial_branch.backbone.parameters()).detach().clone()
    freq_init = model.frequency_branch.features[0].conv.weight.detach().clone()
    attn_hidden_init = model.attention_scorer[0].weight.detach().clone()
    attn_out_init = model.attention_scorer[2].weight.detach().clone()
    fusion_init = model.fusion_classifier[0].weight.detach().clone()

    x_norm = _sample_normalized_batch(batch_size=8, size=64, seed=13)
    y = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1], dtype=torch.long)
    loader = DataLoader(TensorDataset(x_norm, y), batch_size=4, shuffle=False)

    trainer = Trainer(model=model, config=cfg)
    result = trainer.fit(train_loader=loader, val_loader=loader, test_loader=loader)

    assert result.epochs_completed == 2
    assert result.test_metrics is not None
    assert (tmp_path / "ckpts" / "best.pth").is_file()
    assert (tmp_path / "ckpts" / "last.pth").is_file()

    assert not torch.equal(next(model.spatial_branch.backbone.parameters()).detach(), spatial_init)
    assert not torch.equal(model.frequency_branch.features[0].conv.weight.detach(), freq_init)
    assert not torch.equal(model.attention_scorer[0].weight.detach(), attn_hidden_init)
    assert not torch.equal(model.attention_scorer[2].weight.detach(), attn_out_init)
    assert not torch.equal(model.fusion_classifier[0].weight.detach(), fusion_init)

    ckpt = load_trusted_checkpoint(tmp_path / "ckpts" / "last.pth", map_location="cpu")
    assert ckpt["epoch"] == 2

    reloaded = build_model(cfg)
    load_model_weights_safe(reloaded, tmp_path / "ckpts" / "best.pth", device="cpu")
    reloaded.eval()
    model.eval()
    with torch.no_grad():
        logits_orig, weights_orig = model.forward_with_attention(x_norm[:3])
        logits_loaded, weights_loaded = reloaded.forward_with_attention(x_norm[:3])
        assert torch.allclose(logits_orig, logits_loaded, atol=1e-6)
        assert torch.allclose(weights_orig, weights_loaded, atol=1e-6)

    # Verify original concat checkpoint save/load remains strictly compatible
    concat_model = HybridFusionClassifier(
        pretrained=False,
        fusion_mode="concat",
        input_normalization="xception41",
    )
    concat_ckpt_path = tmp_path / "concat_state.pt"
    torch.save(concat_model.state_dict(), concat_ckpt_path)

    reloaded_concat = HybridFusionClassifier(
        pretrained=False,
        fusion_mode="concat",
        input_normalization="xception41",
    )
    loaded_state = torch.load(concat_ckpt_path, map_location="cpu", weights_only=True)
    reloaded_concat.load_state_dict(loaded_state, strict=True)
    concat_model.eval()
    reloaded_concat.eval()
    with torch.no_grad():
        assert torch.allclose(concat_model(x_norm[:2]), reloaded_concat(x_norm[:2]), atol=1e-6)
