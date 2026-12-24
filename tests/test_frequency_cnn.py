"""Unit tests for FrequencyCNNClassifier, model factory, configs, and CPU smoke training."""

from __future__ import annotations

import pytest
import torch
from pytorch_grad_cam import GradCAM
from torch.utils.data import DataLoader, TensorDataset

from src.data import IMAGENET_MEAN, IMAGENET_STD, XCEPTION41_MEAN, XCEPTION41_STD, normalize_rgb_tensor
from src.models import (
    FrequencyCNNClassifier,
    XceptionDeepfakeClassifier,
    build_frequency_cnn_model,
    build_model,
)
from src.training.train import load_layered_config
from src.training.trainer import Trainer


def test_frequency_cnn_modes_channels_and_shapes() -> None:
    x_299 = torch.rand(2, 3, 299, 299)
    x_small = torch.rand(2, 3, 64, 64)

    expected_in_channels = {"fft": 3, "dct": 3, "both": 6}
    for mode, expected_ch in expected_in_channels.items():
        model = FrequencyCNNClassifier(frequency_mode=mode, embedding_dim=256, dropout=0.4)
        first_conv = model.features[0].conv
        assert first_conv.in_channels == expected_ch
        assert first_conv.out_channels == 32

        feat_299 = model.extract_frequency_features(x_299)
        emb_299 = model.extract_embedding(x_299)
        logits_299 = model(x_299)

        assert tuple(feat_299.shape) == (2, 256, 18, 18)
        assert tuple(emb_299.shape) == (2, 256)
        assert tuple(logits_299.shape) == (2, 2)
        assert torch.isfinite(logits_299).all()

        # Raw logits should not be softmax-normalized probabilities
        assert not torch.allclose(torch.softmax(logits_299, dim=-1), logits_299)

        logits_small = model(x_small)
        emb_small = model.extract_embedding(x_small)
        assert tuple(logits_small.shape) == (2, 2)
        assert tuple(emb_small.shape) == (2, 256)


def test_normalization_reversal_and_amp_float32_extraction() -> None:
    x_unit = torch.rand(2, 3, 64, 64)
    x_xcep = normalize_rgb_tensor(x_unit, preset="xception41")
    x_imgnet = normalize_rgb_tensor(x_unit, preset="imagenet")

    model_unit = FrequencyCNNClassifier(frequency_mode="both", dropout=0.0)
    model_xcep = FrequencyCNNClassifier(
        frequency_mode="both",
        dropout=0.0,
        input_mean=XCEPTION41_MEAN,
        input_std=XCEPTION41_STD,
    )
    model_imgnet = FrequencyCNNClassifier(
        frequency_mode="both",
        dropout=0.0,
        input_mean=IMAGENET_MEAN,
        input_std=IMAGENET_STD,
    )
    model_xcep.load_state_dict(model_unit.state_dict())
    model_imgnet.load_state_dict(model_unit.state_dict())
    model_unit.eval()
    model_xcep.eval()
    model_imgnet.eval()

    with torch.no_grad():
        ref_logits = model_unit(x_unit)
        xcep_logits = model_xcep(x_xcep)
        imgnet_logits = model_imgnet(x_imgnet)

    assert torch.allclose(ref_logits, xcep_logits, atol=1e-4)
    assert torch.allclose(ref_logits, imgnet_logits, atol=1e-4)

    # Unconfigured model rejects standardized negative values instead of misinterpreting them
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        model_unit(x_imgnet)

    # Forward under CPU bfloat16 autocast remains finite
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        amp_logits = model_xcep(x_xcep.to(torch.bfloat16))
        assert torch.isfinite(amp_logits).all()


def test_backpropagation_gradients_and_parameter_counts() -> None:
    counts_by_mode: dict[str, dict[str, int]] = {}
    for mode in ("fft", "dct", "both"):
        model = FrequencyCNNClassifier(
            frequency_mode=mode,
            input_mean=XCEPTION41_MEAN,
            input_std=XCEPTION41_STD,
        )
        counts = model.count_parameters()
        assert counts["frozen"] == 0
        assert counts["trainable"] == counts["total"]
        assert counts["total"] > 0
        counts_by_mode[mode] = counts

        x = normalize_rgb_tensor(torch.rand(2, 3, 64, 64), preset="xception41").requires_grad_(True)
        logits = model(x)
        loss = logits.sum()
        loss.backward()

        assert x.grad is not None
        assert torch.isfinite(x.grad).all()
        assert model.features[0].conv.weight.grad is not None
        assert torch.isfinite(model.features[0].conv.weight.grad).all()
        assert model.classifier.weight.grad is not None

    # Only first conv input channels differ: (6 - 3) * 32 * 3 * 3 = 864 parameters
    assert counts_by_mode["fft"]["total"] == counts_by_mode["dct"]["total"]
    assert counts_by_mode["both"]["total"] - counts_by_mode["fft"]["total"] == 864


def test_gradcam_target_layer_compatibility() -> None:
    model = FrequencyCNNClassifier(
        frequency_mode="both",
        input_mean=XCEPTION41_MEAN,
        input_std=XCEPTION41_STD,
    )
    model.eval()
    target_layers = model.get_target_layers()
    assert len(target_layers) == 1
    assert isinstance(target_layers[0], torch.nn.Conv2d)

    x = normalize_rgb_tensor(torch.rand(1, 3, 64, 64), preset="xception41")
    cam = GradCAM(model=model, target_layers=target_layers)
    heatmaps = cam(input_tensor=x, targets=None)
    assert heatmaps.shape == (1, 64, 64)
    assert not torch.isnan(torch.from_numpy(heatmaps)).any()


def test_model_factory_configs_and_xception_compatibility(monkeypatch) -> None:
    # Ensure no pretrained weights are ever downloaded for frequency models
    import timm

    monkeypatch.setattr(
        timm,
        "create_model",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("timm should not be called for frequency CNN")),
    )

    baseline_default = load_layered_config("configs/default.yaml")
    configs_expected = [
        ("configs/fft_cnn.yaml", "fft_cnn", "fft", 3),
        ("configs/dct_cnn.yaml", "dct_cnn", "dct", 3),
        ("configs/frequency_cnn_both.yaml", "frequency_cnn", "both", 6),
    ]

    seen_dirs: set[str] = set()
    for cfg_path, arch, mode, in_ch in configs_expected:
        cfg = load_layered_config("configs/default.yaml", override_configs=[cfg_path])
        assert cfg["project"]["seed"] == 42
        assert cfg["data"]["image_size"] == 299
        assert cfg["data"]["mean"] == [0.5, 0.5, 0.5]
        assert cfg["data"]["std"] == [0.5, 0.5, 0.5]
        assert cfg["augmentation"] == baseline_default["augmentation"]
        assert cfg["model"]["architecture"] == arch
        assert cfg["model"]["frequency_mode"] == mode
        assert cfg["model"]["pretrained"] is False
        assert cfg["model"]["dropout"] == pytest.approx(0.4)
        assert cfg["model"]["embedding_dim"] == 256
        assert cfg["training"]["batch_size"] == 16
        assert cfg["training"]["eval_batch_size"] == 32
        assert cfg["training"]["grad_accum_steps"] == 2
        assert cfg["training"]["learning_rate"] == pytest.approx(0.0002)
        assert cfg["training"]["weight_decay"] == pytest.approx(0.0005)
        assert cfg["training"]["epochs"] == 6
        assert cfg["training"]["early_stopping_patience"] == 2
        assert cfg["training"]["early_stopping_min_delta"] == pytest.approx(0.001)
        assert cfg["training"]["monitor_metric"] == "val_loss"
        assert cfg["training"]["monitor_mode"] == "min"

        for key in ("checkpoint_dir", "results_dir", "logs_dir"):
            path_str = cfg["paths"][key]
            assert "/content/drive" not in path_str
            assert path_str not in seen_dirs
            seen_dirs.add(path_str)

        model = build_model(cfg)
        assert isinstance(model, FrequencyCNNClassifier)
        assert model.frequency_mode == mode
        assert model.features[0].conv.in_channels == in_ch
        assert model.frequency_transform.input_mean == XCEPTION41_MEAN
        assert model.frequency_transform.input_std == XCEPTION41_STD

    # Direct build_frequency_cnn_model validation
    with pytest.raises(TypeError):
        build_frequency_cnn_model("invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        FrequencyCNNClassifier(frequency_mode="wavelet")
    with pytest.raises(ValueError):
        FrequencyCNNClassifier(num_classes=1)

    # Restore timm and verify Xception41 factory remains intact
    monkeypatch.undo()
    xcep_cfg = load_layered_config(
        "configs/default.yaml",
        override_configs=["configs/xception_regularized.yaml"],
        cli_overrides=["model.pretrained=false"],
    )
    xcep_model = build_model(xcep_cfg)
    assert isinstance(xcep_model, XceptionDeepfakeClassifier)
    assert xcep_model.backbone_name == "xception41"


def test_cpu_smoke_training_updates_parameters(tmp_path) -> None:
    cfg = load_layered_config(
        "configs/default.yaml",
        override_configs=["configs/frequency_cnn_both.yaml"],
        cli_overrides=[
            f"paths.checkpoint_dir={(tmp_path / 'ckpts').as_posix()}",
            f"paths.results_dir={(tmp_path / 'res').as_posix()}",
            f"paths.logs_dir={(tmp_path / 'logs').as_posix()}",
            "compute.device=cpu",
            "compute.amp=false",
            "training.epochs=1",
            "training.batch_size=4",
            "training.grad_accum_steps=1",
        ],
    )
    model = build_model(cfg)
    assert isinstance(model, FrequencyCNNClassifier)

    initial_conv_weight = model.features[0].conv.weight.detach().clone()
    initial_head_weight = model.classifier.weight.detach().clone()

    # Synthetic normalized RGB batch (xception41 mean/std = 0.5)
    x_unit = torch.rand(8, 3, 64, 64)
    x_norm = normalize_rgb_tensor(x_unit, preset="xception41")
    y = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1], dtype=torch.long)
    loader = DataLoader(TensorDataset(x_norm, y), batch_size=4, shuffle=False)

    trainer = Trainer(model=model, config=cfg)
    result = trainer.fit(train_loader=loader, val_loader=loader, test_loader=loader)

    assert result.epochs_completed == 1
    assert result.test_metrics is not None
    assert (tmp_path / "ckpts" / "best.pth").is_file()
    assert not torch.equal(model.features[0].conv.weight.detach(), initial_conv_weight)
    assert not torch.equal(model.classifier.weight.detach(), initial_head_weight)
