"""Unit tests for spatial and frequency-domain Grad-CAM explainability."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from torch import nn

from src.data import IMAGENET_MEAN, IMAGENET_STD, XCEPTION41_MEAN, XCEPTION41_STD, normalize_rgb_tensor
from src.evaluation import (
    GradCAMExplainer,
    GradCAMResult,
    apply_heatmap_colormap,
    create_spatial_overlay,
    generate_gradcam,
    normalize_cam_map,
    resize_cam_map,
    resolve_attribution_domain_and_layer,
    save_spatial_overlay,
    save_spectral_heatmap,
    tensor_to_rgb_uint8,
)
from src.models import FrequencyCNNClassifier, HybridFusionClassifier, XceptionDeepfakeClassifier


def _normalized_batch(
    batch_size: int = 2,
    size: int = 64,
    preset: str = "xception41",
    seed: int = 10,
) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    rgb = torch.rand(batch_size, 3, size, size, generator=generator)
    return rgb, normalize_rgb_tensor(rgb, preset=preset)


def test_constant_map_normalization_and_resizing() -> None:
    zero_map = np.zeros((7, 7), dtype=np.float32)
    flat_map = np.full((7, 7), 4.25, dtype=np.float32)
    varied_map = np.array([[0.0, 2.0], [4.0, 8.0]], dtype=np.float32)

    norm_zero = normalize_cam_map(zero_map)
    norm_flat = normalize_cam_map(flat_map)
    norm_batch = normalize_cam_map(np.stack((flat_map, np.pad(varied_map, ((0, 5), (0, 5))))))

    assert np.isfinite(norm_zero).all() and np.array_equal(norm_zero, zero_map)
    assert np.isfinite(norm_flat).all() and np.all(norm_flat == 0.0)
    assert norm_batch.shape == (2, 7, 7)
    assert np.all(norm_batch[0] == 0.0)
    assert float(norm_batch[1].min()) == pytest.approx(0.0)
    assert float(norm_batch[1].max()) == pytest.approx(1.0)

    resized = resize_cam_map(norm_batch, (64, 48))
    assert resized.shape == (2, 64, 48)
    assert np.isfinite(resized).all()

    with pytest.raises(ValueError, match="NaN or Inf"):
        normalize_cam_map(np.array([[np.nan, 0.0], [1.0, 2.0]], dtype=np.float32))


def test_zero_gradient_model_returns_finite_constant_cam() -> None:
    class _TinyZeroGradSpatialModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv2d(3, 4, kernel_size=3, padding=1)
            self.head = nn.Linear(4, 2)
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)

        def get_target_layers(self) -> list[nn.Module]:
            return [self.conv]

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            feats = torch.relu(self.conv(x)).mean(dim=(2, 3))
            return self.head(feats)

    model = _TinyZeroGradSpatialModel()
    _, x_norm = _normalized_batch(batch_size=1, size=32)
    result = generate_gradcam(model, x_norm, domain="spatial")

    assert result.heatmaps.shape == (1, 32, 32)
    assert np.isfinite(result.heatmaps).all()
    assert np.all(result.heatmaps == 0.0)


def test_spatial_and_frequency_domain_validation() -> None:
    xception = XceptionDeepfakeClassifier(pretrained=False)
    freq_cnn = FrequencyCNNClassifier(frequency_mode="fft", input_normalization="xception41")
    hybrid = HybridFusionClassifier(
        pretrained=False,
        frequency_mode="both",
        fusion_mode="concat",
        input_normalization="xception41",
    )

    assert resolve_attribution_domain_and_layer(xception, domain=None)[0] == "spatial"
    assert resolve_attribution_domain_and_layer(freq_cnn, domain=None)[0] == "frequency"
    assert resolve_attribution_domain_and_layer(hybrid, domain="spatial")[1] is hybrid.get_target_layers()[-1]
    assert (
        resolve_attribution_domain_and_layer(hybrid, domain="frequency")[1]
        is hybrid.get_frequency_target_layers()[-1]
    )

    with pytest.raises(ValueError, match="Unsupported attribution domain"):
        GradCAMExplainer(xception, domain="temporal")
    with pytest.raises(ValueError, match="only supports domain='spatial'"):
        GradCAMExplainer(xception, domain="frequency")
    with pytest.raises(ValueError, match="only supports domain='frequency'"):
        GradCAMExplainer(freq_cnn, domain="spatial")


def test_target_selection_batched_targets_and_outputs() -> None:
    model = XceptionDeepfakeClassifier(backbone_name="xception41", pretrained=False)
    explainer = GradCAMExplainer(model, domain="spatial")
    _, x_norm = _normalized_batch(batch_size=2, size=64, seed=4)

    res_auto = explainer.explain(x_norm, target_class=None)
    assert isinstance(res_auto, GradCAMResult)
    assert res_auto.domain == "spatial"
    assert res_auto.heatmaps.shape == (2, 64, 64)
    assert res_auto.heatmaps.dtype == np.float32
    assert np.isfinite(res_auto.heatmaps).all()
    assert float(res_auto.heatmaps.min()) >= 0.0
    assert float(res_auto.heatmaps.max()) <= 1.0
    assert res_auto.logits.shape == (2, 2)
    assert res_auto.probabilities.shape == (2, 2)
    assert torch.allclose(res_auto.probabilities.sum(dim=1), torch.ones(2), atol=1e-5)
    assert torch.equal(res_auto.target_classes, res_auto.predicted_classes)
    assert res_auto.attention_weights is None

    res_real = explainer.explain(x_norm, target_class=0)
    res_fake = explainer.explain(x_norm, target_class=1, output_size=(96, 80))
    res_mixed = explainer.explain(x_norm, target_class=[1, 0])

    assert torch.equal(res_real.target_classes, torch.tensor([0, 0]))
    assert torch.equal(res_fake.target_classes, torch.tensor([1, 1]))
    assert res_fake.heatmaps.shape == (2, 96, 80)
    assert torch.equal(res_mixed.target_classes, torch.tensor([1, 0]))

    res_tensor_targets = explainer.explain(x_norm, target_class=torch.tensor([0, 1]))
    assert torch.equal(res_tensor_targets.target_classes, torch.tensor([0, 1]))

    with pytest.raises(ValueError, match="out of range"):
        explainer.explain(x_norm, target_class=2)
    with pytest.raises(ValueError, match="Expected 2 per-sample"):
        explainer.explain(x_norm, target_class=[0])
    with pytest.raises(TypeError, match="not bool"):
        explainer.explain(x_norm, target_class=True)


@pytest.mark.parametrize("frequency_mode", ["fft", "dct", "both"])
def test_frequency_cnn_gradcam_all_modes(frequency_mode: str) -> None:
    model = FrequencyCNNClassifier(
        frequency_mode=frequency_mode,
        embedding_dim=256,
        input_normalization="xception41",
    )
    _, x_norm = _normalized_batch(batch_size=2, size=64, seed=9)
    res = generate_gradcam(model, x_norm, domain="frequency", target_class=[0, 1])

    assert res.domain == "frequency"
    assert res.heatmaps.shape == (2, 64, 64)
    assert np.isfinite(res.heatmaps).all()
    assert float(res.heatmaps.min()) >= 0.0
    assert float(res.heatmaps.max()) <= 1.0
    assert res.attention_weights is None


@pytest.mark.parametrize("fusion_mode", ["concat", "attention"])
def test_hybrid_fusion_spatial_and_frequency_gradcam(fusion_mode: str) -> None:
    model = HybridFusionClassifier(
        pretrained=False,
        frequency_mode="both",
        fusion_mode=fusion_mode,
        attention_hidden_dim=128,
        input_normalization="xception41",
    )
    _, x_norm = _normalized_batch(batch_size=2, size=64, seed=12)

    spatial_res = generate_gradcam(model, x_norm, domain="spatial", target_class=1)
    freq_res = generate_gradcam(model, x_norm, domain="frequency", target_class=0)

    assert spatial_res.domain == "spatial"
    assert freq_res.domain == "frequency"
    assert spatial_res.heatmaps.shape == (2, 64, 64)
    assert freq_res.heatmaps.shape == (2, 64, 64)
    assert np.isfinite(spatial_res.heatmaps).all() and np.isfinite(freq_res.heatmaps).all()
    assert torch.allclose(spatial_res.logits, freq_res.logits, atol=1e-5)

    if fusion_mode == "attention":
        assert spatial_res.attention_weights is not None
        assert spatial_res.attention_weights.shape == (2, 2)
        assert torch.allclose(spatial_res.attention_weights.sum(dim=1), torch.ones(2), atol=1e-5)
        no_attn = generate_gradcam(model, x_norm, domain="spatial", return_attention=False)
        assert no_attn.attention_weights is None
    else:
        assert spatial_res.attention_weights is None
        assert freq_res.attention_weights is None


def test_frozen_backbone_and_inference_contexts() -> None:
    xception_frozen = XceptionDeepfakeClassifier(pretrained=False, freeze_backbone=True)
    hybrid_frozen = HybridFusionClassifier(
        pretrained=False,
        frequency_mode="both",
        fusion_mode="attention",
        freeze_backbone=True,
        input_normalization="xception41",
    )

    with torch.no_grad():
        _, x_no_grad = _normalized_batch(batch_size=1, size=64, seed=15)
        res_xception = generate_gradcam(xception_frozen, x_no_grad, domain="spatial")
        assert res_xception.heatmaps.shape == (1, 64, 64)
        assert np.isfinite(res_xception.heatmaps).all()

    with torch.inference_mode():
        _, x_infer = _normalized_batch(batch_size=1, size=64, seed=16)
        assert x_infer.is_inference()
        res_spatial = generate_gradcam(hybrid_frozen, x_infer, domain="spatial")
        res_freq = generate_gradcam(hybrid_frozen, x_infer, domain="frequency")
        assert res_spatial.heatmaps.shape == (1, 64, 64)
        assert res_freq.heatmaps.shape == (1, 64, 64)
        assert res_spatial.attention_weights is not None

    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
        _, x_half_ctx = _normalized_batch(batch_size=1, size=64, seed=17)
        res_fp32 = generate_gradcam(hybrid_frozen, x_half_ctx.to(torch.bfloat16), domain="frequency")
        assert res_fp32.logits.dtype == torch.float32
        assert res_fp32.probabilities.dtype == torch.float32
        assert res_fp32.heatmaps.dtype == np.float32
        assert np.isfinite(res_fp32.heatmaps).all()


def test_state_restoration_grad_preservation_bn_invariance_and_hook_cleanup() -> None:
    model = FrequencyCNNClassifier(frequency_mode="fft", input_normalization="xception41")
    model.train()  # Intentionally start in train mode
    _, x_norm = _normalized_batch(batch_size=2, size=64, seed=21)

    bn_layer = model.features[0].bn
    assert bn_layer.running_mean is not None
    bn_mean_before = bn_layer.running_mean.detach().clone()
    bn_batches_before = bn_layer.num_batches_tracked.detach().clone()

    # Populate an existing parameter gradient and confirm Grad-CAM does not mutate it
    sentinel_param = model.classifier.weight
    sentinel_param.grad = torch.full_like(sentinel_param, 3.5)
    other_param = model.features[0].conv.weight
    assert other_param.grad is None

    explainer = GradCAMExplainer(model, domain="frequency")
    assert len(explainer.target_layer._forward_hooks) == 0

    result = explainer.explain(x_norm, target_class=1)
    assert result.heatmaps.shape == (2, 64, 64)
    assert model.training is True
    assert len(explainer.target_layer._forward_hooks) == 0
    assert other_param.grad is None
    assert torch.equal(sentinel_param.grad, torch.full_like(sentinel_param, 3.5))
    assert torch.equal(bn_layer.running_mean, bn_mean_before)
    assert torch.equal(bn_layer.num_batches_tracked, bn_batches_before)

    # Confirm hook cleanup and training-state restoration even when an exception occurs
    with pytest.raises(ValueError, match="out of range"):
        explainer.explain(x_norm, target_class=99)
    assert model.training is True
    assert len(explainer.target_layer._forward_hooks) == 0

    model.eval()
    with pytest.raises(ValueError):
        explainer.explain(torch.randn(2, 1, 64, 64))
    assert model.training is False
    assert len(explainer.target_layer._forward_hooks) == 0


def test_rgb_alignment_opencv_conversion_and_spectral_saving(tmp_path: Path) -> None:
    # Verify exact normalization reversal and RGB spatial alignment
    unit_img = torch.zeros(3, 32, 48, dtype=torch.float32)
    unit_img[0, :, :24] = 1.0  # Pure red left half
    unit_img[2, :, 24:] = 0.5  # Half-blue right half

    x_xcep = normalize_rgb_tensor(unit_img.unsqueeze(0), mean=XCEPTION41_MEAN, std=XCEPTION41_STD)
    x_inet = normalize_rgb_tensor(unit_img.unsqueeze(0), mean=IMAGENET_MEAN, std=IMAGENET_STD)

    recovered_xcep = tensor_to_rgb_uint8(x_xcep[0], input_normalization="xception41")
    recovered_inet = tensor_to_rgb_uint8(x_inet[0], input_normalization="imagenet")
    expected_rgb = np.round(unit_img.permute(1, 2, 0).numpy() * 255.0).astype(np.uint8)

    assert recovered_xcep.shape == (32, 48, 3)
    assert np.allclose(recovered_xcep, expected_rgb, atol=1)
    assert np.allclose(recovered_inet, expected_rgb, atol=1)

    low_res_cam = np.array([[1.0, 0.0], [0.5, 0.2]], dtype=np.float32)
    heatmap_rgb = apply_heatmap_colormap(low_res_cam)
    assert heatmap_rgb.shape == (2, 2, 3) and heatmap_rgb.dtype == np.uint8

    # alpha=0.0 yields exact unnormalized RGB image without channel swap
    overlay_id = create_spatial_overlay(
        x_xcep[0],
        low_res_cam,
        alpha=0.0,
        input_normalization="xception41",
        domain="spatial",
    )
    assert overlay_id.shape == (32, 48, 3)
    assert np.allclose(overlay_id, expected_rgb, atol=1)

    overlay_blend = create_spatial_overlay(
        x_xcep[0],
        low_res_cam,
        alpha=0.45,
        input_normalization="xception41",
        domain="spatial",
    )
    assert overlay_blend.shape == (32, 48, 3) and overlay_blend.dtype == np.uint8

    # Saving overlay via OpenCV must preserve RGB channel layout (Red on left half, Blue on right)
    overlay_path = save_spatial_overlay(overlay_id, tmp_path / "spatial_overlay.png")
    assert overlay_path.is_file()
    read_rgb = cv2.cvtColor(cv2.imread(str(overlay_path)), cv2.COLOR_BGR2RGB)
    assert read_rgb.shape == (32, 48, 3)
    assert int(read_rgb[:, :24, 0].mean()) > 240 and int(read_rgb[:, :24, 2].mean()) < 10
    assert int(read_rgb[:, 24:, 2].mean()) > 115 and int(read_rgb[:, 24:, 0].mean()) < 10

    # Block overlaying frequency CAM onto spatial facial RGB image
    with pytest.raises(ValueError, match="Frequency-domain attribution"):
        create_spatial_overlay(recovered_xcep, low_res_cam, domain="frequency")

    for mode in ("fft", "dct", "both"):
        out_file = save_spectral_heatmap(
            np.random.rand(64, 64).astype(np.float32),
            tmp_path / f"spectral_{mode}.png",
            frequency_mode=mode,
            prediction_text="Pred: Fake (1) | Prob(Fake)=0.52",
            spectrum=np.random.rand(3, 64, 64).astype(np.float32),
        )
        assert out_file.is_file()


def test_gradcam_exploration_notebook_is_valid_nbformat() -> None:
    nb_path = Path("notebooks/04_gradcam_exploration.ipynb")
    assert nb_path.is_file()
    payload = json.loads(nb_path.read_text(encoding="utf-8"))
    assert payload["nbformat"] == 4
    assert len(payload["cells"]) >= 8
