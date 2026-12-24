"""Unit tests for checkpoint loading, preprocessing, and image inference."""

from __future__ import annotations

from pathlib import Path
import time

import numpy as np
from PIL import Image
import pytest
import safetensors.torch
import timm
import torch

from src.data.frequency import IMAGENET_MEAN, IMAGENET_STD, XCEPTION41_MEAN, XCEPTION41_STD
from src.evaluation import GradCAMExplainer
from src.inference import (
    CheckpointError,
    DeepfakePredictor,
    FaceDetectionError,
    ImagePredictionResult,
)
from src.models import build_model
from src.preprocessing.face_extraction import FaceDetectionResult
from src.training.train import load_layered_config


class _MockFaceDetector:
    """Deterministic offline stand-in for FaceExtractor."""

    def __init__(self, bbox: tuple[int, int, int, int] | None = (8, 8, 56, 56)) -> None:
        self.bbox = bbox
        self.active_backend = "mock"

    def extract_face(self, image_rgb: np.ndarray) -> FaceDetectionResult | None:
        if self.bbox is None:
            return None
        x1, y1, x2, y2 = self.bbox
        crop = image_rgb[y1:y2, x1:x2]
        return FaceDetectionResult(
            image_rgb=crop,
            detected=True,
            bbox=self.bbox,
            confidence=0.99,
            backend_used="mock",
            fallback_reason=None,
        )


def _save_state_checkpoint(
    cfg_override: str,
    dest: Path,
    *,
    use_safetensors: bool = False,
    seed: int = 123,
) -> tuple[dict[str, object], torch.nn.Module]:
    torch.manual_seed(seed)
    cfg = load_layered_config(
        "configs/default.yaml",
        override_configs=[cfg_override],
        cli_overrides=["model.pretrained=false"],
    )
    model = build_model(cfg)
    model.eval()
    if use_safetensors:
        safetensors.torch.save_file(model.state_dict(), str(dest))
    else:
        torch.save({"model_state_dict": model.state_dict()}, dest)
    return cfg, model


@pytest.mark.parametrize(
    ("config_path", "expected_size", "expected_mean", "expected_std", "use_safetensors"),
    [
        ("configs/xception.yaml", 224, IMAGENET_MEAN, IMAGENET_STD, True),
        ("configs/xception_regularized.yaml", 299, XCEPTION41_MEAN, XCEPTION41_STD, False),
        ("configs/fft_cnn.yaml", 299, XCEPTION41_MEAN, XCEPTION41_STD, False),
        ("configs/dct_cnn.yaml", 299, XCEPTION41_MEAN, XCEPTION41_STD, False),
        ("configs/frequency_cnn_both.yaml", 299, XCEPTION41_MEAN, XCEPTION41_STD, False),
        ("configs/hybrid_fusion.yaml", 299, XCEPTION41_MEAN, XCEPTION41_STD, False),
        ("configs/hybrid_attention.yaml", 299, XCEPTION41_MEAN, XCEPTION41_STD, True),
    ],
)
def test_predictor_supports_all_six_architectures_offline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    config_path: str,
    expected_size: int,
    expected_mean: tuple[float, float, float],
    expected_std: tuple[float, float, float],
    use_safetensors: bool,
) -> None:
    ext = "safetensors" if use_safetensors else "pth"
    ckpt_path = tmp_path / f"model.{ext}"
    _, ref_model = _save_state_checkpoint(
        config_path,
        ckpt_path,
        use_safetensors=use_safetensors,
        seed=42,
    )

    real_create = timm.create_model

    def _guard_create(model_name, pretrained=False, **kwargs):
        assert pretrained is False
        return real_create(model_name, pretrained=False, **kwargs)

    monkeypatch.setattr(timm, "create_model", _guard_create)

    predictor = DeepfakePredictor(
        ckpt_path,
        config=config_path,
        device="cpu",
    )
    assert predictor.image_size == expected_size
    assert predictor.mean == pytest.approx(expected_mean)
    assert predictor.std == pytest.approx(expected_std)

    rgb = np.random.default_rng(7).integers(0, 256, size=(96, 96, 3), dtype=np.uint8)
    result = predictor.predict_image(rgb)
    assert isinstance(result, ImagePredictionResult)
    assert result.predicted_class in (0, 1)
    assert result.predicted_label in ("Real", "Fake")
    assert result.real_probability + result.fake_probability == pytest.approx(1.0, abs=1e-5)
    assert result.inference_time_sec >= 0.0

    # Match direct model evaluation exactly
    tensor, _rgb, _, _ = predictor.preprocess_image(rgb)
    ref_model.eval()
    with torch.no_grad():
        ref_logits = ref_model(tensor.unsqueeze(0))[0]
    assert np.allclose(result.raw_logits, ref_logits.numpy(), atol=1e-5)


def test_checkpoint_validation_missing_incompatible_and_trusted_pickle(tmp_path: Path) -> None:
    # Missing file
    with pytest.raises(FileNotFoundError):
        DeepfakePredictor(tmp_path / "does_not_exist.pth", config="configs/fft_cnn.yaml")

    # Incompatible weights vs config
    fft_ckpt = tmp_path / "fft.pth"
    _save_state_checkpoint("configs/fft_cnn.yaml", fft_ckpt)
    with pytest.raises(CheckpointError, match="do not match architecture"):
        DeepfakePredictor(fft_ckpt, config="configs/xception.yaml", device="cpu")

    # Missing config for weights-only checkpoint
    with pytest.raises(CheckpointError, match="No configuration supplied"):
        DeepfakePredictor(fft_ckpt, config=None, device="cpu")

    # Empty/corrupt dict
    bad_ckpt = tmp_path / "empty.pth"
    torch.save({}, bad_ckpt)
    with pytest.raises(CheckpointError, match="empty"):
        DeepfakePredictor(bad_ckpt, config="configs/fft_cnn.yaml", device="cpu")

    # Full training checkpoint containing numpy rng state requires explicit trust_checkpoint=True
    cfg, model = _save_state_checkpoint("configs/fft_cnn.yaml", tmp_path / "unused.pth")
    full_ckpt = tmp_path / "trusted_training_ckpt.pth"
    torch.save(
        {
            "epoch": 2,
            "model_state_dict": model.state_dict(),
            "config": cfg,
            "rng_states": {"numpy": np.random.get_state()},
        },
        full_ckpt,
    )

    with pytest.raises(CheckpointError, match="trust_checkpoint=True"):
        DeepfakePredictor(full_ckpt, config=None, device="cpu", trust_checkpoint=False)

    trusted_predictor = DeepfakePredictor(
        full_ckpt,
        config=None,
        device="cpu",
        trust_checkpoint=True,
    )
    assert trusted_predictor.checkpoint_format == "trusted_checkpoint"
    assert trusted_predictor.image_size == 299


def test_image_inputs_preprocessing_batching_threshold_and_face_failure(tmp_path: Path) -> None:
    ckpt_path = tmp_path / "dct.pth"
    _save_state_checkpoint("configs/dct_cnn.yaml", ckpt_path, seed=9)
    predictor = DeepfakePredictor(ckpt_path, config="configs/dct_cnn.yaml", device="cpu")

    rng = np.random.default_rng(11)
    arr_rgb = rng.integers(0, 256, size=(80, 96, 3), dtype=np.uint8)
    pil_rgb = Image.fromarray(arr_rgb, mode="RGB")
    img_path = tmp_path / "sample.png"
    pil_rgb.save(img_path)

    res_arr = predictor.predict_image(arr_rgb)
    res_pil = predictor.predict_image(pil_rgb)
    res_path = predictor.predict_image(img_path)
    assert res_arr.fake_probability == pytest.approx(res_pil.fake_probability, abs=1e-6)
    assert res_arr.fake_probability == pytest.approx(res_path.fake_probability, abs=1e-6)

    # Batch inference matches single image predictions cleanly
    arr_rgb_2 = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
    single_2 = predictor.predict_image(arr_rgb_2)
    batch_res = predictor.predict_batch([arr_rgb, arr_rgb_2], batch_size=1)
    assert len(batch_res) == 2
    assert batch_res[0].fake_probability == pytest.approx(res_arr.fake_probability, abs=1e-6)
    assert batch_res[1].fake_probability == pytest.approx(single_2.fake_probability, abs=1e-6)

    # Configurable threshold overrides predicted class/label accurately
    fp = res_arr.fake_probability
    low_thresh = predictor.predict_image(arr_rgb, threshold=max(0.0, fp - 0.05))
    high_thresh = predictor.predict_image(arr_rgb, threshold=min(1.0, fp + 0.05))
    assert low_thresh.predicted_class == 1 and low_thresh.predicted_label == "Fake"
    assert high_thresh.predicted_class == 0 and high_thresh.predicted_label == "Real"

    # Reject bad image array shapes
    with pytest.raises(ValueError, match="3-channel RGB"):
        predictor.predict_image(np.zeros((32, 32), dtype=np.uint8))

    # Face detection mode: valid crop works; missing face MUST raise rather than substituting full frame
    crop_predictor = DeepfakePredictor(
        ckpt_path,
        config="configs/dct_cnn.yaml",
        device="cpu",
        face_mode="detect_crop",
        face_extractor=_MockFaceDetector(bbox=(10, 10, 70, 70)),
    )
    cropped_res = crop_predictor.predict_image(arr_rgb)
    assert cropped_res.face_detected is True
    assert cropped_res.face_bbox == (10, 10, 70, 70)

    failing_crop_predictor = DeepfakePredictor(
        ckpt_path,
        config="configs/dct_cnn.yaml",
        device="cpu",
        face_mode="detect_crop",
        face_extractor=_MockFaceDetector(bbox=None),
    )
    with pytest.raises(FaceDetectionError, match="silent full-frame fallback is disabled"):
        failing_crop_predictor.predict_image(arr_rgb)


def test_explanations_attention_weights_and_nested_gradcam_state_restoration(tmp_path: Path) -> None:
    ckpt_attn = tmp_path / "hybrid_attn.safetensors"
    _save_state_checkpoint(
        "configs/hybrid_attention.yaml",
        ckpt_attn,
        use_safetensors=True,
        seed=5,
    )
    predictor = DeepfakePredictor(
        ckpt_attn,
        config="configs/hybrid_attention.yaml",
        device="cpu",
    )

    rgb = np.random.default_rng(3).integers(0, 256, size=(128, 128, 3), dtype=np.uint8)
    pred_only = predictor.predict_image(rgb)
    assert pred_only.attention_weights is not None
    assert pred_only.attention_weights["spatial"] + pred_only.attention_weights["frequency"] == pytest.approx(
        1.0, abs=1e-5
    )

    exp = predictor.predict_with_explanation(rgb)
    assert exp.prediction.attention_weights is not None
    assert exp.spatial_heatmap is not None and exp.spatial_heatmap.shape == (299, 299)
    assert exp.spatial_overlay is not None and exp.spatial_overlay.shape == (299, 299, 3)
    assert exp.frequency_heatmap is not None and exp.frequency_heatmap.shape == (299, 299)
    assert exp.frequency_mode == "both"

    vis_dir = tmp_path / "vis_out"
    saved = exp.save_visualizations(vis_dir, prefix="test_img")
    assert set(saved.keys()) == {"spatial_overlay", "spectral_heatmap"}
    assert Path(saved["spatial_overlay"]).is_file()
    assert Path(saved["spectral_heatmap"]).is_file()
    assert len(list(vis_dir.iterdir())) == 2  # Original image is never copied

    # Verify nested mixed module train/eval states are restored exactly by GradCAMExplainer
    model = predictor.model
    model.train()
    model.spatial_branch.eval()
    assert model.training is True
    assert model.spatial_branch.training is False
    assert model.frequency_branch.training is True

    tensor, _, _, _ = predictor.preprocess_image(rgb)
    explainer = GradCAMExplainer(model, domain="spatial")
    _ = explainer.explain(tensor.unsqueeze(0))

    assert model.training is True
    assert model.spatial_branch.training is False
    assert model.frequency_branch.training is True
    for bn in model.spatial_branch.modules():
        if isinstance(bn, torch.nn.BatchNorm2d):
            assert bn.training is False

    # Restore mixed state cleanly even if GradCAM raises
    with pytest.raises(ValueError, match="out of range"):
        explainer.explain(tensor.unsqueeze(0), target_class=99)
    assert model.training is True
    assert model.spatial_branch.training is False
    assert model.frequency_branch.training is True
