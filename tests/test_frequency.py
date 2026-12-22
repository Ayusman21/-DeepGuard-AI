"""Tests for differentiable FFT and DCT-II frequency feature extraction."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import scipy.fft
import torch

from src.data import (
    DCTExtractor,
    FFTExtractor,
    FrequencyTransform,
    IMAGENET_MEAN,
    IMAGENET_STD,
    XCEPTION41_MEAN,
    XCEPTION41_STD,
    clear_dct_cache,
    create_dct_matrix,
    extract_dct_magnitude,
    extract_fft_magnitude,
    get_frequency_transform_from_config,
    normalize_rgb_tensor,
    unnormalize_rgb_tensor,
)
from src.training.train import load_layered_config


def test_output_shapes_and_modes() -> None:
    x = torch.rand(2, 3, 64, 64)

    fft_mod = FrequencyTransform(mode="fft")
    dct_mod = FrequencyTransform(mode="dct")
    both_mod = FrequencyTransform(mode="both")

    out_fft = fft_mod(x)
    out_dct = dct_mod(x)
    out_both = both_mod(x)

    assert torch.allclose(FFTExtractor()(x), out_fft)
    assert torch.allclose(DCTExtractor()(x), out_dct)

    assert fft_mod.out_channels == 3
    assert dct_mod.out_channels == 3
    assert both_mod.out_channels == 6

    assert tuple(out_fft.shape) == (2, 3, 64, 64)
    assert tuple(out_dct.shape) == (2, 3, 64, 64)
    assert tuple(out_both.shape) == (2, 6, 64, 64)

    assert torch.allclose(out_both[:, :3], out_fft)
    assert torch.allclose(out_both[:, 3:], out_dct)

    # Zero trainable parameters
    assert sum(p.numel() for p in both_mod.parameters()) == 0


def test_rectangular_image_support() -> None:
    x = torch.rand(3, 3, 48, 80)
    out = FrequencyTransform(mode="both")(x)
    assert tuple(out.shape) == (3, 6, 48, 80)
    assert torch.isfinite(out).all()


def test_constant_image_frequency_response() -> None:
    h, w = 32, 32
    val = 0.5
    x = torch.full((1, 3, h, w), val, dtype=torch.float32)

    fft_out = extract_fft_magnitude(x)
    dct_out = extract_dct_magnitude(x)

    # Shifted FFT DC lies at center (h // 2, w // 2) with magnitude val * sqrt(h * w)
    expected_dc = math.log1p(val * math.sqrt(h * w))
    assert float(fft_out[0, 0, h // 2, w // 2]) == pytest.approx(expected_dc, rel=1e-5)

    fft_ac = fft_out.clone()
    fft_ac[:, :, h // 2, w // 2] = 0.0
    assert torch.allclose(fft_ac, torch.zeros_like(fft_ac), atol=1e-5)

    # Orthonormal 2D DCT-II DC lies at top-left (0, 0) with magnitude val * sqrt(h * w)
    assert float(dct_out[0, 0, 0, 0]) == pytest.approx(expected_dc, rel=1e-5)

    dct_ac = dct_out.clone()
    dct_ac[:, :, 0, 0] = 0.0
    assert torch.allclose(dct_ac, torch.zeros_like(dct_ac), atol=1e-5)


def test_sinusoidal_frequency_response_low_vs_high() -> None:
    h, w = 64, 64
    xs = torch.linspace(0.0, 1.0 - 1.0 / w, w).view(1, 1, 1, w).expand(1, 3, h, w)

    low_img = 0.5 + 0.4 * torch.sin(2.0 * math.pi * 2.0 * xs)
    high_img = 0.5 + 0.4 * torch.sin(2.0 * math.pi * 20.0 * xs)

    fft_low = extract_fft_magnitude(low_img)[0, 0]
    fft_high = extract_fft_magnitude(high_img)[0, 0]
    # Along DC row (h // 2), excluding DC center (w // 2), peak shifts outward for higher frequency
    row_low = fft_low[h // 2].clone()
    row_high = fft_high[h // 2].clone()
    row_low[w // 2] = 0.0
    row_high[w // 2] = 0.0
    dist_low = abs(int(torch.argmax(row_low).item()) - w // 2)
    dist_high = abs(int(torch.argmax(row_high).item()) - w // 2)
    assert dist_high > dist_low

    # In DCT-II top row (v=0), higher frequency moves further right from column 0
    dct_low_row = extract_dct_magnitude(low_img)[0, 0, 0].clone()
    dct_high_row = extract_dct_magnitude(high_img)[0, 0, 0].clone()
    dct_low_row[0] = 0.0
    dct_high_row[0] = 0.0
    assert int(torch.argmax(dct_high_row).item()) > int(torch.argmax(dct_low_row).item())


def test_dct_numerical_agreement_with_scipy() -> None:
    rng = np.random.default_rng(123)
    for shape in ((2, 3, 32, 32), (2, 3, 40, 72)):
        arr = rng.random(shape, dtype=np.float32)
        ref_raw = scipy.fft.dctn(arr, axes=(-2, -1), type=2, norm="ortho")
        ref_log = np.log1p(np.abs(ref_raw))

        x = torch.from_numpy(arr)
        c_h = create_dct_matrix(shape[2], device="cpu")
        c_w = create_dct_matrix(shape[3], device="cpu")
        raw_torch = torch.matmul(torch.matmul(c_h, x), c_w.t()).numpy()
        log_torch = extract_dct_magnitude(x).numpy()

        assert np.allclose(raw_torch, ref_raw, atol=1e-4, rtol=1e-4)
        assert np.allclose(log_torch, ref_log, atol=1e-4, rtol=1e-4)


def test_dct_matrix_caching_and_orthonormality() -> None:
    clear_dct_cache()
    c1 = create_dct_matrix(64, device="cpu")
    c2 = create_dct_matrix(64, device="cpu")
    assert c1 is c2
    assert c1.requires_grad is False

    identity = torch.matmul(c1, c1.t())
    assert torch.allclose(identity, torch.eye(64), atol=1e-5)


def test_normalization_reversal_and_double_normalization_protection() -> None:
    x_unit = torch.rand(2, 3, 32, 32)

    norm_imgnet = normalize_rgb_tensor(x_unit, preset="imagenet")
    rec_imgnet = unnormalize_rgb_tensor(norm_imgnet, mean=IMAGENET_MEAN, std=IMAGENET_STD)
    assert torch.allclose(rec_imgnet, x_unit, atol=1e-5)

    norm_xcep = normalize_rgb_tensor(x_unit, preset="xception41")
    rec_xcep = unnormalize_rgb_tensor(norm_xcep, preset="xception41")
    assert torch.allclose(rec_xcep, x_unit, atol=1e-5)

    # FrequencyTransform with input_normalization reverses standardization identically
    ft_unit = FrequencyTransform(mode="both")
    ft_imgnet = FrequencyTransform(mode="both", input_normalization="imagenet")
    ft_xcep = FrequencyTransform(mode="both", mean=XCEPTION41_MEAN, std=XCEPTION41_STD)

    ref = ft_unit(x_unit)
    assert torch.allclose(ft_imgnet(norm_imgnet), ref, atol=1e-4)
    assert torch.allclose(ft_xcep(norm_xcep), ref, atol=1e-4)

    # Prevent accidental double normalization when tensor is already normalized outside [0, 1]
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        normalize_rgb_tensor(norm_imgnet, preset="imagenet")

    # Prevent feeding un-reversed standardized tensors into FrequencyTransform without config
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        ft_unit(norm_imgnet)

    # Prevent unnormalizing unscaled [0, 255] or mismatched preset tensors
    unscaled_255 = torch.full((1, 3, 16, 16), 200.0)
    with pytest.raises(ValueError):
        unnormalize_rgb_tensor(unscaled_255, preset="imagenet")

    # Config factory integration
    reg_cfg = load_layered_config("configs/default.yaml", override_configs=["configs/xception_regularized.yaml"])
    ft_cfg = get_frequency_transform_from_config(reg_cfg, expect_normalized_input=True)
    assert ft_cfg.input_mean == XCEPTION41_MEAN
    assert ft_cfg.input_std == XCEPTION41_STD


def test_invalid_inputs_raise_clean_errors() -> None:
    ft = FrequencyTransform(mode="both")

    with pytest.raises(TypeError):
        ft(np.zeros((1, 3, 32, 32), dtype=np.float32))  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ft(torch.rand(3, 32, 32))
    with pytest.raises(ValueError):
        ft(torch.rand(2, 1, 32, 32))
    with pytest.raises(TypeError):
        ft(torch.randint(0, 255, (2, 3, 32, 32), dtype=torch.uint8))

    bad_nan = torch.rand(1, 3, 16, 16)
    bad_nan[0, 0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="NaN"):
        ft(bad_nan)

    bad_inf = torch.rand(1, 3, 16, 16)
    bad_inf[0, 0, 0, 0] = float("inf")
    with pytest.raises(ValueError, match="Inf"):
        ft(bad_inf)

    with pytest.raises(ValueError):
        FrequencyTransform(mode="wavelet")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        create_dct_matrix(0)
    with pytest.raises(ValueError):
        unnormalize_rgb_tensor(torch.rand(1, 3, 16, 16), mean=IMAGENET_MEAN)


def test_determinism_finite_outputs_and_float32_under_amp() -> None:
    x_rand = torch.rand(2, 3, 48, 48)
    x_zeros = torch.zeros(1, 3, 32, 32)
    x_ones = torch.ones(1, 3, 32, 32)

    ft = FrequencyTransform(mode="both")
    out_1 = ft(x_rand)
    out_2 = ft(x_rand)
    assert torch.equal(out_1, out_2)

    for sample in (x_rand, x_zeros, x_ones):
        res = ft(sample)
        assert res.dtype == torch.float32
        assert torch.isfinite(res).all()
        assert float(res.min()) >= 0.0

    # Mixed precision / float16 / bfloat16 input must still compute and return float32
    x_half = x_rand.to(torch.float16)
    out_half = ft(x_half)
    assert out_half.dtype == torch.float32
    assert torch.isfinite(out_half).all()

    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        out_amp = ft(x_rand.to(torch.bfloat16))
        assert out_amp.dtype == torch.float32
        assert torch.isfinite(out_amp).all()


def test_backpropagation_and_gradient_flow() -> None:
    for mode in ("fft", "dct", "both"):
        x = torch.rand(2, 3, 32, 32, requires_grad=True)
        ft = FrequencyTransform(mode=mode)
        out = ft(x)
        loss = (out ** 2).mean()
        loss.backward()
        assert x.grad is not None
        assert x.grad.shape == x.shape
        assert torch.isfinite(x.grad).all()
        assert float(x.grad.abs().sum()) > 0.0

    # Gradient flow through normalization reversal as well
    x_raw = torch.rand(2, 3, 32, 32, requires_grad=True)
    x_norm = normalize_rgb_tensor(x_raw, preset="imagenet")
    out_norm = FrequencyTransform(mode="both", input_normalization="imagenet")(x_norm)
    out_norm.sum().backward()
    assert x_raw.grad is not None
    assert torch.isfinite(x_raw.grad).all()
    assert float(x_raw.grad.abs().sum()) > 0.0

    # Corner case: exact zero input yields finite zero/non-NaN gradients
    x_zero = torch.zeros(1, 3, 16, 16, requires_grad=True)
    FrequencyTransform(mode="both")(x_zero).sum().backward()
    assert x_zero.grad is not None
    assert torch.isfinite(x_zero.grad).all()


def test_frequency_notebook_is_valid_nbformat() -> None:
    nb_path = Path("notebooks/03_frequency_exploration.ipynb")
    assert nb_path.is_file()
    raw = nb_path.read_text(encoding="utf-8")
    data = json.loads(raw)
    assert data["nbformat"] == 4
    assert len(data["cells"]) >= 6
    for token in ("FFT", "DCT", "phase", "block-based JPEG DCT", "FrequencyTransform"):
        assert token in raw
