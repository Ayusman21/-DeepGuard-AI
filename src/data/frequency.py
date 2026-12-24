"""Differentiable 2D FFT and 2D DCT-II feature extractors for DeepGuard-AI.

Both transforms operate on batched RGB tensors of shape ``(B, 3, H, W)`` with
values in ``[0, 1]`` and compute spectral magnitudes in ``float32`` so gradients
flow cleanly even when training runs under AMP.

Notes on forensic interpretation:
- Taking magnitudes drops FFT phase and DCT coefficient signs.
- ``DCTExtractor`` computes a full-image orthonormal 2D DCT-II, which behaves
  differently from 8x8 block-wise JPEG DCT.
- Frequency cues are supplementary indicators, not standalone proof of tampering.
"""

from __future__ import annotations

from functools import lru_cache
import math
from typing import Any, Literal, Mapping, Sequence, cast

import torch
from torch import nn

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)
XCEPTION41_MEAN: tuple[float, float, float] = (0.5, 0.5, 0.5)
XCEPTION41_STD: tuple[float, float, float] = (0.5, 0.5, 0.5)

NORMALIZATION_PRESETS: dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]] = {
    "imagenet": (IMAGENET_MEAN, IMAGENET_STD),
    "xception41": (XCEPTION41_MEAN, XCEPTION41_STD),
}

FrequencyMode = Literal["fft", "dct", "both"]


def _resolve_mean_std(
    preset: str | None = None,
    mean: Sequence[float] | None = None,
    std: Sequence[float] | None = None,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    if mean is not None or std is not None:
        if mean is None or std is None:
            raise ValueError("Both 'mean' and 'std' must be provided together.")
        if len(mean) != 3 or len(std) != 3:
            raise ValueError(f"Expected 3-channel mean/std, got {len(mean)} and {len(std)}.")
        mean_vals = (float(mean[0]), float(mean[1]), float(mean[2]))
        std_vals = (float(std[0]), float(std[1]), float(std[2]))
        if any(s <= 0.0 for s in std_vals):
            raise ValueError(f"Standard deviation values must be positive, got {std_vals}.")
        return mean_vals, std_vals

    if preset is None:
        raise ValueError("Provide a preset ('imagenet', 'xception41') or explicit mean/std.")
    key = preset.strip().lower()
    if key not in NORMALIZATION_PRESETS:
        raise ValueError(
            f"Unknown normalization preset '{preset}'. Expected one of {sorted(NORMALIZATION_PRESETS)}."
        )
    return NORMALIZATION_PRESETS[key]


def validate_rgb_tensor(
    x: torch.Tensor,
    *,
    require_unit_range: bool = True,
    tol: float = 1e-4,
    check_finite: bool = True,
) -> torch.Tensor:
    """Validate an RGB batch ``(B, 3, H, W)`` and cast it to ``float32``.

    When ``require_unit_range=True``, rejects tensors outside ``[0, 1]`` so
    standardized or unscaled ``[0, 255]`` inputs fail early instead of producing
    misleading spectra.
    """
    if not isinstance(x, torch.Tensor):
        raise TypeError(f"Expected torch.Tensor, got {type(x).__name__}.")
    if x.ndim != 4:
        raise ValueError(f"Expected 4D tensor (B, 3, H, W), got {tuple(x.shape)}.")
    if x.shape[0] < 1 or x.shape[2] < 1 or x.shape[3] < 1:
        raise ValueError(f"Batch and spatial sizes must be >= 1, got {tuple(x.shape)}.")
    if x.shape[1] != 3:
        raise ValueError(f"Expected 3 RGB channels at dim=1, got {x.shape[1]}.")
    if not torch.is_floating_point(x):
        raise TypeError(f"Expected floating-point tensor, got {x.dtype}.")

    x_fp32 = x.to(dtype=torch.float32)
    if check_finite and not torch.isfinite(x_fp32).all():
        raise ValueError("Input tensor contains NaN or Inf values.")

    if require_unit_range:
        min_val = float(x_fp32.detach().min().item())
        max_val = float(x_fp32.detach().max().item())
        if min_val < -tol or max_val > 1.0 + tol:
            raise ValueError(
                f"Input tensor values [{min_val:.4f}, {max_val:.4f}] lie outside [0, 1]. "
                "Reverse normalization first with unnormalize_rgb_tensor(...) or set input_normalization."
            )
        if min_val < 0.0 or max_val > 1.0:
            x_fp32 = x_fp32.clamp(0.0, 1.0)

    return x_fp32


def normalize_rgb_tensor(
    x: torch.Tensor,
    *,
    preset: str | None = "imagenet",
    mean: Sequence[float] | None = None,
    std: Sequence[float] | None = None,
    tol: float = 1e-4,
) -> torch.Tensor:
    """Standardize a ``[0, 1]`` RGB batch ``(B, 3, H, W)`` without double-normalizing."""
    x_unit = validate_rgb_tensor(x, require_unit_range=True, tol=tol)
    resolved_mean, resolved_std = _resolve_mean_std(preset=preset, mean=mean, std=std)

    mean_t = torch.tensor(resolved_mean, dtype=torch.float32, device=x_unit.device).view(1, 3, 1, 1)
    std_t = torch.tensor(resolved_std, dtype=torch.float32, device=x_unit.device).view(1, 3, 1, 1)
    return (x_unit - mean_t) / std_t


def unnormalize_rgb_tensor(
    x: torch.Tensor,
    *,
    preset: str | None = "imagenet",
    mean: Sequence[float] | None = None,
    std: Sequence[float] | None = None,
    clamp: bool = True,
    strict_bounds: bool = True,
    tol: float = 1e-3,
) -> torch.Tensor:
    """Invert channel standardization ``(x * std + mean)`` back to ``[0, 1]`` float32.

    Supports ImageNet and Xception41 presets or explicit ``mean``/``std``. When
    ``strict_bounds=True``, verifies the recovered values lie within ``[0, 1]``
    to catch mismatched presets, unscaled ``[0, 255]`` inputs, or double reversal.
    """
    x_fp32 = validate_rgb_tensor(x, require_unit_range=False)
    resolved_mean, resolved_std = _resolve_mean_std(preset=preset, mean=mean, std=std)

    mean_t = torch.tensor(resolved_mean, dtype=torch.float32, device=x_fp32.device).view(1, 3, 1, 1)
    std_t = torch.tensor(resolved_std, dtype=torch.float32, device=x_fp32.device).view(1, 3, 1, 1)
    restored = x_fp32 * std_t + mean_t

    if strict_bounds:
        min_val = float(restored.detach().min().item())
        max_val = float(restored.detach().max().item())
        if min_val < -tol or max_val > 1.0 + tol:
            raise ValueError(
                f"Recovered range [{min_val:.4f}, {max_val:.4f}] is outside [0, 1]. "
                "Verify the input matches the chosen mean/std preset."
            )

    return restored.clamp(0.0, 1.0) if clamp else restored


@lru_cache(maxsize=64)
def _cached_dct_matrix(size: int, device_type: str, device_index: int | None) -> torch.Tensor:
    # Build outside inference_mode so cached bases remain usable in later autograd/Grad-CAM calls.
    device = torch.device(device_type) if device_index is None else torch.device(device_type, device_index)
    with torch.inference_mode(False):
        k = torch.arange(size, dtype=torch.float32, device=device).unsqueeze(1)
        n = torch.arange(size, dtype=torch.float32, device=device).unsqueeze(0)

        scale = torch.full((size, 1), math.sqrt(2.0 / size), dtype=torch.float32, device=device)
        scale[0, 0] = math.sqrt(1.0 / size)

        basis = scale * torch.cos(math.pi * (2.0 * n + 1.0) * k / (2.0 * size))
        basis.requires_grad_(False)
    return basis


def create_dct_matrix(size: int, device: torch.device | str | None = None) -> torch.Tensor:
    """Return a cached orthonormal 1D DCT-II matrix of shape ``(size, size)`` in float32."""
    if int(size) < 1:
        raise ValueError(f"DCT size must be >= 1, got {size}.")
    resolved = torch.device("cpu") if device is None else torch.device(device)
    return _cached_dct_matrix(int(size), resolved.type, resolved.index)


def clear_dct_cache() -> None:
    """Clear cached DCT basis matrices."""
    _cached_dct_matrix.cache_clear()


def extract_fft_magnitude(x: torch.Tensor, *, validate_range: bool = True) -> torch.Tensor:
    """Compute centered log-magnitude 2D FFT spectra ``log1p(|fftshift(fft2(x))|)``.

    Input shape is ``(B, 3, H, W)`` in ``[0, 1]``; output shape is ``(B, 3, H, W)``
    in ``float32`` with orthonormal scaling (``norm='ortho'``) and preserved gradients.
    """
    device_type = x.device.type if isinstance(x, torch.Tensor) else "cpu"
    # Keep float32 precision under AMP so complex FFT operations do not run in float16.
    with torch.amp.autocast(device_type=device_type, enabled=False):
        x_fp32 = validate_rgb_tensor(x, require_unit_range=validate_range)
        spectrum = torch.fft.fft2(x_fp32, dim=(-2, -1), norm="ortho")
        shifted = torch.fft.fftshift(spectrum, dim=(-2, -1))
        return torch.log1p(torch.abs(shifted))


def extract_dct_magnitude(x: torch.Tensor, *, validate_range: bool = True) -> torch.Tensor:
    """Compute log-compressed orthonormal 2D Type-II DCT magnitudes ``log1p(|C_H X C_W^T|)``.

    Supports square and rectangular ``(B, 3, H, W)`` RGB inputs in ``[0, 1]`` and
    returns ``(B, 3, H, W)`` in ``float32``, matching ``scipy.fft.dctn(..., norm='ortho')``.
    """
    device_type = x.device.type if isinstance(x, torch.Tensor) else "cpu"
    with torch.amp.autocast(device_type=device_type, enabled=False):
        x_fp32 = validate_rgb_tensor(x, require_unit_range=validate_range)
        _, _, height, width = x_fp32.shape
        c_h = create_dct_matrix(height, device=x_fp32.device)
        c_w = create_dct_matrix(width, device=x_fp32.device)
        coeffs = torch.matmul(torch.matmul(c_h, x_fp32), c_w.t())
        return torch.log1p(torch.abs(coeffs))


class FFTExtractor(nn.Module):
    """Parameter-free module extracting centered log-magnitude 2D FFT spectra ``(B, 3, H, W)``."""

    out_channels: int = 3

    def __init__(self, validate_range: bool = True) -> None:
        super().__init__()
        self.validate_range = bool(validate_range)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return extract_fft_magnitude(x, validate_range=self.validate_range)


class DCTExtractor(nn.Module):
    """Parameter-free module extracting orthonormal 2D DCT-II log magnitudes ``(B, 3, H, W)``."""

    out_channels: int = 3

    def __init__(self, validate_range: bool = True) -> None:
        super().__init__()
        self.validate_range = bool(validate_range)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return extract_dct_magnitude(x, validate_range=self.validate_range)


class FrequencyTransform(nn.Module):
    """Unified frequency feature extractor supporting ``fft``, ``dct``, or concatenated ``both``.

    Converts ``(B, 3, H, W)`` RGB tensors into ``(B, 3, H, W)`` (``fft``/``dct``)
    or ``(B, 6, H, W)`` (``both``) in ``float32``. Optionally reverses ImageNet or
    Xception41 standardization when ``input_normalization`` or ``mean``/``std`` is set.
    """

    def __init__(
        self,
        mode: FrequencyMode = "both",
        *,
        input_normalization: str | None = None,
        mean: Sequence[float] | None = None,
        std: Sequence[float] | None = None,
        clamp_unnormalized: bool = True,
        strict_norm_bounds: bool = True,
    ) -> None:
        super().__init__()
        normalized_mode = str(mode).strip().lower()
        if normalized_mode not in {"fft", "dct", "both"}:
            raise ValueError(f"Unsupported mode '{mode}'. Expected 'fft', 'dct', or 'both'.")

        self.mode: FrequencyMode = cast(FrequencyMode, normalized_mode)
        self.clamp_unnormalized = bool(clamp_unnormalized)
        self.strict_norm_bounds = bool(strict_norm_bounds)

        if input_normalization is not None and str(input_normalization).strip().lower() == "none":
            input_normalization = None

        if input_normalization is not None or mean is not None or std is not None:
            resolved_mean, resolved_std = _resolve_mean_std(
                preset=input_normalization,
                mean=mean,
                std=std,
            )
            self.input_mean: tuple[float, float, float] | None = resolved_mean
            self.input_std: tuple[float, float, float] | None = resolved_std
        else:
            self.input_mean = None
            self.input_std = None

        self.fft = FFTExtractor(validate_range=True)
        self.dct = DCTExtractor(validate_range=True)

    @property
    def out_channels(self) -> int:
        return 6 if self.mode == "both" else 3

    def _to_unit_rgb(self, x: torch.Tensor) -> torch.Tensor:
        if self.input_mean is not None and self.input_std is not None:
            return unnormalize_rgb_tensor(
                x,
                mean=self.input_mean,
                std=self.input_std,
                clamp=self.clamp_unnormalized,
                strict_bounds=self.strict_norm_bounds,
            )
        return validate_rgb_tensor(x, require_unit_range=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        device_type = x.device.type if isinstance(x, torch.Tensor) else "cpu"
        with torch.amp.autocast(device_type=device_type, enabled=False):
            unit_rgb = self._to_unit_rgb(x)
            if self.mode == "fft":
                return self.fft(unit_rgb)
            if self.mode == "dct":
                return self.dct(unit_rgb)
            return torch.cat((self.fft(unit_rgb), self.dct(unit_rgb)), dim=1)


def get_frequency_transform_from_config(
    config: Mapping[str, Any],
    *,
    expect_normalized_input: bool = True,
) -> FrequencyTransform:
    """Build a ``FrequencyTransform`` using ``data`` and ``model`` fields from a config dict."""
    data_cfg = config.get("data", {})
    model_cfg = config.get("model", {})
    raw_mode = str(model_cfg.get("frequency_mode", "both")).strip().lower()
    if raw_mode not in {"fft", "dct", "both"}:
        raise ValueError(f"Unsupported frequency_mode '{raw_mode}' in config.")
    mode = cast(FrequencyMode, raw_mode)

    if expect_normalized_input:
        mean = data_cfg.get("mean", IMAGENET_MEAN)
        std = data_cfg.get("std", IMAGENET_STD)
        return FrequencyTransform(mode=mode, mean=mean, std=std)

    return FrequencyTransform(mode=mode)
