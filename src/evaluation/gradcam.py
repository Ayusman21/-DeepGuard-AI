"""PyTorch Grad-CAM attribution and visualization utilities for DeepGuard-AI.

Supports spatial-domain attribution (Xception41 and hybrid fusion spatial branch)
and frequency-domain attribution (FrequencyCNN and hybrid fusion frequency branch).

Forensic scope note:
- Grad-CAM highlights activations contributing to a raw class logit in either image space
  or spectral space, depending on ``domain``.
- Softmax probabilities returned alongside heatmaps are uncalibrated model scores, not
  calibrated confidence estimates.
- Neither Grad-CAM maps nor attention branch weights establish causal proof of
  image manipulation.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from src.data.frequency import unnormalize_rgb_tensor, validate_rgb_tensor
from src.models.frequency_cnn import FrequencyCNNClassifier
from src.models.hybrid_fusion import HybridFusionClassifier
from src.models.xception import XceptionDeepfakeClassifier

AttributionDomain = Literal["spatial", "frequency"]
SUPPORTED_ATTRIBUTION_DOMAINS: tuple[str, ...] = ("spatial", "frequency")
DEFAULT_CLASS_NAMES: tuple[str, str] = ("Real", "Fake")

SPECTRAL_MODE_METADATA: dict[str, dict[str, str]] = {
    "fft": {
        "title": "Frequency Grad-CAM - 2D FFT Log-Magnitude Spectrum",
        "xlabel": "Horizontal Frequency Index (u)",
        "ylabel": "Vertical Frequency Index (v)",
        "coord_note": "2D FFT magnitude coordinates (centered DC; not pixel locations)",
    },
    "dct": {
        "title": "Frequency Grad-CAM - Full-Image 2D DCT-II Spectrum",
        "xlabel": "Horizontal DCT Index (k_x)",
        "ylabel": "Vertical DCT Index (k_y)",
        "coord_note": "Full-image 2D DCT-II coordinates (DC at top-left; not pixel locations)",
    },
    "both": {
        "title": "Frequency Grad-CAM - Combined 2D FFT + DCT-II Spectra",
        "xlabel": "Spectral Horizontal Index",
        "ylabel": "Spectral Vertical Index",
        "coord_note": "Combined 2D FFT + full-image 2D DCT-II coordinates (not pixel locations)",
    },
}


@dataclass(frozen=True)
class GradCAMResult:
    """Outputs produced by ``GradCAMExplainer.explain`` for a batch of inputs."""

    heatmaps: np.ndarray
    predicted_classes: torch.Tensor
    target_classes: torch.Tensor
    logits: torch.Tensor
    probabilities: torch.Tensor
    domain: AttributionDomain
    target_layer_name: str
    attention_weights: torch.Tensor | None = None


def _resolve_model_device(model: nn.Module, fallback: torch.device) -> torch.device:
    for param in model.parameters():
        return param.device
    for buf in model.buffers():
        return buf.device
    return fallback


def _resolve_module_name(model: nn.Module, target_layer: nn.Module) -> str:
    for name, module in model.named_modules():
        if module is target_layer:
            return name or type(target_layer).__name__
    return type(target_layer).__name__


def resolve_attribution_domain_and_layer(
    model: nn.Module,
    domain: str | None = None,
    target_layer: nn.Module | None = None,
) -> tuple[AttributionDomain, nn.Module]:
    """Validate attribution ``domain`` for ``model`` and select the target conv layer."""
    if not isinstance(model, nn.Module):
        raise TypeError(f"Expected model to be a torch.nn.Module, got {type(model).__name__}.")

    if domain is None:
        if isinstance(model, FrequencyCNNClassifier):
            resolved_domain: AttributionDomain = "frequency"
        elif isinstance(model, (XceptionDeepfakeClassifier, HybridFusionClassifier)):
            resolved_domain = "spatial"
        elif hasattr(model, "get_target_layers"):
            resolved_domain = "spatial"
        elif hasattr(model, "get_frequency_target_layers"):
            resolved_domain = "frequency"
        else:
            raise ValueError(
                "Could not infer attribution domain; specify domain='spatial' or domain='frequency'."
            )
    else:
        normalized = str(domain).strip().lower()
        if normalized not in SUPPORTED_ATTRIBUTION_DOMAINS:
            raise ValueError(
                f"Unsupported attribution domain '{domain}'. "
                f"Supported options: {list(SUPPORTED_ATTRIBUTION_DOMAINS)}."
            )
        resolved_domain = cast(AttributionDomain, normalized)

    if isinstance(model, FrequencyCNNClassifier):
        if resolved_domain != "frequency":
            raise ValueError(
                "FrequencyCNNClassifier operates exclusively in spectral space and only "
                "supports domain='frequency', got domain='spatial'."
            )
        layers = [target_layer] if target_layer is not None else model.get_target_layers()
    elif isinstance(model, XceptionDeepfakeClassifier):
        if resolved_domain != "spatial":
            raise ValueError(
                "XceptionDeepfakeClassifier operates exclusively in spatial image space and "
                "only supports domain='spatial', got domain='frequency'."
            )
        layers = [target_layer] if target_layer is not None else model.get_target_layers()
    elif isinstance(model, HybridFusionClassifier):
        if target_layer is not None:
            layers = [target_layer]
        elif resolved_domain == "spatial":
            layers = model.get_target_layers()
        else:
            layers = model.get_frequency_target_layers()
    else:
        if target_layer is not None:
            layers = [target_layer]
        elif resolved_domain == "spatial" and hasattr(model, "get_target_layers"):
            layers = model.get_target_layers()
        elif resolved_domain == "frequency" and hasattr(model, "get_frequency_target_layers"):
            layers = model.get_frequency_target_layers()
        else:
            raise ValueError(
                f"Model {type(model).__name__} does not expose target layers for domain='{resolved_domain}'."
            )

    if not layers:
        raise RuntimeError(
            f"No target layers returned for {type(model).__name__} with domain='{resolved_domain}'."
        )
    selected_layer = layers[-1]
    if not isinstance(selected_layer, nn.Module):
        raise TypeError(
            f"Expected target layer to be an nn.Module, got {type(selected_layer).__name__}."
        )
    return resolved_domain, selected_layer


def _resolve_target_classes(
    target_class: int | Sequence[int] | torch.Tensor | None,
    predicted_classes: torch.Tensor,
    num_classes: int,
) -> torch.Tensor:
    batch_size = int(predicted_classes.shape[0])
    device = predicted_classes.device

    if target_class is None:
        return predicted_classes.clone()

    if isinstance(target_class, bool):
        raise TypeError("target_class must be an integer class index (0 or 1), not bool.")

    if isinstance(target_class, (int, np.integer)):
        cls_idx = int(target_class)
        if not 0 <= cls_idx < num_classes:
            raise ValueError(
                f"target_class {cls_idx} out of range for num_classes={num_classes}."
            )
        return torch.full((batch_size,), cls_idx, dtype=torch.long, device=device)

    if isinstance(target_class, torch.Tensor):
        if target_class.dtype == torch.bool or target_class.is_floating_point():
            raise TypeError(f"target_class tensor must have integer dtype, got {target_class.dtype}.")
        if target_class.ndim == 0:
            return _resolve_target_classes(int(target_class.item()), predicted_classes, num_classes)
        if target_class.ndim != 1 or int(target_class.shape[0]) != batch_size:
            raise ValueError(
                f"Expected 1D target_class tensor of length {batch_size}, got {tuple(target_class.shape)}."
            )
        resolved = target_class.to(device=device, dtype=torch.long)
    elif isinstance(target_class, Sequence) and not isinstance(target_class, (str, bytes)):
        if len(target_class) != batch_size:
            raise ValueError(
                f"Expected {batch_size} per-sample target classes, got {len(target_class)}."
            )
        parsed: list[int] = []
        for item in target_class:
            if isinstance(item, bool) or not isinstance(item, (int, np.integer)):
                raise TypeError(f"Per-sample target classes must be integers, got {type(item).__name__}.")
            parsed.append(int(item))
        resolved = torch.tensor(parsed, dtype=torch.long, device=device)
    else:
        raise TypeError(
            "target_class must be None, an int, a sequence of ints, or an integer torch.Tensor."
        )

    if int(resolved.min().item()) < 0 or int(resolved.max().item()) >= num_classes:
        raise ValueError(
            f"All target classes must lie in [0, {num_classes - 1}], got {resolved.tolist()}."
        )
    return resolved


def normalize_cam_map(cam: np.ndarray | torch.Tensor, eps: float = 1e-8) -> np.ndarray:
    """Scale a 2D ``(H, W)`` or batched 3D ``(B, H, W)`` CAM map per sample to ``[0, 1]``.

    Constant or near-constant maps (such as all-zero post-ReLU activations) safely return
    zeros instead of dividing by zero.
    """
    arr = cam.detach().cpu().numpy() if isinstance(cam, torch.Tensor) else np.asarray(cam)
    arr_f32 = np.asarray(arr, dtype=np.float32)

    if arr_f32.ndim not in {2, 3}:
        raise ValueError(f"Expected 2D (H, W) or 3D (B, H, W) CAM array, got shape {arr_f32.shape}.")
    if not np.isfinite(arr_f32).all():
        raise ValueError("CAM array contains NaN or Inf values.")

    if arr_f32.ndim == 2:
        val_min = float(arr_f32.min())
        val_max = float(arr_f32.max())
        denom = val_max - val_min
        if denom <= eps:
            return np.zeros_like(arr_f32, dtype=np.float32)
        scaled = (arr_f32 - val_min) / denom
        return np.clip(scaled, 0.0, 1.0).astype(np.float32, copy=False)

    out = np.zeros_like(arr_f32, dtype=np.float32)
    for idx in range(arr_f32.shape[0]):
        out[idx] = normalize_cam_map(arr_f32[idx], eps=eps)
    return out


def resize_cam_map(cam: np.ndarray | torch.Tensor, size: tuple[int, int]) -> np.ndarray:
    """Bilinearly resize a 2D ``(H_k, W_k)`` or 3D ``(B, H_k, W_k)`` CAM to ``size=(H, W)``."""
    if len(size) != 2:
        raise ValueError(f"Expected size=(height, width), got {size}.")
    target_h, target_w = int(size[0]), int(size[1])
    if target_h < 1 or target_w < 1:
        raise ValueError(f"Target CAM dimensions must be >= 1, got {(target_h, target_w)}.")

    arr = cam.detach().cpu().numpy() if isinstance(cam, torch.Tensor) else np.asarray(cam)
    arr_f32 = np.asarray(arr, dtype=np.float32)
    if arr_f32.ndim == 2:
        if arr_f32.shape == (target_h, target_w):
            return arr_f32.copy()
        resized = cv2.resize(arr_f32, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
        return np.asarray(resized, dtype=np.float32)

    if arr_f32.ndim == 3:
        batch_out = np.empty((arr_f32.shape[0], target_h, target_w), dtype=np.float32)
        for idx in range(arr_f32.shape[0]):
            batch_out[idx] = resize_cam_map(arr_f32[idx], (target_h, target_w))
        return batch_out

    raise ValueError(f"Expected 2D or 3D CAM array, got shape {arr_f32.shape}.")


def apply_heatmap_colormap(
    cam: np.ndarray | torch.Tensor,
    colormap: int = cv2.COLORMAP_JET,
) -> np.ndarray:
    """Convert a normalized ``(H, W)`` CAM map in ``[0, 1]`` into an RGB ``uint8`` heatmap."""
    norm_cam = normalize_cam_map(cam)
    if norm_cam.ndim != 2:
        raise ValueError(f"Expected a single 2D (H, W) CAM map, got shape {norm_cam.shape}.")

    uint8_map = np.clip(np.round(norm_cam * 255.0), 0, 255).astype(np.uint8)
    bgr_heatmap = cv2.applyColorMap(uint8_map, colormap)
    return cv2.cvtColor(bgr_heatmap, cv2.COLOR_BGR2RGB)


def tensor_to_rgb_uint8(
    image_tensor: torch.Tensor,
    *,
    input_normalization: str | None = None,
    mean: Sequence[float] | None = None,
    std: Sequence[float] | None = None,
) -> np.ndarray:
    """Convert a single ``(3, H, W)`` or ``(1, 3, H, W)`` RGB tensor into display ``uint8`` RGB.

    Reverses dataset standardization when ``input_normalization`` or ``mean``/``std`` is supplied;
    otherwise validates that input pixels lie in ``[0, 1]``.
    """
    if not isinstance(image_tensor, torch.Tensor):
        raise TypeError(f"Expected torch.Tensor, got {type(image_tensor).__name__}.")

    if image_tensor.ndim == 3:
        batched = image_tensor.unsqueeze(0)
    elif image_tensor.ndim == 4 and image_tensor.shape[0] == 1:
        batched = image_tensor
    else:
        raise ValueError(
            f"Expected (3, H, W) or (1, 3, H, W) tensor, got {tuple(image_tensor.shape)}."
        )

    if input_normalization is not None and str(input_normalization).strip().lower() == "none":
        input_normalization = None

    with torch.no_grad():
        if input_normalization is not None or mean is not None or std is not None:
            unit_rgb = unnormalize_rgb_tensor(
                batched.detach().cpu(),
                preset=input_normalization,
                mean=mean,
                std=std,
                clamp=True,
                strict_bounds=True,
            )
        else:
            unit_rgb = validate_rgb_tensor(batched.detach().cpu(), require_unit_range=True)

    hwc = unit_rgb[0].permute(1, 2, 0).numpy()
    return np.clip(np.round(hwc * 255.0), 0, 255).astype(np.uint8)


def _as_rgb_uint8(
    image_rgb: np.ndarray | torch.Tensor,
    *,
    input_normalization: str | None = None,
    mean: Sequence[float] | None = None,
    std: Sequence[float] | None = None,
) -> np.ndarray:
    if isinstance(image_rgb, torch.Tensor):
        return tensor_to_rgb_uint8(
            image_rgb,
            input_normalization=input_normalization,
            mean=mean,
            std=std,
        )

    arr = np.asarray(image_rgb)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected RGB image of shape (H, W, 3), got {arr.shape}.")
    if np.issubdtype(arr.dtype, np.floating):
        if not np.isfinite(arr).all():
            raise ValueError("RGB image contains NaN or Inf values.")
        if arr.min() < -1e-4 or arr.max() > 1.0 + 1e-4:
            raise ValueError(
                f"Floating RGB image values [{arr.min():.4f}, {arr.max():.4f}] must be in [0, 1]."
            )
        return np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr


def create_spatial_overlay(
    image_rgb: np.ndarray | torch.Tensor,
    cam: np.ndarray | torch.Tensor,
    *,
    alpha: float = 0.45,
    colormap: int = cv2.COLORMAP_JET,
    input_normalization: str | None = None,
    mean: Sequence[float] | None = None,
    std: Sequence[float] | None = None,
    domain: str = "spatial",
) -> np.ndarray:
    """Blend a spatial Grad-CAM heatmap over the matching preprocessed RGB image.

    Rejects ``domain='frequency'`` so frequency-space attribution maps are never
    superimposed directly onto spatial facial images.
    """
    if str(domain).strip().lower() != "spatial":
        raise ValueError(
            "Frequency-domain attribution maps index spectral coordinates rather than image pixels "
            "and must not be overlaid directly onto spatial RGB images."
        )
    if not 0.0 <= float(alpha) <= 1.0:
        raise ValueError(f"alpha must lie in [0.0, 1.0], got {alpha}.")

    base_rgb = _as_rgb_uint8(
        image_rgb,
        input_normalization=input_normalization,
        mean=mean,
        std=std,
    )
    img_h, img_w = base_rgb.shape[:2]

    cam_arr = cam.detach().cpu().numpy() if isinstance(cam, torch.Tensor) else np.asarray(cam)
    if cam_arr.ndim != 2:
        raise ValueError(f"Expected 2D (H, W) CAM for single overlay, got shape {cam_arr.shape}.")

    resized = resize_cam_map(cam_arr, (img_h, img_w))
    colored_rgb = apply_heatmap_colormap(resized, colormap=colormap)
    weight = float(alpha)
    blended = (1.0 - weight) * base_rgb.astype(np.float32) + weight * colored_rgb.astype(np.float32)
    return np.clip(np.round(blended), 0, 255).astype(np.uint8)


def save_spatial_overlay(
    overlay_rgb: np.ndarray,
    output_path: str | Path,
) -> Path:
    """Save an RGB ``uint8`` spatial Grad-CAM overlay using OpenCV RGB->BGR conversion."""
    arr = _as_rgb_uint8(overlay_rgb)
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    if not cv2.imwrite(str(target), bgr):
        raise RuntimeError(f"Failed to write spatial overlay image to '{target}'.")
    return target


def save_spectral_heatmap(
    cam: np.ndarray | torch.Tensor,
    output_path: str | Path,
    *,
    frequency_mode: str = "both",
    title: str | None = None,
    colormap: str = "magma",
    prediction_text: str | None = None,
    spectrum: np.ndarray | torch.Tensor | None = None,
) -> Path:
    """Save a standalone spectral Grad-CAM figure with accurate frequency-domain labels."""
    norm_mode = str(frequency_mode).strip().lower()
    if norm_mode not in SPECTRAL_MODE_METADATA:
        raise ValueError(
            f"Unsupported frequency_mode '{frequency_mode}'. "
            f"Expected one of {sorted(SPECTRAL_MODE_METADATA)}."
        )

    meta = SPECTRAL_MODE_METADATA[norm_mode]
    norm_cam = normalize_cam_map(cam)
    if norm_cam.ndim != 2:
        raise ValueError(f"Expected 2D (H, W) spectral CAM map, got shape {norm_cam.shape}.")

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    resolved_title = title or meta["title"]

    if spectrum is not None:
        spec_arr = (
            spectrum.detach().cpu().numpy() if isinstance(spectrum, torch.Tensor) else np.asarray(spectrum)
        )
        if spec_arr.ndim == 3:
            spec_2d = spec_arr.mean(axis=0, dtype=np.float32)
        elif spec_arr.ndim == 2:
            spec_2d = spec_arr.astype(np.float32, copy=False)
        else:
            raise ValueError(
                f"Expected 2D (H, W) or 3D (C, H, W) spectrum tensor, got {spec_arr.shape}."
            )

        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6))
        im0 = axes[0].imshow(spec_2d, cmap="viridis")
        axes[0].set_title(f"Input {norm_mode.upper()} Log-Magnitude Spectrum")
        axes[0].set_xlabel(meta["xlabel"])
        axes[0].set_ylabel(meta["ylabel"])
        fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

        im1 = axes[1].imshow(norm_cam, cmap=colormap, vmin=0.0, vmax=1.0)
        axes[1].set_title(resolved_title)
        axes[1].set_xlabel(meta["xlabel"])
        axes[1].set_ylabel(meta["ylabel"])
        fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04, label="Normalized Attribution")
    else:
        fig, ax = plt.subplots(figsize=(5.8, 5.0))
        im = ax.imshow(norm_cam, cmap=colormap, vmin=0.0, vmax=1.0)
        ax.set_title(resolved_title)
        ax.set_xlabel(meta["xlabel"])
        ax.set_ylabel(meta["ylabel"])
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Normalized Attribution")

    footer = meta["coord_note"]
    if prediction_text:
        footer = f"{prediction_text} | {footer}"
    fig.suptitle(footer, fontsize=9, y=0.02)
    fig.tight_layout(rect=(0.0, 0.04, 1.0, 1.0))
    fig.savefig(target, dpi=150)
    plt.close(fig)
    return target


class GradCAMExplainer:
    """Gradient-weighted Class Activation Mapping (Grad-CAM) in PyTorch.

    Captures target convolutional activations via a temporary forward hook and
    computes spatial importance weights with ``torch.autograd.grad`` without
    mutating model parameter gradients, weights, or BatchNorm statistics.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        domain: str | None = None,
        target_layer: nn.Module | None = None,
    ) -> None:
        self.model = model
        resolved_domain, resolved_layer = resolve_attribution_domain_and_layer(
            model,
            domain=domain,
            target_layer=target_layer,
        )
        self.domain: AttributionDomain = resolved_domain
        self.target_layer: nn.Module = resolved_layer
        self.target_layer_name: str = _resolve_module_name(model, resolved_layer)

    def explain(
        self,
        inputs: torch.Tensor,
        *,
        target_class: int | Sequence[int] | torch.Tensor | None = None,
        output_size: tuple[int, int] | None = None,
        return_attention: bool = True,
    ) -> GradCAMResult:
        """Compute normalized ``[0, 1]`` Grad-CAM maps for ``inputs`` of shape ``(B, 3, H, W)``."""
        if not isinstance(inputs, torch.Tensor):
            raise TypeError(f"Expected inputs as torch.Tensor, got {type(inputs).__name__}.")
        if inputs.ndim != 4:
            raise ValueError(f"Expected 4D input tensor (B, C, H, W), got shape {tuple(inputs.shape)}.")
        if inputs.shape[0] < 1 or inputs.shape[2] < 1 or inputs.shape[3] < 1:
            raise ValueError(f"Batch and spatial sizes must be >= 1, got {tuple(inputs.shape)}.")
        if not torch.is_floating_point(inputs):
            raise TypeError(f"Expected floating-point inputs, got {inputs.dtype}.")

        out_h, out_w = (
            (int(inputs.shape[2]), int(inputs.shape[3]))
            if output_size is None
            else (int(output_size[0]), int(output_size[1]))
        )
        if out_h < 1 or out_w < 1:
            raise ValueError(f"output_size must contain positive integers, got {(out_h, out_w)}.")

        model_device = _resolve_model_device(self.model, inputs.device)
        # Preserve each nested module's training flag independently (handles mixed train/eval branches).
        module_states = [(module, module.training) for module in self.model.modules()]
        captured: list[torch.Tensor] = []

        def _capture_forward(_module: nn.Module, _mod_inputs: Any, mod_output: Any) -> None:
            tensor_out = mod_output[0] if isinstance(mod_output, (tuple, list)) else mod_output
            if not isinstance(tensor_out, torch.Tensor):
                raise TypeError(
                    f"Target layer '{self.target_layer_name}' produced non-tensor output: "
                    f"{type(tensor_out).__name__}."
                )
            captured.append(tensor_out)

        self.model.eval()
        hook_handle = self.target_layer.register_forward_hook(_capture_forward)

        try:
            # Override inference_mode/no_grad callers so frozen backbones and eval callers can differentiate.
            with torch.inference_mode(False):
                with torch.enable_grad():
                    with torch.amp.autocast(device_type=model_device.type, enabled=False):
                        x_work = (
                            inputs.detach()
                            .clone()
                            .to(device=model_device, dtype=torch.float32)
                            .requires_grad_(True)
                        )

                        attention_weights: torch.Tensor | None = None
                        if (
                            return_attention
                            and isinstance(self.model, HybridFusionClassifier)
                            and self.model.fusion_mode == "attention"
                        ):
                            logits, attention_weights = self.model.forward_with_attention(x_work)
                        else:
                            logits = self.model(x_work)

                        if logits.ndim != 2 or logits.shape[0] != inputs.shape[0]:
                            raise ValueError(
                                f"Expected logits of shape ({inputs.shape[0]}, C), got {tuple(logits.shape)}."
                            )

                        if not captured:
                            raise RuntimeError(
                                f"Forward pass did not invoke target layer '{self.target_layer_name}'."
                            )
                        activations = captured[-1]
                        if activations.ndim != 4:
                            raise ValueError(
                                f"Expected 4D conv activations (B, K, H_k, W_k) from '{self.target_layer_name}', "
                                f"got {tuple(activations.shape)}."
                            )
                        if not activations.requires_grad:
                            raise RuntimeError(
                                f"Captured activations from '{self.target_layer_name}' do not track gradients."
                            )

                        logits_f32 = logits.to(dtype=torch.float32)
                        activations_f32 = activations.to(dtype=torch.float32)

                        probabilities = torch.softmax(logits_f32.detach(), dim=1)
                        predicted_classes = torch.argmax(logits_f32.detach(), dim=1)
                        target_classes = _resolve_target_classes(
                            target_class,
                            predicted_classes,
                            num_classes=int(logits_f32.shape[1]),
                        )

                        selected_scores = logits_f32.gather(
                            1,
                            target_classes.unsqueeze(1),
                        ).squeeze(1)

                        grads = torch.autograd.grad(
                            outputs=selected_scores,
                            inputs=activations_f32,
                            grad_outputs=torch.ones_like(selected_scores),
                            retain_graph=False,
                            create_graph=False,
                        )[0]

                        weights = grads.mean(dim=(2, 3), keepdim=True)
                        weighted_sum = (weights * activations_f32).sum(dim=1, keepdim=True)
                        positive_cam = F.relu(weighted_sum)
                        if positive_cam.shape[-2:] != (out_h, out_w):
                            resized_cam = F.interpolate(
                                positive_cam,
                                size=(out_h, out_w),
                                mode="bilinear",
                                align_corners=False,
                            )
                        else:
                            resized_cam = positive_cam

                        heatmaps = normalize_cam_map(resized_cam.squeeze(1).detach().cpu())
        finally:
            hook_handle.remove()
            for module, orig_training in module_states:
                module.training = orig_training

        return GradCAMResult(
            heatmaps=heatmaps,
            predicted_classes=predicted_classes.detach().cpu().to(dtype=torch.long),
            target_classes=target_classes.detach().cpu().to(dtype=torch.long),
            logits=logits_f32.detach().cpu(),
            probabilities=probabilities.detach().cpu(),
            domain=self.domain,
            target_layer_name=self.target_layer_name,
            attention_weights=(
                attention_weights.detach().cpu().to(dtype=torch.float32)
                if attention_weights is not None
                else None
            ),
        )

    def __call__(
        self,
        inputs: torch.Tensor,
        *,
        target_class: int | Sequence[int] | torch.Tensor | None = None,
        output_size: tuple[int, int] | None = None,
        return_attention: bool = True,
    ) -> GradCAMResult:
        return self.explain(
            inputs,
            target_class=target_class,
            output_size=output_size,
            return_attention=return_attention,
        )


def generate_gradcam(
    model: nn.Module,
    inputs: torch.Tensor,
    *,
    domain: str | None = None,
    target_class: int | Sequence[int] | torch.Tensor | None = None,
    output_size: tuple[int, int] | None = None,
    target_layer: nn.Module | None = None,
    return_attention: bool = True,
) -> GradCAMResult:
    """One-shot wrapper around ``GradCAMExplainer`` for spatial or frequency Grad-CAM."""
    explainer = GradCAMExplainer(model, domain=domain, target_layer=target_layer)
    return explainer.explain(
        inputs,
        target_class=target_class,
        output_size=output_size,
        return_attention=return_attention,
    )
