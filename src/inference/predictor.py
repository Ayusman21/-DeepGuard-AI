"""Checkpoint loading, deterministic preprocessing, and image inference for DeepGuard-AI."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any, Literal

import numpy as np
from PIL import Image, UnidentifiedImageError
import torch

from src.data.frequency import IMAGENET_MEAN, IMAGENET_STD
from src.data.transforms import apply_transform, get_eval_transforms
from src.evaluation.gradcam import (
    GradCAMExplainer,
    create_spatial_overlay,
    save_spatial_overlay,
    save_spectral_heatmap,
    tensor_to_rgb_uint8,
)
from src.models import build_model
from src.models.frequency_cnn import FrequencyCNNClassifier
from src.models.hybrid_fusion import HybridFusionClassifier
from src.models.xception import XceptionDeepfakeClassifier
from src.preprocessing.face_extraction import FaceExtractor
from src.training.train import load_layered_config
from src.training.trainer import load_trusted_checkpoint
from src.utils.config import deep_merge, load_config
from src.utils.device import resolve_device

CLASS_NAMES: tuple[str, str] = ("Real", "Fake")
SUPPORTED_IMAGE_FACE_MODES: tuple[str, ...] = ("full_image", "detect_crop")

_DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "default.yaml"


class CheckpointError(RuntimeError):
    """Raised when a model checkpoint cannot be safely loaded or validated."""


class FaceDetectionError(RuntimeError):
    """Raised when face detection is required but no valid face detector or face crop exists."""


@dataclass(frozen=True)
class ImagePredictionResult:
    """Single-image prediction payload (Real=0, Fake=1)."""

    predicted_class: int
    predicted_label: str
    real_probability: float
    fake_probability: float
    raw_logits: tuple[float, float]
    threshold: float
    inference_time_sec: float
    architecture: str
    face_mode: str
    face_detected: bool | None = None
    face_bbox: tuple[int, int, int, int] | None = None
    attention_weights: dict[str, float] | None = None
    probability_note: str = (
        "Uncalibrated softmax probabilities; not calibrated confidence or proof of manipulation."
    )

    def to_dict(self) -> dict[str, Any]:
        """Serialize prediction fields into JSON-compatible primitives."""
        return {
            "predicted_class": int(self.predicted_class),
            "predicted_label": self.predicted_label,
            "real_probability": float(self.real_probability),
            "fake_probability": float(self.fake_probability),
            "raw_logits": [float(self.raw_logits[0]), float(self.raw_logits[1])],
            "threshold": float(self.threshold),
            "inference_time_sec": float(self.inference_time_sec),
            "architecture": self.architecture,
            "face_mode": self.face_mode,
            "face_detected": self.face_detected,
            "face_bbox": list(self.face_bbox) if self.face_bbox is not None else None,
            "attention_weights": dict(self.attention_weights)
            if self.attention_weights is not None
            else None,
            "probability_note": self.probability_note,
        }


@dataclass(frozen=True)
class ExplanationResult:
    """Image prediction paired with optional spatial and/or spectral Grad-CAM maps."""

    prediction: ImagePredictionResult
    preprocessed_rgb: np.ndarray
    spatial_heatmap: np.ndarray | None = None
    spatial_overlay: np.ndarray | None = None
    spatial_target_layer: str | None = None
    frequency_heatmap: np.ndarray | None = None
    frequency_mode: str | None = None
    frequency_target_layer: str | None = None
    frequency_spectrum: np.ndarray | None = None
    explanation_note: str = (
        "Grad-CAM and branch attention weights reflect model sensitivity and do not prove "
        "causal attribution or image manipulation."
    )

    def save_visualizations(
        self,
        output_dir: str | Path,
        prefix: str = "image",
    ) -> dict[str, str]:
        """Save generated spatial overlays and standalone spectral heatmaps only."""
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        saved: dict[str, str] = {}

        if self.spatial_overlay is not None:
            spatial_path = save_spatial_overlay(
                self.spatial_overlay,
                out_dir / f"{prefix}_spatial_overlay.png",
            )
            saved["spatial_overlay"] = str(spatial_path)

        if self.frequency_heatmap is not None:
            freq_mode = self.frequency_mode or "both"
            pred = self.prediction
            caption = (
                f"Pred: {pred.predicted_label} ({pred.predicted_class}) | "
                f"Uncalibrated P(Fake)={pred.fake_probability:.4f}"
            )
            spectral_path = save_spectral_heatmap(
                self.frequency_heatmap,
                out_dir / f"{prefix}_spectral_heatmap.png",
                frequency_mode=freq_mode,
                prediction_text=caption,
                spectrum=self.frequency_spectrum,
            )
            saved["spectral_heatmap"] = str(spectral_path)

        return saved

    def to_dict(self, saved_visualizations: Mapping[str, str] | None = None) -> dict[str, Any]:
        """Return JSON-serializable summary without large pixel arrays."""
        payload = {
            "prediction": self.prediction.to_dict(),
            "has_spatial_gradcam": self.spatial_heatmap is not None,
            "spatial_target_layer": self.spatial_target_layer,
            "has_frequency_gradcam": self.frequency_heatmap is not None,
            "frequency_mode": self.frequency_mode,
            "frequency_target_layer": self.frequency_target_layer,
            "explanation_note": self.explanation_note,
        }
        if saved_visualizations:
            payload["saved_visualizations"] = dict(saved_visualizations)
        return payload


def _validate_threshold(threshold: float) -> float:
    val = float(threshold)
    if not 0.0 <= val <= 1.0:
        raise ValueError(f"threshold must lie in [0.0, 1.0], got {threshold}.")
    return val


def _describe_architecture(model: torch.nn.Module, model_cfg: Mapping[str, Any]) -> str:
    if isinstance(model, HybridFusionClassifier):
        return f"hybrid_fusion:{model.fusion_mode}:{model.frequency_branch.frequency_mode}"
    if isinstance(model, FrequencyCNNClassifier):
        return f"{model_cfg.get('architecture', 'frequency_cnn')}:{model.frequency_mode}"
    if isinstance(model, XceptionDeepfakeClassifier):
        return str(model.backbone_name)
    return str(model_cfg.get("architecture", type(model).__name__))


def _load_config_mapping(
    config: str | Path | Mapping[str, Any] | None,
    override_configs: Sequence[str | Path] | None,
    checkpoint_payload: Mapping[str, Any] | None,
    checkpoint_path: Path,
) -> dict[str, Any]:
    if isinstance(config, Mapping):
        if override_configs:
            raise ValueError("override_configs cannot be used when config is an in-memory Mapping.")
        resolved = {k: v for k, v in config.items()}
    elif config is not None:
        cfg_path = Path(config)
        if not cfg_path.is_file():
            raise FileNotFoundError(f"Configuration file not found: {cfg_path}")
        if _DEFAULT_CONFIG_PATH.is_file() and cfg_path.resolve() != _DEFAULT_CONFIG_PATH.resolve():
            resolved = load_layered_config(
                _DEFAULT_CONFIG_PATH,
                override_configs=[cfg_path, *(override_configs or ())],
            )
        else:
            resolved = load_layered_config(cfg_path, override_configs=override_configs)
    elif checkpoint_payload is not None and isinstance(checkpoint_payload.get("config"), Mapping):
        resolved = dict(checkpoint_payload["config"])
        for extra in override_configs or ():
            resolved = deep_merge(resolved, load_config(extra))
    else:
        sibling = checkpoint_path.parent / "resolved_config.yaml"
        if sibling.is_file():
            resolved = load_layered_config(sibling, override_configs=override_configs)
        else:
            raise CheckpointError(
                f"No configuration supplied and none embedded in '{checkpoint_path}' or '{sibling}'. "
                "Pass config explicitly."
            )

    model_cfg = dict(resolved.get("model", {}))
    # Never trigger network weight downloads when loading a trained checkpoint for inference.
    model_cfg["pretrained"] = False
    resolved["model"] = model_cfg
    return resolved


def _load_checkpoint_payload(
    checkpoint_path: Path,
    *,
    trust_checkpoint: bool,
) -> tuple[dict[str, torch.Tensor], Mapping[str, Any] | None, str]:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path}")

    suffix = checkpoint_path.suffix.lower()
    if suffix == ".safetensors":
        import safetensors.torch

        tensors = safetensors.torch.load_file(str(checkpoint_path), device="cpu")
        if not tensors:
            raise CheckpointError(f"Safetensors file '{checkpoint_path}' contains no weights.")
        return dict(tensors), None, "safetensors"

    try:
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        format_used = "weights_only"
    except Exception as safe_exc:
        if not trust_checkpoint:
            raise CheckpointError(
                f"Safe weights_only loading failed for '{checkpoint_path}': {safe_exc}. "
                "Full training checkpoints with optimizer/RNG metadata require "
                "trust_checkpoint=True (only enable for trusted checkpoints)."
            ) from safe_exc
        try:
            payload = load_trusted_checkpoint(checkpoint_path, map_location="cpu")
        except Exception as trusted_exc:
            raise CheckpointError(
                f"Failed to load trusted checkpoint '{checkpoint_path}': {trusted_exc}"
            ) from trusted_exc
        format_used = "trusted_checkpoint"

    if not isinstance(payload, Mapping) or len(payload) == 0:
        raise CheckpointError(f"Checkpoint '{checkpoint_path}' is empty or not a state mapping.")

    if "model_state_dict" in payload:
        raw_state = payload["model_state_dict"]
        embedded = payload
    else:
        raw_state = payload
        embedded = None

    if not isinstance(raw_state, Mapping) or len(raw_state) == 0:
        raise CheckpointError(f"Checkpoint '{checkpoint_path}' has an invalid or empty state_dict.")

    state_dict: dict[str, torch.Tensor] = {}
    for key, val in raw_state.items():
        if not isinstance(val, torch.Tensor):
            raise CheckpointError(
                f"Expected tensor weight for key '{key}' in '{checkpoint_path}', "
                f"got {type(val).__name__}."
            )
        state_dict[str(key)] = val

    return state_dict, embedded, format_used


def coerce_rgb_uint8(image: Image.Image | np.ndarray | str | Path) -> np.ndarray:
    """Convert an image file path, PIL image, or RGB NumPy array to ``(H, W, 3)`` uint8."""
    if isinstance(image, (str, Path)):
        path = Path(image)
        if not path.is_file():
            raise FileNotFoundError(f"Input image not found: {path}")
        try:
            with Image.open(path) as handle:
                return np.asarray(handle.convert("RGB"), dtype=np.uint8)
        except (UnidentifiedImageError, OSError) as exc:
            raise ValueError(f"Unable to decode image file '{path}': {exc}") from exc

    if isinstance(image, Image.Image):
        return np.asarray(image.convert("RGB"), dtype=np.uint8)

    if isinstance(image, np.ndarray):
        if image.ndim != 3 or image.shape[2] != 3 or image.shape[0] < 1 or image.shape[1] < 1:
            raise ValueError(
                f"Expected non-empty 3-channel RGB image (H, W, 3), got {image.shape}."
            )
        if np.issubdtype(image.dtype, np.floating):
            if not np.isfinite(image).all():
                raise ValueError("Input RGB image contains NaN or Inf values.")
            if image.min() < -1e-4 or image.max() > 1.0 + 1e-4:
                raise ValueError(
                    f"Floating RGB image values [{image.min():.4f}, {image.max():.4f}] must be in [0, 1]."
                )
            return np.clip(np.round(image * 255.0), 0, 255).astype(np.uint8)
        if image.dtype != np.uint8:
            return np.clip(image, 0, 255).astype(np.uint8)
        return image

    raise TypeError(
        f"Expected image path, PIL.Image.Image, or RGB np.ndarray, got {type(image).__name__}."
    )


class DeepfakePredictor:
    """End-to-end checkpoint loader and inference wrapper for images and explanations.

    Notes on scope and limitations:
    - Predictions reflect uncalibrated two-class model probabilities (Real=0, Fake=1).
    - In ``face_mode='full_image'``, uncropped backgrounds or multiple people can dilute cues.
    - In ``face_mode='detect_crop'``, failure to detect a face raises ``FaceDetectionError``
      instead of silently falling back to the uncropped frame.
    """

    def __init__(
        self,
        checkpoint_path: str | Path,
        config: str | Path | Mapping[str, Any] | None = None,
        *,
        override_configs: Sequence[str | Path] | None = None,
        device: str | torch.device = "auto",
        threshold: float = 0.5,
        face_mode: Literal["full_image", "detect_crop"] = "full_image",
        face_extractor: Any | None = None,
        trust_checkpoint: bool = False,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.threshold = _validate_threshold(threshold)

        norm_face_mode = str(face_mode).strip().lower()
        if norm_face_mode not in SUPPORTED_IMAGE_FACE_MODES:
            raise ValueError(
                f"Unsupported face_mode '{face_mode}'. "
                f"Expected one of {list(SUPPORTED_IMAGE_FACE_MODES)}."
            )
        self.face_mode: Literal["full_image", "detect_crop"] = norm_face_mode  # type: ignore[assignment]

        self.device = (
            resolve_device(device)
            if isinstance(device, str)
            else torch.device(device)
        )

        state_dict, embedded_payload, load_mode = _load_checkpoint_payload(
            self.checkpoint_path,
            trust_checkpoint=bool(trust_checkpoint),
        )
        self.checkpoint_format = load_mode
        self.config = _load_config_mapping(
            config=config,
            override_configs=override_configs,
            checkpoint_payload=embedded_payload,
            checkpoint_path=self.checkpoint_path,
        )

        data_cfg = self.config.get("data", {})
        model_cfg = self.config.get("model", {})
        preproc_cfg = self.config.get("preprocessing", {})

        self.image_size = int(data_cfg.get("image_size", 224))
        self.mean = tuple(float(v) for v in data_cfg.get("mean", IMAGENET_MEAN))
        self.std = tuple(float(v) for v in data_cfg.get("std", IMAGENET_STD))
        if len(self.mean) != 3 or len(self.std) != 3:
            raise ValueError("data.mean and data.std must each have 3 values.")

        self.model = build_model(self.config)
        try:
            self.model.load_state_dict(state_dict, strict=True)
        except Exception as exc:
            raise CheckpointError(
                f"Checkpoint weights in '{self.checkpoint_path}' do not match architecture "
                f"'{model_cfg.get('architecture')}': {exc}"
            ) from exc

        self.model.to(self.device)
        self.model.eval()
        self.architecture = _describe_architecture(self.model, model_cfg)
        self.transform = get_eval_transforms(
            image_size=self.image_size,
            mean=self.mean,
            std=self.std,
        )
        self._preproc_cfg = dict(preproc_cfg)
        self._face_extractor = face_extractor

    def _get_face_extractor(self) -> Any:
        if self._face_extractor is not None:
            return self._face_extractor

        requested_backend = str(self._preproc_cfg.get("face_detector", "auto")).strip().lower()
        if requested_backend == "full_image":
            requested_backend = "auto"

        extractor = FaceExtractor(
            backend=requested_backend,  # type: ignore[arg-type]
            crop_mode="detect_crop",
            margin=float(self._preproc_cfg.get("face_margin", 0.25)),
            min_face_size=int(self._preproc_cfg.get("min_face_size", 40)),
            mtcnn_thresholds=tuple(
                float(x) for x in self._preproc_cfg.get("mtcnn_thresholds", (0.6, 0.7, 0.7))
            ),  # type: ignore[arg-type]
            yunet_model_path=self._preproc_cfg.get("yunet_model_path"),
            device=self.device,
        )
        if extractor.active_backend == "full_image":
            raise FaceDetectionError(
                "No real face detector backend could be initialized; refusing to silently "
                "substitute full-frame images in detect_crop mode."
            )
        self._face_extractor = extractor
        return extractor

    def preprocess_image(
        self,
        image: Image.Image | np.ndarray | str | Path,
        *,
        face_mode: str | None = None,
    ) -> tuple[torch.Tensor, np.ndarray, bool | None, tuple[int, int, int, int] | None]:
        """Validate, optionally detect/crop face, and apply deterministic eval transforms."""
        effective_mode = self.face_mode if face_mode is None else str(face_mode).strip().lower()
        if effective_mode not in SUPPORTED_IMAGE_FACE_MODES:
            raise ValueError(
                f"Unsupported face_mode '{face_mode}'. Expected one of {list(SUPPORTED_IMAGE_FACE_MODES)}."
            )

        rgb_uint8 = coerce_rgb_uint8(image)
        face_detected: bool | None = None
        face_bbox: tuple[int, int, int, int] | None = None

        if effective_mode == "detect_crop":
            extractor = self._get_face_extractor()
            det = extractor.extract_face(rgb_uint8)
            if det is None or not det.detected or det.image_rgb.size == 0:
                raise FaceDetectionError(
                    "No face detected in input image; silent full-frame fallback is disabled."
                )
            rgb_for_model = coerce_rgb_uint8(det.image_rgb)
            face_detected = True
            face_bbox = det.bbox
        else:
            rgb_for_model = rgb_uint8

        tensor = apply_transform(self.transform, rgb_for_model).to(dtype=torch.float32)
        preprocessed_rgb = tensor_to_rgb_uint8(tensor, mean=self.mean, std=self.std)
        return tensor, preprocessed_rgb, face_detected, face_bbox

    def _run_model_forward(
        self,
        batch_tensor: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        self.model.eval()
        with torch.inference_mode():
            batch_device = batch_tensor.to(self.device, dtype=torch.float32)
            if (
                isinstance(self.model, HybridFusionClassifier)
                and self.model.fusion_mode == "attention"
            ):
                logits, attention = self.model.forward_with_attention(batch_device)
                return logits.detach().cpu().to(torch.float32), attention.detach().cpu().to(
                    torch.float32
                )
            logits = self.model(batch_device)
            return logits.detach().cpu().to(torch.float32), None

    def _build_prediction_record(
        self,
        logits_1d: torch.Tensor,
        attention_1d: torch.Tensor | None,
        *,
        threshold: float,
        elapsed_sec: float,
        face_mode: str,
        face_detected: bool | None,
        face_bbox: tuple[int, int, int, int] | None,
    ) -> ImagePredictionResult:
        probs = torch.softmax(logits_1d, dim=0)
        real_prob = float(probs[0].item())
        fake_prob = float(probs[1].item())
        pred_cls = 1 if fake_prob >= threshold else 0
        attention_dict = (
            {
                "spatial": float(attention_1d[0].item()),
                "frequency": float(attention_1d[1].item()),
            }
            if attention_1d is not None
            else None
        )
        return ImagePredictionResult(
            predicted_class=pred_cls,
            predicted_label=CLASS_NAMES[pred_cls],
            real_probability=real_prob,
            fake_probability=fake_prob,
            raw_logits=(float(logits_1d[0].item()), float(logits_1d[1].item())),
            threshold=threshold,
            inference_time_sec=float(elapsed_sec),
            architecture=self.architecture,
            face_mode=face_mode,
            face_detected=face_detected,
            face_bbox=face_bbox,
            attention_weights=attention_dict,
        )

    def predict_image(
        self,
        image: Image.Image | np.ndarray | str | Path,
        *,
        threshold: float | None = None,
        face_mode: str | None = None,
    ) -> ImagePredictionResult:
        """Predict Real (0) or Fake (1) for a single image using eval transforms."""
        eff_threshold = self.threshold if threshold is None else _validate_threshold(threshold)
        eff_face_mode = self.face_mode if face_mode is None else str(face_mode).strip().lower()

        t0 = time.perf_counter()
        tensor, _rgb, face_detected, face_bbox = self.preprocess_image(
            image, face_mode=eff_face_mode
        )
        logits, attention = self._run_model_forward(tensor.unsqueeze(0))
        elapsed = time.perf_counter() - t0

        return self._build_prediction_record(
            logits[0],
            attention[0] if attention is not None else None,
            threshold=eff_threshold,
            elapsed_sec=elapsed,
            face_mode=eff_face_mode,
            face_detected=face_detected,
            face_bbox=face_bbox,
        )

    def predict_batch(
        self,
        images: Sequence[Image.Image | np.ndarray | str | Path],
        *,
        threshold: float | None = None,
        face_mode: str | None = None,
        batch_size: int = 32,
    ) -> list[ImagePredictionResult]:
        """Run batched inference on a sequence of images without gradient tracking."""
        if len(images) == 0:
            raise ValueError("images batch must not be empty.")
        if int(batch_size) < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}.")

        eff_threshold = self.threshold if threshold is None else _validate_threshold(threshold)
        eff_face_mode = self.face_mode if face_mode is None else str(face_mode).strip().lower()

        t0 = time.perf_counter()
        tensors: list[torch.Tensor] = []
        detections: list[tuple[bool | None, tuple[int, int, int, int] | None]] = []
        for item in images:
            tensor, _rgb, detected, bbox = self.preprocess_image(item, face_mode=eff_face_mode)
            tensors.append(tensor)
            detections.append((detected, bbox))

        all_logits: list[torch.Tensor] = []
        all_attn: list[torch.Tensor] = []
        step = int(batch_size)
        for start in range(0, len(tensors), step):
            chunk = torch.stack(tensors[start : start + step], dim=0)
            chunk_logits, chunk_attn = self._run_model_forward(chunk)
            all_logits.append(chunk_logits)
            if chunk_attn is not None:
                all_attn.append(chunk_attn)

        logits_cat = torch.cat(all_logits, dim=0)
        attn_cat = torch.cat(all_attn, dim=0) if all_attn else None
        per_item_time = (time.perf_counter() - t0) / len(images)

        results: list[ImagePredictionResult] = []
        for idx, (detected, bbox) in enumerate(detections):
            results.append(
                self._build_prediction_record(
                    logits_cat[idx],
                    attn_cat[idx] if attn_cat is not None else None,
                    threshold=eff_threshold,
                    elapsed_sec=per_item_time,
                    face_mode=eff_face_mode,
                    face_detected=detected,
                    face_bbox=bbox,
                )
            )
        return results

    def predict_with_explanation(
        self,
        image: Image.Image | np.ndarray | str | Path,
        *,
        threshold: float | None = None,
        face_mode: str | None = None,
        target_class: int | None = None,
        return_spatial_cam: bool = True,
        return_frequency_cam: bool = True,
        alpha: float = 0.45,
    ) -> ExplanationResult:
        """Predict on a single image and generate spatial and/or frequency Grad-CAM maps."""
        eff_threshold = self.threshold if threshold is None else _validate_threshold(threshold)
        eff_face_mode = self.face_mode if face_mode is None else str(face_mode).strip().lower()

        t0 = time.perf_counter()
        tensor, preprocessed_rgb, face_detected, face_bbox = self.preprocess_image(
            image, face_mode=eff_face_mode
        )
        batch_tensor = tensor.unsqueeze(0)

        supports_spatial = isinstance(self.model, (XceptionDeepfakeClassifier, HybridFusionClassifier))
        supports_frequency = isinstance(self.model, (FrequencyCNNClassifier, HybridFusionClassifier))

        spatial_heatmap: np.ndarray | None = None
        spatial_overlay: np.ndarray | None = None
        spatial_layer: str | None = None
        frequency_heatmap: np.ndarray | None = None
        frequency_mode: str | None = None
        frequency_layer: str | None = None
        frequency_spectrum: np.ndarray | None = None

        logits_1d: torch.Tensor | None = None
        attn_1d: torch.Tensor | None = None

        if supports_spatial and return_spatial_cam:
            spatial_res = GradCAMExplainer(self.model, domain="spatial").explain(
                batch_tensor,
                target_class=target_class,
                return_attention=True,
            )
            spatial_heatmap = spatial_res.heatmaps[0]
            spatial_layer = spatial_res.target_layer_name
            spatial_overlay = create_spatial_overlay(
                preprocessed_rgb,
                spatial_heatmap,
                alpha=alpha,
                domain="spatial",
            )
            logits_1d = spatial_res.logits[0]
            if spatial_res.attention_weights is not None:
                attn_1d = spatial_res.attention_weights[0]

        if supports_frequency and return_frequency_cam:
            freq_res = GradCAMExplainer(self.model, domain="frequency").explain(
                batch_tensor,
                target_class=target_class,
                return_attention=True,
            )
            frequency_heatmap = freq_res.heatmaps[0]
            frequency_layer = freq_res.target_layer_name
            freq_branch = (
                self.model.frequency_branch
                if isinstance(self.model, HybridFusionClassifier)
                else self.model
            )
            frequency_mode = str(freq_branch.frequency_mode)
            with torch.inference_mode():
                spec = freq_branch.frequency_transform(
                    batch_tensor.to(self.device, dtype=torch.float32)
                )
            frequency_spectrum = spec[0].detach().cpu().numpy()
            if logits_1d is None:
                logits_1d = freq_res.logits[0]
            if attn_1d is None and freq_res.attention_weights is not None:
                attn_1d = freq_res.attention_weights[0]

        if logits_1d is None:
            logits_batch, attn_batch = self._run_model_forward(batch_tensor)
            logits_1d = logits_batch[0]
            attn_1d = attn_batch[0] if attn_batch is not None else None

        elapsed = time.perf_counter() - t0
        prediction = self._build_prediction_record(
            logits_1d,
            attn_1d,
            threshold=eff_threshold,
            elapsed_sec=elapsed,
            face_mode=eff_face_mode,
            face_detected=face_detected,
            face_bbox=face_bbox,
        )

        return ExplanationResult(
            prediction=prediction,
            preprocessed_rgb=preprocessed_rgb,
            spatial_heatmap=spatial_heatmap,
            spatial_overlay=spatial_overlay,
            spatial_target_layer=spatial_layer,
            frequency_heatmap=frequency_heatmap,
            frequency_mode=frequency_mode,
            frequency_target_layer=frequency_layer,
            frequency_spectrum=frequency_spectrum,
        )
