"""Evaluation metrics and explainability utilities for DeepGuard-AI."""

from src.evaluation.gradcam import (
    DEFAULT_CLASS_NAMES,
    SPECTRAL_MODE_METADATA,
    SUPPORTED_ATTRIBUTION_DOMAINS,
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
from src.evaluation.metrics import (
    compute_binary_classification_metrics,
    logits_to_predictions,
    logits_to_probabilities,
    plot_confusion_matrix,
    plot_roc_curve,
    plot_training_curves,
)

__all__ = [
    "DEFAULT_CLASS_NAMES",
    "GradCAMExplainer",
    "GradCAMResult",
    "SPECTRAL_MODE_METADATA",
    "SUPPORTED_ATTRIBUTION_DOMAINS",
    "apply_heatmap_colormap",
    "compute_binary_classification_metrics",
    "create_spatial_overlay",
    "generate_gradcam",
    "logits_to_predictions",
    "logits_to_probabilities",
    "normalize_cam_map",
    "plot_confusion_matrix",
    "plot_roc_curve",
    "plot_training_curves",
    "resize_cam_map",
    "resolve_attribution_domain_and_layer",
    "save_spatial_overlay",
    "save_spectral_heatmap",
    "tensor_to_rgb_uint8",
]
