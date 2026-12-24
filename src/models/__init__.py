"""Model registry and factory functions for DeepGuard-AI."""

from __future__ import annotations

from importlib import import_module
from typing import Any, Mapping

from torch import nn

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "ConvBlock": ("src.models.frequency_cnn", "ConvBlock"),
    "FrequencyCNNClassifier": ("src.models.frequency_cnn", "FrequencyCNNClassifier"),
    "HybridFusionClassifier": ("src.models.hybrid_fusion", "HybridFusionClassifier"),
    "SUPPORTED_FREQUENCY_ARCHITECTURES": (
        "src.models.frequency_cnn",
        "SUPPORTED_FREQUENCY_ARCHITECTURES",
    ),
    "SUPPORTED_FUSION_MODES": ("src.models.hybrid_fusion", "SUPPORTED_FUSION_MODES"),
    "SUPPORTED_XCEPTION_BACKBONES": ("src.models.xception", "SUPPORTED_XCEPTION_BACKBONES"),
    "XceptionClassifier": ("src.models.xception", "XceptionClassifier"),
    "XceptionDeepfakeClassifier": ("src.models.xception", "XceptionDeepfakeClassifier"),
    "build_frequency_cnn_model": ("src.models.frequency_cnn", "build_frequency_cnn_model"),
    "build_hybrid_fusion_model": ("src.models.hybrid_fusion", "build_hybrid_fusion_model"),
    "build_xception_model": ("src.models.xception", "build_xception_model"),
}

__all__ = [
    "ConvBlock",
    "FrequencyCNNClassifier",
    "HybridFusionClassifier",
    "SUPPORTED_FREQUENCY_ARCHITECTURES",
    "SUPPORTED_FUSION_MODES",
    "XceptionClassifier",
    "XceptionDeepfakeClassifier",
    "build_frequency_cnn_model",
    "build_hybrid_fusion_model",
    "build_model",
    "build_xception_model",
]


def __getattr__(name: str) -> Any:
    if name not in _LAZY_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = _LAZY_EXPORTS[name]
    module = import_module(module_name)
    return getattr(module, attr_name)


def build_model(
    config: Mapping[str, Any] | None = None,
    architecture: str | None = None,
    **overrides: Any,
) -> nn.Module:
    """Instantiate a configured DeepGuard-AI model architecture."""
    if config is not None and not isinstance(config, Mapping):
        raise TypeError(f"build_model expects a config mapping or None, got {type(config).__name__}")

    cfg = dict(config or {})
    nested_model_cfg = cfg.get("model")
    if isinstance(nested_model_cfg, Mapping):
        model_cfg = dict(nested_model_cfg)
        data_cfg = dict(cfg.get("data", {})) if isinstance(cfg.get("data"), Mapping) else {}
    else:
        model_cfg = dict(cfg)
        data_cfg = {}
    model_cfg.update(overrides)

    arch = str(architecture or model_cfg.get("architecture", "xception")).strip().lower()

    xception_mod = import_module("src.models.xception")
    if arch in xception_mod.SUPPORTED_XCEPTION_BACKBONES:
        if arch != "xception" and "backbone_name" not in model_cfg:
            model_cfg["backbone_name"] = arch
        return xception_mod.build_xception_model(model_cfg)

    freq_mod = import_module("src.models.frequency_cnn")
    if arch in freq_mod.SUPPORTED_FREQUENCY_ARCHITECTURES:
        model_cfg["architecture"] = arch
        if arch in {"fft_cnn", "dct_cnn"}:
            model_cfg["frequency_mode"] = freq_mod.SUPPORTED_FREQUENCY_ARCHITECTURES[arch]
        elif "frequency_mode" not in model_cfg:
            model_cfg["frequency_mode"] = "both"

        if "input_mean" not in model_cfg and "mean" in data_cfg:
            model_cfg["input_mean"] = data_cfg["mean"]
        if "input_std" not in model_cfg and "std" in data_cfg:
            model_cfg["input_std"] = data_cfg["std"]
        return freq_mod.build_frequency_cnn_model(model_cfg)

    if arch == "hybrid_fusion":
        hybrid_mod = import_module("src.models.hybrid_fusion")
        if "input_mean" not in model_cfg and "mean" in data_cfg:
            model_cfg["input_mean"] = data_cfg["mean"]
        if "input_std" not in model_cfg and "std" in data_cfg:
            model_cfg["input_std"] = data_cfg["std"]
        return hybrid_mod.build_hybrid_fusion_model(model_cfg)

    available = sorted(
        list(xception_mod.SUPPORTED_XCEPTION_BACKBONES.keys())
        + list(freq_mod.SUPPORTED_FREQUENCY_ARCHITECTURES.keys())
        + ["hybrid_fusion"]
    )
    raise ValueError(
        f"Architecture '{arch}' is not implemented yet or unknown. "
        f"Currently available: {available}."
    )
