"""Model registry and factory functions for DeepGuard-AI."""

from __future__ import annotations

from importlib import import_module
from typing import Any, Mapping

from torch import nn

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "SUPPORTED_XCEPTION_BACKBONES": ("src.models.xception", "SUPPORTED_XCEPTION_BACKBONES"),
    "XceptionClassifier": ("src.models.xception", "XceptionClassifier"),
    "XceptionDeepfakeClassifier": ("src.models.xception", "XceptionDeepfakeClassifier"),
    "build_xception_model": ("src.models.xception", "build_xception_model"),
}

__all__ = [
    "XceptionClassifier",
    "XceptionDeepfakeClassifier",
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
    else:
        model_cfg = dict(cfg)
    model_cfg.update(overrides)

    arch = str(architecture or model_cfg.get("architecture", "xception")).strip().lower()
    xception_mod = import_module("src.models.xception")
    if arch in xception_mod.SUPPORTED_XCEPTION_BACKBONES:
        if arch != "xception" and "backbone_name" not in model_cfg:
            model_cfg["backbone_name"] = arch
        return xception_mod.build_xception_model(model_cfg)

    raise ValueError(
        f"Architecture '{arch}' is not implemented yet or unknown. "
        f"Currently available: {sorted(xception_mod.SUPPORTED_XCEPTION_BACKBONES.keys())}."
    )
