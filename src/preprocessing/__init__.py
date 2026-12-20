"""Preprocessing package exports with lazy loading to keep CLI entrypoints warning-free."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "FaceDetectionResult": ("src.preprocessing.face_extraction", "FaceDetectionResult"),
    "FaceExtractor": ("src.preprocessing.face_extraction", "FaceExtractor"),
    "build_dataset_manifest": ("src.preprocessing.dataset_builder", "build_dataset_manifest"),
    "deduplicate_splits": ("src.preprocessing.dataset_builder", "deduplicate_splits"),
    "download_kaggle_dataset": ("src.preprocessing.kaggle_downloader", "download_kaggle_dataset"),
    "explore_dataset": ("src.preprocessing.dataset_explorer", "explore_dataset"),
    "extract_faces_from_video": ("src.preprocessing.face_extraction", "extract_faces_from_video"),
    "extract_frames": ("src.preprocessing.frame_extraction", "extract_frames"),
    "get_eval_transforms": ("src.preprocessing.transforms", "get_eval_transforms"),
    "get_shared_geometric_transforms": (
        "src.preprocessing.transforms",
        "get_shared_geometric_transforms",
    ),
    "get_spatial_tensor_post_transform": (
        "src.preprocessing.transforms",
        "get_spatial_tensor_post_transform",
    ),
    "get_train_transforms": ("src.preprocessing.transforms", "get_train_transforms"),
    "save_exploration_plots": ("src.preprocessing.dataset_explorer", "save_exploration_plots"),
    "uint8_rgb_to_float_chw": ("src.preprocessing.transforms", "uint8_rgb_to_float_chw"),
}

__all__ = sorted(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = _EXPORTS[name]
    module = import_module(module_name)
    return getattr(module, attr_name)
