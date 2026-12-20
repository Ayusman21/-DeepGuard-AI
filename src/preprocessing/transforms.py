"""Spatial and frequency-safe image augmentation and tensor transforms."""

from __future__ import annotations

import os
from typing import Any, Mapping, Sequence

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

import albumentations as A
import numpy as np
from albumentations.pytorch import ToTensorV2

DEFAULT_IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
DEFAULT_IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)


def get_train_transforms(
    image_size: int = 224,
    mean: Sequence[float] = DEFAULT_IMAGENET_MEAN,
    std: Sequence[float] = DEFAULT_IMAGENET_STD,
    aug_cfg: Mapping[str, Any] | None = None,
) -> A.Compose:
    """Build Albumentations training transforms for spatial RGB tensors."""
    cfg = dict(aug_cfg or {})
    hflip_p = float(cfg.get("horizontal_flip_prob", 0.5))
    b_limit = float(cfg.get("brightness_limit", 0.08))
    c_limit = float(cfg.get("contrast_limit", 0.08))
    jpeg_p = float(cfg.get("jpeg_compression_prob", 0.0))
    jpeg_q = tuple(cfg.get("jpeg_quality_range", (75, 100)))
    blur_p = float(cfg.get("gaussian_blur_prob", 0.0))

    transforms: list[Any] = [
        A.Resize(height=image_size, width=image_size),
        A.HorizontalFlip(p=hflip_p),
        A.RandomBrightnessContrast(
            brightness_limit=b_limit,
            contrast_limit=c_limit,
            p=0.5 if (b_limit > 0 or c_limit > 0) else 0.0,
        ),
        A.ImageCompression(quality_range=(int(jpeg_q[0]), int(jpeg_q[1])), p=jpeg_p),
        A.GaussianBlur(blur_limit=(3, 5), p=blur_p),
        A.Normalize(mean=tuple(mean), std=tuple(std)),
        ToTensorV2(),
    ]
    return A.Compose(transforms)


def get_eval_transforms(
    image_size: int = 224,
    mean: Sequence[float] = DEFAULT_IMAGENET_MEAN,
    std: Sequence[float] = DEFAULT_IMAGENET_STD,
) -> A.Compose:
    """Build deterministic validation/testing transforms for spatial RGB tensors."""
    return A.Compose(
        [
            A.Resize(height=image_size, width=image_size),
            A.Normalize(mean=tuple(mean), std=tuple(std)),
            ToTensorV2(),
        ]
    )


def get_shared_geometric_transforms(
    image_size: int = 224,
    is_train: bool = False,
    horizontal_flip_prob: float = 0.5,
) -> A.Compose:
    """Resize (and optionally flip) uint8 RGB image identically for spatial + frequency branches."""
    steps: list[Any] = [A.Resize(height=image_size, width=image_size)]
    if is_train and horizontal_flip_prob > 0:
        steps.append(A.HorizontalFlip(p=float(horizontal_flip_prob)))
    return A.Compose(steps)


def get_spatial_tensor_post_transform(
    is_train: bool = False,
    mean: Sequence[float] = DEFAULT_IMAGENET_MEAN,
    std: Sequence[float] = DEFAULT_IMAGENET_STD,
    aug_cfg: Mapping[str, Any] | None = None,
) -> A.Compose:
    """Apply photometric/compression augmentations (train only) plus normalization to tensor."""
    cfg = dict(aug_cfg or {})
    steps: list[Any] = []
    if is_train:
        b_limit = float(cfg.get("brightness_limit", 0.08))
        c_limit = float(cfg.get("contrast_limit", 0.08))
        jpeg_p = float(cfg.get("jpeg_compression_prob", 0.0))
        jpeg_q = tuple(cfg.get("jpeg_quality_range", (75, 100)))
        blur_p = float(cfg.get("gaussian_blur_prob", 0.0))
        steps.extend(
            [
                A.RandomBrightnessContrast(
                    brightness_limit=b_limit,
                    contrast_limit=c_limit,
                    p=0.5 if (b_limit > 0 or c_limit > 0) else 0.0,
                ),
                A.ImageCompression(quality_range=(int(jpeg_q[0]), int(jpeg_q[1])), p=jpeg_p),
                A.GaussianBlur(blur_limit=(3, 5), p=blur_p),
            ]
        )
    steps.extend([A.Normalize(mean=tuple(mean), std=tuple(std)), ToTensorV2()])
    return A.Compose(steps)


def uint8_rgb_to_float_chw(image_rgb: np.ndarray) -> np.ndarray:
    """Convert uint8 RGB image ``(H, W, 3)`` into float32 ``(3, H, W)`` in ``[0, 1]``."""
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) RGB image, got shape {image_rgb.shape}")
    arr = np.asarray(image_rgb, dtype=np.float32) / 255.0
    return np.transpose(arr, (2, 0, 1)).copy()
