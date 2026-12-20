"""Image preprocessing and frequency-preserving transforms for DeepGuard-AI."""

from __future__ import annotations

import os
from typing import Any, Mapping, Sequence

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

import albumentations as A
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2
from PIL import Image

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)


def get_train_transforms(
    image_size: int = 224,
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
    aug_cfg: Mapping[str, Any] | None = None,
    seed: int | None = None,
) -> A.Compose:
    """Build conservative training transforms that preserve frequency-domain cues.

    Only spatial resizing, horizontal flipping, and mild brightness/contrast adjustments
    are enabled by default. Destructive transforms such as Gaussian blur, JPEG
    re-compression, or heavy geometric warping are omitted by default so spectral
    artifacts remain intact for spatial and frequency-domain branches.
    """
    cfg = dict(aug_cfg or {})
    hflip_p = float(cfg.get("horizontal_flip_prob", 0.5))
    b_limit = float(cfg.get("brightness_limit", 0.08))
    c_limit = float(cfg.get("contrast_limit", 0.08))
    bc_prob = float(cfg.get("brightness_contrast_prob", 0.25))

    transforms: list[Any] = [A.Resize(height=int(image_size), width=int(image_size))]
    if hflip_p > 0.0:
        transforms.append(A.HorizontalFlip(p=hflip_p))
    if bc_prob > 0.0 and (b_limit > 0.0 or c_limit > 0.0):
        transforms.append(
            A.RandomBrightnessContrast(
                brightness_limit=b_limit,
                contrast_limit=c_limit,
                p=bc_prob,
            )
        )

    transforms.extend(
        [
            A.Normalize(mean=tuple(mean), std=tuple(std)),
            ToTensorV2(),
        ]
    )
    return A.Compose(transforms, seed=seed)


def get_eval_transforms(
    image_size: int = 224,
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
) -> A.Compose:
    """Build deterministic validation/test transforms with zero random augmentation."""
    return A.Compose(
        [
            A.Resize(height=int(image_size), width=int(image_size)),
            A.Normalize(mean=tuple(mean), std=tuple(std)),
            ToTensorV2(),
        ]
    )


def get_transforms(
    split: str,
    image_size: int = 224,
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
    aug_cfg: Mapping[str, Any] | None = None,
    seed: int | None = None,
) -> A.Compose:
    """Return train or deterministic evaluation transforms based on ``split``."""
    normalized = split.strip().lower()
    if normalized in {"train", "training"}:
        return get_train_transforms(
            image_size=image_size,
            mean=mean,
            std=std,
            aug_cfg=aug_cfg,
            seed=seed,
        )
    if normalized in {"val", "valid", "validation", "test", "testing", "eval"}:
        return get_eval_transforms(image_size=image_size, mean=mean, std=std)
    raise ValueError(f"Unsupported split '{split}' for transform construction.")


def apply_transform(transform: A.Compose, image: Image.Image | np.ndarray) -> torch.Tensor:
    """Apply an Albumentations pipeline to a PIL Image or RGB NumPy array."""
    if isinstance(image, Image.Image):
        rgb_array = np.asarray(image.convert("RGB"), dtype=np.uint8)
    elif isinstance(image, np.ndarray):
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(f"Expected 3-channel RGB array, got shape {image.shape}")
        rgb_array = np.asarray(image, dtype=np.uint8)
    else:
        raise TypeError(f"Expected PIL.Image.Image or np.ndarray, got {type(image).__name__}")

    result = transform(image=rgb_array)
    return result["image"]


def denormalize_tensor(
    tensor: torch.Tensor,
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
) -> np.ndarray:
    """Invert ImageNet normalization on a ``(C, H, W)`` tensor to ``(H, W, 3)`` float32 ``[0, 1]``."""
    if tensor.ndim != 3 or tensor.shape[0] != 3:
        raise ValueError(f"Expected tensor of shape (3, H, W), got {tuple(tensor.shape)}")
    mean_t = torch.tensor(mean, dtype=tensor.dtype, device=tensor.device).view(3, 1, 1)
    std_t = torch.tensor(std, dtype=tensor.dtype, device=tensor.device).view(3, 1, 1)
    restored = (tensor * std_t + mean_t).clamp(0.0, 1.0)
    return restored.detach().cpu().permute(1, 2, 0).numpy()
