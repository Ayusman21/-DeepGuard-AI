"""Unit tests for Phase 3 image preprocessing and frequency-preserving transforms."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from PIL import Image

from src.data.transforms import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    apply_transform,
    denormalize_tensor,
    get_eval_transforms,
    get_train_transforms,
    get_transforms,
)
import albumentations as A


def test_eval_transform_is_deterministic_and_imagenet_normalized() -> None:
    eval_tfm = get_eval_transforms(image_size=224)
    img_np = np.full((300, 180, 3), 128, dtype=np.uint8)

    out_1 = apply_transform(eval_tfm, img_np)
    out_2 = apply_transform(eval_tfm, img_np)

    assert isinstance(out_1, torch.Tensor)
    assert tuple(out_1.shape) == (3, 224, 224)
    assert out_1.dtype == torch.float32
    assert torch.allclose(out_1, out_2)

    expected_ch0 = (128.0 / 255.0 - IMAGENET_MEAN[0]) / IMAGENET_STD[0]
    assert pytest.approx(float(out_1[0, 0, 0].item()), rel=1e-4) == expected_ch0


def test_train_transform_is_conservative_and_preserves_frequency_cues() -> None:
    train_tfm = get_train_transforms(image_size=224)
    transform_types = tuple(type(t) for t in train_tfm.transforms)

    assert A.GaussianBlur not in transform_types
    assert A.ImageCompression not in transform_types
    assert A.Resize in transform_types
    assert A.HorizontalFlip in transform_types

    pil_rgb = Image.fromarray(np.random.randint(0, 256, size=(256, 256, 3), dtype=np.uint8))
    tensor = apply_transform(train_tfm, pil_rgb)
    assert tuple(tensor.shape) == (3, 224, 224)


def test_pil_grayscale_and_rgba_convert_to_rgb_and_denormalize() -> None:
    eval_tfm = get_transforms("test", image_size=224)

    gray = Image.fromarray(np.full((120, 120), 200, dtype=np.uint8), mode="L")
    rgba = Image.fromarray(np.full((120, 120, 4), 200, dtype=np.uint8), mode="RGBA")

    t_gray = apply_transform(eval_tfm, gray)
    t_rgba = apply_transform(eval_tfm, rgba)

    assert tuple(t_gray.shape) == (3, 224, 224)
    assert tuple(t_rgba.shape) == (3, 224, 224)

    vis = denormalize_tensor(t_gray)
    assert vis.shape == (224, 224, 3)
    assert np.allclose(vis, 200.0 / 255.0, atol=1e-4)


def test_get_transforms_dispatch_and_validation() -> None:
    assert isinstance(get_transforms("train", image_size=224), A.Compose)
    assert isinstance(get_transforms("Validation", image_size=224), A.Compose)
    assert isinstance(get_transforms("test", image_size=224), A.Compose)

    with pytest.raises(ValueError):
        get_transforms("unknown_split")
