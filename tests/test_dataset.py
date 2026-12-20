"""Unit tests for Phase 3 dataset inspection, duplicate detection, and PyTorch DataLoaders."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from src.data.dataloader import build_dataloaders
from src.data.dataset import (
    CLASS_TO_IDX,
    IDX_TO_CLASS,
    DeepfakeImageDataset,
    scan_dataset_splits,
    verify_split_directories,
)
from src.utils.config import load_config
from src.utils.device import resolve_dataset_dir


def _save_rgb(path: Path, seed_val: int, size: tuple[int, int] = (256, 256)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed_val)
    arr = rng.integers(0, 256, size=(size[1], size[0], 3), dtype=np.uint8)
    Image.fromarray(arr, mode="RGB").save(path, format="PNG")


def _build_synthetic_kaggle_tree(root: Path, nested_dataset_folder: bool = False) -> Path:
    base = root / "Dataset" if nested_dataset_folder else root
    for i in range(4):
        _save_rgb(base / "Train" / "Real" / f"real_tr_{i}.png", seed_val=10 + i, size=(256, 256))
        _save_rgb(base / "Train" / "Fake" / f"fake_tr_{i}.png", seed_val=100 + i, size=(240, 240))
    for i in range(2):
        _save_rgb(base / "Validation" / "Real" / f"real_va_{i}.png", seed_val=200 + i, size=(256, 256))
        _save_rgb(base / "Validation" / "Fake" / f"fake_va_{i}.png", seed_val=300 + i, size=(256, 256))
    for i in range(2):
        _save_rgb(base / "Test" / "Real" / f"real_te_{i}.png", seed_val=400 + i, size=(256, 256))
        _save_rgb(base / "Test" / "Fake" / f"fake_te_{i}.png", seed_val=500 + i, size=(256, 256))
    return base


def test_explicit_label_mapping_real_0_fake_1(tmp_path) -> None:
    assert CLASS_TO_IDX == {"real": 0, "fake": 1}
    assert IDX_TO_CLASS == {0: "Real", 1: "Fake"}

    base = _build_synthetic_kaggle_tree(tmp_path / "ds")
    ds = DeepfakeImageDataset(split_dir=base / "Train", split_name="train", image_size=224)

    labels_by_name = {}
    for idx in range(len(ds)):
        tensor, label = ds[idx]
        assert tuple(tensor.shape) == (3, 224, 224)
        sample_name = ds.samples[idx].label_name
        labels_by_name.setdefault(sample_name, set()).add(label)

    assert labels_by_name["Real"] == {0}
    assert labels_by_name["Fake"] == {1}


def test_verify_nested_dataset_folders_and_missing_error(tmp_path) -> None:
    outer = tmp_path / "kaggle_root"
    _build_synthetic_kaggle_tree(outer, nested_dataset_folder=True)

    resolved_root, split_paths, _ = verify_split_directories(outer)
    assert resolved_root == outer / "Dataset"
    assert split_paths["train"].name == "Train"
    assert split_paths["val"].name == "Validation"
    assert split_paths["test"].name == "Test"

    with pytest.raises(FileNotFoundError):
        verify_split_directories(tmp_path / "missing_dir")


def test_scan_detects_corrupted_images_and_exact_cross_split_duplicates(tmp_path) -> None:
    base = _build_synthetic_kaggle_tree(tmp_path / "ds_audit")

    # Add a grayscale image to verify RGB conversion during loading
    gray_path = base / "Train" / "Real" / "gray_img.png"
    Image.fromarray(np.full((128, 128), 120, dtype=np.uint8), mode="L").save(gray_path)

    # Add corrupted file inside Validation/Fake
    corrupt_path = base / "Validation" / "Fake" / "corrupt.jpg"
    corrupt_path.write_bytes(b"corrupted-jpeg-bytes")

    # Add exact byte-identical copy of Train/Real/real_tr_0.png inside Test/Real
    dup_path = base / "Test" / "Real" / "dup_from_train.png"
    dup_path.write_bytes((base / "Train" / "Real" / "real_tr_0.png").read_bytes())

    samples_raw, report = scan_dataset_splits(
        dataset_dir=base,
        verify_images=True,
        compute_hashes=True,
        deduplicate_across_splits=False,
    )
    assert report["corrupted_images_count"] == 1
    assert report["corrupted_images"][0]["filepath"].endswith("corrupt.jpg")
    assert report["exact_duplicate_audit"]["cross_split_duplicate_hashes"] == 1
    assert report["exact_duplicate_audit"]["cross_split_pair_overlaps"]["test-train"] == 1
    assert "Source-video and subject-identity metadata are not available" in report[
        "source_identity_leakage_limitation"
    ]
    assert report["split_stats"]["train"]["class_counts"]["Real"] == 5
    assert report["split_stats"]["train"]["color_modes"]["L"] == 1
    assert len(samples_raw["test"]) == 5

    # Now verify deduplication removes only the leaked copy in Test
    samples_clean, report_clean = scan_dataset_splits(
        dataset_dir=base,
        verify_images=True,
        compute_hashes=True,
        deduplicate_across_splits=True,
    )
    assert report_clean["exact_duplicate_audit"]["removed_cross_split_duplicates"] == 1
    assert len(samples_clean["test"]) == 4


def test_build_dataloaders_deterministic_and_configurable(tmp_path) -> None:
    base = _build_synthetic_kaggle_tree(tmp_path / "ds_loader")
    cfg = load_config(
        "configs/default.yaml",
        cli_overrides=[
            f"paths.dataset_dir={base.as_posix()}",
            "training.batch_size=3",
            "training.eval_batch_size=2",
            "compute.num_workers=0",
            "compute.device=cpu",
            "augmentation.brightness_contrast_prob=0.0",
        ],
    )

    loaders_a = build_dataloaders(config=cfg, seed=42)
    loaders_b = build_dataloaders(config=cfg, seed=42)

    assert loaders_a.device.type == "cpu"
    assert loaders_a.train.pin_memory is False
    assert set(loaders_a.keys()) == {"train", "val", "test"}

    batch_imgs_a, batch_lbls_a = next(iter(loaders_a["train"]))
    batch_imgs_b, batch_lbls_b = next(iter(loaders_b["train"]))

    assert tuple(batch_imgs_a.shape) == (3, 3, 224, 224)
    assert batch_imgs_a.dtype == torch.float32
    assert set(batch_lbls_a.tolist()).issubset({0, 1})
    assert torch.equal(batch_lbls_a, batch_lbls_b)
    assert torch.allclose(batch_imgs_a, batch_imgs_b)

    val_imgs, val_lbls = next(iter(loaders_a.val))
    test_imgs, test_lbls = next(iter(loaders_a.test))
    assert tuple(val_imgs.shape) == (2, 3, 224, 224)
    assert tuple(test_imgs.shape) == (2, 3, 224, 224)
    assert set(val_lbls.tolist()).issubset({0, 1})
    assert set(test_lbls.tolist()).issubset({0, 1})


def test_build_dataloaders_multiprocess_workers(tmp_path) -> None:
    base = _build_synthetic_kaggle_tree(tmp_path / "ds_mp")
    cfg = load_config(
        "configs/default.yaml",
        cli_overrides=[
            f"paths.dataset_dir={base.as_posix()}",
            "training.batch_size=4",
            "training.eval_batch_size=4",
            "compute.num_workers=2",
            "compute.device=cpu",
        ],
    )
    loaders = build_dataloaders(config=cfg, seed=42)
    imgs, lbls = next(iter(loaders.train))
    assert tuple(imgs.shape) == (4, 3, 224, 224)
    assert set(lbls.tolist()).issubset({0, 1})


def test_configurable_windows_and_colab_paths() -> None:
    win_cfg = load_config("configs/default.yaml")
    colab_cfg = load_config("configs/default.yaml", override_path="configs/colab_drive.yaml")

    assert resolve_dataset_dir(win_cfg).as_posix().endswith("datasets/raw/deepfake-and-real-images")
    assert colab_cfg["paths"]["dataset_dir"] == "/content/deepguard_data/raw/deepfake-and-real-images"
    assert colab_cfg["paths"]["checkpoint_dir"] == "/content/drive/MyDrive/DeepGuard-AI/checkpoints"


def test_exploration_notebook_is_valid_nbformat() -> None:
    nb_path = Path("notebooks/01_dataset_exploration.ipynb")
    assert nb_path.exists()
    data = json.loads(nb_path.read_text(encoding="utf-8"))
    assert data["nbformat"] == 4
    assert len(data["cells"]) >= 6
