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
    load_split_manifest,
    load_split_manifests,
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


def test_manifest_save_and_reuse_without_rescanning_and_relocation(tmp_path, monkeypatch) -> None:
    base_a = _build_synthetic_kaggle_tree(tmp_path / "session_a")
    base_b = _build_synthetic_kaggle_tree(tmp_path / "session_b")
    manifest_path = tmp_path / "drive_manifests" / "manifest.csv"
    summary_path = tmp_path / "drive_manifests" / "manifest_summary.json"

    cfg_a = load_config(
        "configs/default.yaml",
        cli_overrides=[
            f"paths.dataset_dir={base_a.as_posix()}",
            f"paths.manifest_path={manifest_path.as_posix()}",
            f"paths.manifest_summary_path={summary_path.as_posix()}",
            "compute.device=cpu",
            "compute.num_workers=0",
            "data.reuse_manifest=true",
            "data.save_manifest=true",
            "training.batch_size=2",
            "training.eval_batch_size=2",
        ],
    )

    first_loaders = build_dataloaders(config=cfg_a, seed=42)
    assert manifest_path.is_file()
    assert summary_path.is_file()
    assert first_loaders.report.get("loaded_from_manifest") is None

    # Ensure second call does not invoke scan_dataset_splits and resolves relocated session_b root
    import src.data.dataloader as dl_mod

    def _fail_if_rescanned(*args, **kwargs):
        raise AssertionError("scan_dataset_splits should not be called when reusing saved manifest")

    monkeypatch.setattr(dl_mod, "scan_dataset_splits", _fail_if_rescanned)

    cfg_b = load_config(
        "configs/default.yaml",
        cli_overrides=[
            f"paths.dataset_dir={base_b.as_posix()}",
            f"paths.manifest_path={manifest_path.as_posix()}",
            f"paths.manifest_summary_path={summary_path.as_posix()}",
            "compute.device=cpu",
            "compute.num_workers=0",
            "data.reuse_manifest=true",
            "training.batch_size=2",
            "training.eval_batch_size=2",
        ],
    )
    second_loaders = build_dataloaders(config=cfg_b, seed=42)
    assert second_loaders.report.get("loaded_from_manifest") is True
    assert len(second_loaders.datasets["train"]) == len(first_loaders.datasets["train"])
    assert str(second_loaders.datasets["train"].samples[0].filepath).startswith(str(base_b))


def test_load_split_manifest_enforces_class_contract_and_validates_files(tmp_path) -> None:
    bad_manifest = tmp_path / "bad_manifest.csv"
    img_path = tmp_path / "img.png"
    _save_rgb(img_path, seed_val=1, size=(64, 64))
    bad_manifest.write_text(
        f"filepath,relative_path,label,label_name,split\n{img_path},,1,Real,train\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Real=0, Fake=1"):
        load_split_manifest(bad_manifest, verify_exists=True)

    with pytest.raises(FileNotFoundError):
        load_split_manifest(tmp_path / "missing.csv")


def test_regularized_colab_notebook_is_valid_nbformat() -> None:
    nb_path = Path("notebooks/02b_xception_regularized_colab.ipynb")
    assert nb_path.exists()
    raw_text = nb_path.read_text(encoding="utf-8")
    data = json.loads(raw_text)
    assert data["nbformat"] == 4
    assert len(data["cells"]) >= 6
    for required_token in (
        "train_20k.csv",
        "val_4k.csv",
        "test_full.csv",
        "verified_dataset.csv",
        "RUN_FINAL_TEST_EVAL",
        "evaluate_saved_checkpoint",
    ):
        assert required_token in raw_text


def test_load_separate_drive_split_manifests_and_verified_csv(tmp_path) -> None:
    outer = tmp_path / "kaggle_cache"
    _build_synthetic_kaggle_tree(outer, nested_dataset_folder=True)
    manifests_dir = tmp_path / "drive_manifests"
    manifests_dir.mkdir(parents=True, exist_ok=True)

    # Separate Drive manifests storing relative image paths in `filepath` (without `split` or `label_name`)
    (manifests_dir / "train_20k.csv").write_text(
        "filepath,label\n"
        "Train/Real/real_tr_0.png,0\n"
        "Train\\Fake\\fake_tr_0.png,1\n",
        encoding="utf-8",
    )
    (manifests_dir / "val_4k.csv").write_text(
        "filepath,label\n"
        "Validation/Real/real_va_0.png,0\n"
        "Validation/Fake/fake_va_0.png,1\n",
        encoding="utf-8",
    )
    (manifests_dir / "test_full.csv").write_text(
        "filepath,label\n"
        "Dataset/Test/Real/real_te_0.png,0\n"
        "Test/Fake/fake_te_0.png,1\n",
        encoding="utf-8",
    )
    (manifests_dir / "verified_dataset.csv").write_text(
        "filepath,label,split\n"
        "Train/Real/real_tr_0.png,0,Train\n"
        "Validation/Fake/fake_va_0.png,1,Validation\n"
        "Test/Real/real_te_0.png,0,Test\n",
        encoding="utf-8",
    )

    samples_sep, report_sep = load_split_manifests(
        split_manifest_paths={
            "train": manifests_dir / "train_20k.csv",
            "val": manifests_dir / "val_4k.csv",
            "test": manifests_dir / "test_full.csv",
        },
        dataset_dir=outer,
        expected_counts={"train": 2, "val": 2, "test": 2},
    )
    assert report_sep["loaded_from_manifest"] is True
    assert len(samples_sep["train"]) == 2
    assert samples_sep["train"][0].label == 0 and samples_sep["train"][0].label_name == "Real"
    assert samples_sep["train"][1].label == 1 and samples_sep["train"][1].label_name == "Fake"
    assert samples_sep["test"][0].filepath.exists()

    samples_ver, report_ver = load_split_manifest(
        manifest_path=manifests_dir / "verified_dataset.csv",
        dataset_dir=outer,
    )
    assert report_ver["loaded_from_manifest"] is True
    assert len(samples_ver["train"]) == 1
    assert len(samples_ver["val"]) == 1
    assert len(samples_ver["test"]) == 1


def test_strict_manifest_mode_blocks_rescan_fallback_and_validates_counts(tmp_path, monkeypatch) -> None:
    base = _build_synthetic_kaggle_tree(tmp_path / "ds_strict")
    manifests_dir = tmp_path / "manifests"
    manifests_dir.mkdir(parents=True, exist_ok=True)

    # Missing manifest must raise FileNotFoundError instead of scanning full dataset
    cfg_missing = load_config(
        "configs/default.yaml",
        cli_overrides=[
            f"paths.dataset_dir={base.as_posix()}",
            f"paths.manifest_path={(manifests_dir / 'missing.csv').as_posix()}",
            "data.require_manifest=true",
            "compute.device=cpu",
            "compute.num_workers=0",
        ],
    )
    with pytest.raises(FileNotFoundError, match="require_manifest=True"):
        build_dataloaders(config=cfg_missing)

    # Present split manifests must load exact records without calling scan_dataset_splits
    (manifests_dir / "train_20k.csv").write_text(
        "filepath,label\nTrain/Real/real_tr_0.png,0\nTrain/Fake/fake_tr_0.png,1\n",
        encoding="utf-8",
    )
    (manifests_dir / "val_4k.csv").write_text(
        "filepath,label\nValidation/Real/real_va_0.png,0\nValidation/Fake/fake_va_0.png,1\n",
        encoding="utf-8",
    )
    (manifests_dir / "test_full.csv").write_text(
        "filepath,label\nTest/Real/real_te_0.png,0\nTest/Fake/fake_te_0.png,1\n",
        encoding="utf-8",
    )

    import src.data.dataloader as dl_mod

    monkeypatch.setattr(
        dl_mod,
        "scan_dataset_splits",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("Should never rescan dataset")),
    )

    cfg_wrong_count = load_config(
        "configs/default.yaml",
        cli_overrides=[
            f"paths.dataset_dir={base.as_posix()}",
            f"paths.split_manifests.train={(manifests_dir / 'train_20k.csv').as_posix()}",
            f"paths.split_manifests.val={(manifests_dir / 'val_4k.csv').as_posix()}",
            f"paths.split_manifests.test={(manifests_dir / 'test_full.csv').as_posix()}",
            "data.require_manifest=true",
            "data.expected_split_counts={train: 20000, val: 4000, test: 10905}",
            "compute.device=cpu",
            "compute.num_workers=0",
        ],
    )
    with pytest.raises(ValueError, match="count mismatch"):
        build_dataloaders(config=cfg_wrong_count)

    cfg_exact = load_config(
        "configs/default.yaml",
        cli_overrides=[
            f"paths.dataset_dir={base.as_posix()}",
            f"paths.split_manifests.train={(manifests_dir / 'train_20k.csv').as_posix()}",
            f"paths.split_manifests.val={(manifests_dir / 'val_4k.csv').as_posix()}",
            f"paths.split_manifests.test={(manifests_dir / 'test_full.csv').as_posix()}",
            "data.require_manifest=true",
            "data.expected_split_counts={train: 2, val: 2, test: 2}",
            "training.batch_size=2",
            "training.eval_batch_size=2",
            "compute.device=cpu",
            "compute.num_workers=0",
        ],
    )
    loaders = build_dataloaders(config=cfg_exact, seed=42)
    assert len(loaders.datasets["train"]) == 2
    assert len(loaders.datasets["val"]) == 2
    assert len(loaders.datasets["test"]) == 2
