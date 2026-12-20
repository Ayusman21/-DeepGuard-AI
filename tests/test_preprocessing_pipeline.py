"""Unit tests for Phase 2 preprocessing, exploration, face extraction, and manifest building."""

from __future__ import annotations

import builtins
import types
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from src.preprocessing.dataset_builder import build_dataset_manifest
from src.preprocessing.dataset_explorer import explore_dataset, save_exploration_plots
from src.preprocessing.face_extraction import FaceExtractor, expand_and_clamp_bbox, extract_faces_from_video
from src.preprocessing.frame_extraction import extract_frames
from src.preprocessing.kaggle_downloader import download_kaggle_dataset
from src.preprocessing.transforms import (
    get_eval_transforms,
    get_shared_geometric_transforms,
    get_spatial_tensor_post_transform,
    get_train_transforms,
    uint8_rgb_to_float_chw,
)


def _write_synthetic_image(path: Path, value: int, size: tuple[int, int] = (64, 64), add_pattern: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.full((size[1], size[0], 3), value, dtype=np.uint8)
    if add_pattern:
        arr[8:24, 8:40, 0] = (value + 80) % 255
        arr[28:52, 20:56, 2] = (value + 140) % 255
    Image.fromarray(arr).save(path)


def _create_synthetic_video(video_path: Path, num_frames: int = 12, width: int = 96, height: int = 96) -> None:
    video_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_path), fourcc, 10.0, (width, height))
    assert writer.isOpened(), "Failed to create synthetic video with mp4v codec"
    try:
        for i in range(num_frames):
            frame = np.full((height, width, 3), (i * 20) % 255, dtype=np.uint8)
            cv2.rectangle(frame, (10, 10), (50, 50), (255, 0, 0), -1)
            writer.write(frame)
    finally:
        writer.release()


def test_frame_extraction_and_video_face_extraction(tmp_path) -> None:
    video_path = tmp_path / "sample.mp4"
    _create_synthetic_video(video_path, num_frames=12)

    frames_dir = tmp_path / "frames"
    saved = extract_frames(video_path, frames_dir, frame_interval=3, max_frames=3)
    assert saved == 3
    assert len(list(frames_dir.glob("*.jpg"))) == 3

    with pytest.raises(ValueError):
        extract_frames(video_path, frames_dir, frame_interval=0, max_frames=3)

    extractor = FaceExtractor(backend="full_image", crop_mode="full_image")
    faces = extract_faces_from_video(
        video_path=video_path,
        output_dir=tmp_path / "faces",
        extractor=extractor,
        frame_interval=4,
        max_frames=2,
        target_size=64,
    )
    assert len(faces) == 2
    img = Image.open(faces[0])
    assert img.size == (64, 64)


def test_mtcnn_backend_initializes_on_pytorch_216_and_fallbacks_cleanly() -> None:
    extractor = FaceExtractor(backend="mtcnn", crop_mode="detect_or_full", device="cpu")
    assert extractor.active_backend == "mtcnn"

    blank = np.zeros((128, 128, 3), dtype=np.uint8)
    result = extractor.extract_face(blank)
    assert result is not None
    assert result.detected is False
    assert result.fallback_reason == "no_face_detected"
    assert result.image_rgb.shape == (128, 128, 3)

    strict_extractor = FaceExtractor(backend="mtcnn", crop_mode="detect_crop", device="cpu")
    assert strict_extractor.extract_face(blank) is None


def test_expand_and_clamp_bbox() -> None:
    bbox = expand_and_clamp_bbox((10, 10, 50, 50), image_width=100, image_height=80, margin=0.25)
    assert bbox == (0, 0, 60, 60)


def test_transforms_outputs() -> None:
    rgb = np.random.randint(0, 256, size=(160, 160, 3), dtype=np.uint8)
    train_tfm = get_train_transforms(image_size=128)
    eval_tfm = get_eval_transforms(image_size=128)

    out_train = train_tfm(image=rgb)["image"]
    out_eval = eval_tfm(image=rgb)["image"]
    assert tuple(out_train.shape) == (3, 128, 128)
    assert tuple(out_eval.shape) == (3, 128, 128)

    geom = get_shared_geometric_transforms(image_size=128, is_train=True, horizontal_flip_prob=1.0)
    flipped_rgb = geom(image=rgb)["image"]
    assert flipped_rgb.shape == (128, 128, 3)
    assert flipped_rgb.dtype == np.uint8

    float_chw = uint8_rgb_to_float_chw(flipped_rgb)
    assert float_chw.shape == (3, 128, 128)
    assert 0.0 <= float_chw.min() <= float_chw.max() <= 1.0

    post = get_spatial_tensor_post_transform(is_train=True)
    spatial_tensor = post(image=flipped_rgb)["image"]
    assert tuple(spatial_tensor.shape) == (3, 128, 128)


def test_dataset_explorer_detects_corruption_and_cross_split_duplicates(tmp_path) -> None:
    root = tmp_path / "raw_ds"
    _write_synthetic_image(root / "Train" / "Real" / "r1.png", 20, size=(64, 64))
    _write_synthetic_image(root / "Train" / "Fake" / "f1.png", 100, size=(80, 80))
    # Exact duplicate across Train and Test
    _write_synthetic_image(root / "Test" / "Real" / "r1_dup.png", 20, size=(64, 64))
    # Corrupted image file
    bad_file = root / "Validation" / "Fake" / "corrupt.jpg"
    bad_file.parent.mkdir(parents=True, exist_ok=True)
    bad_file.write_bytes(b"not-an-image")

    report = explore_dataset(
        dataset_root=root,
        output_report_path=tmp_path / "report.json",
        compute_hashes=True,
    )
    assert report["total_images"] == 4
    assert report["corrupted_images_count"] == 1
    assert report["cross_split_exact_duplicate_hashes"] == 1
    assert report["split_class_counts"]["train"]["real"] == 1
    assert report["split_class_counts"]["train"]["fake"] == 1

    plots = save_exploration_plots(report, tmp_path / "plots")
    assert len(plots) == 2
    assert all(p.exists() for p in plots)


def test_dataset_builder_group_aware_split_prevents_leakage(tmp_path) -> None:
    root = tmp_path / "video_frames"
    for g_idx in range(6):
        cls_name = "Real" if g_idx % 2 == 0 else "Fake"
        for frame_idx in range(3):
            _write_synthetic_image(
                root / cls_name / f"vid{g_idx}_frame_{frame_idx:06d}.png",
                value=(g_idx * 35 + frame_idx * 5) % 250,
            )

    df, summary = build_dataset_manifest(
        dataset_root=root,
        manifest_path=tmp_path / "manifest.csv",
        summary_path=tmp_path / "summary.json",
        val_ratio=0.2,
        test_ratio=0.2,
        deduplicate_across_splits=False,
        seed=42,
    )
    assert summary["group_split_used"] is True
    assert set(df["split"]).issubset({"train", "val", "test"})

    groups_by_split = {
        sp: set(grp["group_id"]) for sp, grp in df.groupby("split")
    }
    split_names = list(groups_by_split.keys())
    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            assert groups_by_split[split_names[i]].isdisjoint(groups_by_split[split_names[j]])


def test_dataset_builder_preserves_existing_splits_and_deduplicates(tmp_path) -> None:
    root = tmp_path / "kaggle_like"
    _write_synthetic_image(root / "Train" / "Real" / "real_0.png", 30)
    _write_synthetic_image(root / "Train" / "Fake" / "fake_0.png", 90)
    _write_synthetic_image(root / "Validation" / "Real" / "real_1.png", 150)
    _write_synthetic_image(root / "Test" / "Real" / "real_0_leaked.png", 30)
    _write_synthetic_image(root / "Test" / "Fake" / "fake_1.png", 210)

    df, summary = build_dataset_manifest(
        dataset_root=root,
        manifest_path=tmp_path / "manifest.csv",
        summary_path=tmp_path / "summary.json",
        respect_existing_splits=True,
        deduplicate_across_splits=True,
    )
    assert summary["deduplication"]["removed_exact"] == 1
    assert len(df) == 4
    assert summary["limitation_note"] is not None


def test_kaggle_downloader_mocked_and_validation(tmp_path, monkeypatch) -> None:
    with pytest.raises(ValueError):
        download_kaggle_dataset("invalid_handle", target_dir=tmp_path)

    fake_cache = tmp_path / "cache" / "ds"
    _write_synthetic_image(fake_cache / "Train" / "Real" / "a.png", 40)

    fake_module = types.SimpleNamespace(
        dataset_download=lambda handle, force_download=False: str(fake_cache)
    )
    real_import = builtins.__import__

    def _mock_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "kagglehub":
            return fake_module
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", _mock_import)

    cache_only = download_kaggle_dataset(
        "manjilkarki/deepfake-and-real-images", target_dir=tmp_path / "raw", link_mode="cache_only"
    )
    assert cache_only == fake_cache

    copied = download_kaggle_dataset(
        "manjilkarki/deepfake-and-real-images", target_dir=tmp_path / "raw", link_mode="copy"
    )
    assert (copied / "Train" / "Real" / "a.png").exists()
