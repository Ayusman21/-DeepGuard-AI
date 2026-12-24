"""Unit tests for video frame sampling, face filtering, aggregation, and CLI inference."""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image
import pytest
import torch

from src.inference import (
    DeepfakePredictor,
    VideoDeepfakePredictor,
)
from src.inference.cli import run_cli
from src.models import build_model
from src.preprocessing.face_extraction import FaceDetectionResult
from src.training.train import load_layered_config


class _SelectiveFrameFaceExtractor:
    """Mock extractor yielding a face crop only when the green channel mean exceeds a cutoff."""

    def __init__(self, skip_green_below: float = 0.0) -> None:
        self.skip_green_below = float(skip_green_below)
        self.active_backend = "mock"

    def extract_face(self, image_rgb: np.ndarray) -> FaceDetectionResult | None:
        if float(image_rgb[:, :, 1].mean()) < self.skip_green_below:
            return None
        h, w = image_rgb.shape[:2]
        bbox = (4, 4, w - 4, h - 4)
        return FaceDetectionResult(
            image_rgb=image_rgb[bbox[1] : bbox[3], bbox[0] : bbox[2]],
            detected=True,
            bbox=bbox,
            confidence=0.95,
            backend_used="mock",
            fallback_reason=None,
        )


def _create_test_predictor(tmp_path: Path, cfg_path: str = "configs/fft_cnn.yaml") -> tuple[Path, DeepfakePredictor]:
    torch.manual_seed(17)
    cfg = load_layered_config(
        "configs/default.yaml",
        override_configs=[cfg_path],
        cli_overrides=["model.pretrained=false"],
    )
    model = build_model(cfg)
    model.eval()
    ckpt = tmp_path / "test_model.pth"
    torch.save({"model_state_dict": model.state_dict()}, ckpt)
    predictor = DeepfakePredictor(ckpt, config=cfg_path, device="cpu")
    return ckpt, predictor


def _write_synthetic_video(
    video_path: Path,
    frame_colors_bgr: list[tuple[int, int, int]],
    *,
    fps: float = 10.0,
    size: tuple[int, int] = (64, 64),
) -> Path:
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(video_path), fourcc, fps, size)
    assert writer.isOpened()
    try:
        for bgr in frame_colors_bgr:
            frame = np.zeros((size[1], size[0], 3), dtype=np.uint8)
            frame[:, :] = bgr
            writer.write(frame)
    finally:
        writer.release()
    return video_path


def test_video_uniform_sampling_face_skipping_aggregation_and_explanations(tmp_path: Path) -> None:
    _, predictor = _create_test_predictor(tmp_path, cfg_path="configs/hybrid_attention.yaml")

    # 8-frame video; first 2 frames have green=10 (no face detected by mock), remaining 6 have green=180
    colors = [(30, 10, 40), (30, 10, 40)] + [(30, 180, 40 + i * 25) for i in range(6)]
    video_path = _write_synthetic_video(tmp_path / "sample.avi", colors, fps=10.0)

    extractor = _SelectiveFrameFaceExtractor(skip_green_below=100.0)
    video_predictor = VideoDeepfakePredictor(
        predictor,
        max_frames=6,
        min_valid_frames=3,
        face_mode="detect_crop",
        face_extractor=extractor,
    )

    vis_dir = tmp_path / "video_vis"
    result = video_predictor.predict_video(
        video_path,
        threshold=0.5,
        explain=True,
        max_explain_frames=2,
        output_dir=vis_dir,
    )

    assert result.status == "completed"
    assert result.sampling_mode == "uniform"
    assert result.metadata_reliable is True
    assert result.sampled_frames == 6
    assert result.analyzed_frames + result.skipped_frames == result.sampled_frames
    assert result.analyzed_frames >= 4
    assert result.skipped_frames >= 1

    analyzed = [rec for rec in result.frame_predictions if rec.status == "analyzed"]
    skipped = [rec for rec in result.frame_predictions if rec.status == "skipped"]
    assert all(rec.skip_reason == "no_face_detected" for rec in skipped)
    assert all(rec.fake_probability is None and rec.predicted_class is None for rec in skipped)

    expected_mean_fake = float(np.mean([rec.fake_probability for rec in analyzed]))
    assert result.mean_fake_probability == pytest.approx(expected_mean_fake, abs=1e-6)
    assert result.predicted_class in (0, 1)
    assert result.predicted_label in ("Real", "Fake")
    assert len(result.timestamps_sec) == result.sampled_frames

    # Only top 2 frames explained according to policy
    assert result.explanation_policy is not None
    assert result.explanation_policy["strategy"] == "top_fake_score"
    assert len(result.frame_explanations) == 2
    assert len(result.explanation_policy["selected_frame_indices"]) == 2
    for exp_item in result.frame_explanations:
        assert "spatial_overlay" in exp_item.saved_visualizations
        assert "spectral_heatmap" in exp_item.saved_visualizations
        assert Path(exp_item.saved_visualizations["spatial_overlay"]).is_file()
        assert Path(exp_item.saved_visualizations["spectral_heatmap"]).is_file()

    # No raw video copy created inside visualization directory
    saved_names = {p.name for p in vis_dir.iterdir()}
    assert "sample.avi" not in saved_names


def test_video_insufficient_data_when_too_few_valid_faces(tmp_path: Path) -> None:
    _, predictor = _create_test_predictor(tmp_path, cfg_path="configs/fft_cnn.yaml")
    colors = [(20, 10, 20)] * 4 + [(20, 200, 20)]
    video_path = _write_synthetic_video(tmp_path / "mostly_empty.avi", colors, fps=10.0)

    video_predictor = VideoDeepfakePredictor(
        predictor,
        max_frames=5,
        min_valid_frames=3,
        face_mode="detect_crop",
        face_extractor=_SelectiveFrameFaceExtractor(skip_green_below=100.0),
    )
    res = video_predictor.predict_video(video_path)

    assert res.status == "insufficient_data"
    assert res.predicted_class is None
    assert res.predicted_label == "Insufficient Data"
    assert res.mean_fake_probability is None
    assert res.mean_real_probability is None
    assert res.analyzed_frames == 1
    assert res.skipped_frames == 4


def test_video_unreliable_metadata_failed_decode_empty_and_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, predictor = _create_test_predictor(tmp_path, cfg_path="configs/dct_cnn.yaml")
    dummy_video = tmp_path / "mock.avi"
    dummy_video.write_bytes(b"mock")

    # Missing file
    video_predictor = VideoDeepfakePredictor(predictor, face_mode="full_image", max_frames=4, min_valid_frames=2)
    with pytest.raises(FileNotFoundError):
        video_predictor.predict_video(tmp_path / "missing.avi")

    # Unreadable capture guarantees release() called
    release_calls = {"count": 0}

    class _UnopenedCapture:
        def isOpened(self) -> bool:
            return False

        def release(self) -> None:
            release_calls["count"] += 1

    monkeypatch.setattr(cv2, "VideoCapture", lambda _path: _UnopenedCapture())
    with pytest.raises(ValueError, match="Unable to open"):
        video_predictor.predict_video(dummy_video)
    assert release_calls["count"] == 1

    # Unreliable metadata (frame_count=0, fps=NaN) falls back sequentially and skips one failed decode
    frames = [
        (True, np.full((32, 32, 3), 120, dtype=np.uint8)),
        (True, None),  # failed mid-stream decode
        (True, np.full((32, 32, 3), 180, dtype=np.uint8)),
        (True, np.full((32, 32, 3), 210, dtype=np.uint8)),
        (False, None),
    ]

    class _MockFallbackCapture:
        def __init__(self) -> None:
            self.idx = 0
            self.released = False

        def isOpened(self) -> bool:
            return True

        def get(self, prop: int) -> float:
            if prop == cv2.CAP_PROP_FRAME_COUNT:
                return 0.0
            if prop == cv2.CAP_PROP_FPS:
                return float("nan")
            if prop == cv2.CAP_PROP_POS_MSEC:
                return float(self.idx * 100.0)
            return 0.0

        def read(self) -> tuple[bool, np.ndarray | None]:
            item = frames[self.idx]
            self.idx += 1
            return item

        def release(self) -> None:
            self.released = True

    cap_instance = _MockFallbackCapture()
    monkeypatch.setattr(cv2, "VideoCapture", lambda _path: cap_instance)
    res_fallback = video_predictor.predict_video(dummy_video)

    assert cap_instance.released is True
    assert res_fallback.sampling_mode == "sequential_fallback"
    assert res_fallback.metadata_reliable is False
    assert res_fallback.sampled_frames == 4
    assert res_fallback.analyzed_frames == 3
    assert res_fallback.skipped_frames == 1
    assert res_fallback.frame_predictions[1].skip_reason == "frame_decode_failed"
    assert res_fallback.status == "completed"

    # Empty capture (0 readable frames) fails loudly and still releases capture
    class _EmptyCapture(_MockFallbackCapture):
        def read(self) -> tuple[bool, np.ndarray | None]:
            return (False, None)

    empty_cap = _EmptyCapture()
    monkeypatch.setattr(cv2, "VideoCapture", lambda _path: empty_cap)
    with pytest.raises(ValueError, match="zero frames decoded"):
        video_predictor.predict_video(dummy_video)
    assert empty_cap.released is True


def test_inference_cli_help_image_and_video_modes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    help_proc = subprocess.run(
        [sys.executable, "-m", "src.inference.cli", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_proc.returncode == 0
    for flag in (
        "--checkpoint",
        "--config",
        "--image",
        "--video",
        "--device",
        "--threshold",
        "--max-frames",
        "--explain",
        "--output-dir",
    ):
        assert flag in help_proc.stdout

    ckpt_path, _ = _create_test_predictor(tmp_path, cfg_path="configs/frequency_cnn_both.yaml")

    img_path = tmp_path / "cli_input.png"
    Image.fromarray(np.full((64, 64, 3), 128, dtype=np.uint8)).save(img_path)

    # Prediction-only CLI run without saving files
    vis_dir = tmp_path / "cli_vis"
    img_payload = run_cli(
        [
            "--checkpoint",
            str(ckpt_path),
            "--config",
            "configs/frequency_cnn_both.yaml",
            "--image",
            str(img_path),
            "--device",
            "cpu",
            "--threshold",
            "0.5",
        ]
    )
    assert img_payload["mode"] == "image"
    assert "prediction" in img_payload
    assert not vis_dir.exists()

    # Explanation CLI run with output_dir saves spectral heatmap without copying input image
    img_exp_payload = run_cli(
        [
            "--checkpoint",
            str(ckpt_path),
            "--config",
            "configs/frequency_cnn_both.yaml",
            "--image",
            str(img_path),
            "--device",
            "cpu",
            "--explain",
            "--output-dir",
            str(vis_dir),
        ]
    )
    assert img_exp_payload["has_frequency_gradcam"] is True
    assert Path(img_exp_payload["saved_visualizations"]["spectral_heatmap"]).is_file()
    assert not (vis_dir / "cli_input.png").exists()

    # Video CLI run using mocked face extraction via --face-mode full_image
    video_path = _write_synthetic_video(
        tmp_path / "cli_vid.avi",
        [(30, 120, 200) for _ in range(4)],
        fps=8.0,
    )
    vid_payload = run_cli(
        [
            "--checkpoint",
            str(ckpt_path),
            "--config",
            "configs/frequency_cnn_both.yaml",
            "--video",
            str(video_path),
            "--device",
            "cpu",
            "--max-frames",
            "4",
            "--min-valid-frames",
            "2",
            "--face-mode",
            "full_image",
        ]
    )
    serialized = json.dumps(vid_payload)
    parsed = json.loads(serialized)
    assert parsed["mode"] == "video"
    assert parsed["status"] == "completed"
    assert parsed["sampled_frames"] == 4
    assert parsed["analyzed_frames"] == 4
    assert len(parsed["frame_predictions"]) == 4
