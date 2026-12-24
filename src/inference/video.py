"""Video frame sampling, face processing, and mean-score aggregation for DeepGuard-AI."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
import time
from typing import Any, Literal

import cv2
import numpy as np

from src.inference.predictor import (
    CLASS_NAMES,
    DeepfakePredictor,
    ExplanationResult,
    FaceDetectionError,
    _validate_threshold,
    coerce_rgb_uint8,
)
from src.preprocessing.face_extraction import FaceExtractor

SUPPORTED_VIDEO_FACE_MODES: tuple[str, ...] = ("detect_crop", "full_image")


@dataclass(frozen=True)
class _SampledFrame:
    frame_index: int
    timestamp_sec: float | None
    rgb_uint8: np.ndarray | None
    decode_error: str | None = None


@dataclass(frozen=True)
class VideoFrameRecord:
    """Per-frame sampling, face detection, and prediction details."""

    frame_index: int
    timestamp_sec: float | None
    status: Literal["analyzed", "skipped"]
    skip_reason: str | None = None
    face_detected: bool | None = None
    face_bbox: tuple[int, int, int, int] | None = None
    predicted_class: int | None = None
    predicted_label: str | None = None
    real_probability: float | None = None
    fake_probability: float | None = None
    attention_weights: dict[str, float] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize frame record into JSON-compatible values."""
        return {
            "frame_index": int(self.frame_index),
            "timestamp_sec": self.timestamp_sec,
            "status": self.status,
            "skip_reason": self.skip_reason,
            "face_detected": self.face_detected,
            "face_bbox": list(self.face_bbox) if self.face_bbox is not None else None,
            "predicted_class": self.predicted_class,
            "predicted_label": self.predicted_label,
            "real_probability": self.real_probability,
            "fake_probability": self.fake_probability,
            "attention_weights": dict(self.attention_weights)
            if self.attention_weights is not None
            else None,
        }


@dataclass(frozen=True)
class VideoFrameExplanation:
    """Selective Grad-CAM explanation attached to an analyzed video frame."""

    frame_index: int
    timestamp_sec: float | None
    explanation: ExplanationResult
    saved_visualizations: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload = self.explanation.to_dict(saved_visualizations=self.saved_visualizations or None)
        payload["frame_index"] = int(self.frame_index)
        payload["timestamp_sec"] = self.timestamp_sec
        return payload


@dataclass(frozen=True)
class VideoPredictionResult:
    """Video-level deepfake score summary using frame-based mean aggregation."""

    status: Literal["completed", "insufficient_data"]
    predicted_class: int | None
    predicted_label: str
    mean_fake_probability: float | None
    mean_real_probability: float | None
    threshold: float
    sampled_frames: int
    analyzed_frames: int
    skipped_frames: int
    min_valid_frames: int
    inference_time_sec: float
    architecture: str
    face_mode: str
    sampling_mode: str
    metadata_reliable: bool
    reported_frame_count: int | None
    reported_fps: float | None
    frame_predictions: list[VideoFrameRecord]
    timestamps_sec: list[float | None]
    status_reason: str | None = None
    explanation_policy: dict[str, Any] | None = None
    frame_explanations: list[VideoFrameExplanation] = field(default_factory=list)
    analysis_notes: tuple[str, ...] = (
        "Frame-based mean probability aggregation; does not model temporal dynamics.",
        "Analyzes the largest detected face per frame without cross-frame identity tracking.",
        "Probabilities are uncalibrated softmax scores and do not prove manipulation.",
    )

    def to_dict(self) -> dict[str, Any]:
        """Serialize video analysis into JSON-safe dictionary."""
        return {
            "status": self.status,
            "status_reason": self.status_reason,
            "predicted_class": self.predicted_class,
            "predicted_label": self.predicted_label,
            "mean_fake_probability": self.mean_fake_probability,
            "mean_real_probability": self.mean_real_probability,
            "threshold": float(self.threshold),
            "sampled_frames": int(self.sampled_frames),
            "analyzed_frames": int(self.analyzed_frames),
            "skipped_frames": int(self.skipped_frames),
            "min_valid_frames": int(self.min_valid_frames),
            "inference_time_sec": float(self.inference_time_sec),
            "architecture": self.architecture,
            "face_mode": self.face_mode,
            "sampling_mode": self.sampling_mode,
            "metadata_reliable": bool(self.metadata_reliable),
            "reported_frame_count": self.reported_frame_count,
            "reported_fps": self.reported_fps,
            "timestamps_sec": list(self.timestamps_sec),
            "frame_predictions": [rec.to_dict() for rec in self.frame_predictions],
            "explanation_policy": dict(self.explanation_policy)
            if self.explanation_policy is not None
            else None,
            "frame_explanations": [item.to_dict() for item in self.frame_explanations],
            "analysis_notes": list(self.analysis_notes),
        }


class VideoDeepfakePredictor:
    """Sample video frames uniformly, crop faces, aggregate frame scores, and explain peaks.

    Limitations documented for video inference:
    - Uses frame-based mean probability aggregation rather than a temporal network.
    - Selects the largest face per sampled frame independently (no multi-person tracking).
    - Frames without detected faces or failed decodes are skipped and never treated as Real or Fake.
    """

    def __init__(
        self,
        predictor: DeepfakePredictor,
        *,
        max_frames: int = 30,
        min_valid_frames: int = 3,
        face_mode: Literal["detect_crop", "full_image"] = "detect_crop",
        face_extractor: Any | None = None,
    ) -> None:
        if int(max_frames) < 1:
            raise ValueError(f"max_frames must be >= 1, got {max_frames}.")
        if int(min_valid_frames) < 1:
            raise ValueError(f"min_valid_frames must be >= 1, got {min_valid_frames}.")

        norm_mode = str(face_mode).strip().lower()
        if norm_mode not in SUPPORTED_VIDEO_FACE_MODES:
            raise ValueError(
                f"Unsupported video face_mode '{face_mode}'. "
                f"Expected one of {list(SUPPORTED_VIDEO_FACE_MODES)}."
            )

        self.predictor = predictor
        self.max_frames = int(max_frames)
        self.min_valid_frames = int(min_valid_frames)
        self.face_mode: Literal["detect_crop", "full_image"] = norm_mode  # type: ignore[assignment]
        self._face_extractor = face_extractor

    def _get_face_extractor(self) -> Any:
        if self._face_extractor is not None:
            return self._face_extractor

        preproc_cfg = self.predictor.config.get("preprocessing", {})
        requested_backend = str(preproc_cfg.get("face_detector", "auto")).strip().lower()
        if requested_backend == "full_image":
            requested_backend = "auto"

        extractor = FaceExtractor(
            backend=requested_backend,  # type: ignore[arg-type]
            crop_mode="detect_crop",
            margin=float(preproc_cfg.get("face_margin", 0.25)),
            min_face_size=int(preproc_cfg.get("min_face_size", 40)),
            mtcnn_thresholds=tuple(
                float(x) for x in preproc_cfg.get("mtcnn_thresholds", (0.6, 0.7, 0.7))
            ),  # type: ignore[arg-type]
            yunet_model_path=preproc_cfg.get("yunet_model_path"),
            device=self.predictor.device,
        )
        if extractor.active_backend == "full_image":
            raise FaceDetectionError(
                "No real face detector backend could be initialized for video face cropping; "
                "refusing to silently substitute full frames."
            )
        self._face_extractor = extractor
        return extractor

    @staticmethod
    def _sample_video_frames(
        video_path: Path,
        max_frames: int,
    ) -> tuple[list[_SampledFrame], str, bool, int | None, float | None]:
        if not video_path.is_file():
            raise FileNotFoundError(f"Video file not found: {video_path}")

        cap = cv2.VideoCapture(str(video_path))
        try:
            if not cap.isOpened():
                raise ValueError(f"Unable to open video file: {video_path}")

            raw_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
            raw_fps = cap.get(cv2.CAP_PROP_FPS)

            fps_valid = (
                raw_fps is not None
                and math.isfinite(float(raw_fps))
                and 0.0 < float(raw_fps) <= 240.0
            )
            fps = float(raw_fps) if fps_valid else None

            count_valid = (
                raw_count is not None
                and math.isfinite(float(raw_count))
                and int(raw_count) >= 1
            )
            reported_count = int(raw_count) if count_valid else None
            metadata_reliable = bool(count_valid and fps_valid)

            sampled: list[_SampledFrame] = []
            if count_valid and reported_count is not None:
                sampling_mode = "uniform"
                num_targets = min(reported_count, max_frames)
                raw_indices = np.linspace(0, reported_count - 1, num=num_targets, dtype=int).tolist()
                target_indices = list(dict.fromkeys(int(i) for i in raw_indices))

                for frame_idx in target_indices:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, float(frame_idx))
                    ret, frame_bgr = cap.read()
                    pos_msec = cap.get(cv2.CAP_PROP_POS_MSEC)
                    timestamp_sec = _compute_timestamp_sec(frame_idx, fps, pos_msec)
                    if not ret or frame_bgr is None or getattr(frame_bgr, "size", 0) == 0:
                        sampled.append(
                            _SampledFrame(
                                frame_index=frame_idx,
                                timestamp_sec=timestamp_sec,
                                rgb_uint8=None,
                                decode_error="frame_decode_failed",
                            )
                        )
                    else:
                        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                        sampled.append(
                            _SampledFrame(
                                frame_index=frame_idx,
                                timestamp_sec=timestamp_sec,
                                rgb_uint8=rgb,
                            )
                        )
            else:
                sampling_mode = "sequential_fallback"
                frame_idx = 0
                while len(sampled) < max_frames:
                    ret, frame_bgr = cap.read()
                    if not ret:
                        break
                    pos_msec = cap.get(cv2.CAP_PROP_POS_MSEC)
                    timestamp_sec = _compute_timestamp_sec(frame_idx, fps, pos_msec)
                    if frame_bgr is None or getattr(frame_bgr, "size", 0) == 0:
                        sampled.append(
                            _SampledFrame(
                                frame_index=frame_idx,
                                timestamp_sec=timestamp_sec,
                                rgb_uint8=None,
                                decode_error="frame_decode_failed",
                            )
                        )
                    else:
                        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                        sampled.append(
                            _SampledFrame(
                                frame_index=frame_idx,
                                timestamp_sec=timestamp_sec,
                                rgb_uint8=rgb,
                            )
                        )
                    frame_idx += 1
        finally:
            cap.release()

        decoded_count = sum(1 for item in sampled if item.rgb_uint8 is not None)
        if not sampled or decoded_count == 0:
            raise ValueError(f"Empty or unreadable video '{video_path}': zero frames decoded.")

        return sampled, sampling_mode, metadata_reliable, reported_count, fps

    def predict_video(
        self,
        video_path: str | Path,
        *,
        threshold: float | None = None,
        max_frames: int | None = None,
        min_valid_frames: int | None = None,
        explain: bool = False,
        max_explain_frames: int = 3,
        output_dir: str | Path | None = None,
    ) -> VideoPredictionResult:
        """Analyze sampled video frames and return mean-aggregated prediction + optional CAMs."""
        eff_threshold = (
            self.predictor.threshold if threshold is None else _validate_threshold(threshold)
        )
        eff_max_frames = self.max_frames if max_frames is None else int(max_frames)
        eff_min_valid = self.min_valid_frames if min_valid_frames is None else int(min_valid_frames)
        eff_max_explain = int(max_explain_frames)

        if eff_max_frames < 1:
            raise ValueError(f"max_frames must be >= 1, got {eff_max_frames}.")
        if eff_min_valid < 1:
            raise ValueError(f"min_valid_frames must be >= 1, got {eff_min_valid}.")
        if explain and eff_max_explain < 1:
            raise ValueError(f"max_explain_frames must be >= 1, got {eff_max_explain}.")

        t0 = time.perf_counter()
        sampled, sampling_mode, metadata_reliable, reported_count, fps = self._sample_video_frames(
            Path(video_path),
            max_frames=eff_max_frames,
        )

        extractor = self._get_face_extractor() if self.face_mode == "detect_crop" else None

        valid_crops: list[np.ndarray] = []
        valid_meta: list[tuple[int, float | None, bool, tuple[int, int, int, int] | None]] = []
        skipped_records: dict[int, VideoFrameRecord] = {}

        for sample in sampled:
            if sample.rgb_uint8 is None:
                skipped_records[sample.frame_index] = VideoFrameRecord(
                    frame_index=sample.frame_index,
                    timestamp_sec=sample.timestamp_sec,
                    status="skipped",
                    skip_reason=sample.decode_error or "frame_decode_failed",
                )
                continue

            if self.face_mode == "detect_crop":
                assert extractor is not None
                det = extractor.extract_face(sample.rgb_uint8)
                if det is None or not det.detected or det.image_rgb.size == 0:
                    skipped_records[sample.frame_index] = VideoFrameRecord(
                        frame_index=sample.frame_index,
                        timestamp_sec=sample.timestamp_sec,
                        status="skipped",
                        skip_reason="no_face_detected",
                        face_detected=False,
                    )
                    continue
                crop_rgb = coerce_rgb_uint8(det.image_rgb)
                valid_crops.append(crop_rgb)
                valid_meta.append((sample.frame_index, sample.timestamp_sec, True, det.bbox))
            else:
                valid_crops.append(sample.rgb_uint8)
                valid_meta.append((sample.frame_index, sample.timestamp_sec, False, None))

        analyzed_map: dict[int, tuple[VideoFrameRecord, np.ndarray]] = {}
        if valid_crops:
            batch_preds = self.predictor.predict_batch(
                valid_crops,
                threshold=eff_threshold,
                face_mode="full_image",
            )
            for (frame_idx, ts, detected, bbox), pred, crop in zip(
                valid_meta, batch_preds, valid_crops
            ):
                analyzed_map[frame_idx] = (
                    VideoFrameRecord(
                        frame_index=frame_idx,
                        timestamp_sec=ts,
                        status="analyzed",
                        face_detected=detected if self.face_mode == "detect_crop" else None,
                        face_bbox=bbox,
                        predicted_class=pred.predicted_class,
                        predicted_label=pred.predicted_label,
                        real_probability=pred.real_probability,
                        fake_probability=pred.fake_probability,
                        attention_weights=pred.attention_weights,
                    ),
                    crop,
                )

        ordered_records: list[VideoFrameRecord] = []
        for sample in sampled:
            if sample.frame_index in analyzed_map:
                ordered_records.append(analyzed_map[sample.frame_index][0])
            else:
                ordered_records.append(skipped_records[sample.frame_index])

        analyzed_records = [r for r in ordered_records if r.status == "analyzed"]
        analyzed_count = len(analyzed_records)
        sampled_count = len(ordered_records)
        skipped_count = sampled_count - analyzed_count
        timestamps = [r.timestamp_sec for r in ordered_records]

        if analyzed_count < eff_min_valid:
            status: Literal["completed", "insufficient_data"] = "insufficient_data"
            mean_fake: float | None = None
            mean_real: float | None = None
            predicted_cls: int | None = None
            predicted_label = "Insufficient Data"
            status_reason: str | None = (
                f"Analyzed {analyzed_count} valid frame(s); "
                f"minimum required is {eff_min_valid}."
            )
        else:
            status = "completed"
            mean_fake = float(
                np.mean([float(r.fake_probability) for r in analyzed_records if r.fake_probability is not None])
            )
            mean_real = float(
                np.mean([float(r.real_probability) for r in analyzed_records if r.real_probability is not None])
            )
            predicted_cls = 1 if mean_fake >= eff_threshold else 0
            predicted_label = CLASS_NAMES[predicted_cls]
            status_reason = None

        frame_explanations: list[VideoFrameExplanation] = []
        explanation_policy: dict[str, Any] | None = None
        if explain:
            selected_records = sorted(
                analyzed_records,
                key=lambda rec: (-(rec.fake_probability or 0.0), rec.frame_index),
            )[:eff_max_explain]
            explanation_policy = {
                "enabled": True,
                "strategy": "top_fake_score",
                "max_explain_frames": eff_max_explain,
                "selected_frame_indices": [rec.frame_index for rec in selected_records],
                "temporal_note": "Explanations cover selected frames only; not a temporal attribution model.",
            }
            for rec in selected_records:
                crop = analyzed_map[rec.frame_index][1]
                exp_res = self.predictor.predict_with_explanation(
                    crop,
                    threshold=eff_threshold,
                    face_mode="full_image",
                )
                saved_paths = (
                    exp_res.save_visualizations(
                        output_dir,
                        prefix=f"frame_{rec.frame_index:06d}",
                    )
                    if output_dir is not None
                    else {}
                )
                frame_explanations.append(
                    VideoFrameExplanation(
                        frame_index=rec.frame_index,
                        timestamp_sec=rec.timestamp_sec,
                        explanation=exp_res,
                        saved_visualizations=saved_paths,
                    )
                )

        elapsed = time.perf_counter() - t0
        return VideoPredictionResult(
            status=status,
            predicted_class=predicted_cls,
            predicted_label=predicted_label,
            mean_fake_probability=mean_fake,
            mean_real_probability=mean_real,
            threshold=eff_threshold,
            sampled_frames=sampled_count,
            analyzed_frames=analyzed_count,
            skipped_frames=skipped_count,
            min_valid_frames=eff_min_valid,
            inference_time_sec=float(elapsed),
            architecture=self.predictor.architecture,
            face_mode=self.face_mode,
            sampling_mode=sampling_mode,
            metadata_reliable=metadata_reliable,
            reported_frame_count=reported_count,
            reported_fps=fps,
            frame_predictions=ordered_records,
            timestamps_sec=timestamps,
            status_reason=status_reason,
            explanation_policy=explanation_policy,
            frame_explanations=frame_explanations,
        )


def _compute_timestamp_sec(
    frame_index: int,
    fps: float | None,
    pos_msec: Any,
) -> float | None:
    if fps is not None and fps > 0.0:
        return round(float(frame_index) / fps, 4)
    if pos_msec is not None:
        val = float(pos_msec)
        if math.isfinite(val) and val > 0.0:
            return round(val / 1000.0, 4)
    return None
