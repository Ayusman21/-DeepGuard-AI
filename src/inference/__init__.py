"""Image and video inference pipeline for DeepGuard-AI."""

from src.inference.predictor import (
    CLASS_NAMES,
    SUPPORTED_IMAGE_FACE_MODES,
    CheckpointError,
    DeepfakePredictor,
    ExplanationResult,
    FaceDetectionError,
    ImagePredictionResult,
    coerce_rgb_uint8,
)
from src.inference.video import (
    SUPPORTED_VIDEO_FACE_MODES,
    VideoDeepfakePredictor,
    VideoFrameExplanation,
    VideoFrameRecord,
    VideoPredictionResult,
)

__all__ = [
    "CLASS_NAMES",
    "CheckpointError",
    "DeepfakePredictor",
    "ExplanationResult",
    "FaceDetectionError",
    "ImagePredictionResult",
    "SUPPORTED_IMAGE_FACE_MODES",
    "SUPPORTED_VIDEO_FACE_MODES",
    "VideoDeepfakePredictor",
    "VideoFrameExplanation",
    "VideoFrameRecord",
    "VideoPredictionResult",
    "coerce_rgb_uint8",
]
