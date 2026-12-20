"""Face detection and cropped-face extraction for images and video frames."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Literal

import cv2
import numpy as np
import torch

from src.preprocessing.frame_extraction import extract_frames
from src.utils.logger import get_logger

FaceBackend = Literal["auto", "mtcnn", "yunet", "full_image"]
CropMode = Literal["detect_crop", "detect_or_full", "full_image"]


@dataclass(frozen=True)
class FaceDetectionResult:
    """Result container for a single-image face extraction call."""

    image_rgb: np.ndarray
    detected: bool
    bbox: tuple[int, int, int, int] | None
    confidence: float | None
    backend_used: str
    fallback_reason: str | None = None


@contextmanager
def _scoped_facenet_torch_load() -> Iterator[None]:
    """Allow PyTorch >= 2.6 to load facenet-pytorch's bundled legacy weight files safely."""
    import facenet_pytorch

    pkg_data_dir = (Path(facenet_pytorch.__file__).resolve().parent / "data").resolve()
    allowed_names = {"pnet.pt", "rnet.pt", "onet.pt"}
    original_torch_load = torch.load

    def _safe_load(file_obj: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(file_obj, (str, Path)):
            resolved = Path(file_obj).resolve()
            if (
                resolved.parent == pkg_data_dir
                and resolved.name in allowed_names
                and "weights_only" not in kwargs
            ):
                kwargs["weights_only"] = False
        return original_torch_load(file_obj, *args, **kwargs)

    torch.load = _safe_load
    try:
        yield
    finally:
        torch.load = original_torch_load


def expand_and_clamp_bbox(
    bbox: tuple[float, float, float, float],
    image_width: int,
    image_height: int,
    margin: float = 0.25,
) -> tuple[int, int, int, int]:
    """Expand bounding box ``(x1, y1, x2, y2)`` symmetrically by ``margin`` and clamp."""
    x1, y1, x2, y2 = bbox
    box_w = max(1.0, x2 - x1)
    box_h = max(1.0, y2 - y1)
    pad_x = box_w * max(0.0, float(margin))
    pad_y = box_h * max(0.0, float(margin))

    nx1 = max(0, int(np.floor(x1 - pad_x)))
    ny1 = max(0, int(np.floor(y1 - pad_y)))
    nx2 = min(image_width, int(np.ceil(x2 + pad_x)))
    ny2 = min(image_height, int(np.ceil(y2 + pad_y)))

    if nx2 <= nx1 or ny2 <= ny1:
        return (0, 0, image_width, image_height)
    return (nx1, ny1, nx2, ny2)


class FaceExtractor:
    """Configurable face detector and cropper supporting MTCNN, YuNet, and full-image mode."""

    def __init__(
        self,
        backend: FaceBackend = "auto",
        crop_mode: CropMode = "detect_or_full",
        margin: float = 0.25,
        min_face_size: int = 40,
        mtcnn_thresholds: tuple[float, float, float] = (0.6, 0.7, 0.7),
        yunet_model_path: str | Path | None = None,
        device: torch.device | str | None = None,
    ) -> None:
        if backend not in {"auto", "mtcnn", "yunet", "full_image"}:
            raise ValueError(f"Unsupported backend: {backend}")
        if crop_mode not in {"detect_crop", "detect_or_full", "full_image"}:
            raise ValueError(f"Unsupported crop_mode: {crop_mode}")

        self.logger = get_logger("deepguard.face_extraction")
        self.requested_backend = backend
        self.crop_mode = crop_mode
        self.margin = float(margin)
        self.min_face_size = int(min_face_size)
        self.mtcnn_thresholds = list(mtcnn_thresholds)
        self.yunet_model_path = Path(yunet_model_path) if yunet_model_path else None
        self.device = (
            torch.device(device)
            if device is not None
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )

        self._detector: Any = None
        self.active_backend = self._initialize_backend()

    def _initialize_backend(self) -> str:
        if self.crop_mode == "full_image" or self.requested_backend == "full_image":
            return "full_image"

        if self.requested_backend in {"auto", "yunet"}:
            if self.yunet_model_path is not None and self.yunet_model_path.exists():
                if hasattr(cv2, "FaceDetectorYN"):
                    self._detector = cv2.FaceDetectorYN.create(
                        str(self.yunet_model_path),
                        "",
                        (320, 320),
                        0.6,
                        0.3,
                        5000,
                    )
                    return "yunet"
            elif self.requested_backend == "yunet":
                raise FileNotFoundError(
                    f"YuNet model path not found: {self.yunet_model_path}"
                )

        if self.requested_backend in {"auto", "mtcnn"}:
            try:
                from facenet_pytorch import MTCNN

                with _scoped_facenet_torch_load():
                    self._detector = MTCNN(
                        keep_all=True,
                        min_face_size=self.min_face_size,
                        thresholds=self.mtcnn_thresholds,
                        device=self.device,
                    )
                return "mtcnn"
            except Exception as exc:
                if self.requested_backend == "mtcnn":
                    raise RuntimeError(f"Failed to initialize MTCNN backend: {exc}") from exc
                self.logger.warning(
                    "MTCNN initialization failed (%s); falling back to full_image mode.", exc
                )

        return "full_image"

    def _detect_largest_face(
        self, image_rgb: np.ndarray
    ) -> tuple[tuple[float, float, float, float] | None, float | None]:
        height, width = image_rgb.shape[:2]

        if self.active_backend == "mtcnn":
            boxes, probs = self._detector.detect(image_rgb)
            if boxes is None or len(boxes) == 0:
                return None, None
            areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
            best_idx = int(np.argmax(areas))
            box = boxes[best_idx]
            prob = float(probs[best_idx]) if probs is not None and probs[best_idx] is not None else None
            return (float(box[0]), float(box[1]), float(box[2]), float(box[3])), prob

        if self.active_backend == "yunet":
            self._detector.setInputSize((width, height))
            image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
            _, faces = self._detector.detect(image_bgr)
            if faces is None or len(faces) == 0:
                return None, None
            areas = faces[:, 2] * faces[:, 3]
            best_idx = int(np.argmax(areas))
            x, y, w, h = faces[best_idx, :4]
            score = float(faces[best_idx, 14])
            return (float(x), float(y), float(x + w), float(y + h)), score

        return None, None

    def extract_face(self, image_rgb: np.ndarray) -> FaceDetectionResult | None:
        """Detect and crop the primary face from an RGB uint8 image array."""
        if image_rgb is None or image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
            raise ValueError("Expected RGB image with shape (H, W, 3)")

        height, width = image_rgb.shape[:2]
        if self.active_backend == "full_image" or self.crop_mode == "full_image":
            return FaceDetectionResult(
                image_rgb=image_rgb,
                detected=False,
                bbox=(0, 0, width, height),
                confidence=None,
                backend_used="full_image",
                fallback_reason="full_image_mode",
            )

        raw_bbox, conf = self._detect_largest_face(image_rgb)
        if raw_bbox is None:
            if self.crop_mode == "detect_crop":
                return None
            return FaceDetectionResult(
                image_rgb=image_rgb,
                detected=False,
                bbox=(0, 0, width, height),
                confidence=None,
                backend_used=self.active_backend,
                fallback_reason="no_face_detected",
            )

        x1, y1, x2, y2 = expand_and_clamp_bbox(raw_bbox, width, height, margin=self.margin)
        crop = image_rgb[y1:y2, x1:x2]
        if crop.size == 0:
            if self.crop_mode == "detect_crop":
                return None
            return FaceDetectionResult(
                image_rgb=image_rgb,
                detected=False,
                bbox=(0, 0, width, height),
                confidence=None,
                backend_used=self.active_backend,
                fallback_reason="empty_crop",
            )

        return FaceDetectionResult(
            image_rgb=crop,
            detected=True,
            bbox=(x1, y1, x2, y2),
            confidence=conf,
            backend_used=self.active_backend,
            fallback_reason=None,
        )


def extract_faces_from_video(
    video_path: str | Path,
    output_dir: str | Path,
    extractor: FaceExtractor | None = None,
    frame_interval: int = 10,
    max_frames: int = 30,
    target_size: int | None = None,
    keep_temp_frames: bool = False,
) -> list[Path]:
    """Extract frames from ``video_path`` and save cropped face images to ``output_dir``."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = out_dir / "_raw_frames"
    extract_frames(
        video_path=video_path,
        output_dir=frames_dir,
        frame_interval=frame_interval,
        max_frames=max_frames,
    )

    face_extractor = extractor or FaceExtractor()
    saved_faces: list[Path] = []
    for frame_file in sorted(frames_dir.glob("*.jpg")):
        bgr = cv2.imread(str(frame_file))
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        result = face_extractor.extract_face(rgb)
        if result is None:
            continue
        face_rgb = result.image_rgb
        if target_size is not None and target_size > 0:
            face_rgb = cv2.resize(face_rgb, (target_size, target_size), interpolation=cv2.INTER_AREA)

        dest_path = out_dir / frame_file.name
        face_bgr = cv2.cvtColor(face_rgb, cv2.COLOR_RGB2BGR)
        if cv2.imwrite(str(dest_path), face_bgr):
            saved_faces.append(dest_path)

    if not keep_temp_frames and frames_dir.exists():
        for temp_file in frames_dir.iterdir():
            temp_file.unlink()
        frames_dir.rmdir()

    return saved_faces
