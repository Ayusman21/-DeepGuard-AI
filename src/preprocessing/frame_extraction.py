
import cv2
from pathlib import Path


def extract_frames(
    video_path,
    output_dir,
    frame_interval=10,
    max_frames=30
):
    if frame_interval <= 0 or max_frames <= 0:
        raise ValueError(
            "frame_interval and max_frames must be positive"
        )

    video_path = Path(video_path)
    output_dir = Path(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Cannot open video: {video_path}")

    frame_count = 0
    saved_count = 0

    try:
        while cap.isOpened():

            ret, frame = cap.read()

            if not ret:
                break

            if frame_count % frame_interval == 0:

                filename = (
                    f"{video_path.stem}_"
                    f"frame_{frame_count:06d}.jpg"
                )

                frame_path = output_dir / filename

                if not cv2.imwrite(str(frame_path), frame):
                    raise IOError(
                        f"Failed to save {frame_path}"
                    )

                saved_count += 1

                if saved_count >= max_frames:
                    break

            frame_count += 1

    finally:
        cap.release()

    print(f"Video: {video_path.name}")
    print(f"Frames extracted: {saved_count}")

    return saved_count
