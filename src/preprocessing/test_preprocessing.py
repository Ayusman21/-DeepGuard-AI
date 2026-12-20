
from src.preprocessing.frame_extraction import extract_frames


def main():

    extract_frames(
        video_path="datasets/raw/sample.mp4",
        output_dir="datasets/processed/sample_frames",
        frame_interval=10,
        max_frames=30
    )


if __name__ == "__main__":
    main()
