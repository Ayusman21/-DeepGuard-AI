"""Command-line interface for image and video deepfake inference and attribution."""

from __future__ import annotations

import argparse
import json
from typing import Sequence

from src.inference.predictor import DeepfakePredictor
from src.inference.video import VideoDeepfakePredictor


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run DeepGuard-AI image or video inference using a trained checkpoint. "
            "Predictions are uncalibrated model estimates, not definitive proof of manipulation."
        )
    )
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Path to trained model weights (.safetensors, weights-only .pth, or trusted .pth).",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Optional YAML configuration path overriding configs/default.yaml.",
    )
    parser.add_argument(
        "--override",
        nargs="*",
        default=None,
        help="Optional additional override YAML paths.",
    )

    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--image", default=None, help="Path to an input RGB image.")
    input_group.add_argument("--video", default=None, help="Path to an input video file.")

    parser.add_argument(
        "--device",
        default="auto",
        help="Execution device: auto | cpu | cuda | cuda:N.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Decision threshold on P(Fake=1) (default: 0.5).",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=30,
        help="Maximum uniformly sampled frames for video inference (default: 30).",
    )
    parser.add_argument(
        "--min-valid-frames",
        type=int,
        default=3,
        help="Minimum analyzed facial frames needed for video prediction (default: 3).",
    )
    parser.add_argument(
        "--max-explain-frames",
        type=int,
        default=3,
        help="Maximum frames to explain with Grad-CAM when --video and --explain are set (default: 3).",
    )
    parser.add_argument(
        "--face-mode",
        choices=("full_image", "detect_crop"),
        default=None,
        help="Face handling mode (defaults to 'full_image' for images and 'detect_crop' for videos).",
    )
    parser.add_argument(
        "--explain",
        action="store_true",
        help="Compute spatial and/or frequency Grad-CAM attribution alongside predictions.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Directory to save generated Grad-CAM visualizations when --explain is set.",
    )
    parser.add_argument(
        "--trust-checkpoint",
        action="store_true",
        help=(
            "Explicitly allow loading full training checkpoints containing non-tensor "
            "optimizer/RNG metadata with weights_only=False."
        ),
    )
    return parser


def run_cli(argv: Sequence[str] | None = None) -> dict[str, object]:
    """Parse CLI arguments, execute inference, and return a JSON-serializable result mapping."""
    parser = build_parser()
    args = parser.parse_args(argv)

    image_face_mode = args.face_mode or "full_image"
    predictor = DeepfakePredictor(
        checkpoint_path=args.checkpoint,
        config=args.config,
        override_configs=args.override,
        device=args.device,
        threshold=args.threshold,
        face_mode=image_face_mode,
        trust_checkpoint=bool(args.trust_checkpoint),
    )

    if args.image is not None:
        if args.explain:
            exp_res = predictor.predict_with_explanation(args.image)
            saved = (
                exp_res.save_visualizations(args.output_dir, prefix="image")
                if args.output_dir is not None
                else None
            )
            return {
                "mode": "image",
                "input": str(args.image),
                **exp_res.to_dict(saved_visualizations=saved),
            }

        pred = predictor.predict_image(args.image)
        return {
            "mode": "image",
            "input": str(args.image),
            "prediction": pred.to_dict(),
        }

    video_face_mode = args.face_mode or "detect_crop"
    video_predictor = VideoDeepfakePredictor(
        predictor,
        max_frames=args.max_frames,
        min_valid_frames=args.min_valid_frames,
        face_mode=video_face_mode,
    )
    video_res = video_predictor.predict_video(
        args.video,
        explain=bool(args.explain),
        max_explain_frames=args.max_explain_frames,
        output_dir=args.output_dir if args.explain else None,
    )
    return {
        "mode": "video",
        "input": str(args.video),
        **video_res.to_dict(),
    }


def main(argv: Sequence[str] | None = None) -> None:
    payload = run_cli(argv)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
