"""Dataset exploration and data-leakage audit utilities for DeepGuard-AI."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, UnidentifiedImageError

from src.utils.config import load_config
from src.utils.logger import get_logger

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

SPLIT_ALIASES = {
    "train": "train",
    "training": "train",
    "val": "val",
    "valid": "val",
    "validation": "val",
    "dev": "val",
    "test": "test",
    "testing": "test",
    "eval": "test",
}

CLASS_ALIASES = {
    "real": ("real", 0),
    "original": ("real", 0),
    "authentic": ("real", 0),
    "pristine": ("real", 0),
    "fake": ("fake", 1),
    "deepfake": ("fake", 1),
    "manipulated": ("fake", 1),
    "synthetic": ("fake", 1),
}


def compute_sha256(filepath: Path, chunk_size: int = 65536) -> str:
    """Compute SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with filepath.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def compute_dhash(image: Image.Image, hash_size: int = 8) -> str:
    """Compute 64-bit difference hash (dHash) for near-duplicate detection."""
    gray = image.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
    pixels = np.asarray(gray, dtype=np.int16)
    diff = pixels[:, 1:] > pixels[:, :-1]
    bits = diff.flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    width = (hash_size * hash_size) // 4
    return f"{value:0{width}x}"


def infer_split_from_path(rel_parts: tuple[str, ...]) -> str:
    """Infer dataset split from directory hierarchy tokens."""
    for part in rel_parts[:-1]:
        normalized = re.sub(r"[^a-z0-9]+", "_", part.lower()).strip("_")
        for token in normalized.split("_"):
            if token in SPLIT_ALIASES:
                return SPLIT_ALIASES[token]
    return "unsplit"


def infer_label_from_path(rel_parts: tuple[str, ...]) -> tuple[str | None, int | None]:
    """Infer binary real/fake label from directory names, then filename prefix."""
    for part in reversed(rel_parts[:-1]):
        normalized = re.sub(r"[^a-z0-9]+", "_", part.lower()).strip("_")
        for token in normalized.split("_"):
            if token in CLASS_ALIASES:
                return CLASS_ALIASES[token]

    stem = Path(rel_parts[-1]).stem.lower()
    for token in re.split(r"[^a-z0-9]+", stem):
        if token in CLASS_ALIASES:
            return CLASS_ALIASES[token]
    return None, None


def extract_group_hint(filepath: Path, group_regex: str | None = None) -> str | None:
    """Extract optional source video or identity group token from path/filename."""
    if group_regex:
        match = re.search(group_regex, filepath.stem)
        if match:
            if "group_id" in match.groupdict():
                return match.group("group_id")
            if match.groups():
                return match.group(1)
            return match.group(0)

    stem = filepath.stem
    frame_match = re.match(r"^(.+?)_frame_\d+$", stem, flags=re.IGNORECASE)
    if frame_match:
        return frame_match.group(1)
    return None


def explore_dataset(
    dataset_root: str | Path,
    output_report_path: str | Path | None = None,
    max_image_checks: int | None = None,
    compute_hashes: bool = True,
    group_regex: str | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Inspect dataset directory layout, counts, image integrity, resolutions, and duplicates."""
    logger = get_logger("deepguard.dataset_explorer")
    root = Path(dataset_root)
    if not root.exists():
        raise FileNotFoundError(f"Dataset root does not exist: {root}")

    all_files = sorted(p for p in root.rglob("*") if p.is_file())
    image_files = [p for p in all_files if p.suffix.lower() in IMAGE_EXTENSIONS]
    video_files = [p for p in all_files if p.suffix.lower() in VIDEO_EXTENSIONS]
    other_files = [
        p for p in all_files if p.suffix.lower() not in IMAGE_EXTENSIONS | VIDEO_EXTENSIONS
    ]

    split_class_counts: dict[str, Counter[str]] = defaultdict(Counter)
    extension_counts = Counter(p.suffix.lower() for p in image_files + video_files)
    top_level_entries = sorted(p.name for p in root.iterdir())
    group_hints_found = 0

    for img_path in image_files:
        rel_parts = img_path.relative_to(root).parts
        split = infer_split_from_path(rel_parts)
        label_name, _ = infer_label_from_path(rel_parts)
        split_class_counts[split][label_name or "unknown"] += 1
        if extract_group_hint(img_path, group_regex=group_regex) is not None:
            group_hints_found += 1

    images_to_inspect = image_files
    sampled_inspection = False
    if max_image_checks is not None and max_image_checks > 0 and len(image_files) > max_image_checks:
        rng = np.random.default_rng(seed)
        indices = np.sort(rng.choice(len(image_files), size=max_image_checks, replace=False))
        images_to_inspect = [image_files[int(idx)] for idx in indices]
        sampled_inspection = True

    widths: list[int] = []
    heights: list[int] = []
    modes: Counter[str] = Counter()
    resolution_counts: Counter[str] = Counter()
    corrupted_files: list[str] = []
    sha_to_splits: dict[str, set[str]] = defaultdict(set)
    dhash_to_splits: dict[str, set[str]] = defaultdict(set)
    sha_occurrences: Counter[str] = Counter()

    for img_path in images_to_inspect:
        rel_parts = img_path.relative_to(root).parts
        split = infer_split_from_path(rel_parts)
        try:
            with Image.open(img_path) as img:
                img.load()
                width, height = img.size
                widths.append(width)
                heights.append(height)
                modes[img.mode] += 1
                resolution_counts[f"{width}x{height}"] += 1
                if compute_hashes:
                    dhash = compute_dhash(img)
                    dhash_to_splits[dhash].add(split)
            if compute_hashes:
                sha = compute_sha256(img_path)
                sha_occurrences[sha] += 1
                sha_to_splits[sha].add(split)
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            logger.warning("Corrupted or unreadable image %s: %s", img_path, exc)
            corrupted_files.append(str(img_path))

    exact_duplicate_groups = sum(1 for count in sha_occurrences.values() if count > 1)
    cross_split_exact_duplicates = sum(1 for splits in sha_to_splits.values() if len(splits) > 1)
    cross_split_near_duplicates = sum(1 for splits in dhash_to_splits.values() if len(splits) > 1)

    resolution_stats: dict[str, Any] = {}
    if widths and heights:
        resolution_stats = {
            "min_width": int(min(widths)),
            "median_width": float(np.median(widths)),
            "max_width": int(max(widths)),
            "min_height": int(min(heights)),
            "median_height": float(np.median(heights)),
            "max_height": int(max(heights)),
            "top_resolutions": dict(resolution_counts.most_common(10)),
        }

    report: dict[str, Any] = {
        "dataset_root": str(root.resolve()),
        "top_level_entries": top_level_entries,
        "total_files": len(all_files),
        "total_images": len(image_files),
        "total_videos": len(video_files),
        "other_files_count": len(other_files),
        "extension_counts": dict(extension_counts),
        "split_class_counts": {k: dict(v) for k, v in sorted(split_class_counts.items())},
        "inspected_images_count": len(images_to_inspect),
        "sampled_inspection": sampled_inspection,
        "corrupted_images_count": len(corrupted_files),
        "corrupted_images": corrupted_files[:50],
        "color_modes": dict(modes),
        "resolution_stats": resolution_stats,
        "group_hints_detected": group_hints_found,
        "exact_duplicate_hash_groups": exact_duplicate_groups,
        "cross_split_exact_duplicate_hashes": cross_split_exact_duplicates,
        "cross_split_near_duplicate_dhashes": cross_split_near_duplicates,
        "sample_filenames": [str(p.relative_to(root)) for p in image_files[:10]],
    }

    if output_report_path is not None:
        target = Path(output_report_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2)
        logger.info("Saved dataset exploration report to: %s", target)

    return report


def save_exploration_plots(report: dict[str, Any], output_dir: str | Path) -> list[Path]:
    """Generate class-balance and resolution summary plots from an exploration report."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []

    split_counts = report.get("split_class_counts", {})
    if split_counts:
        splits = list(split_counts.keys())
        classes = sorted({cls for counts in split_counts.values() for cls in counts.keys()})
        x = np.arange(len(splits))
        width = 0.8 / max(1, len(classes))

        fig, ax = plt.subplots(figsize=(8, 4.5))
        for idx, cls_name in enumerate(classes):
            vals = [split_counts[sp].get(cls_name, 0) for sp in splits]
            ax.bar(x + idx * width, vals, width=width, label=cls_name)
        ax.set_xticks(x + width * (len(classes) - 1) / 2)
        ax.set_xticklabels(splits)
        ax.set_ylabel("Image Count")
        ax.set_title("Dataset Class Distribution by Split")
        ax.legend()
        fig.tight_layout()

        class_plot = out_dir / "dataset_class_distribution.png"
        fig.savefig(class_plot, dpi=150)
        plt.close(fig)
        saved_paths.append(class_plot)

    top_res = report.get("resolution_stats", {}).get("top_resolutions", {})
    if top_res:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        labels = list(top_res.keys())
        values = list(top_res.values())
        ax.barh(labels[::-1], values[::-1])
        ax.set_xlabel("Inspected Image Count")
        ax.set_title("Top Image Resolutions")
        fig.tight_layout()

        res_plot = out_dir / "dataset_resolutions.png"
        fig.savefig(res_plot, dpi=150)
        plt.close(fig)
        saved_paths.append(res_plot)

    return saved_paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Explore dataset layout, quality, and leakage risks.")
    parser.add_argument("--config", default="configs/default.yaml", help="Base config YAML path.")
    parser.add_argument("--override", default=None, help="Optional override config YAML path.")
    parser.add_argument("--dataset-dir", default=None, help="Directory containing dataset files.")
    parser.add_argument("--output-report", default=None, help="Output JSON report path.")
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optional cap on inspected images for quick inspection.",
    )
    parser.add_argument("--no-hashes", action="store_true", help="Skip SHA-256 and dHash checks.")
    parser.add_argument("--save-plots", action="store_true", help="Save PNG charts to results_dir.")
    args = parser.parse_args()

    cfg = load_config(args.config, args.override)
    dataset_dir = args.dataset_dir or cfg["paths"]["raw_dir"]
    report_path = args.output_report or cfg["paths"]["exploration_report_path"]

    report = explore_dataset(
        dataset_root=dataset_dir,
        output_report_path=report_path,
        max_image_checks=args.max_samples,
        compute_hashes=not args.no_hashes,
        group_regex=cfg["data"].get("group_id_regex"),
        seed=cfg["project"]["seed"],
    )
    if args.save_plots:
        save_exploration_plots(report, cfg["paths"]["results_dir"])

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
