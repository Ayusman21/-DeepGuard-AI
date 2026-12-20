"""Dataset download utility powered by KaggleHub with zero hardcoded credentials."""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path
from typing import Literal

from src.utils.config import load_config
from src.utils.logger import get_logger

LinkMode = Literal["cache_only", "copy", "symlink"]


def download_kaggle_dataset(
    dataset_handle: str,
    target_dir: str | Path = "datasets/raw",
    link_mode: LinkMode = "copy",
    force_download: bool = False,
) -> Path:
    """Download a Kaggle dataset via ``kagglehub`` and optionally mirror it to ``target_dir``.

    Authentication relies exclusively on standard KaggleHub mechanisms
    (environment variables ``KAGGLE_USERNAME`` / ``KAGGLE_KEY``, ``~/.kaggle/kaggle.json``,
    or interactive ``kagglehub.login()``). Never hardcode credentials in code or configs.
    """
    logger = get_logger("deepguard.kaggle_downloader")

    try:
        import kagglehub
    except ImportError as exc:
        raise ImportError(
            "kagglehub is required for dataset downloading. Install it with: pip install kagglehub"
        ) from exc

    if not dataset_handle or "/" not in dataset_handle:
        raise ValueError(
            f"Invalid Kaggle dataset handle '{dataset_handle}'. Expected 'owner/dataset-slug'."
        )

    if link_mode not in {"cache_only", "copy", "symlink"}:
        raise ValueError(f"Unsupported link_mode '{link_mode}'. Use cache_only, copy, or symlink.")

    logger.info("Downloading dataset '%s' via kagglehub...", dataset_handle)
    try:
        cache_path = Path(kagglehub.dataset_download(dataset_handle, force_download=force_download))
    except TypeError:
        cache_path = Path(kagglehub.dataset_download(dataset_handle))
    except Exception as exc:
        raise RuntimeError(
            "Failed to download dataset via kagglehub. Ensure network access and Kaggle "
            "credentials (~/.kaggle/kaggle.json or KAGGLE_USERNAME/KAGGLE_KEY) are configured."
        ) from exc

    if not cache_path.exists():
        raise FileNotFoundError(f"kagglehub returned a non-existent path: {cache_path}")

    logger.info("Dataset cached at: %s", cache_path)
    if link_mode == "cache_only":
        return cache_path

    dataset_slug = dataset_handle.split("/")[-1]
    destination = Path(target_dir) / dataset_slug
    destination.parent.mkdir(parents=True, exist_ok=True)

    if destination.exists() and not force_download and any(destination.iterdir()):
        logger.info("Destination already populated (%s); skipping transfer.", destination)
        return destination

    if link_mode == "symlink":
        if destination.exists():
            if destination.is_symlink():
                destination.unlink()
            else:
                shutil.rmtree(destination)
        try:
            os.symlink(cache_path, destination, target_is_directory=True)
            logger.info("Symlinked dataset to: %s", destination)
            return destination
        except OSError as exc:
            logger.warning("Symlink creation failed (%s); falling back to copy.", exc)

    shutil.copytree(cache_path, destination, dirs_exist_ok=True)
    logger.info("Copied dataset to: %s", destination)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description="Download DeepGuard-AI dataset via KaggleHub.")
    parser.add_argument("--config", default="configs/default.yaml", help="Path to base YAML config.")
    parser.add_argument("--override", default=None, help="Optional override YAML config.")
    parser.add_argument("--dataset", default=None, help="Override Kaggle dataset handle.")
    parser.add_argument("--target-dir", default=None, help="Override raw dataset directory.")
    parser.add_argument(
        "--mode",
        choices=["cache_only", "copy", "symlink"],
        default="copy",
        help="Whether to use kagglehub cache directly, copy, or symlink into raw_dir.",
    )
    parser.add_argument("--force", action="store_true", help="Force re-download and overwrite.")
    args = parser.parse_args()

    cfg = load_config(args.config, args.override)
    handle = args.dataset or cfg["data"]["kaggle_dataset"]
    raw_dir = args.target_dir or cfg["paths"]["raw_dir"]
    resolved_path = download_kaggle_dataset(
        dataset_handle=handle,
        target_dir=raw_dir,
        link_mode=args.mode,
        force_download=args.force,
    )
    print(f"Dataset ready at: {resolved_path}")


if __name__ == "__main__":
    main()
