"""PyTorch Dataset, split folder verification, corruption scanning, and duplicate auditing."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from PIL import Image, UnidentifiedImageError
from torch.utils.data import Dataset

from src.data.transforms import apply_transform, get_eval_transforms
import albumentations as A
import numpy as np
import torch
from src.preprocessing.dataset_explorer import (
    IMAGE_EXTENSIONS,
    SPLIT_ALIASES,
    compute_sha256,
    extract_group_hint,
)
from src.utils.logger import get_logger

CLASS_TO_IDX: dict[str, int] = {"real": 0, "fake": 1}
IDX_TO_CLASS: dict[int, str] = {0: "Real", 1: "Fake"}

DEFAULT_SPLIT_DIR_NAMES: dict[str, str] = {
    "train": "Train",
    "val": "Validation",
    "test": "Test",
}

SPLIT_SEARCH_CANDIDATES: dict[str, tuple[str, ...]] = {
    "train": ("Train", "train", "training", "Training"),
    "val": ("Validation", "validation", "Val", "val", "Valid", "valid", "dev"),
    "test": ("Test", "test", "testing", "Testing", "eval"),
}

CLASS_SEARCH_CANDIDATES: dict[str, tuple[str, ...]] = {
    "real": ("Real", "real", "Original", "original", "Authentic", "authentic"),
    "fake": ("Fake", "fake", "Deepfake", "deepfake", "Manipulated", "manipulated"),
}


@dataclass(frozen=True)
class SampleRecord:
    """Metadata for a single verified dataset image."""

    filepath: Path
    label: int
    label_name: str
    split: str
    sha256: str | None = None
    width: int | None = None
    height: int | None = None
    mode: str | None = None
    group_id: str | None = None


def _has_split_subfolders(candidate: Path) -> bool:
    if not candidate.is_dir():
        return False
    child_names = {p.name.lower() for p in candidate.iterdir() if p.is_dir()}
    return any(alias in child_names for alias in SPLIT_ALIASES)


def locate_dataset_root(dataset_dir: str | Path) -> Path:
    """Locate the root folder containing split directories (e.g. direct or nested ``Dataset/``)."""
    root = Path(dataset_dir)
    if not root.exists():
        raise FileNotFoundError(f"Dataset directory does not exist: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"Dataset path is not a directory: {root}")

    if _has_split_subfolders(root):
        return root

    dataset_subdir = root / "Dataset"
    if _has_split_subfolders(dataset_subdir):
        return dataset_subdir

    for child in sorted(root.iterdir()):
        if _has_split_subfolders(child):
            return child

    raise FileNotFoundError(
        f"Could not find Train/Validation/Test split directories under '{root}'. "
        f"Found top-level entries: {[p.name for p in sorted(root.iterdir())]}"
    )


def _find_matching_subdir(parent: Path, preferred: str, candidates: Sequence[str]) -> Path | None:
    exact = parent / preferred
    if exact.is_dir():
        return exact
    existing = {p.name.lower(): p for p in parent.iterdir() if p.is_dir()}
    for name in (preferred, *candidates):
        match = existing.get(name.lower())
        if match is not None:
            return match
    return None


def verify_split_directories(
    dataset_dir: str | Path,
    split_dir_names: Mapping[str, str] | None = None,
    required_splits: Sequence[str] = ("train", "val", "test"),
) -> tuple[Path, dict[str, Path], dict[str, dict[str, Path]]]:
    """Verify actual split folder names and explicit Real=0 / Fake=1 class folders on disk."""
    resolved_root = locate_dataset_root(dataset_dir)
    preferred_splits = dict(DEFAULT_SPLIT_DIR_NAMES)
    if split_dir_names:
        preferred_splits.update(split_dir_names)

    split_paths: dict[str, Path] = {}
    class_paths: dict[str, dict[str, Path]] = {}

    for split_key in required_splits:
        pref_name = preferred_splits.get(split_key, split_key)
        candidates = SPLIT_SEARCH_CANDIDATES.get(split_key, (pref_name,))
        split_path = _find_matching_subdir(resolved_root, pref_name, candidates)
        if split_path is None:
            available = [p.name for p in sorted(resolved_root.iterdir()) if p.is_dir()]
            raise FileNotFoundError(
                f"Expected directory for split '{split_key}' (preferred '{pref_name}') not found in "
                f"'{resolved_root}'. Available directories: {available}"
            )
        split_paths[split_key] = split_path

        split_classes: dict[str, Path] = {}
        for cls_key in ("real", "fake"):
            cls_path = _find_matching_subdir(
                split_path,
                IDX_TO_CLASS[CLASS_TO_IDX[cls_key]],
                CLASS_SEARCH_CANDIDATES[cls_key],
            )
            if cls_path is None:
                available_cls = [p.name for p in sorted(split_path.iterdir()) if p.is_dir()]
                raise FileNotFoundError(
                    f"Expected class directory '{cls_key}' not found inside '{split_path}'. "
                    f"Available directories: {available_cls}"
                )
            split_classes[cls_key] = cls_path
        class_paths[split_key] = split_classes

    return resolved_root, split_paths, class_paths


def scan_dataset_splits(
    dataset_dir: str | Path,
    split_dir_names: Mapping[str, str] | None = None,
    required_splits: Sequence[str] = ("train", "val", "test"),
    verify_images: bool = True,
    compute_hashes: bool = True,
    group_regex: str | None = None,
    deduplicate_across_splits: bool = False,
) -> tuple[dict[str, list[SampleRecord]], dict[str, Any]]:
    """Inspect split directories, detect corrupted images, compute statistics, and audit SHA-256 duplicates."""
    logger = get_logger("deepguard.data.dataset")
    resolved_root, split_paths, class_paths = verify_split_directories(
        dataset_dir=dataset_dir,
        split_dir_names=split_dir_names,
        required_splits=required_splits,
    )

    samples_by_split: dict[str, list[SampleRecord]] = {sp: [] for sp in required_splits}
    corrupted_images: list[dict[str, str]] = []
    split_stats: dict[str, Any] = {}

    hash_to_records: dict[str, list[SampleRecord]] = defaultdict(list)
    group_hints_count = 0

    for split_key in required_splits:
        widths: list[int] = []
        heights: list[int] = []
        color_modes: Counter[str] = Counter()
        class_counts: Counter[str] = Counter()
        corrupted_in_split = 0

        for cls_key in ("real", "fake"):
            label = CLASS_TO_IDX[cls_key]
            label_name = IDX_TO_CLASS[label]
            cls_dir = class_paths[split_key][cls_key]

            files = sorted(
                p for p in cls_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
            )
            for img_path in files:
                width: int | None = None
                height: int | None = None
                mode: str | None = None
                sha256: str | None = None

                if verify_images:
                    try:
                        with Image.open(img_path) as img:
                            img.load()
                            width, height = img.size
                            mode = img.mode
                        widths.append(width)
                        heights.append(height)
                        color_modes[mode] += 1
                    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
                        corrupted_in_split += 1
                        corrupted_images.append(
                            {
                                "filepath": str(img_path),
                                "split": split_key,
                                "label_name": label_name,
                                "error": f"{type(exc).__name__}: {exc}",
                            }
                        )
                        logger.warning("Corrupted image detected and skipped (%s): %s", img_path, exc)
                        continue

                if compute_hashes:
                    sha256 = compute_sha256(img_path)

                group_id = extract_group_hint(img_path, group_regex=group_regex)
                if group_id is not None:
                    group_hints_count += 1

                record = SampleRecord(
                    filepath=img_path,
                    label=label,
                    label_name=label_name,
                    split=split_key,
                    sha256=sha256,
                    width=width,
                    height=height,
                    mode=mode,
                    group_id=group_id,
                )
                samples_by_split[split_key].append(record)
                class_counts[label_name] += 1
                if sha256 is not None:
                    hash_to_records[sha256].append(record)

        total_valid = sum(class_counts.values())
        real_count = class_counts.get("Real", 0)
        fake_count = class_counts.get("Fake", 0)
        split_stats[split_key] = {
            "folder_name": split_paths[split_key].name,
            "total_valid": total_valid,
            "corrupted_count": corrupted_in_split,
            "class_counts": {"Real": real_count, "Fake": fake_count},
            "class_proportions": {
                "Real": round(real_count / total_valid, 4) if total_valid else 0.0,
                "Fake": round(fake_count / total_valid, 4) if total_valid else 0.0,
            },
            "color_modes": dict(color_modes),
            "resolution_stats": {
                "min_width": int(min(widths)),
                "median_width": float(np.median(widths)),
                "max_width": int(max(widths)),
                "min_height": int(min(heights)),
                "median_height": float(np.median(heights)),
                "max_height": int(max(heights)),
            }
            if widths and heights
            else {},
        }

    within_split_duplicate_hashes = 0
    cross_split_duplicate_hashes = 0
    cross_split_pair_overlaps: Counter[str] = Counter()
    cross_split_examples: list[dict[str, Any]] = []

    if compute_hashes:
        for digest, recs in hash_to_records.items():
            if len(recs) <= 1:
                continue
            splits_present = sorted({r.split for r in recs})
            if len(splits_present) == 1:
                within_split_duplicate_hashes += 1
            else:
                cross_split_duplicate_hashes += 1
                for i in range(len(splits_present)):
                    for j in range(i + 1, len(splits_present)):
                        cross_split_pair_overlaps[f"{splits_present[i]}-{splits_present[j]}"] += 1
                if len(cross_split_examples) < 20:
                    cross_split_examples.append(
                        {
                            "sha256": digest,
                            "splits": splits_present,
                            "files": [str(r.filepath) for r in recs[:5]],
                        }
                    )

    removed_cross_split_duplicates = 0
    if deduplicate_across_splits and compute_hashes and cross_split_duplicate_hashes > 0:
        priority = {"train": 0, "val": 1, "test": 2}
        seen_hashes: dict[str, str] = {}
        for split_key in sorted(samples_by_split.keys(), key=lambda s: priority.get(s, 99)):
            filtered: list[SampleRecord] = []
            for rec in samples_by_split[split_key]:
                if rec.sha256 is not None and rec.sha256 in seen_hashes and seen_hashes[rec.sha256] != split_key:
                    removed_cross_split_duplicates += 1
                    continue
                if rec.sha256 is not None and rec.sha256 not in seen_hashes:
                    seen_hashes[rec.sha256] = split_key
                filtered.append(rec)
            samples_by_split[split_key] = filtered

    total_valid_images = sum(len(v) for v in samples_by_split.values())
    if group_hints_count == 0:
        leakage_note = (
            "Source-video and subject-identity metadata are not available in this directory layout; "
            "pre-existing Train/Validation/Test splits are preserved and audited for exact SHA-256 "
            "duplicates, but potential cross-split identity or frame correlation cannot be excluded."
        )
    else:
        leakage_note = (
            f"Detected {group_hints_count} files with filename group hints; verify group isolation "
            "when re-splitting."
        )

    report: dict[str, Any] = {
        "resolved_root": str(resolved_root.resolve()),
        "verified_split_folders": {k: v.name for k, v in split_paths.items()},
        "class_mapping": {"Real": 0, "Fake": 1},
        "total_valid_images": total_valid_images,
        "corrupted_images_count": len(corrupted_images),
        "corrupted_images": corrupted_images,
        "split_stats": split_stats,
        "exact_duplicate_audit": {
            "enabled": compute_hashes,
            "unique_sha256_count": len(hash_to_records) if compute_hashes else 0,
            "within_split_duplicate_hashes": within_split_duplicate_hashes,
            "cross_split_duplicate_hashes": cross_split_duplicate_hashes,
            "cross_split_pair_overlaps": dict(cross_split_pair_overlaps),
            "removed_cross_split_duplicates": removed_cross_split_duplicates,
            "examples": cross_split_examples,
        },
        "group_hints_detected": group_hints_count,
        "source_identity_leakage_limitation": leakage_note,
    }

    return samples_by_split, report


class DeepfakeImageDataset(Dataset[Any]):
    """PyTorch Dataset enforcing RGB conversion, explicit Real=0/Fake=1 labels, and transforms."""

    def __init__(
        self,
        samples: Sequence[SampleRecord] | None = None,
        split_dir: str | Path | None = None,
        split_name: str = "train",
        transform: A.Compose | None = None,
        image_size: int = 224,
        verify_on_init: bool = False,
        return_metadata: bool = False,
    ) -> None:
        self.logger = get_logger("deepguard.data.dataset")
        self.split_name = split_name
        self.transform = transform or get_eval_transforms(image_size=image_size)
        self.return_metadata = return_metadata
        self.class_to_idx = dict(CLASS_TO_IDX)
        self.idx_to_class = dict(IDX_TO_CLASS)

        if samples is not None:
            self.samples = list(samples)
        elif split_dir is not None:
            self.samples, self.corrupted_on_init = self._load_from_split_dir(
                Path(split_dir), split_name=split_name, verify_images=verify_on_init
            )
        else:
            raise ValueError("Provide either 'samples' or 'split_dir' to DeepfakeImageDataset.")

        if not self.samples:
            raise ValueError(f"No valid images found for split '{split_name}'.")

    @staticmethod
    def _load_from_split_dir(
        split_dir: Path,
        split_name: str,
        verify_images: bool,
    ) -> tuple[list[SampleRecord], list[dict[str, str]]]:
        if not split_dir.is_dir():
            raise FileNotFoundError(f"Split directory does not exist: {split_dir}")

        records: list[SampleRecord] = []
        corrupted: list[dict[str, str]] = []
        for cls_key in ("real", "fake"):
            label = CLASS_TO_IDX[cls_key]
            label_name = IDX_TO_CLASS[label]
            cls_dir = _find_matching_subdir(
                split_dir, label_name, CLASS_SEARCH_CANDIDATES[cls_key]
            )
            if cls_dir is None:
                raise FileNotFoundError(
                    f"Expected class directory '{label_name}' not found inside '{split_dir}'."
                )
            files = sorted(
                p for p in cls_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
            )
            for img_path in files:
                if verify_images:
                    try:
                        with Image.open(img_path) as img:
                            img.load()
                    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
                        corrupted.append(
                            {
                                "filepath": str(img_path),
                                "split": split_name,
                                "label_name": label_name,
                                "error": f"{type(exc).__name__}: {exc}",
                            }
                        )
                        continue
                records.append(
                    SampleRecord(
                        filepath=img_path,
                        label=label,
                        label_name=label_name,
                        split=split_name,
                    )
                )
        return records, corrupted

    def get_class_counts(self) -> dict[str, int]:
        """Return sample counts keyed by ``Real`` and ``Fake``."""
        counts = Counter(sample.label_name for sample in self.samples)
        return {"Real": counts.get("Real", 0), "Fake": counts.get("Fake", 0)}

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Any:
        sample = self.samples[index]
        try:
            with Image.open(sample.filepath) as img:
                rgb_img = img.convert("RGB")
                tensor = apply_transform(self.transform, rgb_img)
        except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
            raise RuntimeError(f"Failed to load image '{sample.filepath}': {exc}") from exc

        if self.return_metadata:
            metadata = {
                "filepath": str(sample.filepath),
                "label_name": sample.label_name,
                "split": sample.split,
            }
            return tensor, sample.label, metadata

        return tensor, sample.label
