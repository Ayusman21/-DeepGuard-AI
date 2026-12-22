"""PyTorch Dataset, split folder verification, corruption scanning, and duplicate auditing."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd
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


def _optional_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text if text else None


def _optional_int(value: Any) -> int | None:
    text = _optional_str(value)
    if text is None:
        return None
    return int(float(text))


def save_split_manifest(
    samples_by_split: Mapping[str, Sequence[SampleRecord]],
    report: Mapping[str, Any],
    manifest_path: str | Path,
    summary_path: str | Path | None = None,
    relative_root: str | Path | None = None,
) -> Path:
    """Persist verified split sample records and summary JSON for fast Colab manifest reuse."""
    target = Path(manifest_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    root_str = str(relative_root) if relative_root is not None else str(report.get("resolved_root", ""))
    root_path = Path(root_str).resolve() if root_str else None

    rows: list[dict[str, Any]] = []
    for split_key, records in samples_by_split.items():
        for rec in records:
            resolved_file = rec.filepath.resolve()
            rel_path = ""
            if root_path is not None:
                try:
                    rel_path = resolved_file.relative_to(root_path).as_posix()
                except ValueError:
                    rel_path = ""
            rows.append(
                {
                    "filepath": str(resolved_file),
                    "relative_path": rel_path,
                    "label": int(rec.label),
                    "label_name": rec.label_name,
                    "split": split_key,
                    "sha256": rec.sha256 or "",
                    "width": rec.width if rec.width is not None else "",
                    "height": rec.height if rec.height is not None else "",
                    "mode": rec.mode or "",
                    "group_id": rec.group_id or "",
                }
            )

    df = pd.DataFrame(rows)
    tmp_csv = target.with_name(f"{target.name}.tmp")
    df.to_csv(tmp_csv, index=False)
    os.replace(tmp_csv, target)

    if summary_path is not None:
        summary_target = Path(summary_path)
        summary_target.parent.mkdir(parents=True, exist_ok=True)
        tmp_json = summary_target.with_name(f"{summary_target.name}.tmp")
        with tmp_json.open("w", encoding="utf-8") as handle:
            json.dump(dict(report), handle, indent=2)
        os.replace(tmp_json, summary_target)

    return target


def _resolve_manifest_row_path(
    raw_filepath: str,
    rel_path: str | None,
    split_key: str,
    dataset_dir: str | Path | None,
    resolved_root: Path | None,
    verify_exists: bool,
) -> Path:
    """Resolve an image path from a manifest row supporting relative paths in ``filepath``."""
    cleaned_raw = raw_filepath.replace("\\", "/").strip()
    cleaned_rel = rel_path.replace("\\", "/").strip() if rel_path else None

    if resolved_root is not None or dataset_dir is not None:
        base_ds = Path(dataset_dir) if dataset_dir is not None else None
        candidates: list[Path] = []

        if cleaned_rel:
            if resolved_root is not None:
                candidates.append(resolved_root / cleaned_rel)
            if base_ds is not None and base_ds != resolved_root:
                candidates.append(base_ds / cleaned_rel)

        raw_path_obj = Path(cleaned_raw)
        if not raw_path_obj.is_absolute():
            if resolved_root is not None:
                candidates.append(resolved_root / cleaned_raw)
                split_folder = DEFAULT_SPLIT_DIR_NAMES.get(split_key, split_key)
                if not cleaned_raw.lower().startswith(f"{split_folder.lower()}/"):
                    candidates.append(resolved_root / split_folder / cleaned_raw)
            if base_ds is not None and base_ds != resolved_root:
                candidates.append(base_ds / cleaned_raw)
        else:
            candidates.append(raw_path_obj)

        for cand in candidates:
            if cand.exists():
                return cand
        if not verify_exists and candidates:
            return candidates[0]

        raise FileNotFoundError(
            f"Manifest image '{cleaned_rel or cleaned_raw}' not found under dataset directory "
            f"'{dataset_dir or resolved_root}'. Checked: {[str(c) for c in candidates]}"
        )

    sample_path = Path(cleaned_raw)
    if verify_exists and not sample_path.exists():
        raise FileNotFoundError(f"Manifest image path does not exist: {sample_path}")
    return sample_path


def _parse_manifest_label(row: Mapping[str, Any]) -> tuple[int, str]:
    """Parse and validate explicit Real=0 / Fake=1 label from a manifest row."""
    raw_label = _optional_str(row.get("label"))
    raw_label_name = _optional_str(row.get("label_name")) or _optional_str(row.get("class"))

    if raw_label is None and raw_label_name is None:
        raise ValueError("Manifest row is missing both 'label' and 'label_name' columns.")

    if raw_label is not None:
        label = int(float(raw_label))
        if label not in IDX_TO_CLASS:
            raise ValueError(f"Invalid binary label {label}; expected 0 (Real) or 1 (Fake).")
        if raw_label_name is not None:
            expected = CLASS_TO_IDX.get(raw_label_name.lower())
            if expected is None or expected != label:
                raise ValueError(
                    f"Manifest class contract violation: label_name='{raw_label_name}', label={label}. "
                    "Expected Real=0, Fake=1."
                )
        return label, IDX_TO_CLASS[label]

    assert raw_label_name is not None
    mapped = CLASS_TO_IDX.get(raw_label_name.lower())
    if mapped is None:
        raise ValueError(
            f"Unknown label_name '{raw_label_name}' in manifest; expected Real or Fake."
        )
    return mapped, IDX_TO_CLASS[mapped]


def _read_manifest_records(
    manifest_file: Path,
    dataset_dir: str | Path | None,
    resolved_root: Path | None,
    verify_exists: bool,
    default_split: str | None = None,
) -> list[SampleRecord]:
    if not manifest_file.is_file():
        raise FileNotFoundError(f"Manifest file not found: {manifest_file}")

    df = pd.read_csv(manifest_file, keep_default_na=False)
    if "filepath" not in df.columns:
        raise ValueError(f"Manifest '{manifest_file}' is missing required 'filepath' column.")
    if "label" not in df.columns and "label_name" not in df.columns and "class" not in df.columns:
        raise ValueError(
            f"Manifest '{manifest_file}' must contain 'label' and/or 'label_name' column."
        )
    if default_split is None and "split" not in df.columns:
        raise ValueError(
            f"Combined manifest '{manifest_file}' is missing required 'split' column."
        )

    records: list[SampleRecord] = []
    for row in df.to_dict(orient="records"):
        raw_split = _optional_str(row.get("split"))
        if raw_split is not None:
            split_key = SPLIT_ALIASES.get(raw_split.lower(), raw_split.lower())
        elif default_split is not None:
            split_key = default_split
        else:
            raise ValueError(f"Manifest '{manifest_file}' contains a row with empty 'split'.")

        label, label_name = _parse_manifest_label(row)
        sample_path = _resolve_manifest_row_path(
            raw_filepath=str(row["filepath"]),
            rel_path=_optional_str(row.get("relative_path")),
            split_key=split_key,
            dataset_dir=dataset_dir,
            resolved_root=resolved_root,
            verify_exists=verify_exists,
        )
        records.append(
            SampleRecord(
                filepath=sample_path,
                label=label,
                label_name=label_name,
                split=split_key,
                sha256=_optional_str(row.get("sha256")),
                width=_optional_int(row.get("width")),
                height=_optional_int(row.get("height")),
                mode=_optional_str(row.get("mode")),
                group_id=_optional_str(row.get("group_id")),
            )
        )
    return records


def _build_manifest_report(
    samples_by_split: Mapping[str, Sequence[SampleRecord]],
    resolved_root: Path | None,
    manifest_sources: Mapping[str, str] | str,
    summary_path: str | Path | None = None,
) -> dict[str, Any]:
    report: dict[str, Any] = {}
    if summary_path is not None and Path(summary_path).is_file():
        with Path(summary_path).open("r", encoding="utf-8") as handle:
            report = json.load(handle)
    else:
        split_stats: dict[str, Any] = {}
        for split_key, recs in samples_by_split.items():
            counts = Counter(r.label_name for r in recs)
            total = len(recs)
            real_c = counts.get("Real", 0)
            fake_c = counts.get("Fake", 0)
            split_stats[split_key] = {
                "total_valid": total,
                "class_counts": {"Real": real_c, "Fake": fake_c},
                "class_proportions": {
                    "Real": round(real_c / total, 4) if total else 0.0,
                    "Fake": round(fake_c / total, 4) if total else 0.0,
                },
            }
        report = {
            "resolved_root": str(resolved_root.resolve()) if resolved_root is not None else "",
            "class_mapping": {"Real": 0, "Fake": 1},
            "total_valid_images": sum(len(v) for v in samples_by_split.values()),
            "split_stats": split_stats,
        }

    report["loaded_from_manifest"] = True
    report["manifest_path"] = (
        dict(manifest_sources)
        if isinstance(manifest_sources, Mapping)
        else str(Path(manifest_sources).resolve())
    )
    return report


def load_split_manifest(
    manifest_path: str | Path,
    dataset_dir: str | Path | None = None,
    summary_path: str | Path | None = None,
    verify_exists: bool = True,
    required_splits: Sequence[str] = ("train", "val", "test"),
) -> tuple[dict[str, list[SampleRecord]], dict[str, Any]]:
    """Load a combined split manifest CSV (e.g. ``manifest.csv`` or ``verified_dataset.csv``)."""
    manifest_file = Path(manifest_path)
    resolved_root: Path | None = None
    if dataset_dir is not None and Path(dataset_dir).exists():
        try:
            resolved_root = locate_dataset_root(dataset_dir)
        except FileNotFoundError:
            resolved_root = Path(dataset_dir)

    all_records = _read_manifest_records(
        manifest_file=manifest_file,
        dataset_dir=dataset_dir,
        resolved_root=resolved_root,
        verify_exists=verify_exists,
        default_split=None,
    )

    samples_by_split: dict[str, list[SampleRecord]] = {sp: [] for sp in required_splits}
    for rec in all_records:
        if rec.split in samples_by_split:
            samples_by_split[rec.split].append(rec)

    for split_key in required_splits:
        if not samples_by_split[split_key]:
            raise ValueError(
                f"Loaded manifest '{manifest_file}' has 0 samples for required split '{split_key}'."
            )

    report = _build_manifest_report(
        samples_by_split=samples_by_split,
        resolved_root=resolved_root,
        manifest_sources=str(manifest_file),
        summary_path=summary_path,
    )
    return samples_by_split, report


def load_split_manifests(
    split_manifest_paths: Mapping[str, str | Path],
    dataset_dir: str | Path | None = None,
    summary_path: str | Path | None = None,
    verify_exists: bool = True,
    required_splits: Sequence[str] = ("train", "val", "test"),
    expected_counts: Mapping[str, int] | None = None,
) -> tuple[dict[str, list[SampleRecord]], dict[str, Any]]:
    """Load separate per-split manifest CSVs (e.g. ``train_20k.csv``, ``val_4k.csv``, ``test_full.csv``)."""
    resolved_root: Path | None = None
    if dataset_dir is not None and Path(dataset_dir).exists():
        try:
            resolved_root = locate_dataset_root(dataset_dir)
        except FileNotFoundError:
            resolved_root = Path(dataset_dir)

    samples_by_split: dict[str, list[SampleRecord]] = {}
    resolved_sources: dict[str, str] = {}
    for split_key in required_splits:
        if split_key not in split_manifest_paths or not split_manifest_paths[split_key]:
            raise ValueError(
                f"Missing manifest path for required split '{split_key}' in split_manifests."
            )
        manifest_file = Path(split_manifest_paths[split_key])
        records = _read_manifest_records(
            manifest_file=manifest_file,
            dataset_dir=dataset_dir,
            resolved_root=resolved_root,
            verify_exists=verify_exists,
            default_split=split_key,
        )
        if not records:
            raise ValueError(f"Split manifest '{manifest_file}' contains 0 records for '{split_key}'.")
        samples_by_split[split_key] = records
        resolved_sources[split_key] = str(manifest_file.resolve())

    if expected_counts:
        for split_key, expected_n in expected_counts.items():
            if split_key in samples_by_split and len(samples_by_split[split_key]) != int(expected_n):
                raise ValueError(
                    f"Split '{split_key}' count mismatch: expected {int(expected_n)} records from "
                    f"manifest '{resolved_sources[split_key]}', got {len(samples_by_split[split_key])}."
                )

    report = _build_manifest_report(
        samples_by_split=samples_by_split,
        resolved_root=resolved_root,
        manifest_sources=resolved_sources,
        summary_path=summary_path,
    )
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
