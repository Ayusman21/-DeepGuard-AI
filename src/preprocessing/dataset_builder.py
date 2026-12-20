"""Dataset manifest builder with group-aware splitting and cross-split leakage deduplication."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold, StratifiedShuffleSplit

from src.preprocessing.dataset_explorer import (
    IMAGE_EXTENSIONS,
    compute_dhash,
    compute_sha256,
    extract_group_hint,
    infer_label_from_path,
    infer_split_from_path,
)
from src.preprocessing.face_extraction import FaceExtractor
from src.utils.config import load_config
from src.utils.logger import get_logger


def _stratified_three_way_split(
    labels: np.ndarray,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> np.ndarray:
    """Assign 'train', 'val', and 'test' splits while preserving class proportions."""
    n_samples = len(labels)
    splits = np.array(["train"] * n_samples, dtype=object)
    holdout_ratio = val_ratio + test_ratio
    if holdout_ratio <= 0 or holdout_ratio >= 1.0:
        raise ValueError("val_ratio + test_ratio must be strictly between 0 and 1")

    sss_holdout = StratifiedShuffleSplit(n_splits=1, test_size=holdout_ratio, random_state=seed)
    train_idx, holdout_idx = next(sss_holdout.split(np.zeros(n_samples), labels))

    if val_ratio > 0 and test_ratio > 0 and len(holdout_idx) >= 2:
        rel_test = test_ratio / holdout_ratio
        holdout_labels = labels[holdout_idx]
        sss_val_test = StratifiedShuffleSplit(n_splits=1, test_size=rel_test, random_state=seed)
        val_rel, test_rel = next(sss_val_test.split(np.zeros(len(holdout_idx)), holdout_labels))
        splits[holdout_idx[val_rel]] = "val"
        splits[holdout_idx[test_rel]] = "test"
    elif val_ratio > 0:
        splits[holdout_idx] = "val"
    else:
        splits[holdout_idx] = "test"

    del train_idx
    return splits


def _group_aware_three_way_split(
    labels: np.ndarray,
    groups: np.ndarray,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> np.ndarray:
    """Partition samples into train/val/test without splitting any group across sets."""
    unique_groups = np.unique(groups)
    if len(unique_groups) < 3:
        raise ValueError("At least 3 distinct groups are required for 3-way group-aware splitting.")

    splits = np.array(["train"] * len(labels), dtype=object)
    holdout_ratio = val_ratio + test_ratio
    if holdout_ratio <= 0 or holdout_ratio >= 1.0:
        raise ValueError("val_ratio + test_ratio must be strictly between 0 and 1")

    n_splits_holdout = max(2, int(round(1.0 / holdout_ratio)))
    try:
        sgkf = StratifiedGroupKFold(n_splits=n_splits_holdout, shuffle=True, random_state=seed)
        train_idx, holdout_idx = next(sgkf.split(np.zeros(len(labels)), labels, groups))
    except ValueError:
        gss = GroupShuffleSplit(n_splits=1, test_size=holdout_ratio, random_state=seed)
        train_idx, holdout_idx = next(gss.split(np.zeros(len(labels)), labels, groups))

    del train_idx
    holdout_groups = groups[holdout_idx]
    holdout_labels = labels[holdout_idx]

    if val_ratio > 0 and test_ratio > 0 and len(np.unique(holdout_groups)) >= 2:
        rel_test = test_ratio / holdout_ratio
        n_splits_vt = max(2, int(round(1.0 / rel_test)))
        try:
            sgkf_vt = StratifiedGroupKFold(n_splits=n_splits_vt, shuffle=True, random_state=seed)
            val_rel, test_rel = next(
                sgkf_vt.split(np.zeros(len(holdout_idx)), holdout_labels, holdout_groups)
            )
        except ValueError:
            gss_vt = GroupShuffleSplit(n_splits=1, test_size=rel_test, random_state=seed)
            val_rel, test_rel = next(
                gss_vt.split(np.zeros(len(holdout_idx)), holdout_labels, holdout_groups)
            )
        splits[holdout_idx[val_rel]] = "val"
        splits[holdout_idx[test_rel]] = "test"
    elif val_ratio > 0:
        splits[holdout_idx] = "val"
    else:
        splits[holdout_idx] = "test"

    return splits


def deduplicate_splits(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Remove val/test duplicates that match train (or test matching val) by SHA-256 or dHash."""
    if df.empty:
        return df, {"removed_exact": 0, "removed_near": 0}

    priority = {"train": 0, "val": 1, "test": 2}
    ordered = df.assign(_prio=df["split"].map(lambda s: priority.get(s, 3))).sort_values(
        ["_prio", "filepath"]
    )

    seen_sha: dict[str, str] = {}
    seen_dhash: dict[str, str] = {}
    keep_indices: list[Any] = []
    removed_exact = 0
    removed_near = 0

    for idx, row in ordered.iterrows():
        split = str(row["split"])
        sha = row.get("sha256")
        dhash = row.get("dhash")

        if sha and sha in seen_sha and seen_sha[sha] != split:
            removed_exact += 1
            continue
        if dhash and dhash in seen_dhash and seen_dhash[dhash] != split:
            removed_near += 1
            continue

        if sha and sha not in seen_sha:
            seen_sha[sha] = split
        if dhash and dhash not in seen_dhash:
            seen_dhash[dhash] = split
        keep_indices.append(idx)

    cleaned = ordered.loc[keep_indices].drop(columns=["_prio"]).sort_index().reset_index(drop=True)
    return cleaned, {"removed_exact": removed_exact, "removed_near": removed_near}


def build_dataset_manifest(
    dataset_root: str | Path,
    manifest_path: str | Path,
    summary_path: str | Path | None = None,
    source_dataset: str = "deepfake-and-real-images",
    respect_existing_splits: bool = True,
    deduplicate_across_splits: bool = True,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    group_regex: str | None = None,
    compute_hashes: bool = True,
    verify_images: bool = True,
    seed: int = 42,
    processed_face_dir: str | Path | None = None,
    face_extractor: FaceExtractor | None = None,
    target_image_size: int | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Scan dataset images, optionally extract faces, assign leak-safe splits, and save manifest."""
    logger = get_logger("deepguard.dataset_builder")
    root = Path(dataset_root)
    if not root.exists():
        raise FileNotFoundError(f"Dataset root does not exist: {root}")

    image_files = sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not image_files:
        raise ValueError(f"No image files found under {root}")

    records: list[dict[str, Any]] = []
    skipped_unlabeled = 0
    skipped_corrupted = 0
    skipped_no_face = 0

    for idx, img_path in enumerate(image_files):
        rel_parts = img_path.relative_to(root).parts
        label_name, label = infer_label_from_path(rel_parts)
        if label_name is None or label is None:
            skipped_unlabeled += 1
            continue

        split_hint = infer_split_from_path(rel_parts)
        group_id = extract_group_hint(img_path, group_regex=group_regex)
        final_path = img_path
        width: int | None = None
        height: int | None = None
        dhash: str | None = None
        sha256: str | None = None

        if verify_images or compute_hashes or face_extractor is not None:
            try:
                with Image.open(img_path) as img:
                    img.load()
                    rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
                    height, width = rgb.shape[:2]

                if face_extractor is not None and processed_face_dir is not None:
                    result = face_extractor.extract_face(rgb)
                    if result is None:
                        skipped_no_face += 1
                        continue
                    face_rgb = result.image_rgb
                    if target_image_size is not None and target_image_size > 0:
                        face_rgb = cv2.resize(
                            face_rgb,
                            (target_image_size, target_image_size),
                            interpolation=cv2.INTER_AREA,
                        )
                    rel_out = Path(split_hint) / label_name / f"{img_path.stem}_{idx:07d}.png"
                    out_file = Path(processed_face_dir) / rel_out
                    out_file.parent.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(out_file), cv2.cvtColor(face_rgb, cv2.COLOR_RGB2BGR))
                    final_path = out_file
                    height, width = face_rgb.shape[:2]
                    rgb = face_rgb

                if compute_hashes:
                    dhash = compute_dhash(Image.fromarray(rgb))
                    sha256 = compute_sha256(final_path)
            except (UnidentifiedImageError, OSError, ValueError) as exc:
                logger.warning("Skipping unreadable image %s: %s", img_path, exc)
                skipped_corrupted += 1
                continue

        records.append(
            {
                "sample_id": f"{source_dataset}_{idx:07d}",
                "filepath": str(final_path.resolve()),
                "label": int(label),
                "label_name": label_name,
                "split": split_hint,
                "group_id": group_id,
                "source_dataset": source_dataset,
                "width": width,
                "height": height,
                "sha256": sha256,
                "dhash": dhash,
            }
        )

    if not records:
        raise ValueError(f"No valid labeled images were found under {root}")

    df = pd.DataFrame(records)
    existing_splits_present = set(df["split"]).issubset({"train", "val", "test"}) and (
        "train" in set(df["split"])
    )

    group_split_used = False
    split_strategy = "existing_directory_splits"
    limitation_note: str | None = None

    if respect_existing_splits and existing_splits_present:
        if "val" not in set(df["split"]) and val_ratio > 0:
            train_mask = df["split"] == "train"
            train_df = df.loc[train_mask].copy()
            groups_series = train_df["group_id"]
            if groups_series.notna().all() and groups_series.nunique() >= 3:
                sub_splits = _group_aware_three_way_split(
                    train_df["label"].to_numpy(),
                    groups_series.astype(str).to_numpy(),
                    val_ratio=val_ratio / max(1e-6, 1.0 - test_ratio),
                    test_ratio=0.0,
                    seed=seed,
                )
                group_split_used = True
                split_strategy = "existing_test_plus_group_val_split"
            else:
                sss = StratifiedShuffleSplit(
                    n_splits=1, test_size=val_ratio / max(1e-6, 1.0 - test_ratio), random_state=seed
                )
                _, val_rel = next(sss.split(np.zeros(len(train_df)), train_df["label"].to_numpy()))
                sub_splits = np.array(["train"] * len(train_df), dtype=object)
                sub_splits[val_rel] = "val"
                split_strategy = "existing_test_plus_stratified_val_split"
                limitation_note = (
                    "Source-video/identity metadata unavailable; validation split carved via stratified sampling."
                )
            df.loc[train_mask, "split"] = sub_splits
        else:
            if df["group_id"].isna().any():
                limitation_note = (
                    "Pre-existing dataset directory splits were preserved; source-video/identity metadata "
                    "is unavailable, so cross-split identity leakage cannot be guaranteed beyond duplicate hashing."
                )
    else:
        has_all_groups = df["group_id"].notna().all() and df["group_id"].nunique() >= 3
        if has_all_groups:
            df["split"] = _group_aware_three_way_split(
                df["label"].to_numpy(),
                df["group_id"].astype(str).to_numpy(),
                val_ratio=val_ratio,
                test_ratio=test_ratio,
                seed=seed,
            )
            group_split_used = True
            split_strategy = "group_aware_stratified_split"
        else:
            df["split"] = _stratified_three_way_split(
                df["label"].to_numpy(),
                val_ratio=val_ratio,
                test_ratio=test_ratio,
                seed=seed,
            )
            split_strategy = "stratified_random_split"
            limitation_note = (
                "Source-video or subject identity metadata was unavailable; stratified random splitting was used. "
                "Potential identity correlation across splits cannot be excluded without metadata."
            )
            logger.warning(limitation_note)

    dedup_stats = {"removed_exact": 0, "removed_near": 0}
    if deduplicate_across_splits and compute_hashes:
        df, dedup_stats = deduplicate_splits(df)

    out_manifest = Path(manifest_path)
    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_manifest, index=False)

    split_class_counts: dict[str, dict[str, int]] = {}
    for split_name, group_df in df.groupby("split"):
        split_class_counts[str(split_name)] = {
            str(k): int(v) for k, v in Counter(group_df["label_name"]).items()
        }

    summary: dict[str, Any] = {
        "manifest_path": str(out_manifest.resolve()),
        "source_dataset": source_dataset,
        "total_samples": int(len(df)),
        "skipped_unlabeled": skipped_unlabeled,
        "skipped_corrupted": skipped_corrupted,
        "skipped_no_face": skipped_no_face,
        "split_strategy": split_strategy,
        "group_split_used": group_split_used,
        "limitation_note": limitation_note,
        "deduplication": dedup_stats,
        "split_class_counts": split_class_counts,
    }

    if summary_path is not None:
        out_summary = Path(summary_path)
        out_summary.parent.mkdir(parents=True, exist_ok=True)
        with out_summary.open("w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2)

    logger.info("Saved dataset manifest (%d samples) to %s", len(df), out_manifest)
    return df, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build leak-audited dataset manifest CSV.")
    parser.add_argument("--config", default="configs/default.yaml", help="Base config YAML path.")
    parser.add_argument("--override", default=None, help="Optional override YAML path.")
    parser.add_argument("--dataset-dir", default=None, help="Raw or processed dataset directory.")
    parser.add_argument("--extract-faces", action="store_true", help="Run FaceExtractor into processed_dir.")
    parser.add_argument("--no-hashes", action="store_true", help="Skip SHA-256 and dHash checks.")
    args = parser.parse_args()

    cfg = load_config(args.config, args.override)
    data_cfg = cfg["data"]
    prep_cfg = cfg["preprocessing"]
    paths_cfg = cfg["paths"]

    extractor = None
    processed_dir = None
    if args.extract_faces:
        extractor = FaceExtractor(
            backend=prep_cfg["face_detector"],
            crop_mode=prep_cfg["crop_mode"],
            margin=prep_cfg["face_margin"],
            min_face_size=prep_cfg["min_face_size"],
            mtcnn_thresholds=tuple(prep_cfg["mtcnn_thresholds"]),
            yunet_model_path=prep_cfg.get("yunet_model_path"),
        )
        processed_dir = paths_cfg["processed_dir"]

    _, summary = build_dataset_manifest(
        dataset_root=args.dataset_dir or paths_cfg["raw_dir"],
        manifest_path=paths_cfg["manifest_path"],
        summary_path=paths_cfg["manifest_summary_path"],
        source_dataset=data_cfg["dataset_name"],
        respect_existing_splits=data_cfg["respect_existing_splits"],
        deduplicate_across_splits=data_cfg["deduplicate_across_splits"],
        val_ratio=data_cfg["val_ratio"],
        test_ratio=data_cfg["test_ratio"],
        group_regex=data_cfg.get("group_id_regex"),
        compute_hashes=not args.no_hashes,
        seed=cfg["project"]["seed"],
        processed_face_dir=processed_dir,
        face_extractor=extractor,
        target_image_size=data_cfg["image_size"],
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
