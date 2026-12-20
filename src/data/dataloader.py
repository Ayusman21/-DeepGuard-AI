"""PyTorch DataLoader factory for DeepGuard-AI (CPU, CUDA, Windows, and Google Colab)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping

import torch
from torch.utils.data import DataLoader

from src.data.dataset import DeepfakeImageDataset, scan_dataset_splits
from src.data.transforms import get_eval_transforms, get_train_transforms
from src.utils.config import load_config
from src.utils.device import resolve_dataloader_kwargs, resolve_dataset_dir, resolve_device
from src.utils.logger import get_logger
from src.utils.seed import create_dataloader_generator, seed_worker, set_seed


@dataclass
class DataLoadersBundle:
    """Container holding train/val/test DataLoaders, datasets, and inspection report."""

    train: DataLoader[Any]
    val: DataLoader[Any]
    test: DataLoader[Any]
    datasets: dict[str, DeepfakeImageDataset]
    report: dict[str, Any]
    device: torch.device

    def __getitem__(self, key: str) -> DataLoader[Any]:
        mapping = {"train": self.train, "val": self.val, "test": self.test}
        if key not in mapping:
            raise KeyError(f"Unknown split '{key}'. Expected one of {list(mapping.keys())}.")
        return mapping[key]

    def __iter__(self) -> Iterator[str]:
        return iter(("train", "val", "test"))

    def keys(self) -> tuple[str, ...]:
        return ("train", "val", "test")


def build_datasets(
    config: Mapping[str, Any] | None = None,
    config_path: str | Path = "configs/default.yaml",
    override_path: str | Path | None = None,
    data_dir: str | Path | None = None,
    verify_images: bool | None = None,
    check_exact_duplicates: bool | None = None,
    deduplicate_across_splits: bool | None = None,
    seed: int | None = None,
    return_metadata: bool = False,
) -> tuple[dict[str, DeepfakeImageDataset], dict[str, Any], dict[str, Any]]:
    """Build train, val, and test ``DeepfakeImageDataset`` objects with split verification."""
    resolved_cfg = (
        dict(config)
        if config is not None
        else load_config(config_path=config_path, override_path=override_path)
    )
    dataset_root = resolve_dataset_dir(resolved_cfg, explicit_dir=data_dir)

    project_cfg = resolved_cfg.get("project", {})
    data_cfg = resolved_cfg.get("data", {})
    aug_cfg = resolved_cfg.get("augmentation", {})
    resolved_seed = int(project_cfg.get("seed", 42) if seed is None else seed)
    image_size = int(data_cfg.get("image_size", 224))
    mean = tuple(data_cfg.get("mean", (0.485, 0.456, 0.406)))
    std = tuple(data_cfg.get("std", (0.229, 0.224, 0.225)))

    do_verify = (
        bool(data_cfg.get("scan_corrupted", True))
        if verify_images is None
        else bool(verify_images)
    )
    do_hashes = (
        bool(data_cfg.get("check_exact_duplicates", True))
        if check_exact_duplicates is None
        else bool(check_exact_duplicates)
    )
    do_dedup = (
        bool(data_cfg.get("deduplicate_across_splits", True))
        if deduplicate_across_splits is None
        else bool(deduplicate_across_splits)
    )

    samples_by_split, report = scan_dataset_splits(
        dataset_dir=dataset_root,
        split_dir_names=data_cfg.get("split_dirs"),
        required_splits=("train", "val", "test"),
        verify_images=do_verify,
        compute_hashes=do_hashes,
        group_regex=data_cfg.get("group_id_regex"),
        deduplicate_across_splits=do_dedup,
    )

    train_transform = get_train_transforms(
        image_size=image_size,
        mean=mean,
        std=std,
        aug_cfg=aug_cfg,
        seed=resolved_seed,
    )
    eval_transform = get_eval_transforms(
        image_size=image_size,
        mean=mean,
        std=std,
    )

    datasets: dict[str, DeepfakeImageDataset] = {
        "train": DeepfakeImageDataset(
            samples=samples_by_split["train"],
            split_name="train",
            transform=train_transform,
            image_size=image_size,
            return_metadata=return_metadata,
        ),
        "val": DeepfakeImageDataset(
            samples=samples_by_split["val"],
            split_name="val",
            transform=eval_transform,
            image_size=image_size,
            return_metadata=return_metadata,
        ),
        "test": DeepfakeImageDataset(
            samples=samples_by_split["test"],
            split_name="test",
            transform=eval_transform,
            image_size=image_size,
            return_metadata=return_metadata,
        ),
    }

    return datasets, report, resolved_cfg


def build_dataloaders(
    config: Mapping[str, Any] | None = None,
    config_path: str | Path = "configs/default.yaml",
    override_path: str | Path | None = None,
    data_dir: str | Path | None = None,
    batch_size: int | None = None,
    eval_batch_size: int | None = None,
    num_workers: int | None = None,
    pin_memory: bool | None = None,
    seed: int | None = None,
    verify_images: bool | None = None,
    check_exact_duplicates: bool | None = None,
    deduplicate_across_splits: bool | None = None,
    return_metadata: bool = False,
) -> DataLoadersBundle:
    """Create deterministic, CPU/CUDA-compatible train, validation, and test DataLoaders."""
    logger = get_logger("deepguard.data.dataloader")
    datasets, report, resolved_cfg = build_datasets(
        config=config,
        config_path=config_path,
        override_path=override_path,
        data_dir=data_dir,
        verify_images=verify_images,
        check_exact_duplicates=check_exact_duplicates,
        deduplicate_across_splits=deduplicate_across_splits,
        seed=seed,
        return_metadata=return_metadata,
    )

    project_cfg = resolved_cfg.get("project", {})
    compute_cfg = resolved_cfg.get("compute", {})
    train_cfg = resolved_cfg.get("training", {})

    resolved_seed = int(project_cfg.get("seed", 42) if seed is None else seed)
    set_seed(resolved_seed, deterministic=bool(project_cfg.get("deterministic", False)))

    device = resolve_device(str(compute_cfg.get("device", "auto")))
    workers = int(compute_cfg.get("num_workers", 2) if num_workers is None else num_workers)
    req_pin = bool(compute_cfg.get("pin_memory", True) if pin_memory is None else pin_memory)
    loader_hw_kwargs = resolve_dataloader_kwargs(
        device=device,
        num_workers=workers,
        pin_memory=req_pin,
    )

    train_bs = int(train_cfg.get("batch_size", 32) if batch_size is None else batch_size)
    eval_bs = int(train_cfg.get("eval_batch_size", train_bs) if eval_batch_size is None else eval_batch_size)
    drop_last = bool(train_cfg.get("drop_last", False))

    generator = create_dataloader_generator(resolved_seed)
    worker_init = seed_worker if loader_hw_kwargs["num_workers"] > 0 else None

    train_loader = DataLoader(
        datasets["train"],
        batch_size=train_bs,
        shuffle=True,
        drop_last=drop_last,
        worker_init_fn=worker_init,
        generator=generator,
        **loader_hw_kwargs,
    )
    val_loader = DataLoader(
        datasets["val"],
        batch_size=eval_bs,
        shuffle=False,
        drop_last=False,
        worker_init_fn=worker_init,
        **loader_hw_kwargs,
    )
    test_loader = DataLoader(
        datasets["test"],
        batch_size=eval_bs,
        shuffle=False,
        drop_last=False,
        worker_init_fn=worker_init,
        **loader_hw_kwargs,
    )

    logger.info(
        "Built DataLoaders on %s | train=%d, val=%d, test=%d | batch_size=%d | workers=%d | pin_memory=%s",
        device,
        len(datasets["train"]),
        len(datasets["val"]),
        len(datasets["test"]),
        train_bs,
        loader_hw_kwargs["num_workers"],
        loader_hw_kwargs["pin_memory"],
    )

    return DataLoadersBundle(
        train=train_loader,
        val=val_loader,
        test=test_loader,
        datasets=datasets,
        report=report,
        device=device,
    )
