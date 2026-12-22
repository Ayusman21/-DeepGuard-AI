"""CLI training and standalone checkpoint evaluation entrypoint for DeepGuard-AI."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from src.data.dataloader import build_dataloaders
from src.evaluation.metrics import plot_confusion_matrix, plot_roc_curve
from src.models import build_model
from src.training.trainer import Trainer, load_trusted_checkpoint
from src.utils.config import apply_cli_overrides, deep_merge, load_config
from src.utils.device import get_device_info, resolve_device
from src.utils.logger import get_logger
from src.utils.seed import set_seed


def load_layered_config(
    base_config: str | Path,
    override_configs: Sequence[str | Path] | None = None,
    cli_overrides: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Load base YAML config and merge one or more override files plus CLI key=value pairs."""
    cfg = load_config(base_config)
    for override_path in override_configs or ():
        extra = load_config(override_path)
        cfg = deep_merge(cfg, extra)
    return apply_cli_overrides(cfg, cli_overrides)


def run_training(
    config: dict[str, Any],
    data_dir: str | Path | None = None,
    resume_from: str | Path | None = None,
    run_test: bool = True,
    manifest_path: str | Path | None = None,
    split_manifests: Mapping[str, str | Path] | None = None,
    use_saved_manifest: bool | None = None,
    save_manifest: bool | None = None,
    require_manifest: bool | None = None,
) -> dict[str, Any]:
    """Build DataLoaders and model, run training, and return summary dictionary."""
    seed = int(config.get("project", {}).get("seed", 42))
    deterministic = bool(config.get("project", {}).get("deterministic", False))
    set_seed(seed, deterministic=deterministic)

    device = resolve_device(str(config.get("compute", {}).get("device", "auto")))
    logger = get_logger("deepguard.train")
    logger.info("Runtime environment: %s", get_device_info())

    loaders = build_dataloaders(
        config=config,
        data_dir=data_dir,
        seed=seed,
        manifest_path=manifest_path,
        split_manifests=split_manifests,
        use_saved_manifest=use_saved_manifest,
        save_manifest=save_manifest,
        require_manifest=require_manifest,
    )
    model = build_model(config)
    if hasattr(model, "count_parameters"):
        logger.info("Model parameter counts: %s", model.count_parameters())

    trainer = Trainer(model=model, config=config, device=device)
    result = trainer.fit(
        train_loader=loaders.train,
        val_loader=loaders.val,
        test_loader=loaders.test if run_test else None,
        resume_from=resume_from,
    )

    return {
        "epochs_completed": result.epochs_completed,
        "stopped_early": result.stopped_early,
        "best_metric": result.best_metric,
        "best_checkpoint_path": str(result.best_checkpoint_path) if result.best_checkpoint_path else None,
        "last_checkpoint_path": str(result.last_checkpoint_path),
        "test_metrics": result.test_metrics,
    }


def evaluate_saved_checkpoint(
    config: dict[str, Any],
    checkpoint_path: str | Path,
    data_dir: str | Path | None = None,
    manifest_path: str | Path | None = None,
    split_manifests: Mapping[str, str | Path] | None = None,
    use_saved_manifest: bool | None = None,
    require_manifest: bool | None = None,
    split: str = "test",
) -> dict[str, Any]:
    """Evaluate a finalized checkpoint on a held-out split independently of training."""
    if split not in {"val", "test"}:
        raise ValueError(f"split must be 'val' or 'test', got '{split}'")

    seed = int(config.get("project", {}).get("seed", 42))
    set_seed(seed, deterministic=bool(config.get("project", {}).get("deterministic", False)))
    device = resolve_device(str(config.get("compute", {}).get("device", "auto")))
    logger = get_logger("deepguard.eval")

    loaders = build_dataloaders(
        config=config,
        data_dir=data_dir,
        seed=seed,
        manifest_path=manifest_path,
        split_manifests=split_manifests,
        use_saved_manifest=use_saved_manifest,
        save_manifest=False,
        require_manifest=require_manifest,
    )

    eval_cfg = dict(config)
    eval_model_cfg = dict(eval_cfg.get("model", {}))
    eval_model_cfg["pretrained"] = False
    eval_cfg["model"] = eval_model_cfg
    model = build_model(eval_cfg)

    checkpoint = load_trusted_checkpoint(checkpoint_path, map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"])

    trainer = Trainer(model=model, config=config, device=device)
    target_loader = loaders.test if split == "test" else loaders.val
    metrics, y_true, y_prob = trainer.evaluate(target_loader, measure_latency=True)

    results_dir = Path(config.get("paths", {}).get("results_dir", "experiments/results"))
    results_dir.mkdir(parents=True, exist_ok=True)
    prefix = "test" if split == "test" else "val"
    metrics_file = results_dir / f"{prefix}_metrics.json"
    with metrics_file.open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
    plot_confusion_matrix(
        metrics["confusion_matrix"],
        results_dir / f"{prefix}_confusion_matrix.png",
        title=f"{prefix.capitalize()} Confusion Matrix",
    )
    plot_roc_curve(
        y_true,
        y_prob,
        results_dir / f"{prefix}_roc_curve.png",
        roc_auc=metrics["roc_auc"],
        title=f"{prefix.capitalize()} ROC Curve",
    )
    logger.info("Evaluated checkpoint '%s' on %s split -> %s", checkpoint_path, split, metrics_file)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train or evaluate a DeepGuard-AI detection model.")
    parser.add_argument("--config", default="configs/default.yaml", help="Base YAML config path.")
    parser.add_argument(
        "--override",
        nargs="*",
        default=[],
        help="One or more override YAML paths (e.g. configs/colab_drive.yaml configs/xception_regularized.yaml).",
    )
    parser.add_argument("--data-dir", default=None, help="Optional dataset root directory override.")
    parser.add_argument("--manifest", default=None, help="Optional saved manifest CSV path.")
    parser.add_argument(
        "--reuse-manifest",
        action="store_true",
        default=None,
        help="Reuse existing saved manifest CSV without rescanning dataset folders.",
    )
    parser.add_argument(
        "--save-manifest",
        action="store_true",
        default=None,
        help="Save scanned dataset manifest CSV for subsequent recovery runs.",
    )
    parser.add_argument(
        "--require-manifest",
        action="store_true",
        default=None,
        help="Fail loudly instead of falling back to full dataset scanning if manifest is missing.",
    )
    parser.add_argument("--resume", default=None, help="Optional checkpoint path (.pth) to resume from.")
    parser.add_argument(
        "--set",
        nargs="*",
        default=[],
        help="Dotted config overrides (e.g. training.epochs=6 training.batch_size=16).",
    )
    parser.add_argument("--skip-test", action="store_true", help="Skip final test set evaluation during training.")
    parser.add_argument(
        "--eval-only",
        default=None,
        help="Path to finalized checkpoint (.pth) for standalone held-out test evaluation.",
    )
    args = parser.parse_args()

    cfg = load_layered_config(
        base_config=args.config,
        override_configs=args.override,
        cli_overrides=args.set,
    )
    if args.eval_only:
        summary = evaluate_saved_checkpoint(
            config=cfg,
            checkpoint_path=args.eval_only,
            data_dir=args.data_dir,
            manifest_path=args.manifest,
            use_saved_manifest=args.reuse_manifest,
            require_manifest=args.require_manifest,
            split="test",
        )
    else:
        summary = run_training(
            config=cfg,
            data_dir=args.data_dir,
            resume_from=args.resume,
            run_test=not args.skip_test,
            manifest_path=args.manifest,
            use_saved_manifest=args.reuse_manifest,
            save_manifest=args.save_manifest,
            require_manifest=args.require_manifest,
        )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
