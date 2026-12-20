"""CLI training entrypoint for DeepGuard-AI (CPU, local GPU, and Google Colab)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

from src.data.dataloader import build_dataloaders
from src.models import build_model
from src.training.trainer import Trainer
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
) -> dict[str, Any]:
    """Build DataLoaders and model, run training, and return summary dictionary."""
    seed = int(config.get("project", {}).get("seed", 42))
    deterministic = bool(config.get("project", {}).get("deterministic", False))
    set_seed(seed, deterministic=deterministic)

    device = resolve_device(str(config.get("compute", {}).get("device", "auto")))
    logger = get_logger("deepguard.train")
    logger.info("Runtime environment: %s", get_device_info())

    loaders = build_dataloaders(config=config, data_dir=data_dir, seed=seed)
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a DeepGuard-AI detection model.")
    parser.add_argument("--config", default="configs/default.yaml", help="Base YAML config path.")
    parser.add_argument(
        "--override",
        nargs="*",
        default=[],
        help="One or more override YAML paths (e.g. configs/xception.yaml configs/colab_drive.yaml).",
    )
    parser.add_argument("--data-dir", default=None, help="Optional dataset root directory override.")
    parser.add_argument("--resume", default=None, help="Optional checkpoint path (.pth) to resume from.")
    parser.add_argument(
        "--set",
        nargs="*",
        default=[],
        help="Dotted config overrides (e.g. training.epochs=10 training.batch_size=16).",
    )
    parser.add_argument("--skip-test", action="store_true", help="Skip final test set evaluation.")
    args = parser.parse_args()

    cfg = load_layered_config(
        base_config=args.config,
        override_configs=args.override,
        cli_overrides=args.set,
    )
    summary = run_training(
        config=cfg,
        data_dir=args.data_dir,
        resume_from=args.resume,
        run_test=not args.skip_test,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
