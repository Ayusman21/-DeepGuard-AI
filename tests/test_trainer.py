"""Unit tests for evaluation metrics, EarlyStopping, Trainer, and checkpoint recovery."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from src.evaluation.metrics import (
    compute_binary_classification_metrics,
    logits_to_predictions,
    logits_to_probabilities,
)
from src.models import XceptionDeepfakeClassifier, build_model
from src.training.train import load_layered_config, run_training
from src.training.trainer import EarlyStopping, Trainer
from src.utils.config import load_config


def _save_synthetic_rgb(path: Path, value: int, size: tuple[int, int] = (224, 224)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(value)
    arr = rng.integers(0, 256, size=(size[1], size[0], 3), dtype=np.uint8)
    Image.fromarray(arr, mode="RGB").save(path, format="PNG")


def _create_synthetic_dataset(root: Path) -> Path:
    for split, n_per_class in (("Train", 4), ("Validation", 2), ("Test", 2)):
        for i in range(n_per_class):
            _save_synthetic_rgb(root / split / "Real" / f"r_{split}_{i}.png", value=10 + i * 3 + len(split))
            _save_synthetic_rgb(root / split / "Fake" / f"f_{split}_{i}.png", value=100 + i * 3 + len(split))
    return root


def test_metrics_computation_and_single_class_edge_case() -> None:
    logits = np.array([[2.0, -2.0], [-2.0, 2.0], [1.0, 0.0], [0.0, 1.0]])
    probs = logits_to_probabilities(logits)
    preds = logits_to_predictions(logits)
    assert probs.shape == (4,)
    assert preds.tolist() == [0, 1, 0, 1]
    assert probs[0] < 0.5 < probs[1]

    metrics = compute_binary_classification_metrics([0, 1, 0, 1], probs, y_pred=preds)
    assert metrics["accuracy"] == 1.0
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["f1"] == 1.0
    assert metrics["roc_auc"] == 1.0
    assert metrics["confusion_matrix"] == [[2, 0], [0, 2]]

    single_class = compute_binary_classification_metrics([0, 0, 0], [0.1, 0.2, 0.8])
    assert single_class["roc_auc"] is None
    assert single_class["tn"] == 2
    assert single_class["fp"] == 1


def test_early_stopping_modes_and_state_dict() -> None:
    es_max = EarlyStopping(patience=2, min_delta=0.01, mode="max")
    assert es_max.step(0.70) is True
    assert es_max.step(0.705) is False
    assert es_max.should_stop is False
    assert es_max.step(0.705) is False
    assert es_max.should_stop is True

    restored = EarlyStopping(patience=2, min_delta=0.01, mode="max")
    restored.load_state_dict(es_max.state_dict())
    assert restored.best_score == pytest.approx(0.70)
    assert restored.counter == 2
    assert restored.should_stop is True

    es_min = EarlyStopping(patience=2, min_delta=0.01, mode="min")
    assert es_min.step(0.50) is True
    assert es_min.step(0.45) is True
    assert es_min.should_stop is False


def test_trainer_fit_and_checkpoint_resume_on_synthetic_data(tmp_path) -> None:
    dataset_root = _create_synthetic_dataset(tmp_path / "synth_ds")
    ckpt_dir = tmp_path / "checkpoints"
    res_dir = tmp_path / "results"
    log_dir = tmp_path / "logs"

    cfg_1 = load_layered_config(
        "configs/default.yaml",
        override_configs=["configs/xception.yaml"],
        cli_overrides=[
            f"paths.dataset_dir={dataset_root.as_posix()}",
            f"paths.checkpoint_dir={ckpt_dir.as_posix()}",
            f"paths.results_dir={res_dir.as_posix()}",
            f"paths.logs_dir={log_dir.as_posix()}",
            "compute.device=cpu",
            "compute.amp=false",
            "compute.num_workers=0",
            "model.pretrained=false",
            "training.epochs=1",
            "training.batch_size=4",
            "training.eval_batch_size=4",
            "training.freeze_backbone_epochs=1",
        ],
    )

    summary_1 = run_training(cfg_1, run_test=False)
    assert summary_1["epochs_completed"] == 1
    assert (ckpt_dir / "best.pth").exists()
    assert (ckpt_dir / "last.pth").exists()
    assert (res_dir / "history.csv").exists()
    assert (res_dir / "training_curves.png").exists()

    # Resume from last.pth for epoch 2 and run test evaluation
    cfg_2 = load_layered_config(
        "configs/default.yaml",
        override_configs=["configs/xception.yaml"],
        cli_overrides=[
            f"paths.dataset_dir={dataset_root.as_posix()}",
            f"paths.checkpoint_dir={ckpt_dir.as_posix()}",
            f"paths.results_dir={res_dir.as_posix()}",
            f"paths.logs_dir={log_dir.as_posix()}",
            "compute.device=cpu",
            "compute.amp=false",
            "compute.num_workers=0",
            "model.pretrained=false",
            "training.epochs=2",
            "training.batch_size=4",
            "training.eval_batch_size=4",
            "training.freeze_backbone_epochs=1",
        ],
    )

    summary_2 = run_training(cfg_2, resume_from=ckpt_dir / "last.pth", run_test=True)
    assert summary_2["epochs_completed"] == 2
    assert summary_2["test_metrics"] is not None
    assert "avg_ms_per_sample" in summary_2["test_metrics"]
    assert (res_dir / "test_metrics.json").exists()
    assert (res_dir / "test_confusion_matrix.png").exists()
    assert (res_dir / "test_roc_curve.png").exists()

    history = json.loads((res_dir / "history.json").read_text(encoding="utf-8"))
    assert [row["epoch"] for row in history] == [1, 2]


def test_trainer_grad_accumulation_tiny_synthetic_loader(tmp_path) -> None:
    cfg = load_layered_config(
        "configs/default.yaml",
        cli_overrides=[
            f"paths.checkpoint_dir={(tmp_path / 'ckpts').as_posix()}",
            f"paths.results_dir={(tmp_path / 'res').as_posix()}",
            f"paths.logs_dir={(tmp_path / 'logs').as_posix()}",
            "compute.device=cpu",
            "compute.amp=true",
            "training.epochs=1",
            "training.grad_accum_steps=2",
        ],
    )
    model = XceptionDeepfakeClassifier(pretrained=False)
    trainer = Trainer(model=model, config=cfg)
    assert trainer.use_amp is False

    x = torch.randn(6, 3, 224, 224)
    y = torch.tensor([0, 1, 0, 1, 0, 1], dtype=torch.long)
    ds = torch.utils.data.TensorDataset(x, y)
    loader = torch.utils.data.DataLoader(ds, batch_size=2, shuffle=False)

    result = trainer.fit(train_loader=loader, val_loader=loader, test_loader=loader)
    assert result.epochs_completed == 1
    assert result.test_metrics is not None


def test_trainer_backbone_freeze_and_unfreeze_updates_weights(tmp_path) -> None:
    cfg = load_layered_config(
        "configs/default.yaml",
        override_configs=["configs/xception.yaml"],
        cli_overrides=[
            f"paths.checkpoint_dir={(tmp_path / 'ckpts').as_posix()}",
            f"paths.results_dir={(tmp_path / 'res').as_posix()}",
            f"paths.logs_dir={(tmp_path / 'logs').as_posix()}",
            "compute.device=cpu",
            "compute.amp=false",
            "model.pretrained=false",
            "model.freeze_backbone=true",
            "training.epochs=2",
            "training.freeze_backbone_epochs=1",
        ],
    )
    model = build_model(cfg)
    trainer = Trainer(model=model, config=cfg)

    first_backbone_param = next(model.backbone.parameters())
    initial_snapshot = first_backbone_param.detach().clone()

    x = torch.randn(4, 3, 224, 224)
    y = torch.tensor([0, 1, 0, 1], dtype=torch.long)
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x, y), batch_size=2)

    # Epoch 1: backbone stays frozen
    trainer.train_one_epoch(loader, epoch=1)
    assert first_backbone_param.requires_grad is False
    assert torch.equal(first_backbone_param.detach(), initial_snapshot)

    # Epoch 2: backbone unfreezes and optimizer updates tracked backbone parameters
    trainer.train_one_epoch(loader, epoch=2)
    assert first_backbone_param.requires_grad is True
    assert not torch.equal(first_backbone_param.detach(), initial_snapshot)


def test_xception_notebook_is_valid_nbformat() -> None:
    nb_path = Path("notebooks/02_xception_training.ipynb")
    assert nb_path.exists()
    data = json.loads(nb_path.read_text(encoding="utf-8"))
    assert data["nbformat"] == 4
    assert len(data["cells"]) >= 5
