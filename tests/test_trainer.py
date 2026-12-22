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
from src.training.train import evaluate_saved_checkpoint, load_layered_config, run_training
from src.training.trainer import (
    EarlyStopping,
    Trainer,
    load_model_weights_safe,
    load_trusted_checkpoint,
)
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


def test_xception_regularized_config_preserves_baseline_and_sets_params() -> None:
    baseline_cfg = load_layered_config("configs/default.yaml", override_configs=["configs/xception.yaml"])
    assert baseline_cfg["model"]["dropout"] == pytest.approx(0.3)
    assert baseline_cfg["training"]["learning_rate"] == pytest.approx(0.0002)
    assert baseline_cfg["training"]["epochs"] == 15
    assert baseline_cfg["data"]["image_size"] == 224

    reg_cfg = load_layered_config(
        "configs/default.yaml",
        override_configs=["configs/colab_drive.yaml", "configs/xception_regularized.yaml"],
    )
    assert reg_cfg["project"]["seed"] == 42
    assert reg_cfg["model"]["backbone_name"] == "xception41"
    assert reg_cfg["model"]["dropout"] == pytest.approx(0.4)
    assert reg_cfg["training"]["learning_rate"] == pytest.approx(0.00002)
    assert reg_cfg["training"]["weight_decay"] == pytest.approx(0.0005)
    assert reg_cfg["training"]["epochs"] == 6
    assert reg_cfg["training"]["batch_size"] == 16
    assert reg_cfg["training"]["eval_batch_size"] == 32
    assert reg_cfg["training"]["grad_accum_steps"] == 2
    assert reg_cfg["training"]["early_stopping_patience"] == 2
    assert reg_cfg["training"]["early_stopping_min_delta"] == pytest.approx(0.001)
    assert reg_cfg["training"]["monitor_metric"] == "val_loss"
    assert reg_cfg["training"]["monitor_mode"] == "min"
    assert reg_cfg["data"]["image_size"] == 299
    assert reg_cfg["data"]["mean"] == [0.5, 0.5, 0.5]
    assert reg_cfg["data"]["std"] == [0.5, 0.5, 0.5]
    assert reg_cfg["data"]["reuse_manifest"] is True
    assert reg_cfg["augmentation"] == baseline_cfg["augmentation"]
    assert "xception_regularized" in reg_cfg["paths"]["checkpoint_dir"]


def test_requirements_colab_is_portable() -> None:
    req_path = Path("requirements-colab.txt")
    assert req_path.is_file()
    lines = [
        line.strip().lower()
        for line in req_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    joined = "\n".join(lines)
    for forbidden in ("pywinpty", "send2trash", "torch==", "torchvision==", "torchaudio==", "nvidia-"):
        assert forbidden not in joined
    for required in ("timm", "albumentations", "grad-cam", "kagglehub", "safetensors", "pyyaml"):
        assert required in joined


def test_trusted_checkpoint_recovery_cross_device_and_safe_weights(tmp_path) -> None:
    cfg = load_layered_config(
        "configs/default.yaml",
        override_configs=["configs/xception_regularized.yaml"],
        cli_overrides=[
            f"paths.checkpoint_dir={(tmp_path / 'ckpts').as_posix()}",
            f"paths.results_dir={(tmp_path / 'res').as_posix()}",
            f"paths.logs_dir={(tmp_path / 'logs').as_posix()}",
            "compute.device=cpu",
            "compute.amp=false",
            "model.pretrained=false",
            "training.epochs=2",
        ],
    )
    model = build_model(cfg)
    trainer = Trainer(model=model, config=cfg)

    x = torch.randn(4, 3, 299, 299)
    y = torch.tensor([0, 1, 0, 1], dtype=torch.long)
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x, y), batch_size=2)
    trainer.train_one_epoch(loader, epoch=1)
    trainer.early_stopping.step(0.5)

    ckpt_path = trainer.save_checkpoint(tmp_path / "ckpts" / "last.pth", epoch=1)
    loaded = load_trusted_checkpoint(ckpt_path, map_location="cpu")
    assert loaded["epoch"] == 1
    assert isinstance(loaded["rng_states"]["torch_cpu"], torch.Tensor)

    # Simulate loading onto a fresh trainer with empty scaler dict/simulated extra CUDA RNG state
    loaded["scaler_state_dict"] = {}
    loaded["rng_states"]["torch_cuda"] = [torch.get_rng_state().clone()]
    torch.save(loaded, ckpt_path)

    resumed_trainer = Trainer(model=build_model(cfg), config=cfg)
    next_epoch = resumed_trainer.load_checkpoint(ckpt_path)
    assert next_epoch == 2

    # Verify load_model_weights_safe on both full checkpoint and weights_only state_dict
    fresh_model = build_model(cfg)
    load_model_weights_safe(fresh_model, ckpt_path, device="cpu")
    weights_only_path = tmp_path / "weights_only.pt"
    torch.save(fresh_model.state_dict(), weights_only_path)
    load_model_weights_safe(build_model(cfg), weights_only_path, device="cpu")

    # Verify corrupt checkpoint fails explicitly
    bad_ckpt = tmp_path / "bad.pth"
    torch.save({"unexpected": 123}, bad_ckpt)
    with pytest.raises(ValueError, match="model_state_dict"):
        load_trusted_checkpoint(bad_ckpt)


def test_regularized_run_training_saves_and_reuses_manifest_on_cpu(tmp_path) -> None:
    ds_root = tmp_path / "synth_299"
    for split, n_per_class in (("Train", 4), ("Validation", 2), ("Test", 2)):
        for i in range(n_per_class):
            _save_synthetic_rgb(ds_root / split / "Real" / f"r_{split}_{i}.png", value=20 + i + len(split), size=(256, 256))
            _save_synthetic_rgb(ds_root / split / "Fake" / f"f_{split}_{i}.png", value=120 + i + len(split), size=(256, 256))

    manifest_path = tmp_path / "manifests" / "manifest.csv"
    summary_path = tmp_path / "manifests" / "manifest_summary.json"
    ckpt_dir = tmp_path / "ckpts"
    res_dir = tmp_path / "res"
    log_dir = tmp_path / "logs"

    cfg = load_layered_config(
        "configs/default.yaml",
        override_configs=["configs/xception_regularized.yaml"],
        cli_overrides=[
            f"paths.dataset_dir={ds_root.as_posix()}",
            f"paths.manifest_path={manifest_path.as_posix()}",
            f"paths.manifest_summary_path={summary_path.as_posix()}",
            f"paths.checkpoint_dir={ckpt_dir.as_posix()}",
            f"paths.results_dir={res_dir.as_posix()}",
            f"paths.logs_dir={log_dir.as_posix()}",
            "compute.device=cpu",
            "compute.amp=false",
            "compute.num_workers=0",
            "model.pretrained=false",
            "training.epochs=1",
            "training.batch_size=2",
            "training.eval_batch_size=2",
        ],
    )
    out = run_training(cfg, run_test=True)
    assert out["epochs_completed"] == 1
    assert manifest_path.is_file()
    assert (ckpt_dir / "best.pth").is_file()
    assert (ckpt_dir / "last.pth").is_file()
    assert (res_dir / "test_metrics.json").is_file()


def test_separate_training_and_final_heldout_test_evaluation(tmp_path) -> None:
    ds_root = _create_synthetic_dataset(tmp_path / "synth_sep")
    manifests_dir = tmp_path / "drive_manifests"
    manifests_dir.mkdir(parents=True, exist_ok=True)
    (manifests_dir / "train_20k.csv").write_text(
        "\n".join(
            ["filepath,label"]
            + [f"Train/Real/r_Train_{i}.png,0" for i in range(4)]
            + [f"Train/Fake/f_Train_{i}.png,1" for i in range(4)]
        ),
        encoding="utf-8",
    )
    (manifests_dir / "val_4k.csv").write_text(
        "\n".join(
            ["filepath,label"]
            + [f"Validation/Real/r_Validation_{i}.png,0" for i in range(2)]
            + [f"Validation/Fake/f_Validation_{i}.png,1" for i in range(2)]
        ),
        encoding="utf-8",
    )
    (manifests_dir / "test_full.csv").write_text(
        "\n".join(
            ["filepath,label"]
            + [f"Test/Real/r_Test_{i}.png,0" for i in range(2)]
            + [f"Test/Fake/f_Test_{i}.png,1" for i in range(2)]
        ),
        encoding="utf-8",
    )

    ckpt_dir = tmp_path / "ckpts_reg"
    res_dir = tmp_path / "res_reg"
    log_dir = tmp_path / "logs_reg"

    cfg = load_layered_config(
        "configs/default.yaml",
        override_configs=["configs/colab_drive.yaml", "configs/xception_regularized.yaml"],
        cli_overrides=[
            f"paths.dataset_dir={ds_root.as_posix()}",
            f"paths.split_manifests.train={(manifests_dir / 'train_20k.csv').as_posix()}",
            f"paths.split_manifests.val={(manifests_dir / 'val_4k.csv').as_posix()}",
            f"paths.split_manifests.test={(manifests_dir / 'test_full.csv').as_posix()}",
            f"paths.checkpoint_dir={ckpt_dir.as_posix()}",
            f"paths.results_dir={res_dir.as_posix()}",
            f"paths.logs_dir={log_dir.as_posix()}",
            "data.require_manifest=true",
            "data.expected_split_counts={train: 8, val: 4, test: 4}",
            "compute.device=cpu",
            "compute.amp=false",
            "compute.num_workers=0",
            "model.pretrained=false",
            "training.epochs=1",
            "training.batch_size=4",
            "training.eval_batch_size=4",
        ],
    )

    train_summary = run_training(cfg, run_test=False, require_manifest=True)
    assert train_summary["test_metrics"] is None
    assert not (res_dir / "test_metrics.json").exists()
    assert (ckpt_dir / "best.pth").is_file()

    # Final held-out evaluation runs separately using best.pth
    test_metrics = evaluate_saved_checkpoint(
        config=cfg,
        checkpoint_path=ckpt_dir / "best.pth",
        require_manifest=True,
        split="test",
    )
    assert test_metrics["num_samples"] == 4
    assert (res_dir / "test_metrics.json").is_file()
    assert (res_dir / "test_confusion_matrix.png").is_file()
    assert (res_dir / "test_roc_curve.png").is_file()
