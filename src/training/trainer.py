"""Reusable PyTorch Trainer with CPU/CUDA AMP, early stopping, and checkpoint recovery."""

from __future__ import annotations

import json
import math
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import CosineAnnealingLR, LRScheduler, ReduceLROnPlateau, StepLR
from torch.utils.data import DataLoader

from src.evaluation.metrics import (
    compute_binary_classification_metrics,
    logits_to_predictions,
    logits_to_probabilities,
    plot_confusion_matrix,
    plot_roc_curve,
    plot_training_curves,
)
from src.utils.config import save_config
from src.utils.device import is_amp_supported, resolve_device
from src.utils.logger import get_logger


class EarlyStopping:
    """Monitor a validation metric and signal early termination when improvement stalls."""

    def __init__(
        self,
        patience: int = 5,
        min_delta: float = 0.0,
        mode: str = "max",
    ) -> None:
        if patience < 1:
            raise ValueError(f"patience must be >= 1, got {patience}")
        if mode not in {"max", "min"}:
            raise ValueError(f"mode must be 'max' or 'min', got '{mode}'")

        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.mode = mode
        self.best_score: float | None = None
        self.counter: int = 0
        self.should_stop: bool = False

    def step(self, metric_value: float | None) -> bool:
        """Update early stopping state and return True if ``metric_value`` improved."""
        if metric_value is None or (isinstance(metric_value, float) and math.isnan(metric_value)):
            return False

        score = float(metric_value)
        if self.best_score is None:
            self.best_score = score
            self.counter = 0
            return True

        improved = (
            score > self.best_score + self.min_delta
            if self.mode == "max"
            else score < self.best_score - self.min_delta
        )

        if improved:
            self.best_score = score
            self.counter = 0
            return True

        self.counter += 1
        if self.counter >= self.patience:
            self.should_stop = True
        return False

    def state_dict(self) -> dict[str, Any]:
        """Serialize early stopping state for checkpoint recovery."""
        return {
            "patience": self.patience,
            "min_delta": self.min_delta,
            "mode": self.mode,
            "best_score": self.best_score,
            "counter": self.counter,
            "should_stop": self.should_stop,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Restore early stopping state from a checkpoint dictionary."""
        self.patience = int(state.get("patience", self.patience))
        self.min_delta = float(state.get("min_delta", self.min_delta))
        self.mode = str(state.get("mode", self.mode))
        self.best_score = state.get("best_score")
        self.counter = int(state.get("counter", 0))
        self.should_stop = bool(state.get("should_stop", False))


@dataclass
class TrainingResult:
    """Summary returned upon completing ``Trainer.fit``."""

    history: list[dict[str, Any]]
    best_checkpoint_path: Path | None
    last_checkpoint_path: Path
    best_metric: float | None
    epochs_completed: int
    stopped_early: bool
    test_metrics: dict[str, Any] | None = None


def build_optimizer(
    model: nn.Module,
    training_cfg: Mapping[str, Any],
    include_frozen: bool = False,
) -> Optimizer:
    """Create optimizer for model parameters."""
    opt_name = str(training_cfg.get("optimizer", "adamw")).strip().lower()
    lr = float(training_cfg.get("learning_rate", 2e-4))
    weight_decay = float(training_cfg.get("weight_decay", 1e-4))
    params = (
        list(model.parameters())
        if include_frozen
        else [p for p in model.parameters() if p.requires_grad]
    )
    if not params:
        params = list(model.parameters())

    if opt_name == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    if opt_name == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
    if opt_name == "sgd":
        momentum = float(training_cfg.get("momentum", 0.9))
        return torch.optim.SGD(params, lr=lr, momentum=momentum, weight_decay=weight_decay)
    raise ValueError(f"Unsupported optimizer '{opt_name}'.")


def build_scheduler(
    optimizer: Optimizer,
    training_cfg: Mapping[str, Any],
    epochs: int,
) -> LRScheduler | ReduceLROnPlateau | None:
    """Create learning rate scheduler."""
    sched_name = str(training_cfg.get("scheduler", "cosine")).strip().lower()
    min_lr = float(training_cfg.get("min_lr", 1e-6))
    mode = str(training_cfg.get("monitor_mode", "max"))

    if sched_name in {"none", "null", ""}:
        return None
    if sched_name == "cosine":
        return CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=min_lr)
    if sched_name == "plateau":
        return ReduceLROnPlateau(optimizer, mode=mode, factor=0.5, patience=2, min_lr=min_lr)
    if sched_name == "step":
        step_size = max(1, int(training_cfg.get("lr_step_size", 5)))
        return StepLR(optimizer, step_size=step_size, gamma=0.5)
    raise ValueError(f"Unsupported scheduler '{sched_name}'.")


def _unpack_batch(batch: Any) -> tuple[torch.Tensor, torch.Tensor]:
    if isinstance(batch, (tuple, list)) and len(batch) >= 2:
        return batch[0], batch[1]
    if isinstance(batch, Mapping):
        return batch["image"], batch["label"]
    raise TypeError(f"Unsupported batch structure: {type(batch).__name__}")


def _capture_rng_states() -> dict[str, Any]:
    states: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state().detach().cpu(),
    }
    if torch.cuda.is_available():
        states["torch_cuda"] = [s.detach().cpu() for s in torch.cuda.get_rng_state_all()]
    return states


def _to_cpu_uint8_tensor(tensor_like: Any) -> torch.Tensor:
    tensor = torch.as_tensor(tensor_like) if not isinstance(tensor_like, torch.Tensor) else tensor_like
    return tensor.detach().to(device="cpu", dtype=torch.uint8)


def _restore_rng_states(states: Mapping[str, Any] | None) -> None:
    if not states:
        return
    if "python" in states:
        random.setstate(states["python"])
    if "numpy" in states:
        np.random.set_state(states["numpy"])
    if "torch_cpu" in states:
        torch.set_rng_state(_to_cpu_uint8_tensor(states["torch_cpu"]))
    if "torch_cuda" in states and torch.cuda.is_available():
        cuda_states = states["torch_cuda"]
        if isinstance(cuda_states, (list, tuple)) and len(cuda_states) > 0:
            cpu_cuda_states = [_to_cpu_uint8_tensor(s) for s in cuda_states]
            if len(cpu_cuda_states) == torch.cuda.device_count():
                torch.cuda.set_rng_state_all(cpu_cuda_states)
            else:
                torch.cuda.set_rng_state(cpu_cuda_states[0])


def _align_optimizer_state_devices(optimizer: Optimizer, device: torch.device) -> None:
    """Move optimizer state tensors to match parameter devices after CPU checkpoint loading."""
    for state in optimizer.state.values():
        if not isinstance(state, dict):
            continue
        for key, value in list(state.items()):
            if isinstance(value, torch.Tensor):
                # Keep scalar 'step' on CPU unless CUDA device is active and capturable is enabled
                if key == "step" and device.type == "cpu":
                    state[key] = value.cpu()
                elif key != "step":
                    state[key] = value.to(device)


def load_trusted_checkpoint(
    checkpoint_path: str | Path,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Load a trusted DeepGuard-AI training checkpoint safely across CPU/CUDA devices.

    Training resume checkpoints (``last.pth`` / ``best.pth``) store optimizer states,
    scheduler states, config metadata, and NumPy RNG states alongside ``model_state_dict``,
    requiring ``weights_only=False`` for trusted local or Google Drive checkpoints.
    Always loads onto CPU by default first so RNG byte tensors and cross-device mappings
    remain valid across CPU and GPU sessions.
    """
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {ckpt_path}")

    checkpoint = torch.load(ckpt_path, map_location=map_location, weights_only=False)
    if not isinstance(checkpoint, Mapping) or "model_state_dict" not in checkpoint:
        raise ValueError(
            f"Invalid DeepGuard-AI checkpoint format in '{ckpt_path}': missing 'model_state_dict'."
        )
    return dict(checkpoint)


def load_model_weights_safe(
    model: nn.Module,
    weights_path: str | Path,
    device: str | torch.device = "cpu",
) -> None:
    """Load model weights for inference/evaluation, preferring ``weights_only=True`` first."""
    path = Path(weights_path)
    if not path.is_file():
        raise FileNotFoundError(f"Weights file not found: {path}")

    target_device = torch.device(device)
    if path.suffix.lower() == ".safetensors":
        import safetensors.torch

        state_dict = safetensors.torch.load_file(str(path), device="cpu")
        model.load_state_dict(state_dict)
        model.to(target_device)
        return

    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        payload = load_trusted_checkpoint(path, map_location="cpu")

    state_dict = payload["model_state_dict"] if isinstance(payload, Mapping) and "model_state_dict" in payload else payload
    model.load_state_dict(state_dict)
    model.to(target_device)


class Trainer:
    """End-to-end model trainer supporting CPU/CUDA AMP, early stopping, and checkpoint resume."""

    def __init__(
        self,
        model: nn.Module,
        config: Mapping[str, Any],
        device: torch.device | None = None,
        criterion: nn.Module | None = None,
    ) -> None:
        self.config = dict(config)
        self.paths_cfg = dict(self.config.get("paths", {}))
        self.compute_cfg = dict(self.config.get("compute", {}))
        self.training_cfg = dict(self.config.get("training", {}))

        self.device = device or resolve_device(str(self.compute_cfg.get("device", "auto")))
        self.use_amp = is_amp_supported(self.device, bool(self.compute_cfg.get("amp", True)))
        self.model = model.to(self.device)

        label_smoothing = float(self.training_cfg.get("label_smoothing", 0.0))
        self.criterion = criterion or nn.CrossEntropyLoss(label_smoothing=label_smoothing)

        self.epochs = int(self.training_cfg.get("epochs", 15))
        self.grad_accum_steps = max(1, int(self.training_cfg.get("grad_accum_steps", 1)))
        self.grad_clip_norm = float(self.training_cfg.get("grad_clip_norm", 1.0))
        self.freeze_backbone_epochs = int(self.training_cfg.get("freeze_backbone_epochs", 0))
        self.save_best_only = bool(self.training_cfg.get("save_best_only", False))

        self.monitor_metric = str(self.training_cfg.get("monitor_metric", "val_roc_auc"))
        self.monitor_mode = str(self.training_cfg.get("monitor_mode", "max"))

        self.checkpoint_dir = Path(self.paths_cfg.get("checkpoint_dir", "experiments/checkpoints"))
        self.results_dir = Path(self.paths_cfg.get("results_dir", "experiments/results"))
        self.logs_dir = Path(self.paths_cfg.get("logs_dir", "experiments/logs"))
        for directory in (self.checkpoint_dir, self.results_dir, self.logs_dir):
            directory.mkdir(parents=True, exist_ok=True)

        self.logger = get_logger("deepguard.trainer", log_file=self.logs_dir / "training.log")
        self.optimizer = build_optimizer(
            self.model,
            self.training_cfg,
            include_frozen=(self.freeze_backbone_epochs > 0),
        )
        self.scheduler = build_scheduler(self.optimizer, self.training_cfg, epochs=self.epochs)
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

        self.early_stopping = EarlyStopping(
            patience=int(self.training_cfg.get("early_stopping_patience", 5)),
            min_delta=float(self.training_cfg.get("early_stopping_min_delta", 0.0)),
            mode=self.monitor_mode,
        )
        self.history: list[dict[str, Any]] = []

    def train_one_epoch(self, train_loader: DataLoader[Any], epoch: int) -> dict[str, Any]:
        """Run one training epoch with gradient accumulation and optional CUDA AMP."""
        if self.freeze_backbone_epochs > 0 and hasattr(self.model, "set_backbone_trainable"):
            should_train_backbone = epoch > self.freeze_backbone_epochs
            self.model.set_backbone_trainable(should_train_backbone)

        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)

        running_loss = 0.0
        total_samples = 0
        all_targets: list[np.ndarray] = []
        all_probs: list[np.ndarray] = []
        all_preds: list[np.ndarray] = []
        num_batches = len(train_loader)

        for step_idx, batch in enumerate(train_loader):
            images, labels = _unpack_batch(batch)
            images = images.to(self.device, non_blocking=(self.device.type == "cuda"))
            labels = labels.to(self.device, dtype=torch.long, non_blocking=(self.device.type == "cuda"))

            with torch.amp.autocast(device_type=self.device.type, enabled=self.use_amp):
                logits = self.model(images)
                if logits.ndim != 2 or logits.shape[1] != 2:
                    raise ValueError(
                        f"Expected raw model logits of shape (B, 2), got {tuple(logits.shape)}"
                    )
                loss = self.criterion(logits, labels)
                scaled_loss = loss / self.grad_accum_steps

            if self.use_amp:
                self.scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            should_step = ((step_idx + 1) % self.grad_accum_steps == 0) or (
                step_idx + 1 == num_batches
            )
            if should_step:
                if self.grad_clip_norm > 0:
                    if self.use_amp:
                        self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip_norm)

                if self.use_amp:
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    self.optimizer.step()
                self.optimizer.zero_grad(set_to_none=True)

            batch_size = int(labels.size(0))
            running_loss += float(loss.item()) * batch_size
            total_samples += batch_size

            all_targets.append(labels.detach().cpu().numpy())
            all_probs.append(logits_to_probabilities(logits))
            all_preds.append(logits_to_predictions(logits))

        if total_samples == 0:
            raise ValueError("train_loader produced 0 samples.")

        y_true = np.concatenate(all_targets)
        y_prob = np.concatenate(all_probs)
        y_pred = np.concatenate(all_preds)
        metrics = compute_binary_classification_metrics(y_true, y_prob, y_pred=y_pred)
        metrics["loss"] = running_loss / total_samples
        return metrics

    @torch.no_grad()
    def evaluate(
        self,
        loader: DataLoader[Any],
        measure_latency: bool = False,
    ) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
        """Evaluate model on a validation or test DataLoader without gradient tracking."""
        self.model.eval()
        running_loss = 0.0
        total_samples = 0
        all_targets: list[np.ndarray] = []
        all_probs: list[np.ndarray] = []
        all_preds: list[np.ndarray] = []

        start_perf = time.perf_counter()
        for batch in loader:
            images, labels = _unpack_batch(batch)
            images = images.to(self.device, non_blocking=(self.device.type == "cuda"))
            labels = labels.to(self.device, dtype=torch.long, non_blocking=(self.device.type == "cuda"))

            with torch.amp.autocast(device_type=self.device.type, enabled=self.use_amp):
                logits = self.model(images)
                if logits.ndim != 2 or logits.shape[1] != 2:
                    raise ValueError(
                        f"Expected raw model logits of shape (B, 2), got {tuple(logits.shape)}"
                    )
                loss = self.criterion(logits, labels)

            batch_size = int(labels.size(0))
            running_loss += float(loss.item()) * batch_size
            total_samples += batch_size
            all_targets.append(labels.detach().cpu().numpy())
            all_probs.append(logits_to_probabilities(logits))
            all_preds.append(logits_to_predictions(logits))

        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(self.device)
        elapsed_sec = max(1e-9, time.perf_counter() - start_perf)

        if total_samples == 0:
            raise ValueError("Evaluation DataLoader produced 0 samples.")

        y_true = np.concatenate(all_targets)
        y_prob = np.concatenate(all_probs)
        y_pred = np.concatenate(all_preds)
        metrics = compute_binary_classification_metrics(y_true, y_prob, y_pred=y_pred)
        metrics["loss"] = running_loss / total_samples

        if measure_latency:
            metrics["inference_total_sec"] = elapsed_sec
            metrics["avg_ms_per_sample"] = (elapsed_sec * 1000.0) / total_samples
            metrics["throughput_samples_per_sec"] = total_samples / elapsed_sec

        return metrics, y_true, y_prob

    def save_checkpoint(self, path: str | Path, epoch: int) -> Path:
        """Atomically save full training state for checkpointing and Colab session recovery."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp_target = target.with_name(f"{target.name}.tmp")
        payload = {
            "epoch": int(epoch),
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict() if self.scheduler is not None else None,
            "scaler_state_dict": self.scaler.state_dict() if self.use_amp else None,
            "best_metric": self.early_stopping.best_score,
            "early_stopping_state": self.early_stopping.state_dict(),
            "history": self.history,
            "config": self.config,
            "rng_states": _capture_rng_states(),
        }
        try:
            torch.save(payload, tmp_target)
            os.replace(tmp_target, target)
        except Exception:
            if tmp_target.exists():
                tmp_target.unlink()
            raise
        return target

    def load_checkpoint(self, checkpoint_path: str | Path) -> int:
        """Restore training state from a trusted checkpoint across CPU/CUDA and return next epoch."""
        checkpoint = load_trusted_checkpoint(checkpoint_path, map_location="cpu")
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.to(self.device)

        if "optimizer_state_dict" in checkpoint and checkpoint["optimizer_state_dict"] is not None:
            self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            _align_optimizer_state_devices(self.optimizer, self.device)
        if self.scheduler is not None and checkpoint.get("scheduler_state_dict") is not None:
            self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

        scaler_state = checkpoint.get("scaler_state_dict")
        if self.use_amp and isinstance(scaler_state, Mapping) and len(scaler_state) > 0:
            self.scaler.load_state_dict(dict(scaler_state))

        if "early_stopping_state" in checkpoint and checkpoint["early_stopping_state"] is not None:
            self.early_stopping.load_state_dict(checkpoint["early_stopping_state"])
        self.history = list(checkpoint.get("history", []))
        _restore_rng_states(checkpoint.get("rng_states"))

        completed_epoch = int(checkpoint["epoch"])
        self.logger.info(
            "Resumed training checkpoint '%s' from epoch %d on %s.",
            checkpoint_path,
            completed_epoch,
            self.device,
        )
        return completed_epoch + 1

    def _select_monitor_value(self, epoch_record: Mapping[str, Any]) -> float | None:
        val = epoch_record.get(self.monitor_metric)
        if val is None and self.monitor_metric != "val_loss":
            # Fallback to val_loss only if primary metric (e.g. ROC-AUC on single-class batch) is None
            fallback = epoch_record.get("val_loss")
            if self.monitor_mode == "max" and fallback is not None:
                return -float(fallback)
            return float(fallback) if fallback is not None else None
        return float(val) if val is not None else None

    def _persist_history(self) -> None:
        if not self.history:
            return
        pd.DataFrame(self.history).to_csv(self.results_dir / "history.csv", index=False)
        with (self.results_dir / "history.json").open("w", encoding="utf-8") as handle:
            json.dump(self.history, handle, indent=2)
        plot_training_curves(self.history, self.results_dir / "training_curves.png")

    def fit(
        self,
        train_loader: DataLoader[Any],
        val_loader: DataLoader[Any],
        test_loader: DataLoader[Any] | None = None,
        resume_from: str | Path | None = None,
    ) -> TrainingResult:
        """Train across epochs with validation, early stopping, checkpointing, and optional test eval."""
        save_config(self.config, self.results_dir / "resolved_config.yaml")

        start_epoch = 1
        resume_path = resume_from or self.paths_cfg.get("resume_from")
        if resume_path:
            start_epoch = self.load_checkpoint(resume_path)

        best_path = self.checkpoint_dir / "best.pth"
        last_path = self.checkpoint_dir / "last.pth"
        has_best = best_path.exists()
        stopped_early = bool(self.early_stopping.should_stop)

        self.logger.info(
            "Starting training on %s (AMP=%s) | epochs=%d (starting at %d) | monitor=%s (%s)",
            self.device,
            self.use_amp,
            self.epochs,
            start_epoch,
            self.monitor_metric,
            self.monitor_mode,
        )

        if stopped_early:
            self.logger.info(
                "Resumed checkpoint already triggered early stopping; skipping further training epochs."
            )

        for epoch in range(start_epoch, self.epochs + 1):
            if stopped_early:
                break
            t0 = time.perf_counter()
            train_metrics = self.train_one_epoch(train_loader, epoch=epoch)
            val_metrics, _, _ = self.evaluate(val_loader)
            epoch_duration = time.perf_counter() - t0

            current_lr = float(self.optimizer.param_groups[0]["lr"])
            epoch_record: dict[str, Any] = {
                "epoch": epoch,
                "lr": current_lr,
                "epoch_time_sec": round(epoch_duration, 3),
                "train_loss": train_metrics["loss"],
                "train_accuracy": train_metrics["accuracy"],
                "train_f1": train_metrics["f1"],
                "train_roc_auc": train_metrics["roc_auc"],
                "val_loss": val_metrics["loss"],
                "val_accuracy": val_metrics["accuracy"],
                "val_precision": val_metrics["precision"],
                "val_recall": val_metrics["recall"],
                "val_f1": val_metrics["f1"],
                "val_roc_auc": val_metrics["roc_auc"],
            }
            self.history.append(epoch_record)

            monitor_val = self._select_monitor_value(epoch_record)
            improved = self.early_stopping.step(monitor_val)

            if self.scheduler is not None:
                if isinstance(self.scheduler, ReduceLROnPlateau):
                    sched_metric = val_metrics["loss"] if monitor_val is None else monitor_val
                    self.scheduler.step(sched_metric)
                else:
                    self.scheduler.step()

            if improved:
                self.save_checkpoint(best_path, epoch=epoch)
                has_best = True

            if not self.save_best_only:
                self.save_checkpoint(last_path, epoch=epoch)
            elif not last_path.exists() or improved:
                self.save_checkpoint(last_path, epoch=epoch)

            self._persist_history()

            auc_str = f"{val_metrics['roc_auc']:.4f}" if val_metrics["roc_auc"] is not None else "N/A"
            self.logger.info(
                "Epoch %d/%d | train_loss=%.4f acc=%.4f | val_loss=%.4f acc=%.4f f1=%.4f auc=%s | best=%s",
                epoch,
                self.epochs,
                train_metrics["loss"],
                train_metrics["accuracy"],
                val_metrics["loss"],
                val_metrics["accuracy"],
                val_metrics["f1"],
                auc_str,
                improved,
            )

            if self.early_stopping.should_stop:
                stopped_early = True
                self.logger.info("Early stopping triggered at epoch %d.", epoch)
                break

        test_metrics: dict[str, Any] | None = None
        if test_loader is not None:
            if has_best and best_path.exists():
                ckpt = load_trusted_checkpoint(best_path, map_location="cpu")
                self.model.load_state_dict(ckpt["model_state_dict"])
                self.model.to(self.device)
                self.logger.info("Loaded best checkpoint '%s' for test evaluation.", best_path)

            test_metrics, y_true_test, y_prob_test = self.evaluate(test_loader, measure_latency=True)
            with (self.results_dir / "test_metrics.json").open("w", encoding="utf-8") as handle:
                json.dump(test_metrics, handle, indent=2)
            plot_confusion_matrix(
                test_metrics["confusion_matrix"],
                self.results_dir / "test_confusion_matrix.png",
                title="Test Confusion Matrix",
            )
            plot_roc_curve(
                y_true_test,
                y_prob_test,
                self.results_dir / "test_roc_curve.png",
                roc_auc=test_metrics["roc_auc"],
                title="Test ROC Curve",
            )

        return TrainingResult(
            history=self.history,
            best_checkpoint_path=best_path if has_best else None,
            last_checkpoint_path=last_path,
            best_metric=self.early_stopping.best_score,
            epochs_completed=len(self.history),
            stopped_early=stopped_early,
            test_metrics=test_metrics,
        )
