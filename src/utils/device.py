"""Device selection, environment detection, CUDA/CPU fallback, and AMP utilities."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Mapping

import torch

logger = logging.getLogger("deepguard.device")


def is_colab_environment() -> bool:
    """Detect whether the code is executing inside a Google Colab runtime."""
    return "COLAB_RELEASE_TAG" in os.environ or "COLAB_GPU" in os.environ or Path("/content").exists()


def resolve_device(
    device_pref: str = "auto",
    allow_cpu_fallback: bool = True,
) -> torch.device:
    """Resolve the execution device (``auto``, ``cpu``, ``cuda``, or ``cuda:N``)."""
    pref = (device_pref or "auto").strip().lower()
    cuda_available = torch.cuda.is_available()

    if pref == "auto":
        return torch.device("cuda" if cuda_available else "cpu")

    if pref == "cpu":
        return torch.device("cpu")

    if pref == "cuda" or pref.startswith("cuda:"):
        if cuda_available:
            return torch.device(pref)
        if allow_cpu_fallback:
            logger.warning(
                "Requested device '%s' is unavailable (CUDA not detected); falling back to CPU.",
                device_pref,
            )
            return torch.device("cpu")
        raise RuntimeError(f"Requested device '{device_pref}' is unavailable.")

    raise ValueError(f"Unsupported device preference: '{device_pref}'")


def is_amp_supported(device: torch.device, amp_requested: bool = True) -> bool:
    """Return True only when AMP is requested and executing on an available CUDA device."""
    return bool(amp_requested and device.type == "cuda" and torch.cuda.is_available())


def resolve_dataloader_kwargs(
    device: torch.device,
    num_workers: int = 2,
    pin_memory: bool = True,
) -> dict[str, Any]:
    """Build hardware-safe DataLoader keyword arguments for CPU or CUDA."""
    workers = max(0, int(num_workers))
    return {
        "num_workers": workers,
        "pin_memory": bool(pin_memory and device.type == "cuda" and torch.cuda.is_available()),
        "persistent_workers": workers > 0,
    }


def resolve_dataset_dir(
    config: Mapping[str, Any],
    explicit_dir: str | Path | None = None,
) -> Path:
    """Resolve dataset directory across explicit overrides, Google Colab, and local Windows paths."""
    if explicit_dir is not None:
        return Path(explicit_dir)

    paths_cfg = config.get("paths", {})
    if is_colab_environment() and paths_cfg.get("colab_dataset_dir"):
        colab_path = Path(paths_cfg["colab_dataset_dir"])
        if colab_path.exists():
            return colab_path

    if paths_cfg.get("dataset_dir"):
        return Path(paths_cfg["dataset_dir"])
    if paths_cfg.get("raw_dir"):
        return Path(paths_cfg["raw_dir"])
    raise ValueError("Configuration must define paths.dataset_dir or paths.raw_dir")


def get_device_info() -> dict[str, Any]:
    """Collect runtime PyTorch and hardware device details."""
    cuda_available = torch.cuda.is_available()
    info: dict[str, Any] = {
        "torch_version": torch.__version__,
        "cuda_available": cuda_available,
        "cuda_version": torch.version.cuda,
        "device_count": torch.cuda.device_count() if cuda_available else 0,
        "device_name": torch.cuda.get_device_name(0) if cuda_available else "CPU",
        "is_colab": is_colab_environment(),
    }
    return info
