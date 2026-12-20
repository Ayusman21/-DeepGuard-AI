"""Unit tests for configuration, seeding, device resolution, and logging utilities."""

from __future__ import annotations

import random

import numpy as np
import pytest
import torch

from src.utils.config import apply_cli_overrides, load_config, save_config
from src.utils.device import get_device_info, is_amp_supported, resolve_dataloader_kwargs, resolve_device
from src.utils.logger import get_logger
from src.utils.seed import create_dataloader_generator, set_seed


def test_load_config_merge_and_cli_overrides(tmp_path) -> None:
    cfg = load_config(
        "configs/default.yaml",
        override_path="configs/colab_drive.yaml",
        cli_overrides=["training.batch_size=8", "compute.amp=false", "paths.raw_dir=tmp/raw"],
    )
    assert cfg["training"]["batch_size"] == 8
    assert cfg["compute"]["amp"] is False
    assert cfg["paths"]["raw_dir"] == "tmp/raw"
    assert cfg["paths"]["checkpoint_dir"] == "/content/drive/MyDrive/DeepGuard-AI/checkpoints"

    saved = save_config(cfg, tmp_path / "resolved.yaml")
    assert saved.exists()


def test_invalid_cli_override_raises() -> None:
    with pytest.raises(ValueError):
        apply_cli_overrides({"a": 1}, ["missing_equals"])


def test_set_seed_reproducibility() -> None:
    set_seed(123)
    py_a = random.random()
    np_a = float(np.random.rand())
    th_a = float(torch.rand(1).item())

    set_seed(123)
    assert random.random() == py_a
    assert float(np.random.rand()) == np_a
    assert float(torch.rand(1).item()) == th_a

    gen = create_dataloader_generator(123)
    assert isinstance(gen, torch.Generator)


def test_device_and_amp_resolution() -> None:
    cpu = resolve_device("cpu")
    assert cpu.type == "cpu"
    assert is_amp_supported(cpu, amp_requested=True) is False

    fallback = resolve_device("cuda", allow_cpu_fallback=True)
    if torch.cuda.is_available():
        assert fallback.type == "cuda"
        assert is_amp_supported(fallback, amp_requested=True) is True
    else:
        assert fallback.type == "cpu"
        assert is_amp_supported(fallback, amp_requested=True) is False

    dl_kwargs = resolve_dataloader_kwargs(cpu, num_workers=2, pin_memory=True)
    assert dl_kwargs["pin_memory"] is False
    assert dl_kwargs["num_workers"] == 2
    assert dl_kwargs["persistent_workers"] is True

    info = get_device_info()
    assert "torch_version" in info
    assert "cuda_available" in info


def test_logger_writes_file(tmp_path) -> None:
    log_path = tmp_path / "logs" / "test.log"
    logger = get_logger("deepguard.test_logger", log_file=log_path)
    logger.info("hello phase 2")
    for handler in logger.handlers:
        handler.flush()
    assert log_path.exists()
    assert "hello phase 2" in log_path.read_text(encoding="utf-8")
