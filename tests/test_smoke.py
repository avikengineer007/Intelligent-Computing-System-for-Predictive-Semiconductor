"""Phase 0 smoke tests for config validation, seeding, and run logging."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from pydantic import ValidationError

from thermosense.config import ThermoSenseConfig, load_config, set_global_seed
from thermosense.logging_utils import RunLogger


def test_default_config_loads() -> None:
    cfg = load_config(Path("configs/default.yaml"))
    assert cfg.chip.rows == 4
    assert cfg.chip.cols == 4
    assert cfg.safety.allow_actuation is False
    assert cfg.predictor.horizons_s == [1, 5, 10, 30]


def test_invalid_config_raises() -> None:
    with pytest.raises(ValidationError):
        ThermoSenseConfig.model_validate({"chip": {"rows": 1}})


def test_seed_determinism() -> None:
    set_global_seed(123)
    a_np = np.random.rand(4)
    a_pt = torch.rand(4)

    set_global_seed(123)
    b_np = np.random.rand(4)
    b_pt = torch.rand(4)

    assert np.allclose(a_np, b_np)
    assert torch.allclose(a_pt, b_pt)


def test_run_logger_creates_artifacts(tmp_path: Path) -> None:
    cfg = ThermoSenseConfig(runs_dir=tmp_path)
    run = RunLogger(cfg, run_name="smoke", base_dir=tmp_path)
    run.logger.info("Smoke test log entry")
    metrics_path = run.log_metrics({"peak_temp_c": 65.0})

    assert (run.run_dir / "config.yaml").exists()
    assert (run.run_dir / "run.log").exists()
    assert metrics_path.exists()
