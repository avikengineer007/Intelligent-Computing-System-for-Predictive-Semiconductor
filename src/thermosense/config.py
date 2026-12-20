"""Pydantic-validated configuration and reproducibility utilities."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from pydantic import BaseModel, Field


class ChipConfig(BaseModel):
    """Virtual chip floorplan and simulation timing configuration."""

    rows: int = Field(default=4, ge=2, le=16)
    cols: int = Field(default=4, ge=2, le=16)
    ambient_temp_c: float = Field(default=35.0, ge=0.0, le=85.0)
    dt_s: float = Field(default=0.05, gt=0.0, le=1.0)
    emergency_temp_c: float = Field(default=95.0, ge=50.0, le=125.0)


class StressConfig(BaseModel):
    """Thermal stress and fatigue model constants."""

    coffin_manson_exponent: float = Field(default=2.0, gt=0.0)
    activation_energy_ev: float = Field(default=0.7, gt=0.0)
    ref_temp_c: float = Field(default=55.0, ge=0.0)


class PredictorConfig(BaseModel):
    """Thermal forecasting model configuration."""

    horizons_s: list[int] = Field(default_factory=lambda: [1, 5, 10, 30])
    history_window_s: int = Field(default=10, ge=1)
    max_params: int = Field(default=5_000_000, ge=1000)
    use_amp: bool = True


class SchedulerConfig(BaseModel):
    """Workload scheduler configuration."""

    control_period_s: float = Field(default=0.5, gt=0.0)
    migration_cost: float = Field(default=0.5, ge=0.0)
    hysteresis_c: float = Field(default=2.0, ge=0.0)


class SafetyConfig(BaseModel):
    """Non-negotiable hardware safety and watchdog settings."""

    allow_actuation: bool = False
    watchdog_temp_c: float = Field(default=95.0, ge=50.0, le=125.0)


class ThermoSenseConfig(BaseModel):
    """Top-level ThermoSense configuration."""

    seed: int = Field(default=42, ge=0)
    runs_dir: Path = Path("runs")
    chip: ChipConfig = Field(default_factory=ChipConfig)
    stress: StressConfig = Field(default_factory=StressConfig)
    predictor: PredictorConfig = Field(default_factory=PredictorConfig)
    scheduler: SchedulerConfig = Field(default_factory=SchedulerConfig)
    safety: SafetyConfig = Field(default_factory=SafetyConfig)

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a plain JSON/YAML-compatible dictionary."""
        data = self.model_dump()
        data["runs_dir"] = str(self.runs_dir)
        return data


def load_config(path: str | Path) -> ThermoSenseConfig:
    """Load and validate a YAML configuration file."""
    cfg_path = Path(path)
    with cfg_path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return ThermoSenseConfig.model_validate(raw)


def set_global_seed(seed: int) -> None:
    """Set deterministic random seeds across Python, NumPy, and PyTorch."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
