"""Structured experiment logging to runs/<timestamp>/."""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from thermosense.config import ThermoSenseConfig


class RunLogger:
    """Manages an experiment output directory with config, metrics, and log files."""

    def __init__(
        self,
        config: ThermoSenseConfig,
        run_name: str | None = None,
        base_dir: str | Path | None = None,
    ) -> None:
        root = Path(base_dir) if base_dir is not None else config.runs_dir
        ts = datetime.now(UTC).strftime("%Y%m%d_%H%M%S_%f")
        folder_name = f"{ts}_{run_name}" if run_name else ts
        self.run_dir = root / folder_name
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.plots_dir = self.run_dir / "plots"
        self.plots_dir.mkdir(exist_ok=True)

        self._save_config(config)
        self.logger = self._configure_logger()

    def _save_config(self, config: ThermoSenseConfig) -> None:
        cfg_file = self.run_dir / "config.yaml"
        with cfg_file.open("w", encoding="utf-8") as f:
            yaml.safe_dump(config.to_dict(), f, sort_keys=False)

    def _configure_logger(self) -> logging.Logger:
        logger = logging.getLogger(f"thermosense.run.{self.run_dir.name}")
        logger.setLevel(logging.INFO)
        logger.handlers.clear()
        logger.propagate = False

        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        file_handler = logging.FileHandler(self.run_dir / "run.log", encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
        return logger

    def log_metrics(self, metrics: dict[str, Any], filename: str = "metrics.json") -> Path:
        """Persist evaluation or training metrics as JSON."""
        out_path = self.run_dir / filename
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2, sort_keys=True)
        return out_path
