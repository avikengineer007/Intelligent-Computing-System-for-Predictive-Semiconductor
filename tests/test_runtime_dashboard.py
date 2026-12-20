"""Phase 8 tests for closed-loop runtime, sandboxed workers, and dashboard imports."""

from __future__ import annotations

from pathlib import Path

from thermosense.config import ThermoSenseConfig
from thermosense.dashboard import app as dashboard_app
from thermosense.logging_utils import RunLogger
from thermosense.runtime import ClosedLoopRuntime
from thermosense.scheduler import CoolestCoreScheduler


def test_runtime_readonly_mode(tmp_path: Path) -> None:
    cfg = ThermoSenseConfig(runs_dir=tmp_path)
    logger = RunLogger(cfg, run_name="test_ro", base_dir=tmp_path)
    rt = ClosedLoopRuntime(
        scheduler=CoolestCoreScheduler(),
        allow_actuation=False,
        control_period_s=0.15,
        watchdog_temp_c=95.0,
    )
    report = rt.run(duration_s=0.5, run_logger=logger)
    assert report.allow_actuation is False
    assert report.steps >= 2
    assert (logger.run_dir / "metrics.json").exists()


def test_runtime_sandboxed_actuation_and_watchdog(tmp_path: Path) -> None:
    cfg = ThermoSenseConfig(runs_dir=tmp_path)
    logger = RunLogger(cfg, run_name="test_sandbox", base_dir=tmp_path)
    rt = ClosedLoopRuntime(
        scheduler=CoolestCoreScheduler(),
        allow_actuation=True,
        control_period_s=0.15,
        watchdog_temp_c=10.0,  # Force watchdog fallback during test
        num_workers=2,
    )
    report = rt.run(duration_s=0.5, run_logger=logger)
    assert report.allow_actuation is True
    assert report.watchdog_triggers >= 1
    assert any("WATCHDOG" in e for e in report.events)


def test_dashboard_module_exposes_main() -> None:
    assert callable(dashboard_app.main)
