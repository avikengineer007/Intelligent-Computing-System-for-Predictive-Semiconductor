"""Phase 7 tests for robustness ablations and emergency thermal watchdog."""

from __future__ import annotations

from pathlib import Path

from thermosense.chipsim import Floorplan
from thermosense.config import ThermoSenseConfig
from thermosense.eval import run_ablation_suite, simulate_episode
from thermosense.logging_utils import RunLogger
from thermosense.predictor import PersistenceForecaster, make_online_forecaster
from thermosense.scheduler import MPCScheduler
from thermosense.workloads import WorkloadKind, generate_workload


def test_emergency_watchdog_triggers_on_low_limit() -> None:
    fp = Floorplan.create_default(rows=4, cols=4, heterogeneous=True)
    trace = generate_workload(
        WorkloadKind.ADVERSARIAL_HOTSPOT,
        duration_s=20.0,
        seed=5,
        num_tiles=fp.num_tiles,
    )
    # Set a deliberately low emergency watchdog limit (40 C) to verify handoff
    ep = simulate_episode(
        fp,
        trace,
        MPCScheduler(),
        watchdog_temp_c=40.0,
    )
    assert ep.metrics.watchdog_triggers > 0
    assert any("WATCHDOG" in ev for ev in ep.events)


def test_robustness_ablation_suite_runs(tmp_path: Path) -> None:
    fp = Floorplan.create_default(rows=4, cols=4, heterogeneous=True)
    forecaster = make_online_forecaster(PersistenceForecaster(), fp)
    cfg = ThermoSenseConfig(runs_dir=tmp_path)
    logger = RunLogger(cfg, run_name="test_ablations", base_dir=tmp_path)

    summary = run_ablation_suite(
        forecaster,
        seeds=[200, 201],
        duration_s=25.0,
        run_logger=logger,
    )
    assert len(summary) == 7
    assert (logger.run_dir / "ablation_summary.csv").exists()
    assert (logger.run_dir / "ablation_episodes.csv").exists()
