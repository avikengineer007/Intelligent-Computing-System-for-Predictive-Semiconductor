"""Phase 3 tests for workload generators, baseline schedulers, and benchmark harness."""

from __future__ import annotations

from pathlib import Path

from thermosense.config import ThermoSenseConfig
from thermosense.eval import default_baseline_factories, run_benchmark
from thermosense.logging_utils import RunLogger
from thermosense.workloads import WorkloadKind, generate_workload


def test_all_workload_kinds_deterministic() -> None:
    kinds = [
        WorkloadKind.CPU_BOUND,
        WorkloadKind.MEMORY_BOUND,
        WorkloadKind.BURSTY,
        WorkloadKind.PERIODIC,
        WorkloadKind.PHASE_CHANGING,
        WorkloadKind.ADVERSARIAL_HOTSPOT,
    ]
    for kind in kinds:
        t1 = generate_workload(kind, duration_s=30.0, seed=7, num_tiles=16)
        t2 = generate_workload(kind, duration_s=30.0, seed=7, num_tiles=16)
        assert len(t1.tasks) > 0
        assert len(t1.tasks) == len(t2.tasks)
        assert t1.tasks[0] == t2.tasks[0]


def test_baseline_benchmark_outputs_tables_and_plots(tmp_path: Path) -> None:
    cfg = ThermoSenseConfig(runs_dir=tmp_path)
    logger = RunLogger(cfg, run_name="test_baselines", base_dir=tmp_path)

    raw_df, summary_df = run_benchmark(
        policy_factories=default_baseline_factories(),
        seeds=[0, 1, 2],
        workload_kinds=[WorkloadKind.CPU_BOUND, WorkloadKind.ADVERSARIAL_HOTSPOT],
        duration_s=20.0,
        rows=4,
        cols=4,
        run_logger=logger,
    )

    assert len(raw_df) == 2 * 3 * 4  # 2 workloads * 3 seeds * 4 policies
    assert set(summary_df["policy"]) == {
        "round_robin",
        "least_loaded",
        "coolest_core",
        "reactive_dvfs",
    }
    assert (logger.run_dir / "episodes.csv").exists()
    assert (logger.run_dir / "summary.csv").exists()
    assert (logger.run_dir / "metrics.json").exists()
    assert (logger.plots_dir / "policy_comparison.png").exists()
