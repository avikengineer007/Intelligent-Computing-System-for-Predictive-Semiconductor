"""Multi-seed benchmark harness with statistical tests and plots."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from thermosense.chipsim import Floorplan
from thermosense.config import ThermoSenseConfig, load_config, set_global_seed
from thermosense.eval.runner import EpisodeMetrics, ForecasterFn, simulate_episode
from thermosense.logging_utils import RunLogger
from thermosense.scheduler import (
    BaseScheduler,
    CoolestCoreScheduler,
    LeastLoadedScheduler,
    MPCScheduler,
    PredictiveHeuristicScheduler,
    ReactiveDVFSScheduler,
    RoundRobinScheduler,
)
from thermosense.workloads import WorkloadKind, generate_workload

matplotlib.use("Agg")


PolicyFactory = Callable[[], BaseScheduler]


def default_baseline_factories() -> dict[str, PolicyFactory]:
    """Return constructors for the four baseline scheduling policies."""
    return {
        "round_robin": lambda: RoundRobinScheduler(default_dvfs=1),
        "least_loaded": lambda: LeastLoadedScheduler(default_dvfs=1),
        "coolest_core": lambda: CoolestCoreScheduler(default_dvfs=1, hysteresis_c=3.0),
        "reactive_dvfs": lambda: ReactiveDVFSScheduler(throttle_temp_c=72.0, severe_temp_c=80.0),
    }


def default_all_policy_factories() -> dict[str, PolicyFactory]:
    """Return constructors for baseline + predictive scheduling policies."""
    factories = default_baseline_factories()
    factories["predictive_heuristic"] = lambda: PredictiveHeuristicScheduler()
    factories["mpc"] = lambda: MPCScheduler()
    return factories


def run_benchmark(
    policy_factories: dict[str, PolicyFactory],
    seeds: list[int],
    workload_kinds: list[WorkloadKind],
    duration_s: float = 90.0,
    rows: int = 4,
    cols: int = 4,
    forecaster_by_policy: dict[str, ForecasterFn | None] | None = None,
    run_logger: RunLogger | None = None,
    reference_policy: str = "coolest_core",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate all policies across identical workload seeds and compute summary + p-values."""
    fp = Floorplan.create_default(rows=rows, cols=cols, heterogeneous=True)
    records: list[dict[str, object]] = []

    for kind in workload_kinds:
        for seed in seeds:
            trace = generate_workload(
                kind=kind,
                duration_s=duration_s,
                seed=seed,
                num_tiles=fp.num_tiles,
            )
            for pname, factory in policy_factories.items():
                sched = factory()
                f_fn = None if forecaster_by_policy is None else forecaster_by_policy.get(pname)
                ep = simulate_episode(fp, trace, sched, forecaster=f_fn)
                m: EpisodeMetrics = ep.metrics
                records.append(asdict(m))

    raw_df = pd.DataFrame(records)
    metric_cols = [
        "peak_temp_c",
        "mean_temp_c",
        "time_above_threshold_s",
        "mean_spatial_grad_c",
        "max_spatial_grad_c",
        "cycling_damage",
        "total_lifetime_consumed",
        "stress_score",
        "throughput_tasks_per_s",
        "deadline_misses",
        "energy_j",
        "migrations",
        "avg_decision_latency_ms",
    ]

    summary_rows: list[dict[str, object]] = []
    policies = list(policy_factories.keys())
    ref_df = raw_df[raw_df["policy"] == reference_policy].sort_values(["workload", "seed"])

    for pname in policies:
        sub = raw_df[raw_df["policy"] == pname].sort_values(["workload", "seed"])
        row: dict[str, object] = {"policy": pname, "n_episodes": len(sub)}
        for col in metric_cols:
            vals = sub[col].to_numpy(dtype=np.float64)
            row[f"{col}_mean"] = float(np.mean(vals))
            row[f"{col}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0

        if pname != reference_policy and not ref_df.empty and len(sub) == len(ref_df):
            for key_col in ("peak_temp_c", "cycling_damage", "stress_score"):
                _, p_val = stats.ttest_rel(
                    sub[key_col].to_numpy(dtype=np.float64),
                    ref_df[key_col].to_numpy(dtype=np.float64),
                )
                row[f"{key_col}_pval_vs_{reference_policy}"] = float(p_val)
        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)

    if run_logger is not None:
        raw_df.to_csv(run_logger.run_dir / "episodes.csv", index=False)
        summary_df.to_csv(run_logger.run_dir / "summary.csv", index=False)
        run_logger.log_metrics(
            {
                "reference_policy": reference_policy,
                "summary": summary_df.to_dict(orient="records"),
            }
        )
        _save_comparison_plots(summary_df, run_logger.plots_dir)

    return raw_df, summary_df


def _save_comparison_plots(summary_df: pd.DataFrame, plots_dir: Path) -> None:
    """Save bar charts comparing policies on peak temp, cycling damage, and throughput."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    policies = summary_df["policy"].tolist()
    x = np.arange(len(policies))

    specs = [
        ("peak_temp_c", "Peak Temp (°C)"),
        ("cycling_damage", "Cycling Damage"),
        ("throughput_tasks_per_s", "Throughput (tasks/s)"),
    ]
    for ax, (col, title) in zip(axes, specs, strict=True):
        means = summary_df[f"{col}_mean"].to_numpy()
        stds = summary_df[f"{col}_std"].to_numpy()
        ax.bar(x, means, yerr=stds, capsize=4, color="steelblue", alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels(policies, rotation=20, ha="right")
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(plots_dir / "policy_comparison.png", dpi=150)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="ThermoSense Benchmark Runner")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--duration", type=float, default=60.0)
    args = parser.parse_args()

    cfg: ThermoSenseConfig = load_config(args.config)
    set_global_seed(cfg.seed)
    logger = RunLogger(cfg, run_name="baselines")

    seeds = list(range(100, 100 + args.seeds))
    workloads = [
        WorkloadKind.CPU_BOUND,
        WorkloadKind.BURSTY,
        WorkloadKind.ADVERSARIAL_HOTSPOT,
    ]
    _, summary_df = run_benchmark(
        policy_factories=default_baseline_factories(),
        seeds=seeds,
        workload_kinds=workloads,
        duration_s=args.duration,
        rows=cfg.chip.rows,
        cols=cfg.chip.cols,
        run_logger=logger,
    )
    print(
        summary_df[
            [
                "policy",
                "peak_temp_c_mean",
                "cycling_damage_mean",
                "throughput_tasks_per_s_mean",
                "migrations_mean",
            ]
        ].to_string(index=False)
    )
    print(f"\nSaved benchmark artifacts to: {logger.run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
