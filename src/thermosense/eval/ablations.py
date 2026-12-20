"""Robustness and ablation studies: noise, dropout, model-mismatch, horizon, uncertainty."""

from __future__ import annotations

from dataclasses import asdict

import numpy as np
import pandas as pd

from thermosense.chipsim import Floorplan
from thermosense.eval.runner import ForecasterFn, simulate_episode
from thermosense.logging_utils import RunLogger
from thermosense.scheduler import ForecastBundle, MPCScheduler
from thermosense.workloads import WorkloadKind, generate_workload


def perturb_floorplan(fp: Floorplan, scale: float = 0.2, seed: int = 0) -> Floorplan:
    """Return a copy of Floorplan with thermal RC parameters perturbed by +-scale."""
    rng = np.random.default_rng(seed)
    f_cap = rng.uniform(1.0 - scale, 1.0 + scale, size=fp.num_tiles)
    f_rv = rng.uniform(1.0 - scale, 1.0 + scale, size=fp.num_tiles)
    f_rl = rng.uniform(1.0 - scale, 1.0 + scale, size=fp.num_tiles)
    return Floorplan(
        rows=fp.rows,
        cols=fp.cols,
        kinds=list(fp.kinds),
        capacitance_j_per_k=fp.capacitance_j_per_k * f_cap,
        r_vertical_k_per_w=fp.r_vertical_k_per_w * f_rv,
        r_lateral_k_per_w=fp.r_lateral_k_per_w * f_rl,
        c_eff=fp.c_eff.copy(),
        leakage_base_w=fp.leakage_base_w.copy(),
        leakage_alpha=fp.leakage_alpha.copy(),
        hotspot_multiplier=fp.hotspot_multiplier.copy(),
        heatsink_capacitance_j_per_k=fp.heatsink_capacitance_j_per_k
        * float(rng.uniform(1.0 - scale, 1.0 + scale)),
        r_heatsink_ambient_k_per_w=fp.r_heatsink_ambient_k_per_w
        * float(rng.uniform(1.0 - scale, 1.0 + scale)),
        dvfs_states=fp.dvfs_states,
    )


def _mean_only_wrapper(base_fn: ForecasterFn) -> ForecasterFn:
    def _wrapped(
        t_h: np.ndarray, p_h: np.ndarray, u_h: np.ndarray, d_h: np.ndarray
    ) -> ForecastBundle:
        b = base_fn(t_h, p_h, u_h, d_h)
        return ForecastBundle(
            horizons_s=b.horizons_s,
            pred_temps_c=b.pred_temps_c,
            pred_upper_c=b.pred_temps_c.copy(),  # uncertainty off
            pred_stress_score=b.pred_stress_score,
        )

    return _wrapped


def _single_horizon_wrapper(base_fn: ForecasterFn, horizon_idx: int) -> ForecasterFn:
    def _wrapped(
        t_h: np.ndarray, p_h: np.ndarray, u_h: np.ndarray, d_h: np.ndarray
    ) -> ForecastBundle:
        b = base_fn(t_h, p_h, u_h, d_h)
        idx = min(horizon_idx, b.pred_temps_c.shape[0] - 1)
        return ForecastBundle(
            horizons_s=[b.horizons_s[idx]],
            pred_temps_c=b.pred_temps_c[idx : idx + 1],
            pred_upper_c=b.pred_upper_c[idx : idx + 1],
            pred_stress_score=b.pred_stress_score,
        )

    return _wrapped


def run_ablation_suite(
    base_forecaster: ForecasterFn,
    seeds: list[int] | None = None,
    duration_s: float = 40.0,
    run_logger: RunLogger | None = None,
) -> pd.DataFrame:
    """Run ablations across noise, dropout, model mismatch, horizon, and uncertainty."""
    fp = Floorplan.create_default(rows=4, cols=4, heterogeneous=True)
    eval_seeds = seeds or [200, 201, 202]
    perturbed_fp = perturb_floorplan(fp, scale=0.20, seed=99)

    conditions: list[tuple[str, ForecasterFn, float, float, Floorplan | None]] = [
        ("nominal_mpc", base_forecaster, 0.0, 0.0, None),
        ("uncertainty_off", _mean_only_wrapper(base_forecaster), 0.0, 0.0, None),
        ("horizon_1s_only", _single_horizon_wrapper(base_forecaster, 0), 0.0, 0.0, None),
        ("horizon_30s_only", _single_horizon_wrapper(base_forecaster, 3), 0.0, 0.0, None),
        ("sensor_noise_1.5C", base_forecaster, 1.5, 0.0, None),
        ("sensor_dropout_20pct", base_forecaster, 0.0, 0.20, None),
        ("model_mismatch_20pct", base_forecaster, 0.0, 0.0, perturbed_fp),
    ]

    rows: list[dict[str, object]] = []
    for cond_name, f_fn, noise_std, drop_prob, sim_fp in conditions:
        for seed in eval_seeds:
            trace = generate_workload(
                WorkloadKind.ADVERSARIAL_HOTSPOT,
                duration_s=duration_s,
                seed=seed,
                num_tiles=fp.num_tiles,
            )
            ep = simulate_episode(
                fp,
                trace,
                MPCScheduler(),
                forecaster=f_fn,
                sensor_noise_std_c=noise_std,
                sensor_dropout_prob=drop_prob,
                sim_floorplan=sim_fp,
                obs_seed=seed,
            )
            rec = asdict(ep.metrics)
            rec["condition"] = cond_name
            rows.append(rec)

    df = pd.DataFrame(rows)
    summary = (
        df.groupby("condition", as_index=False)
        .agg(
            peak_temp_c_mean=("peak_temp_c", "mean"),
            cycling_damage_mean=("cycling_damage", "mean"),
            throughput_mean=("throughput_tasks_per_s", "mean"),
            watchdog_triggers_sum=("watchdog_triggers", "sum"),
        )
        .sort_values("condition")
    )
    if run_logger is not None:
        df.to_csv(run_logger.run_dir / "ablation_episodes.csv", index=False)
        summary.to_csv(run_logger.run_dir / "ablation_summary.csv", index=False)
    return summary
