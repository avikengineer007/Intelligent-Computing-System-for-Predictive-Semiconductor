"""Phase 6 tests for predictive heuristic and MPC schedulers vs baselines."""

from __future__ import annotations

from pathlib import Path

from thermosense.chipsim import Floorplan
from thermosense.config import ThermoSenseConfig, set_global_seed
from thermosense.eval import default_all_policy_factories, run_benchmark
from thermosense.logging_utils import RunLogger
from thermosense.predictor import (
    GRUForecaster,
    build_dataset_from_episodes,
    generate_diverse_episodes,
    make_online_forecaster,
)
from thermosense.workloads import WorkloadKind


def test_predictive_schedulers_reduce_peak_temp_and_cycling_damage(tmp_path: Path) -> None:
    set_global_seed(42)
    fp = Floorplan.create_default(rows=4, cols=4, heterogeneous=True)
    # Train GRU strictly on training seeds [0, 1]
    train_eps = generate_diverse_episodes(
        fp,
        [WorkloadKind.CPU_BOUND, WorkloadKind.BURSTY, WorkloadKind.ADVERSARIAL_HOTSPOT],
        seeds=[0, 1],
        duration_s=60.0,
    )
    train_ds = build_dataset_from_episodes(train_eps, fp)
    gru = GRUForecaster(epochs=15, hidden_dim=48)
    gru.fit(train_ds)
    online_fn = make_online_forecaster(gru, fp)

    cfg = ThermoSenseConfig(runs_dir=tmp_path)
    logger = RunLogger(cfg, run_name="test_predictive", base_dir=tmp_path)

    # Evaluate on 10 completely unseen test seeds [100..109]
    factories = default_all_policy_factories()
    forecasters = {
        "predictive_heuristic": online_fn,
        "mpc": online_fn,
    }
    _, summary_df = run_benchmark(
        policy_factories=factories,
        seeds=list(range(100, 110)),
        workload_kinds=[WorkloadKind.CPU_BOUND, WorkloadKind.ADVERSARIAL_HOTSPOT],
        duration_s=45.0,
        rows=4,
        cols=4,
        forecaster_by_policy=forecasters,
        run_logger=logger,
        reference_policy="coolest_core",
    )

    by_policy = summary_df.set_index("policy")
    base_peak = float(by_policy.loc["coolest_core", "peak_temp_c_mean"])
    base_cyc = float(by_policy.loc["coolest_core", "cycling_damage_mean"])
    base_tp = float(by_policy.loc["coolest_core", "throughput_tasks_per_s_mean"])

    # Check best predictive policy (mpc or predictive_heuristic)
    pred_policies = ["mpc", "predictive_heuristic"]
    best_pred = min(pred_policies, key=lambda p: float(by_policy.loc[p, "peak_temp_c_mean"]))
    pred_peak = float(by_policy.loc[best_pred, "peak_temp_c_mean"])
    pred_cyc = float(by_policy.loc[best_pred, "cycling_damage_mean"])
    pred_tp = float(by_policy.loc[best_pred, "throughput_tasks_per_s_mean"])
    p_peak = float(by_policy.loc[best_pred, "peak_temp_c_pval_vs_coolest_core"])
    p_cyc = float(by_policy.loc[best_pred, "cycling_damage_pval_vs_coolest_core"])

    assert pred_peak < base_peak
    assert pred_cyc < base_cyc
    assert p_peak < 0.05
    assert p_cyc < 0.05
    assert (base_tp - pred_tp) / base_tp <= 0.05
