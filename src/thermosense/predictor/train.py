"""Training and leave-one-workload-out evaluation script for thermal forecasters."""

from __future__ import annotations

import argparse
from dataclasses import asdict

import pandas as pd

from thermosense.chipsim import Floorplan
from thermosense.config import load_config, set_global_seed
from thermosense.logging_utils import RunLogger
from thermosense.predictor.dataset import (
    build_dataset_from_episodes,
    generate_diverse_episodes,
    split_leave_one_workload_out,
)
from thermosense.predictor.evaluate import ForecasterMetrics, evaluate_forecaster
from thermosense.predictor.models import (
    ARXForecaster,
    BaseForecaster,
    GRUForecaster,
    LightGBMForecaster,
    PersistenceForecaster,
    PhysicsResidualForecaster,
)
from thermosense.workloads import WorkloadKind


def run_loo_comparison(
    held_out: WorkloadKind = WorkloadKind.PHASE_CHANGING,
    duration_s: float = 100.0,
    train_seeds: list[int] | None = None,
    val_seeds: list[int] | None = None,
    run_logger: RunLogger | None = None,
) -> tuple[dict[str, BaseForecaster], list[ForecasterMetrics]]:
    """Train all 5 forecasters and evaluate with leave-one-workload-out."""
    fp = Floorplan.create_default(rows=4, cols=4, heterogeneous=True)
    all_kinds = [
        WorkloadKind.CPU_BOUND,
        WorkloadKind.MEMORY_BOUND,
        WorkloadKind.BURSTY,
        WorkloadKind.PERIODIC,
        WorkloadKind.PHASE_CHANGING,
        WorkloadKind.ADVERSARIAL_HOTSPOT,
    ]
    tr_seeds = train_seeds or [0, 1, 2, 3]
    va_seeds = val_seeds or [10, 11]

    eps_tr_all = generate_diverse_episodes(fp, all_kinds, tr_seeds, duration_s=duration_s)
    eps_va_all = generate_diverse_episodes(
        fp, [k for k in all_kinds if k != held_out], va_seeds, duration_s=duration_s
    )

    ds_all = build_dataset_from_episodes(eps_tr_all, fp)
    train_ds, test_ds = split_leave_one_workload_out(ds_all, held_out.value)
    val_ds = build_dataset_from_episodes(eps_va_all, fp)

    models: list[BaseForecaster] = [
        PersistenceForecaster(),
        ARXForecaster(),
        LightGBMForecaster(),
        GRUForecaster(epochs=20, hidden_dim=48),
        PhysicsResidualForecaster(),
    ]

    trained: dict[str, BaseForecaster] = {}
    results: list[ForecasterMetrics] = []
    for m in models:
        m.fit(train_ds, val_ds)
        metrics = evaluate_forecaster(m, test_ds)
        trained[m.name] = m
        results.append(metrics)

    if run_logger is not None:
        rows = []
        for r in results:
            row = {
                "model": r.model,
                "mae_1s": r.mae_per_horizon.get(1),
                "mae_5s": r.mae_per_horizon.get(5),
                "mae_10s": r.mae_per_horizon.get(10),
                "mae_30s": r.mae_per_horizon.get(30),
                "rmse_10s": r.rmse_per_horizon.get(10),
                "rmse_30s": r.rmse_per_horizon.get(30),
                "hotspot_recall_10s": r.hotspot_recall_10s,
                "hotspot_recall_30s": r.hotspot_recall_30s,
                "upper_coverage": r.upper_coverage,
                "cpu_latency_ms": r.cpu_latency_ms,
            }
            rows.append(row)
        pd.DataFrame(rows).to_csv(run_logger.run_dir / "predictor_comparison.csv", index=False)
        run_logger.log_metrics({"held_out": held_out.value, "models": [asdict(r) for r in results]})
        gru = trained.get("gru")
        if isinstance(gru, GRUForecaster):
            gru.save(run_logger.run_dir / "gru_checkpoint.pt")

    return trained, results


def main() -> int:
    parser = argparse.ArgumentParser(description="Train and evaluate ThermoSense predictors")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--held-out", default="phase_changing")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_global_seed(cfg.seed)
    logger = RunLogger(cfg, run_name="predictor")

    _, results = run_loo_comparison(held_out=WorkloadKind(args.held_out), run_logger=logger)
    for r in results:
        print(
            f"{r.model:18s} | MAE@10s={r.mae_per_horizon[10]:.3f} | "
            f"MAE@30s={r.mae_per_horizon[30]:.3f} | cov={r.upper_coverage:.2f} | "
            f"lat={r.cpu_latency_ms:.2f}ms"
        )
    print(f"\nSaved predictor artifacts to: {logger.run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
