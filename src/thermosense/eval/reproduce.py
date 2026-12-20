"""One-command full benchmark reproduction pipeline."""

from __future__ import annotations

from thermosense.chipsim import Floorplan
from thermosense.config import load_config, set_global_seed
from thermosense.eval.ablations import run_ablation_suite
from thermosense.eval.benchmark import default_all_policy_factories, run_benchmark
from thermosense.logging_utils import RunLogger
from thermosense.predictor import (
    GRUForecaster,
    build_dataset_from_episodes,
    generate_diverse_episodes,
    make_online_forecaster,
)
from thermosense.workloads import WorkloadKind


def main() -> int:
    cfg = load_config("configs/default.yaml")
    set_global_seed(cfg.seed)
    logger = RunLogger(cfg, run_name="reproduce")

    fp = Floorplan.create_default(rows=cfg.chip.rows, cols=cfg.chip.cols, heterogeneous=True)
    train_kinds = [
        WorkloadKind.CPU_BOUND,
        WorkloadKind.MEMORY_BOUND,
        WorkloadKind.BURSTY,
        WorkloadKind.ADVERSARIAL_HOTSPOT,
    ]
    train_eps = generate_diverse_episodes(fp, train_kinds, seeds=[0, 1], duration_s=60.0)
    train_ds = build_dataset_from_episodes(train_eps, fp)

    gru = GRUForecaster(epochs=20, hidden_dim=48, use_amp=cfg.predictor.use_amp)
    gru.fit(train_ds)
    gru.save(logger.run_dir / "gru_checkpoint.pt")
    online_fn = make_online_forecaster(gru, fp)

    test_seeds = list(range(100, 110))
    test_workloads = [WorkloadKind.CPU_BOUND, WorkloadKind.ADVERSARIAL_HOTSPOT]
    _, summary_df = run_benchmark(
        policy_factories=default_all_policy_factories(),
        seeds=test_seeds,
        workload_kinds=test_workloads,
        duration_s=45.0,
        rows=cfg.chip.rows,
        cols=cfg.chip.cols,
        forecaster_by_policy={
            "predictive_heuristic": online_fn,
            "mpc": online_fn,
        },
        run_logger=logger,
        reference_policy="coolest_core",
    )

    ablation_df = run_ablation_suite(
        online_fn,
        seeds=[200, 201, 202],
        duration_s=35.0,
        run_logger=logger,
    )

    print("=== Policy Benchmark Summary (10 unseen test seeds) ===")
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
    print("\n=== Robustness Ablations ===")
    print(ablation_df.to_string(index=False))
    print(f"\nArtifacts saved to: {logger.run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
