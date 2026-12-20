"""Phase 5 tests for multi-horizon thermal predictors and leave-one-workload-out eval."""

from __future__ import annotations

from pathlib import Path

from thermosense.config import ThermoSenseConfig, set_global_seed
from thermosense.logging_utils import RunLogger
from thermosense.predictor.models import GRUForecaster
from thermosense.predictor.train import run_loo_comparison
from thermosense.workloads import WorkloadKind


def test_gru_parameter_budget() -> None:
    gru = GRUForecaster(hidden_dim=48)
    assert gru.num_parameters < 5_000_000


def test_loo_predictor_beats_persistence_and_arx_with_calibrated_latency(tmp_path: Path) -> None:
    set_global_seed(42)
    cfg = ThermoSenseConfig(runs_dir=tmp_path)
    logger = RunLogger(cfg, run_name="test_pred", base_dir=tmp_path)

    trained, results = run_loo_comparison(
        held_out=WorkloadKind.PERIODIC,
        duration_s=90.0,
        train_seeds=[0, 1],
        val_seeds=[10],
        run_logger=logger,
    )
    by_name = {r.model: r for r in results}

    assert set(by_name.keys()) == {
        "persistence",
        "arx",
        "lightgbm",
        "gru",
        "physics_residual",
    }

    best_learned_10 = min(
        by_name["lightgbm"].mae_per_horizon[10],
        by_name["gru"].mae_per_horizon[10],
        by_name["physics_residual"].mae_per_horizon[10],
    )
    best_learned_30 = min(
        by_name["lightgbm"].mae_per_horizon[30],
        by_name["gru"].mae_per_horizon[30],
        by_name["physics_residual"].mae_per_horizon[30],
    )

    assert best_learned_10 < by_name["persistence"].mae_per_horizon[10]
    assert best_learned_10 < by_name["arx"].mae_per_horizon[10]
    assert best_learned_30 < by_name["persistence"].mae_per_horizon[30]
    assert best_learned_30 < by_name["arx"].mae_per_horizon[30]

    for name in ("lightgbm", "gru"):
        assert by_name[name].cpu_latency_ms < 5.0
        assert by_name[name].upper_coverage >= 0.78

    assert (logger.run_dir / "predictor_comparison.csv").exists()
    assert (logger.run_dir / "gru_checkpoint.pt").exists()
    assert "gru" in trained
