"""Phase 4 tests for read-only telemetry collection and RC system identification."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from thermosense.chipsim import Floorplan, RCThermalSimulator
from thermosense.telemetry import (
    TelemetryCollector,
    fit_rc_from_curve,
    fit_two_node_rc_from_curve,
    simulate_lumped_rc,
)
from thermosense.workloads import load_replayed_trace


def test_telemetry_collector_parquet_and_replay(tmp_path: Path) -> None:
    out_pq = tmp_path / "telemetry.parquet"
    collector = TelemetryCollector()
    try:
        df = collector.record(duration_s=0.8, hz=5.0, output_path=out_pq)
    finally:
        collector.close()

    assert out_pq.exists()
    loaded = pd.read_parquet(out_pq)
    assert len(loaded) >= 2
    assert "cpu_util" in loaded.columns
    assert "gpu_temp_c" in loaded.columns
    assert len(df) == len(loaded)

    trace = load_replayed_trace(out_pq)
    assert len(trace.tasks) == len(loaded)


def test_sysid_recovers_lumped_rc_parameters() -> None:
    times = np.arange(0.0, 120.0, 0.5)
    power = np.where((times >= 10.0) & (times < 70.0), 35.0, 5.0)
    true_r, true_c, true_amb = 1.2, 25.0, 35.0
    rng = np.random.default_rng(42)
    clean_temps = simulate_lumped_rc(times, power, true_amb, true_r, true_c, true_amb)
    noisy_temps = clean_temps + rng.normal(0.0, 0.15, size=len(times))

    res = fit_rc_from_curve(times, noisy_temps, power, ambient_temp_c=true_amb)
    assert res.rmse_c < 0.3
    assert abs(res.r_k_per_w - true_r) / true_r < 0.05
    assert abs(res.c_j_per_k - true_c) / true_c < 0.05


def test_sysid_reproduces_chipsim_heating_cooling_curve() -> None:
    fp = Floorplan.create_default(rows=4, cols=4, heterogeneous=True)
    sim = RCThermalSimulator(fp, ambient_temp_c=35.0, dt_s=0.5, auto_fan=False)
    times = np.arange(0.0, 100.0, 0.5)
    mean_temps = np.empty_like(times)
    total_power = np.empty_like(times)

    for k, t in enumerate(times):
        util = np.full(fp.num_tiles, 0.85 if 10.0 <= t < 55.0 else 0.05)
        dvfs = np.full(fp.num_tiles, 2 if 10.0 <= t < 55.0 else 0, dtype=int)
        st = sim.step(util, dvfs)
        mean_temps[k] = float(np.mean(st.temps_c))
        total_power[k] = float(np.sum(st.power_w))

    res = fit_two_node_rc_from_curve(times, mean_temps, total_power, ambient_temp_c=35.0)
    assert res.rmse_c < 1.0
    assert res.mae_c < 0.8
