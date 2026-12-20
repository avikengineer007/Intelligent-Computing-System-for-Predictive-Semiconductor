"""Phase 1 tests for RC thermal network, power model, and floorplan."""

from __future__ import annotations

import time

import numpy as np

from thermosense.chipsim import Floorplan, PowerModel, RCThermalSimulator, TileKind


def test_steady_state_matches_analytic_solution() -> None:
    fp = Floorplan.create_default(rows=4, cols=4, heterogeneous=True)
    sim = RCThermalSimulator(fp, ambient_temp_c=35.0, dt_s=0.05, auto_fan=False)
    sim.fan_speed = 0.5

    rng = np.random.default_rng(42)
    const_power = rng.uniform(1.0, 6.0, size=fp.num_tiles)
    ss_tiles, ss_hs = sim.analytic_steady_state(const_power, fan_speed=0.5)

    util = np.zeros(fp.num_tiles)
    dvfs = np.ones(fp.num_tiles, dtype=int)
    # Run 500 s (10000 steps) to reach thermal steady state (tau_hs ~ 77s -> >6.4 taus)
    for _ in range(10000):
        sim.step(util, dvfs, override_power_w=const_power)

    rel_err_tiles = np.max(np.abs(sim.temps_c - ss_tiles) / ss_tiles)
    rel_err_hs = abs(sim.heatsink_temp_c - ss_hs) / ss_hs
    assert rel_err_tiles < 0.01
    assert rel_err_hs < 0.01


def test_ten_minute_simulation_performance() -> None:
    fp = Floorplan.create_default(rows=4, cols=4, heterogeneous=True)
    sim = RCThermalSimulator(fp, ambient_temp_c=35.0, dt_s=0.05)
    util = np.full(fp.num_tiles, 0.7)
    dvfs = np.ones(fp.num_tiles, dtype=int)

    n_steps = int(600.0 / sim.dt_s)  # 10 minutes = 12,000 steps
    t0 = time.perf_counter()
    for _ in range(n_steps):
        sim.step(util, dvfs)
    elapsed = time.perf_counter() - t0

    assert elapsed < 10.0
    assert np.all(np.isfinite(sim.temps_c))


def test_heterogeneous_floorplan_and_power_model() -> None:
    fp8 = Floorplan.create_default(rows=8, cols=8, heterogeneous=True)
    assert fp8.num_tiles == 64
    assert TileKind.HOTSPOT in fp8.kinds
    assert TileKind.BIG in fp8.kinds
    assert TileKind.LITTLE in fp8.kinds

    pm = PowerModel(fp8)
    temps_cold = np.full(64, 40.0)
    temps_hot = np.full(64, 85.0)
    util = np.ones(64)
    dvfs_low = np.zeros(64, dtype=int)
    dvfs_turbo = np.full(64, 2, dtype=int)

    p_low = pm.compute_power(temps_cold, util, dvfs_low)
    p_turbo = pm.compute_power(temps_cold, util, dvfs_turbo)
    p_hot = pm.compute_power(temps_hot, util, dvfs_turbo)

    assert np.all(p_turbo > p_low)
    assert np.all(p_hot > p_turbo)  # Exponential leakage increases with T
