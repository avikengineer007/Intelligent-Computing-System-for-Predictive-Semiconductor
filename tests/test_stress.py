"""Phase 2 tests for ASTM rainflow counting and thermal stress metrics."""

from __future__ import annotations

import numpy as np

from thermosense.stress import (
    StressConstants,
    compute_spatial_gradient,
    compute_thermal_stress_score,
    compute_tile_damage,
    rainflow_count,
)


def test_rainflow_known_sequence_exact_counts() -> None:
    # Sequence: 0 -> 10 -> 2 -> 8 -> 0
    # Expected: 1 full cycle of range 6 (2<->8, mean 5) + 2 half-cycles of range 10 (0<->10, mean 5)
    seq = np.array([0.0, 5.0, 10.0, 6.0, 2.0, 5.0, 8.0, 4.0, 0.0])
    cycles = rainflow_count(seq)

    full_6 = [c for c in cycles if abs(c.range_c - 6.0) < 1e-6 and c.count == 1.0]
    half_10 = [c for c in cycles if abs(c.range_c - 10.0) < 1e-6 and c.count == 0.5]

    assert len(full_6) == 1
    assert abs(full_6[0].mean_c - 5.0) < 1e-6
    assert len(half_10) == 2
    assert sum(c.count for c in cycles) == 2.0


def test_rainflow_astm_standard_example() -> None:
    # Classic ASTM E1049-85 waveform: [-2, 1, -3, 5, -1, 3, -4, 4, -2]
    seq = np.array([-2.0, 1.0, -3.0, 5.0, -1.0, 3.0, -4.0, 4.0, -2.0])
    cycles = rainflow_count(seq)
    total_counts = sum(c.count for c in cycles)
    # 9 reversals -> 8 half-cycles equivalent total
    assert abs(total_counts - 4.0) < 1e-9
    # Inner cycle (-1, 3) has range 4, full count 1.0
    full_4 = [c for c in cycles if abs(c.range_c - 4.0) < 1e-6 and c.count == 1.0]
    assert len(full_4) >= 1


def test_coffin_manson_and_arrhenius_monotonicity() -> None:
    c = StressConstants()
    t_low = np.tile([45.0, 55.0], 20)
    t_high_amp = np.tile([40.0, 80.0], 20)
    t_hot_mean = np.tile([75.0, 85.0], 20)

    cyc_low, age_low = compute_tile_damage(t_low, dt_s=0.5, constants=c)
    cyc_amp, _ = compute_tile_damage(t_high_amp, dt_s=0.5, constants=c)
    cyc_hot, age_hot = compute_tile_damage(t_hot_mean, dt_s=0.5, constants=c)

    assert cyc_amp > cyc_low  # Larger delta-T causes quadratically more cycling damage
    assert cyc_hot > cyc_low  # Same delta-T=10C, higher mean T accelerates damage
    assert age_hot > age_low  # Higher mean T accelerates Arrhenius aging


def test_spatial_gradient_and_summary() -> None:
    temps = np.full((2, 2), 50.0)
    temps[0, 0] = 70.0
    mean_g, max_g = compute_spatial_gradient(temps.ravel(), rows=2, cols=2)
    assert abs(max_g - 20.0) < 1e-9
    assert mean_g > 0.0

    hist = np.tile(temps.ravel(), (10, 1))
    summary = compute_thermal_stress_score(hist, dt_s=0.5, rows=2, cols=2)
    assert summary.peak_temp_c == 70.0
    assert summary.max_spatial_grad_c == 20.0
    assert summary.stress_score > 0.0
