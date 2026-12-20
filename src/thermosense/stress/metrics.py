"""Thermal stress score, Coffin-Manson cycling damage, and Arrhenius aging."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from thermosense.stress.rainflow import rainflow_count

BOLTZMANN_EV_PER_K = 8.617333262e-5
CELSIUS_TO_KELVIN = 273.15


@dataclass(frozen=True)
class StressConstants:
    """Configurable physical constants for thermal stress and lifetime estimation.

    - coffin_manson_exponent (n): Empirical fatigue exponent (typical 1.9-2.5 for solder/TIM).
    - coffin_manson_scale (A_cm): Reference cycles to failure at delta_T = 1 C.
    - activation_energy_ev (E_a): Arrhenius activation energy in eV (typical 0.7 eV for Si).
    - ref_temp_c (T_ref): Reference operating temperature in Celsius.
    - arrhenius_base_rate_per_s: Baseline fractional lifetime consumed per second at T_ref.
    - min_cycle_range_c: Noise floor below which micro-fluctuations are ignored.
    """

    coffin_manson_exponent: float = 2.0
    coffin_manson_scale: float = 1.0e5
    activation_energy_ev: float = 0.7
    ref_temp_c: float = 55.0
    arrhenius_base_rate_per_s: float = 1.0e-7
    min_cycle_range_c: float = 0.1
    w_peak: float = 1.0
    w_grad: float = 0.8
    w_ramp: float = 0.5
    w_cycle: float = 15.0


@dataclass(frozen=True)
class StressSummary:
    """Aggregated thermal stress and lifetime report over a temperature trajectory."""

    peak_temp_c: float
    mean_temp_c: float
    mean_spatial_grad_c: float
    max_spatial_grad_c: float
    max_ramp_c_per_s: float
    cycling_damage: float
    aging_damage: float
    lifetime_consumed_per_tile: np.ndarray
    total_lifetime_consumed: float
    stress_score: float


def arrhenius_acceleration(temp_c: np.ndarray | float, constants: StressConstants) -> np.ndarray:
    """Compute Arrhenius acceleration factor relative to ref_temp_c."""
    t_k = np.asarray(temp_c, dtype=np.float64) + CELSIUS_TO_KELVIN
    t_ref_k = constants.ref_temp_c + CELSIUS_TO_KELVIN
    exponent = (constants.activation_energy_ev / BOLTZMANN_EV_PER_K) * (1.0 / t_ref_k - 1.0 / t_k)
    return np.exp(np.clip(exponent, -20.0, 20.0))


def compute_spatial_gradient(temps_c: np.ndarray, rows: int, cols: int) -> tuple[float, float]:
    """Compute (mean, max) absolute temperature difference across adjacent tiles."""
    grid = np.asarray(temps_c, dtype=np.float64).reshape(rows, cols)
    diffs: list[np.ndarray] = []
    if rows > 1:
        diffs.append(np.abs(grid[1:, :] - grid[:-1, :]).ravel())
    if cols > 1:
        diffs.append(np.abs(grid[:, 1:] - grid[:, :-1]).ravel())
    if not diffs:
        return 0.0, 0.0
    all_diffs = np.concatenate(diffs)
    return float(np.mean(all_diffs)), float(np.max(all_diffs))


def compute_temporal_ramp(temp_history: np.ndarray, dt_s: float) -> tuple[float, float]:
    """Compute (mean, max) temporal temperature ramp rate in C/s."""
    hist = np.asarray(temp_history, dtype=np.float64)
    if hist.shape[0] < 2 or dt_s <= 0.0:
        return 0.0, 0.0
    ramps = np.abs(np.diff(hist, axis=0)) / dt_s
    return float(np.mean(ramps)), float(np.max(ramps))


def compute_tile_damage(
    temp_series_1d: np.ndarray,
    dt_s: float,
    constants: StressConstants | None = None,
) -> tuple[float, float]:
    """Compute (cycling_damage, aging_damage) for a single tile using Miner's rule."""
    c = constants or StressConstants()
    series = np.asarray(temp_series_1d, dtype=np.float64)

    cycles = rainflow_count(series)
    cycling_dmg = 0.0
    for cyc in cycles:
        if cyc.range_c < c.min_cycle_range_c:
            continue
        nf = c.coffin_manson_scale / (cyc.range_c**c.coffin_manson_exponent)
        af = float(arrhenius_acceleration(cyc.mean_c, c))
        cycling_dmg += (cyc.count / nf) * af

    af_series = arrhenius_acceleration(series, c)
    aging_dmg = float(np.sum(c.arrhenius_base_rate_per_s * af_series * dt_s))
    return cycling_dmg, aging_dmg


def compute_thermal_stress_score(
    temp_history: np.ndarray,
    dt_s: float,
    rows: int,
    cols: int,
    constants: StressConstants | None = None,
) -> StressSummary:
    """Compute full thermal stress summary and per-tile lifetime consumed."""
    c = constants or StressConstants()
    hist = np.asarray(temp_history, dtype=np.float64)
    if hist.ndim != 2:
        raise ValueError("temp_history must have shape (T, num_tiles)")

    num_tiles = hist.shape[1]
    peak_temp = float(np.max(hist))
    mean_temp = float(np.mean(hist))

    mean_grads = []
    max_grads = []
    for t in range(hist.shape[0]):
        mg, mxg = compute_spatial_gradient(hist[t], rows, cols)
        mean_grads.append(mg)
        max_grads.append(mxg)

    mean_spatial_grad = float(np.mean(mean_grads))
    max_spatial_grad = float(np.max(max_grads))
    _, max_ramp = compute_temporal_ramp(hist, dt_s)

    cyc_arr = np.zeros(num_tiles, dtype=np.float64)
    age_arr = np.zeros(num_tiles, dtype=np.float64)
    for i in range(num_tiles):
        cyc_arr[i], age_arr[i] = compute_tile_damage(hist[:, i], dt_s, c)

    lifetime_per_tile = cyc_arr + age_arr
    total_cycling = float(np.mean(cyc_arr))
    total_aging = float(np.mean(age_arr))
    total_lifetime = float(np.mean(lifetime_per_tile))

    # Normalized composite stress score (higher = worse thermal stress)
    peak_excess = max(0.0, peak_temp - c.ref_temp_c)
    stress_score = (
        c.w_peak * peak_excess
        + c.w_grad * max_spatial_grad
        + c.w_ramp * max_ramp
        + c.w_cycle * (total_cycling * 1000.0)
    )

    return StressSummary(
        peak_temp_c=peak_temp,
        mean_temp_c=mean_temp,
        mean_spatial_grad_c=mean_spatial_grad,
        max_spatial_grad_c=max_spatial_grad,
        max_ramp_c_per_s=max_ramp,
        cycling_damage=total_cycling,
        aging_damage=total_aging,
        lifetime_consumed_per_tile=lifetime_per_tile,
        total_lifetime_consumed=total_lifetime,
        stress_score=float(stress_score),
    )
