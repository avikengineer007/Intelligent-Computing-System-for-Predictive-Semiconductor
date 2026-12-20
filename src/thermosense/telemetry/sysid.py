"""System identification of RC thermal model parameters via nonlinear least squares."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares


@dataclass(frozen=True)
class SysIDResult:
    """Identified lump RC thermal parameters and trajectory fit errors."""

    r_k_per_w: float
    c_j_per_k: float
    ambient_temp_c: float
    rmse_c: float
    mae_c: float
    max_err_c: float
    pred_temps_c: np.ndarray


def simulate_lumped_rc(
    times_s: np.ndarray,
    power_w: np.ndarray,
    t0_c: float,
    r_k_per_w: float,
    c_j_per_k: float,
    ambient_temp_c: float,
) -> np.ndarray:
    """Simulate a 1-node RC thermal curve using semi-implicit Euler."""
    n = len(times_s)
    temps = np.empty(n, dtype=np.float64)
    temps[0] = t0_c
    g = 1.0 / max(r_k_per_w, 1e-6)
    c = max(c_j_per_k, 1e-6)

    for k in range(n - 1):
        dt = max(float(times_s[k + 1] - times_s[k]), 1e-4)
        c_dt = c / dt
        temps[k + 1] = (c_dt * temps[k] + power_w[k] + g * ambient_temp_c) / (c_dt + g)
    return temps


def fit_rc_from_curve(
    times_s: np.ndarray,
    temps_c: np.ndarray,
    power_w: np.ndarray,
    ambient_temp_c: float | None = None,
) -> SysIDResult:
    """Fit (R, C, [ambient_temp_c]) to a recorded heating/cooling trajectory."""
    t_arr = np.asarray(times_s, dtype=np.float64)
    y_arr = np.asarray(temps_c, dtype=np.float64)
    p_arr = np.asarray(power_w, dtype=np.float64)
    t0 = float(y_arr[0])

    if ambient_temp_c is None:
        x0 = np.array([1.0, 20.0, float(np.min(y_arr)) - 2.0])
        bounds = ([0.01, 0.05, 0.0], [20.0, 5000.0, 60.0])

        def residuals(params: np.ndarray) -> np.ndarray:
            pred = simulate_lumped_rc(t_arr, p_arr, t0, params[0], params[1], params[2])
            return pred - y_arr

        res = least_squares(residuals, x0=x0, bounds=bounds)
        r_fit, c_fit, amb_fit = float(res.x[0]), float(res.x[1]), float(res.x[2])
    else:
        amb_fit = float(ambient_temp_c)
        x0 = np.array([1.0, 20.0])
        bounds = ([0.01, 0.05], [20.0, 5000.0])

        def residuals_fixed_amb(params: np.ndarray) -> np.ndarray:
            pred = simulate_lumped_rc(t_arr, p_arr, t0, params[0], params[1], amb_fit)
            return pred - y_arr

        res = least_squares(residuals_fixed_amb, x0=x0, bounds=bounds)
        r_fit, c_fit = float(res.x[0]), float(res.x[1])

    pred = simulate_lumped_rc(t_arr, p_arr, t0, r_fit, c_fit, amb_fit)
    err = pred - y_arr
    return SysIDResult(
        r_k_per_w=r_fit,
        c_j_per_k=c_fit,
        ambient_temp_c=amb_fit,
        rmse_c=float(np.sqrt(np.mean(err**2))),
        mae_c=float(np.mean(np.abs(err))),
        max_err_c=float(np.max(np.abs(err))),
        pred_temps_c=pred,
    )


@dataclass(frozen=True)
class TwoNodeSysIDResult:
    """Identified 2-node (die + heatsink) RC parameters and trajectory fit errors."""

    r_die_hs_k_per_w: float
    c_die_j_per_k: float
    r_hs_amb_k_per_w: float
    c_hs_j_per_k: float
    ambient_temp_c: float
    rmse_c: float
    mae_c: float
    max_err_c: float
    pred_temps_c: np.ndarray


def simulate_two_node_rc(
    times_s: np.ndarray,
    power_w: np.ndarray,
    t0_c: float,
    r_die_hs: float,
    c_die: float,
    r_hs_amb: float,
    c_hs: float,
    ambient_temp_c: float,
) -> np.ndarray:
    """Simulate a 2-node (die + heatsink) RC thermal curve using semi-implicit Euler."""
    n = len(times_s)
    t_die_arr = np.empty(n, dtype=np.float64)
    t_die = float(t0_c)
    t_hs = float(t0_c)
    t_die_arr[0] = t_die

    g_v = 1.0 / max(r_die_hs, 1e-6)
    g_a = 1.0 / max(r_hs_amb, 1e-6)
    cd = max(c_die, 1e-6)
    ch = max(c_hs, 1e-6)

    for k in range(n - 1):
        dt = max(float(times_s[k + 1] - times_s[k]), 1e-4)
        cd_dt = cd / dt
        ch_dt = ch / dt
        a00 = cd_dt + g_v
        a01 = -g_v
        a10 = -g_v
        a11 = ch_dt + g_v + g_a
        b0 = cd_dt * t_die + power_w[k]
        b1 = ch_dt * t_hs + g_a * ambient_temp_c
        det = a00 * a11 - a01 * a10
        t_die = (b0 * a11 - a01 * b1) / det
        t_hs = (a00 * b1 - b0 * a10) / det
        t_die_arr[k + 1] = t_die
    return t_die_arr


def fit_two_node_rc_from_curve(
    times_s: np.ndarray,
    temps_c: np.ndarray,
    power_w: np.ndarray,
    ambient_temp_c: float,
) -> TwoNodeSysIDResult:
    """Fit 2-node (die + heatsink) RC parameters to a recorded heating/cooling curve."""
    t_arr = np.asarray(times_s, dtype=np.float64)
    y_arr = np.asarray(temps_c, dtype=np.float64)
    p_arr = np.asarray(power_w, dtype=np.float64)
    t0 = float(y_arr[0])

    x0 = np.array([0.15, 5.0, 0.6, 100.0])
    bounds = ([0.005, 0.1, 0.05, 5.0], [5.0, 200.0, 10.0, 2000.0])

    def residuals(params: np.ndarray) -> np.ndarray:
        pred = simulate_two_node_rc(
            t_arr, p_arr, t0, params[0], params[1], params[2], params[3], ambient_temp_c
        )
        return pred - y_arr

    res = least_squares(residuals, x0=x0, bounds=bounds)
    r_dh, c_d, r_ha, c_h = (float(v) for v in res.x)
    pred = simulate_two_node_rc(t_arr, p_arr, t0, r_dh, c_d, r_ha, c_h, ambient_temp_c)
    err = pred - y_arr
    return TwoNodeSysIDResult(
        r_die_hs_k_per_w=r_dh,
        c_die_j_per_k=c_d,
        r_hs_amb_k_per_w=r_ha,
        c_hs_j_per_k=c_h,
        ambient_temp_c=float(ambient_temp_c),
        rmse_c=float(np.sqrt(np.mean(err**2))),
        mae_c=float(np.mean(np.abs(err))),
        max_err_c=float(np.max(np.abs(err))),
        pred_temps_c=pred,
    )
