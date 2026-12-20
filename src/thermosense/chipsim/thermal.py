"""Vectorized HotSpot-style RC thermal network simulator."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from thermosense.chipsim.floorplan import Floorplan
from thermosense.chipsim.power import PowerModel


@dataclass
class ThermalState:
    """Instantaneous thermal and electrical state of the virtual chip."""

    temps_c: np.ndarray
    heatsink_temp_c: float
    power_w: np.ndarray
    fan_speed: float
    time_s: float


class RCThermalSimulator:
    """Compact 2-layer RC thermal network (die tiles + shared heatsink)."""

    def __init__(
        self,
        floorplan: Floorplan,
        ambient_temp_c: float = 35.0,
        dt_s: float = 0.05,
        auto_fan: bool = True,
        fan_target_temp_c: float = 70.0,
    ) -> None:
        self.floorplan = floorplan
        self.ambient_temp_c = float(ambient_temp_c)
        self.dt_s = float(dt_s)
        self.auto_fan = auto_fan
        self.fan_target_temp_c = float(fan_target_temp_c)
        self.power_model = PowerModel(floorplan)

        self.n = floorplan.num_tiles
        self._laplacian = self._build_tile_conductance_matrix()
        self._g_vert = 1.0 / floorplan.r_vertical_k_per_w

        self.temps_c = np.full(self.n, self.ambient_temp_c, dtype=np.float64)
        self.heatsink_temp_c = self.ambient_temp_c
        self.fan_speed = 0.5
        self.time_s = 0.0
        self.last_power_w = np.zeros(self.n, dtype=np.float64)

    def _build_tile_conductance_matrix(self) -> np.ndarray:
        """Build the symmetric lateral conductance matrix L between neighboring tiles."""
        n = self.n
        rows, cols = self.floorplan.rows, self.floorplan.cols
        r_lat = self.floorplan.r_lateral_k_per_w
        lap = np.zeros((n, n), dtype=np.float64)

        for r in range(rows):
            for c in range(cols):
                i = r * cols + c
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < rows and 0 <= nc < cols:
                        j = nr * cols + nc
                        g_ij = 2.0 / (r_lat[i] + r_lat[j])
                        lap[i, j] -= g_ij
                        lap[i, i] += g_ij
        return lap

    def _g_ambient(self, fan_speed: float) -> float:
        """Effective heatsink-to-ambient conductance modulated by fan/coolant speed."""
        base_g = 1.0 / self.floorplan.r_heatsink_ambient_k_per_w
        return base_g * (0.4 + 0.6 * float(np.clip(fan_speed, 0.0, 1.0)))

    def _update_fan_speed(self) -> None:
        if not self.auto_fan:
            return
        max_t = float(np.max(self.temps_c))
        # Smooth proportional fan curve between (target - 15) and (target + 15)
        raw = 0.25 + 0.75 * (max_t - (self.fan_target_temp_c - 15.0)) / 30.0
        self.fan_speed = float(np.clip(raw, 0.25, 1.0))

    def _build_system_matrix(self, fan_speed: float) -> np.ndarray:
        """Build full (N+1)x(N+1) conductance matrix A where C dT/dt = -A T + b."""
        n = self.n
        a_mat = np.zeros((n + 1, n + 1), dtype=np.float64)
        a_mat[:n, :n] = self._laplacian + np.diag(self._g_vert)
        a_mat[:n, n] = -self._g_vert
        a_mat[n, :n] = -self._g_vert
        g_amb = self._g_ambient(fan_speed)
        a_mat[n, n] = float(np.sum(self._g_vert)) + g_amb
        return a_mat

    def analytic_steady_state(
        self,
        constant_power_w: np.ndarray,
        fan_speed: float | None = None,
    ) -> tuple[np.ndarray, float]:
        """Compute exact analytic steady-state (tile_temps_c, heatsink_temp_c) for fixed power."""
        fs = self.fan_speed if fan_speed is None else fan_speed
        a_mat = self._build_system_matrix(fs)
        rhs = np.zeros(self.n + 1, dtype=np.float64)
        rhs[: self.n] = constant_power_w
        rhs[self.n] = self._g_ambient(fs) * self.ambient_temp_c
        sol = np.linalg.solve(a_mat, rhs)
        return sol[: self.n], float(sol[self.n])

    def reset(self, initial_temp_c: float | None = None) -> ThermalState:
        """Reset thermal state to ambient or specified temperature."""
        t0 = self.ambient_temp_c if initial_temp_c is None else float(initial_temp_c)
        self.temps_c.fill(t0)
        self.heatsink_temp_c = t0
        self.fan_speed = 0.5
        self.time_s = 0.0
        self.last_power_w.fill(0.0)
        return self.state()

    def state(self) -> ThermalState:
        """Return a snapshot of the current thermal state."""
        return ThermalState(
            temps_c=self.temps_c.copy(),
            heatsink_temp_c=float(self.heatsink_temp_c),
            power_w=self.last_power_w.copy(),
            fan_speed=float(self.fan_speed),
            time_s=float(self.time_s),
        )

    def step(
        self,
        utilization: np.ndarray,
        dvfs_indices: np.ndarray,
        override_power_w: np.ndarray | None = None,
    ) -> ThermalState:
        """Advance simulation by one dt_s using unconditionally stable semi-implicit Euler."""
        self._update_fan_speed()

        if override_power_w is not None:
            power_w = np.asarray(override_power_w, dtype=np.float64)
        else:
            power_w = self.power_model.compute_power(self.temps_c, utilization, dvfs_indices)

        n = self.n
        cap = np.empty(n + 1, dtype=np.float64)
        cap[:n] = self.floorplan.capacitance_j_per_k
        cap[n] = self.floorplan.heatsink_capacitance_j_per_k

        inv_dt_c = cap / self.dt_s
        a_mat = self._build_system_matrix(self.fan_speed)
        lhs = np.diag(inv_dt_c) + a_mat

        t_curr = np.empty(n + 1, dtype=np.float64)
        t_curr[:n] = self.temps_c
        t_curr[n] = self.heatsink_temp_c

        rhs = inv_dt_c * t_curr
        rhs[:n] += power_w
        rhs[n] += self._g_ambient(self.fan_speed) * self.ambient_temp_c

        t_next = np.linalg.solve(lhs, rhs)
        self.temps_c = t_next[:n]
        self.heatsink_temp_c = float(t_next[n])
        self.last_power_w = power_w
        self.time_s += self.dt_s
        return self.state()
