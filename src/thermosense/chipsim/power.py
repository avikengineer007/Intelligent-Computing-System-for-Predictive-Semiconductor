"""Vectorized per-tile dynamic + temperature-dependent leakage power model."""

from __future__ import annotations

import numpy as np

from thermosense.chipsim.floorplan import Floorplan


class PowerModel:
    """Computes per-tile dynamic and exponential leakage power."""

    def __init__(self, floorplan: Floorplan, ref_temp_c: float = 45.0) -> None:
        self.floorplan = floorplan
        self.ref_temp_c = ref_temp_c

    def compute_power(
        self,
        temps_c: np.ndarray,
        utilization: np.ndarray,
        dvfs_indices: np.ndarray,
        include_leakage: bool = True,
    ) -> np.ndarray:
        """Return per-tile total power in Watts."""
        util = np.clip(utilization, 0.0, 1.0)
        freqs = np.array(
            [self.floorplan.dvfs_states[int(i)].frequency_ghz for i in dvfs_indices],
            dtype=np.float64,
        )
        volts = np.array(
            [self.floorplan.dvfs_states[int(i)].voltage_v for i in dvfs_indices],
            dtype=np.float64,
        )

        p_dyn = self.floorplan.c_eff * (volts**2) * freqs * util * self.floorplan.hotspot_multiplier
        if not include_leakage:
            return p_dyn

        delta_t = np.clip(temps_c - self.ref_temp_c, -40.0, 90.0)
        p_leak = self.floorplan.leakage_base_w * np.exp(self.floorplan.leakage_alpha * delta_t)
        return p_dyn + p_leak
