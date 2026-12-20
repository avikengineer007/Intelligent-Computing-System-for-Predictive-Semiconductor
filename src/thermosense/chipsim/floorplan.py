"""Chip floorplan representation with heterogeneous tiles and DVFS states."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np


class TileKind(StrEnum):
    """Functional type of a chip tile."""

    BIG = "big"
    LITTLE = "little"
    HOTSPOT = "hotspot"
    CACHE = "cache"


@dataclass(frozen=True)
class DVFSState:
    """Discrete voltage-frequency operating point."""

    name: str
    frequency_ghz: float
    voltage_v: float


DEFAULT_DVFS_STATES: tuple[DVFSState, ...] = (
    DVFSState(name="low", frequency_ghz=1.2, voltage_v=0.75),
    DVFSState(name="nominal", frequency_ghz=2.4, voltage_v=0.95),
    DVFSState(name="turbo", frequency_ghz=3.6, voltage_v=1.15),
    DVFSState(name="efficient", frequency_ghz=1.9, voltage_v=0.86),
)


@dataclass
class Floorplan:
    """2D grid floorplan with per-tile thermal and electrical parameters."""

    rows: int
    cols: int
    kinds: list[TileKind]
    capacitance_j_per_k: np.ndarray
    r_vertical_k_per_w: np.ndarray
    r_lateral_k_per_w: np.ndarray
    c_eff: np.ndarray
    leakage_base_w: np.ndarray
    leakage_alpha: np.ndarray
    hotspot_multiplier: np.ndarray
    heatsink_capacitance_j_per_k: float = 120.0
    r_heatsink_ambient_k_per_w: float = 0.45
    dvfs_states: tuple[DVFSState, ...] = field(default_factory=lambda: DEFAULT_DVFS_STATES)

    @property
    def num_tiles(self) -> int:
        """Total number of tiles on the die."""
        return self.rows * self.cols

    @classmethod
    def create_default(
        cls,
        rows: int = 4,
        cols: int = 4,
        heterogeneous: bool = True,
    ) -> Floorplan:
        """Create a calibrated 2D floorplan with optional big/little/hotspot heterogeneity."""
        n = rows * cols
        kinds: list[TileKind] = []
        cap = np.full(n, 0.25, dtype=np.float64)
        r_vert = np.full(n, 1.8, dtype=np.float64)
        r_lat = np.full(n, 2.5, dtype=np.float64)
        c_eff = np.full(n, 1.6, dtype=np.float64)
        leak_base = np.full(n, 0.35, dtype=np.float64)
        leak_alpha = np.full(n, 0.028, dtype=np.float64)
        hotspot_mult = np.ones(n, dtype=np.float64)

        for r in range(rows):
            for c in range(cols):
                idx = r * cols + c
                if not heterogeneous:
                    kinds.append(TileKind.BIG)
                    continue

                is_center = (rows // 2 - 1 <= r <= rows // 2) and (cols // 2 - 1 <= c <= cols // 2)
                if is_center and (r + c) % 2 == 0:
                    kinds.append(TileKind.HOTSPOT)
                    c_eff[idx] = 2.1
                    leak_base[idx] = 0.45
                    hotspot_mult[idx] = 1.25
                elif r < rows // 2:
                    kinds.append(TileKind.BIG)
                    c_eff[idx] = 1.8
                    leak_base[idx] = 0.38
                else:
                    kinds.append(TileKind.LITTLE)
                    c_eff[idx] = 1.0
                    leak_base[idx] = 0.22
                    cap[idx] = 0.22

        return cls(
            rows=rows,
            cols=cols,
            kinds=kinds,
            capacitance_j_per_k=cap,
            r_vertical_k_per_w=r_vert,
            r_lateral_k_per_w=r_lat,
            c_eff=c_eff,
            leakage_base_w=leak_base,
            leakage_alpha=leak_alpha,
            hotspot_multiplier=hotspot_mult,
        )
