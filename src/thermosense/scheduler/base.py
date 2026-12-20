"""Common scheduler interface, state, and forecast data structures."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass
class ActiveTaskInfo:
    """Lightweight view of an active or queued task for scheduling."""

    task_id: int
    remaining_work: float
    power_scale: float
    deadline_s: float
    priority: int
    assigned_tile: int | None = None
    preferred_tile: int | None = None


@dataclass
class ForecastBundle:
    """Multi-horizon temperature and stress forecast passed to predictive schedulers."""

    horizons_s: list[int]
    pred_temps_c: np.ndarray  # shape: (num_horizons, num_tiles)
    pred_upper_c: np.ndarray  # shape: (num_horizons, num_tiles)
    pred_stress_score: float


@dataclass
class SchedulerState:
    """Observable chip and queue state at a control tick."""

    time_s: float
    temps_c: np.ndarray
    utilization: np.ndarray
    current_dvfs: np.ndarray
    active_tasks: list[ActiveTaskInfo]
    queued_tasks: list[ActiveTaskInfo]
    num_tiles: int
    rows: int
    cols: int


@dataclass
class ScheduleDecision:
    """Placement and DVFS decision returned by a scheduler."""

    assignments: dict[int, int]
    dvfs_indices: np.ndarray
    migrations: int = 0


class BaseScheduler(ABC):
    """Abstract base class for all baseline and predictive schedulers."""

    name: str = "base"

    @abstractmethod
    def decide(
        self,
        state: SchedulerState,
        forecast: ForecastBundle | None = None,
    ) -> ScheduleDecision:
        """Compute task-to-tile placement and per-tile DVFS states."""
