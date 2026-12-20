"""Baseline reactive and load-balancing workload schedulers."""

from __future__ import annotations

import numpy as np

from thermosense.scheduler.base import (
    BaseScheduler,
    ForecastBundle,
    ScheduleDecision,
    SchedulerState,
)


def _tile_loads(state: SchedulerState, assignments: dict[int, int]) -> np.ndarray:
    loads = np.zeros(state.num_tiles, dtype=np.float64)
    for task in state.active_tasks + state.queued_tasks:
        tile = assignments.get(task.task_id)
        if tile is not None:
            loads[tile] += task.remaining_work
    return loads


class RoundRobinScheduler(BaseScheduler):
    """Assigns newly arrived tasks in round-robin order without migration."""

    name = "round_robin"

    def __init__(self, default_dvfs: int = 1) -> None:
        self.default_dvfs = default_dvfs
        self._cursor = 0

    def decide(
        self,
        state: SchedulerState,
        forecast: ForecastBundle | None = None,
    ) -> ScheduleDecision:
        assignments: dict[int, int] = {}
        for t in state.active_tasks:
            if t.assigned_tile is not None:
                assignments[t.task_id] = t.assigned_tile

        for t in state.queued_tasks:
            assignments[t.task_id] = self._cursor % state.num_tiles
            self._cursor += 1

        dvfs = np.full(state.num_tiles, self.default_dvfs, dtype=int)
        return ScheduleDecision(assignments=assignments, dvfs_indices=dvfs, migrations=0)


class LeastLoadedScheduler(BaseScheduler):
    """Places new tasks on the tile with the lowest remaining work."""

    name = "least_loaded"

    def __init__(self, default_dvfs: int = 1) -> None:
        self.default_dvfs = default_dvfs

    def decide(
        self,
        state: SchedulerState,
        forecast: ForecastBundle | None = None,
    ) -> ScheduleDecision:
        assignments: dict[int, int] = {}
        for t in state.active_tasks:
            if t.assigned_tile is not None:
                assignments[t.task_id] = t.assigned_tile

        loads = _tile_loads(state, assignments)
        for t in state.queued_tasks:
            tile = int(np.argmin(loads))
            assignments[t.task_id] = tile
            loads[tile] += t.remaining_work

        dvfs = np.full(state.num_tiles, self.default_dvfs, dtype=int)
        return ScheduleDecision(assignments=assignments, dvfs_indices=dvfs, migrations=0)


class CoolestCoreScheduler(BaseScheduler):
    """Places tasks on the coolest tile and migrates with thermal hysteresis."""

    name = "coolest_core"

    def __init__(self, default_dvfs: int = 1, hysteresis_c: float = 3.0) -> None:
        self.default_dvfs = default_dvfs
        self.hysteresis_c = hysteresis_c

    def decide(
        self,
        state: SchedulerState,
        forecast: ForecastBundle | None = None,
    ) -> ScheduleDecision:
        assignments: dict[int, int] = {}
        migrations = 0
        loads = np.zeros(state.num_tiles, dtype=np.float64)

        # Effective temperature penalizes already-loaded tiles to avoid stacking
        def eff_temp() -> np.ndarray:
            return state.temps_c + 2.5 * loads

        for t in state.active_tasks:
            curr = t.assigned_tile
            if curr is None:
                tile = int(np.argmin(eff_temp()))
                assignments[t.task_id] = tile
                loads[tile] += t.remaining_work
                continue

            scores = eff_temp()
            best = int(np.argmin(scores))
            if best != curr and (state.temps_c[curr] - state.temps_c[best]) > self.hysteresis_c:
                assignments[t.task_id] = best
                loads[best] += t.remaining_work
                migrations += 1
            else:
                assignments[t.task_id] = curr
                loads[curr] += t.remaining_work

        for t in state.queued_tasks:
            tile = int(np.argmin(eff_temp()))
            assignments[t.task_id] = tile
            loads[tile] += t.remaining_work

        dvfs = np.full(state.num_tiles, self.default_dvfs, dtype=int)
        return ScheduleDecision(assignments=assignments, dvfs_indices=dvfs, migrations=migrations)


class ReactiveDVFSScheduler(CoolestCoreScheduler):
    """Coolest-core placement + reactive DVFS throttling above temperature thresholds."""

    name = "reactive_dvfs"

    def __init__(
        self,
        throttle_temp_c: float = 72.0,
        severe_temp_c: float = 80.0,
        hysteresis_c: float = 3.0,
    ) -> None:
        super().__init__(default_dvfs=2, hysteresis_c=hysteresis_c)
        self.throttle_temp_c = throttle_temp_c
        self.severe_temp_c = severe_temp_c

    def decide(
        self,
        state: SchedulerState,
        forecast: ForecastBundle | None = None,
    ) -> ScheduleDecision:
        decision = super().decide(state, forecast)
        dvfs = np.full(state.num_tiles, 2, dtype=int)  # turbo by default
        for i in range(state.num_tiles):
            temp = state.temps_c[i]
            if temp >= self.severe_temp_c:
                dvfs[i] = 0  # low
            elif temp >= self.throttle_temp_c:
                dvfs[i] = 1  # nominal
        decision.dvfs_indices = dvfs
        return decision
