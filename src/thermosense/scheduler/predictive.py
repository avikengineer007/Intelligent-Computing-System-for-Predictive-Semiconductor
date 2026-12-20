"""Predictive thermal-aware workload schedulers (Heuristic + MPC)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from thermosense.scheduler.base import (
    ActiveTaskInfo,
    BaseScheduler,
    ForecastBundle,
    ScheduleDecision,
    SchedulerState,
)


def _neighbor_avg(values: np.ndarray, rows: int, cols: int) -> np.ndarray:
    grid = values.reshape(rows, cols)
    acc = np.zeros_like(grid)
    cnt = np.zeros_like(grid)
    if rows > 1:
        acc[1:, :] += grid[:-1, :]
        cnt[1:, :] += 1.0
        acc[:-1, :] += grid[1:, :]
        cnt[:-1, :] += 1.0
    if cols > 1:
        acc[:, 1:] += grid[:, :-1]
        cnt[:, 1:] += 1.0
        acc[:, :-1] += grid[:, 1:]
        cnt[:, :-1] += 1.0
    return (acc / np.maximum(cnt, 1.0)).ravel()


def _spatial_grad_l2(temps: np.ndarray, rows: int, cols: int) -> float:
    grid = temps.reshape(rows, cols)
    grad = 0.0
    if rows > 1:
        grad += float(np.mean(np.abs(grid[1:, :] - grid[:-1, :])))
    if cols > 1:
        grad += float(np.mean(np.abs(grid[:, 1:] - grid[:, :-1])))
    return grad


class PredictiveHeuristicScheduler(BaseScheduler):
    """Places tasks using forecast upper bound + spatial spreading + preemptive DVFS."""

    name = "predictive_heuristic"

    def __init__(
        self,
        hysteresis_c: float = 2.5,
        preempt_temp_c: float = 46.5,
        severe_temp_c: float = 51.0,
        spatial_weight: float = 0.35,
    ) -> None:
        self.hysteresis_c = hysteresis_c
        self.preempt_temp_c = preempt_temp_c
        self.severe_temp_c = severe_temp_c
        self.spatial_weight = spatial_weight

    def _target_upper(self, state: SchedulerState, forecast: ForecastBundle | None) -> np.ndarray:
        if forecast is None:
            return state.temps_c.copy()
        # Blend 5s and 10s upper bounds (or available horizons)
        if forecast.pred_upper_c.shape[0] >= 3:
            return 0.55 * forecast.pred_upper_c[1] + 0.45 * forecast.pred_upper_c[2]
        return np.mean(forecast.pred_upper_c, axis=0)

    def decide(
        self,
        state: SchedulerState,
        forecast: ForecastBundle | None = None,
    ) -> ScheduleDecision:
        base_upper = self._target_upper(state, forecast)
        nbr_upper = _neighbor_avg(base_upper, state.rows, state.cols)
        thermal_risk = base_upper + self.spatial_weight * nbr_upper

        assignments: dict[int, int] = {}
        loads = np.zeros(state.num_tiles, dtype=np.float64)
        migrations = 0

        def score_tiles() -> np.ndarray:
            return thermal_risk + 2.8 * loads

        for t in state.active_tasks:
            curr = t.assigned_tile
            if curr is None:
                tile = int(np.argmin(score_tiles()))
                assignments[t.task_id] = tile
                loads[tile] += t.remaining_work
                continue

            scores = score_tiles()
            best = int(np.argmin(scores))
            if best != curr and (thermal_risk[curr] - thermal_risk[best]) > self.hysteresis_c:
                assignments[t.task_id] = best
                loads[best] += t.remaining_work
                migrations += 1
            else:
                assignments[t.task_id] = curr
                loads[curr] += t.remaining_work

        for t in state.queued_tasks:
            tile = int(np.argmin(score_tiles()))
            assignments[t.task_id] = tile
            loads[tile] += t.remaining_work

        # Preemptive DVFS based on predicted upper bound & deadline slack
        urgent_tiles = np.zeros(state.num_tiles, dtype=bool)
        for t in state.active_tasks + state.queued_tasks:
            tile = assignments.get(t.task_id)
            if tile is not None and (t.deadline_s - state.time_s) < max(
                1.5, t.remaining_work * 1.4
            ):
                urgent_tiles[tile] = True

        dvfs = np.ones(state.num_tiles, dtype=int)
        for i in range(state.num_tiles):
            if base_upper[i] >= self.severe_temp_c or (
                base_upper[i] >= self.preempt_temp_c and not urgent_tiles[i]
            ):
                dvfs[i] = 0
            else:
                dvfs[i] = 1

        return ScheduleDecision(assignments=assignments, dvfs_indices=dvfs, migrations=migrations)


@dataclass
class MPCWeights:
    """Cost function weights for Model Predictive Control scheduler."""

    w_peak: float = 2.5
    w_excess: float = 0.45
    w_grad: float = 1.2
    w_cycling: float = 0.8
    w_throughput: float = 2.3
    w_migration: float = 1.5
    w_deadline: float = 8.0
    soft_temp_limit_c: float = 45.8


class MPCScheduler(BaseScheduler):
    """Model Predictive Control scheduler optimizing placement + DVFS over forecast horizon."""

    name = "mpc"

    # Relative power and speed factors for DVFS states (0=low, 1=nominal, 2=turbo, 3=efficient)
    _DVFS_POWER = np.array([0.38, 1.0, 2.05, 0.65], dtype=np.float64)
    _DVFS_SPEED = np.array([0.50, 1.0, 1.50, 0.80], dtype=np.float64)

    def __init__(
        self,
        weights: MPCWeights | None = None,
        thermal_gain_c_per_unit_power: float = 6.5,
        hysteresis_c: float = 2.0,
    ) -> None:
        self.w = weights or MPCWeights()
        self.gain = thermal_gain_c_per_unit_power
        self.hysteresis_c = hysteresis_c

    def _base_forecast(self, state: SchedulerState, forecast: ForecastBundle | None) -> np.ndarray:
        if forecast is None:
            return state.temps_c.copy()
        if forecast.pred_upper_c.shape[0] >= 3:
            return 0.5 * forecast.pred_upper_c[1] + 0.5 * forecast.pred_upper_c[2]
        return np.mean(forecast.pred_upper_c, axis=0)

    def _evaluate_cost(
        self,
        state: SchedulerState,
        base_upper: np.ndarray,
        tile_power_proxy: np.ndarray,
        dvfs: np.ndarray,
        tile_loads: np.ndarray,
        min_slack: np.ndarray,
        migrations: int,
    ) -> float:
        curr_power_proxy = state.utilization * self._DVFS_POWER[np.clip(state.current_dvfs, 0, 3)]
        delta_p = tile_power_proxy - curr_power_proxy
        pred_t = base_upper + self.gain * delta_p

        peak_cost = float(np.max(pred_t))
        excess_cost = float(np.sum(np.maximum(0.0, pred_t - self.w.soft_temp_limit_c)))
        grad_cost = _spatial_grad_l2(pred_t, state.rows, state.cols)
        cycling_cost = float(np.mean((pred_t - state.temps_c) ** 2))

        speeds = self._DVFS_SPEED[dvfs]
        active_mask = tile_loads > 0.0
        # Reward turbo slightly on cool tiles while penalizing slow execution on loaded tiles
        tp_loss = float(np.sum(np.where(active_mask, np.maximum(-0.25, 1.0 - speeds), 0.0)))
        deadline_risk = float(
            np.sum(
                np.where(
                    active_mask & (min_slack < (tile_loads / np.maximum(speeds, 0.25)) * 0.95),
                    1.0,
                    0.0,
                )
            )
        )
        return (
            self.w.w_peak * peak_cost
            + self.w.w_excess * excess_cost
            + self.w.w_grad * grad_cost
            + self.w.w_cycling * cycling_cost
            + self.w.w_throughput * tp_loss
            + self.w.w_migration * float(migrations)
            + self.w.w_deadline * deadline_risk
        )

    def decide(
        self,
        state: SchedulerState,
        forecast: ForecastBundle | None = None,
    ) -> ScheduleDecision:
        base_upper = self._base_forecast(state, forecast)
        n = state.num_tiles
        assignments: dict[int, int] = {}
        tile_loads = np.zeros(n, dtype=np.float64)
        tile_pwr = np.zeros(n, dtype=np.float64)
        min_slack = np.full(n, 999.0, dtype=np.float64)
        migrations = 0

        # Step 1: Place/migrate tasks greedily against predicted thermal + load cost
        def _place_cost(tile_idx: int, task: ActiveTaskInfo) -> float:
            p_add = task.power_scale
            est_t = base_upper[tile_idx] + self.gain * p_add
            return float(est_t + 3.0 * tile_loads[tile_idx])

        for t in state.active_tasks:
            curr = t.assigned_tile
            if curr is None:
                best = min(range(n), key=lambda idx: _place_cost(idx, t))
                assignments[t.task_id] = best
            else:
                best = min(range(n), key=lambda idx: _place_cost(idx, t))
                if (
                    best != curr
                    and (_place_cost(curr, t) - _place_cost(best, t)) > self.hysteresis_c
                ):
                    assignments[t.task_id] = best
                    migrations += 1
                else:
                    assignments[t.task_id] = curr

            chosen = assignments[t.task_id]
            tile_loads[chosen] += t.remaining_work
            tile_pwr[chosen] = min(1.0, tile_pwr[chosen] + t.power_scale)
            min_slack[chosen] = min(min_slack[chosen], t.deadline_s - state.time_s)

        for t in state.queued_tasks:
            best = min(range(n), key=lambda idx: _place_cost(idx, t))
            assignments[t.task_id] = best
            tile_loads[best] += t.remaining_work
            tile_pwr[best] = min(1.0, tile_pwr[best] + t.power_scale)
            min_slack[best] = min(min_slack[best], t.deadline_s - state.time_s)

        # Step 2: Coordinate-descent optimization of per-tile DVFS (0, 1, 2)
        dvfs = np.ones(n, dtype=int)
        best_cost = self._evaluate_cost(
            state,
            base_upper,
            tile_pwr * self._DVFS_POWER[dvfs],
            dvfs,
            tile_loads,
            min_slack,
            migrations,
        )
        for i in range(n):
            if tile_loads[i] <= 0.0:
                dvfs[i] = 0
                continue
            best_d = int(dvfs[i])
            for cand_d in (0, 3, 1, 2):
                dvfs[i] = cand_d
                c = self._evaluate_cost(
                    state,
                    base_upper,
                    tile_pwr * self._DVFS_POWER[dvfs],
                    dvfs,
                    tile_loads,
                    min_slack,
                    migrations,
                )
                if c < best_cost:
                    best_cost = c
                    best_d = cand_d
            dvfs[i] = best_d

        return ScheduleDecision(assignments=assignments, dvfs_indices=dvfs, migrations=migrations)
