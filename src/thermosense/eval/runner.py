"""Closed-loop episode simulation runner for evaluating scheduling policies."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from thermosense.chipsim import Floorplan, RCThermalSimulator, TileKind
from thermosense.scheduler import (
    ActiveTaskInfo,
    BaseScheduler,
    CoolestCoreScheduler,
    ForecastBundle,
    SchedulerState,
)
from thermosense.stress import StressConstants, compute_thermal_stress_score
from thermosense.workloads import TaskSpec, WorkloadTrace


@dataclass
class EpisodeMetrics:
    """Summary metrics for a single simulated workload episode."""

    policy: str
    workload: str
    seed: int
    peak_temp_c: float
    mean_temp_c: float
    time_above_threshold_s: float
    mean_spatial_grad_c: float
    max_spatial_grad_c: float
    cycling_damage: float
    aging_damage: float
    total_lifetime_consumed: float
    stress_score: float
    completed_tasks: int
    total_tasks: int
    throughput_tasks_per_s: float
    makespan_s: float
    deadline_misses: int
    energy_j: float
    migrations: int
    avg_decision_latency_ms: float
    watchdog_triggers: int


@dataclass
class EpisodeResult:
    """Metrics plus recorded trajectories from an episode."""

    metrics: EpisodeMetrics
    times_s: np.ndarray
    temp_history: np.ndarray
    power_history: np.ndarray
    util_history: np.ndarray
    dvfs_history: np.ndarray
    events: list[str]


ForecasterFn = Callable[[np.ndarray, np.ndarray, np.ndarray, np.ndarray], ForecastBundle]


def _tile_speed_factor(floorplan: Floorplan, dvfs_idx: int, tile_idx: int) -> float:
    base_freq = floorplan.dvfs_states[int(dvfs_idx)].frequency_ghz / 2.4
    kind = floorplan.kinds[tile_idx]
    kind_mult = 1.15 if kind in (TileKind.BIG, TileKind.HOTSPOT) else 0.85
    return base_freq * kind_mult


def simulate_episode(
    floorplan: Floorplan,
    trace: WorkloadTrace,
    scheduler: BaseScheduler,
    dt_s: float = 0.05,
    control_period_s: float = 0.5,
    temp_threshold_c: float = 75.0,
    watchdog_temp_c: float = 95.0,
    stress_constants: StressConstants | None = None,
    forecaster: ForecasterFn | None = None,
    sensor_noise_std_c: float = 0.0,
    sensor_dropout_prob: float = 0.0,
    sim_floorplan: Floorplan | None = None,
    obs_seed: int = 0,
) -> EpisodeResult:
    """Simulate a full workload trace on the chip with closed-loop scheduling."""
    actual_fp = sim_floorplan if sim_floorplan is not None else floorplan
    sim = RCThermalSimulator(actual_fp, ambient_temp_c=35.0, dt_s=dt_s)
    rng = np.random.default_rng(obs_seed)
    fallback_scheduler = CoolestCoreScheduler(default_dvfs=0, hysteresis_c=2.0)

    n_tiles = actual_fp.num_tiles
    total_steps = int(np.ceil(trace.duration_s / dt_s))
    control_every = max(1, int(round(control_period_s / dt_s)))

    sorted_tasks = sorted(trace.tasks, key=lambda t: t.arrival_s)
    next_task_idx = 0
    active: dict[int, ActiveTaskInfo] = {}
    task_specs: dict[int, TaskSpec] = {}
    dvfs = np.ones(n_tiles, dtype=int)
    util = np.zeros(n_tiles, dtype=np.float64)

    temp_hist = np.zeros((total_steps, n_tiles), dtype=np.float64)
    power_hist = np.zeros((total_steps, n_tiles), dtype=np.float64)
    util_hist = np.zeros((total_steps, n_tiles), dtype=np.float64)
    dvfs_hist = np.zeros((total_steps, n_tiles), dtype=int)
    times = np.zeros(total_steps, dtype=np.float64)

    completed_tasks = 0
    deadline_misses = 0
    last_completion_s = 0.0
    total_migrations = 0
    watchdog_triggers = 0
    decision_latencies_ms: list[float] = []
    events: list[str] = []

    last_valid_temps = sim.temps_c.copy()

    for step_idx in range(total_steps):
        t_now = step_idx * dt_s

        # Enqueue arriving tasks
        newly_arrived: list[ActiveTaskInfo] = []
        while next_task_idx < len(sorted_tasks) and sorted_tasks[next_task_idx].arrival_s <= t_now:
            spec = sorted_tasks[next_task_idx]
            task_specs[spec.task_id] = spec
            newly_arrived.append(
                ActiveTaskInfo(
                    task_id=spec.task_id,
                    remaining_work=spec.work_units,
                    power_scale=spec.power_scale,
                    deadline_s=spec.deadline_s,
                    priority=spec.priority,
                    assigned_tile=None,
                    preferred_tile=spec.preferred_tile,
                )
            )
            next_task_idx += 1

        if step_idx % control_every == 0 or newly_arrived:
            # Observe temperatures with optional sensor noise & dropout
            obs_temps = sim.temps_c.copy()
            if sensor_noise_std_c > 0.0:
                obs_temps += rng.normal(0.0, sensor_noise_std_c, size=n_tiles)
            if sensor_dropout_prob > 0.0:
                mask = rng.random(n_tiles) < sensor_dropout_prob
                obs_temps = np.where(mask, last_valid_temps, obs_temps)
                last_valid_temps = np.where(mask, last_valid_temps, obs_temps)
            else:
                last_valid_temps = obs_temps

            forecast: ForecastBundle | None = None
            if forecaster is not None and step_idx > 0:
                forecast = forecaster(
                    temp_hist[:step_idx],
                    power_hist[:step_idx],
                    util_hist[:step_idx],
                    dvfs_hist[:step_idx],
                )

            # Emergency watchdog check
            max_obs = float(np.max(obs_temps))
            max_pred = float(np.max(forecast.pred_upper_c)) if forecast is not None else max_obs
            use_watchdog = max(max_obs, max_pred) >= watchdog_temp_c

            state = SchedulerState(
                time_s=t_now,
                temps_c=obs_temps,
                utilization=util.copy(),
                current_dvfs=dvfs.copy(),
                active_tasks=list(active.values()),
                queued_tasks=newly_arrived,
                num_tiles=n_tiles,
                rows=actual_fp.rows,
                cols=actual_fp.cols,
            )

            t0 = time.perf_counter()
            if use_watchdog:
                decision = fallback_scheduler.decide(state, None)
                watchdog_triggers += 1
                events.append(
                    f"t={t_now:.2f}s WATCHDOG triggered (max={max(max_obs, max_pred):.1f}C)"
                )
            else:
                decision = scheduler.decide(state, forecast)
            decision_latencies_ms.append((time.perf_counter() - t0) * 1000.0)

            for t_info in newly_arrived:
                active[t_info.task_id] = t_info
            for tid, tile in decision.assignments.items():
                if tid in active:
                    active[tid].assigned_tile = int(tile)

            dvfs = np.clip(decision.dvfs_indices, 0, len(actual_fp.dvfs_states) - 1)
            total_migrations += decision.migrations
            if decision.migrations > 0:
                events.append(f"t={t_now:.2f}s migrated {decision.migrations} task(s)")
        else:
            for t_info in newly_arrived:
                t_info.assigned_tile = t_info.task_id % n_tiles
                active[t_info.task_id] = t_info

        # Compute per-tile utilization from assigned active tasks
        util.fill(0.0)
        tasks_per_tile: dict[int, list[ActiveTaskInfo]] = {}
        for t_info in active.values():
            tile = 0 if t_info.assigned_tile is None else t_info.assigned_tile
            tasks_per_tile.setdefault(tile, []).append(t_info)
            util[tile] = min(1.0, util[tile] + t_info.power_scale)

        # Advance thermal simulator
        sim_state = sim.step(util, dvfs)

        # Advance task execution (shared CPU time on tile)
        finished_ids: list[int] = []
        for tile, tile_tasks in tasks_per_tile.items():
            speed = _tile_speed_factor(actual_fp, int(dvfs[tile]), tile) / len(tile_tasks)
            for t_info in tile_tasks:
                t_info.remaining_work -= speed * dt_s
                if t_info.remaining_work <= 0.0:
                    finished_ids.append(t_info.task_id)

        for tid in finished_ids:
            active.pop(tid, None)
            completed_tasks += 1
            last_completion_s = t_now + dt_s
            if (t_now + dt_s) > task_specs[tid].deadline_s:
                deadline_misses += 1

        times[step_idx] = t_now
        temp_hist[step_idx] = sim_state.temps_c
        power_hist[step_idx] = sim_state.power_w
        util_hist[step_idx] = util
        dvfs_hist[step_idx] = dvfs

    stress = compute_thermal_stress_score(
        temp_hist,
        dt_s=dt_s,
        rows=actual_fp.rows,
        cols=actual_fp.cols,
        constants=stress_constants,
    )
    time_above = float(np.sum(np.max(temp_hist, axis=1) >= temp_threshold_c) * dt_s)
    energy_j = float(np.sum(power_hist) * dt_s)
    makespan = last_completion_s if completed_tasks > 0 else trace.duration_s
    throughput = completed_tasks / max(trace.duration_s, 1e-6)

    metrics = EpisodeMetrics(
        policy=scheduler.name,
        workload=trace.kind.value,
        seed=trace.seed,
        peak_temp_c=stress.peak_temp_c,
        mean_temp_c=stress.mean_temp_c,
        time_above_threshold_s=time_above,
        mean_spatial_grad_c=stress.mean_spatial_grad_c,
        max_spatial_grad_c=stress.max_spatial_grad_c,
        cycling_damage=stress.cycling_damage,
        aging_damage=stress.aging_damage,
        total_lifetime_consumed=stress.total_lifetime_consumed,
        stress_score=stress.stress_score,
        completed_tasks=completed_tasks,
        total_tasks=len(trace.tasks),
        throughput_tasks_per_s=float(throughput),
        makespan_s=float(makespan),
        deadline_misses=deadline_misses,
        energy_j=energy_j,
        migrations=total_migrations,
        avg_decision_latency_ms=float(np.mean(decision_latencies_ms))
        if decision_latencies_ms
        else 0.0,
        watchdog_triggers=watchdog_triggers,
    )
    return EpisodeResult(
        metrics=metrics,
        times_s=times,
        temp_history=temp_hist,
        power_history=power_hist,
        util_history=util_hist,
        dvfs_history=dvfs_hist,
        events=events,
    )
