"""Sliding-window dataset builder for multi-horizon thermal forecasting."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from thermosense.chipsim import Floorplan
from thermosense.eval.runner import EpisodeResult, simulate_episode
from thermosense.scheduler import (
    CoolestCoreScheduler,
    LeastLoadedScheduler,
    RoundRobinScheduler,
)
from thermosense.workloads import WorkloadKind, generate_workload


@dataclass
class ThermalDataset:
    """Windowed multi-horizon dataset for thermal and stress forecasting."""

    x_seq: np.ndarray  # (M, W, N, F) per-tile sequence features
    x_flat: np.ndarray  # (M, N, D_flat) per-tile summary features for tabular/ARX models
    current_temps: np.ndarray  # (M, N)
    y_temps: np.ndarray  # (M, H, N)
    y_stress: np.ndarray  # (M,)
    workloads: list[str]
    horizons_s: list[int]


def _neighbor_mean(temps_c: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """Compute 4-neighbor mean temperature for each tile. Supports (..., N)."""
    orig_shape = temps_c.shape
    grid = temps_c.reshape(*orig_shape[:-1], rows, cols)
    acc = np.zeros_like(grid)
    cnt = np.zeros_like(grid)
    if rows > 1:
        acc[..., 1:, :] += grid[..., :-1, :]
        cnt[..., 1:, :] += 1.0
        acc[..., :-1, :] += grid[..., 1:, :]
        cnt[..., :-1, :] += 1.0
    if cols > 1:
        acc[..., :, 1:] += grid[..., :, :-1]
        cnt[..., :, 1:] += 1.0
        acc[..., :, :-1] += grid[..., :, 1:]
        cnt[..., :, :-1] += 1.0
    mean_nbr = acc / np.maximum(cnt, 1.0)
    return mean_nbr.reshape(orig_shape)


def extract_window_features(
    temp_win: np.ndarray,
    power_win: np.ndarray,
    util_win: np.ndarray,
    dvfs_win: np.ndarray,
    rows: int,
    cols: int,
    dvfs_freqs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract (x_seq, x_flat) for a single window of shape (W, N).

    x_seq shape: (W, N, 7) -> [temp - 35, dT, nbr_temp - temp, power, util, freq, chip_mean - temp]
    x_flat shape: (N, 12) -> tabular summary features per tile
    """
    w, n = temp_win.shape
    dt_temp = np.zeros_like(temp_win)
    if w > 1:
        dt_temp[1:] = temp_win[1:] - temp_win[:-1]
    nbr_temp = _neighbor_mean(temp_win, rows, cols)
    freqs = dvfs_freqs[np.clip(dvfs_win, 0, len(dvfs_freqs) - 1)]
    chip_mean_seq = np.repeat(np.mean(temp_win, axis=1, keepdims=True), n, axis=1)

    x_seq = np.stack(
        [
            temp_win - 35.0,
            dt_temp,
            nbr_temp - temp_win,
            power_win,
            util_win,
            freqs,
            chip_mean_seq - temp_win,
        ],
        axis=-1,
    )

    t_curr = temp_win[-1]
    t_mean_w = np.mean(temp_win, axis=0)
    t_max_w = np.max(temp_win, axis=0)
    t_slope = (temp_win[-1] - temp_win[0]) / max(w - 1, 1)
    t_recent_slope = (temp_win[-1] - temp_win[max(0, w - 3)]) / max(min(2, w - 1), 1)
    p_curr = power_win[-1]
    p_mean_w = np.mean(power_win, axis=0)
    u_curr = util_win[-1]
    u_mean_w = np.mean(util_win, axis=0)
    f_curr = freqs[-1]
    nbr_curr = nbr_temp[-1]
    chip_mean_t = np.full(n, float(np.mean(t_curr)))

    x_flat = np.stack(
        [
            t_curr,
            t_mean_w,
            t_max_w,
            t_slope,
            t_recent_slope,
            nbr_curr,
            chip_mean_t,
            p_curr,
            p_mean_w,
            u_curr,
            u_mean_w,
            f_curr,
        ],
        axis=-1,
    )
    return x_seq.astype(np.float32), x_flat.astype(np.float32)


def build_dataset_from_episodes(
    episodes: list[EpisodeResult],
    floorplan: Floorplan,
    horizons_s: list[int] | None = None,
    history_s: float = 10.0,
    dt_s: float = 0.05,
    sample_every_s: float = 0.5,
) -> ThermalDataset:
    """Build sliding-window samples from simulated episodes."""
    horizons = horizons_s or [1, 5, 10, 30]
    stride = max(1, int(round(sample_every_s / dt_s)))
    win_steps = max(2, int(round(history_s / sample_every_s)))
    horizon_steps = [max(1, int(round(h / sample_every_s))) for h in horizons]
    max_h = max(horizon_steps)
    dvfs_freqs = np.array([s.frequency_ghz for s in floorplan.dvfs_states], dtype=np.float64)

    x_seqs: list[np.ndarray] = []
    x_flats: list[np.ndarray] = []
    curr_ts: list[np.ndarray] = []
    y_temps: list[np.ndarray] = []
    y_stresses: list[float] = []
    workloads: list[str] = []

    for ep in episodes:
        t_ds = ep.temp_history[::stride]
        p_ds = ep.power_history[::stride]
        u_ds = ep.util_history[::stride]
        d_ds = ep.dvfs_history[::stride]
        total_ds = len(t_ds)

        for idx in range(win_steps, total_ds - max_h):
            x_s, x_f = extract_window_features(
                t_ds[idx - win_steps : idx],
                p_ds[idx - win_steps : idx],
                u_ds[idx - win_steps : idx],
                d_ds[idx - win_steps : idx],
                floorplan.rows,
                floorplan.cols,
                dvfs_freqs,
            )
            targets = np.stack([t_ds[idx + h - 1] for h in horizon_steps], axis=0)
            future_win = t_ds[idx : idx + max_h]
            peak_excess = max(0.0, float(np.max(future_win)) - 55.0)
            mean_swing = float(np.mean(np.max(future_win, axis=0) - np.min(future_win, axis=0)))
            stress_target = peak_excess + 0.8 * mean_swing

            x_seqs.append(x_s)
            x_flats.append(x_f)
            curr_ts.append(t_ds[idx - 1].astype(np.float32))
            y_temps.append(targets.astype(np.float32))
            y_stresses.append(stress_target)
            workloads.append(ep.metrics.workload)

    return ThermalDataset(
        x_seq=np.stack(x_seqs, axis=0),
        x_flat=np.stack(x_flats, axis=0),
        current_temps=np.stack(curr_ts, axis=0),
        y_temps=np.stack(y_temps, axis=0),
        y_stress=np.asarray(y_stresses, dtype=np.float32),
        workloads=workloads,
        horizons_s=horizons,
    )


def generate_diverse_episodes(
    floorplan: Floorplan,
    workload_kinds: list[WorkloadKind],
    seeds: list[int],
    duration_s: float = 90.0,
) -> list[EpisodeResult]:
    """Generate diverse closed-loop episodes for training and LOO evaluation."""
    episodes: list[EpisodeResult] = []
    schedulers = [
        RoundRobinScheduler(default_dvfs=1),
        LeastLoadedScheduler(default_dvfs=2),
        CoolestCoreScheduler(default_dvfs=1),
    ]
    for kind in workload_kinds:
        for i, seed in enumerate(seeds):
            trace = generate_workload(
                kind, duration_s=duration_s, seed=seed, num_tiles=floorplan.num_tiles
            )
            sched = schedulers[i % len(schedulers)]
            episodes.append(simulate_episode(floorplan, trace, sched))
    return episodes


def split_leave_one_workload_out(
    dataset: ThermalDataset,
    held_out_workload: str,
) -> tuple[ThermalDataset, ThermalDataset]:
    """Split a ThermalDataset into (train_ds, test_ds) by holding out one workload type."""
    mask_test = np.array([w == held_out_workload for w in dataset.workloads], dtype=bool)
    mask_train = ~mask_test

    def _subset(mask: np.ndarray) -> ThermalDataset:
        return ThermalDataset(
            x_seq=dataset.x_seq[mask],
            x_flat=dataset.x_flat[mask],
            current_temps=dataset.current_temps[mask],
            y_temps=dataset.y_temps[mask],
            y_stress=dataset.y_stress[mask],
            workloads=[w for w, m in zip(dataset.workloads, mask, strict=True) if m],
            horizons_s=dataset.horizons_s,
        )

    return _subset(mask_train), _subset(mask_test)
