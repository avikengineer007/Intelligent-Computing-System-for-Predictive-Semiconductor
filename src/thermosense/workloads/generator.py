"""Synthetic and replayed workload trace generators."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from thermosense.workloads.types import TaskSpec, WorkloadKind, WorkloadTrace


def generate_workload(
    kind: WorkloadKind,
    duration_s: float = 120.0,
    seed: int = 42,
    num_tiles: int = 16,
) -> WorkloadTrace:
    """Generate a deterministic synthetic workload trace for the given profile."""
    rng = np.random.default_rng(seed)
    tasks: list[TaskSpec] = []
    t = 0.0
    task_id = 0

    while t < duration_s - 1.0:
        if kind == WorkloadKind.CPU_BOUND:
            dt = float(rng.uniform(0.3, 0.8))
            work = float(rng.uniform(2.5, 5.5))
            pwr = float(rng.uniform(0.8, 1.0))
            slack = float(rng.uniform(3.0, 6.0))
            pref = None
        elif kind == WorkloadKind.MEMORY_BOUND:
            dt = float(rng.uniform(0.4, 1.0))
            work = float(rng.uniform(2.0, 4.5))
            pwr = float(rng.uniform(0.35, 0.55))
            slack = float(rng.uniform(4.0, 8.0))
            pref = None
        elif kind == WorkloadKind.BURSTY:
            in_burst = (int(t) // 18) % 2 == 0
            dt = float(rng.uniform(0.15, 0.35)) if in_burst else float(rng.uniform(2.0, 4.0))
            work = float(rng.uniform(1.5, 3.5)) if in_burst else float(rng.uniform(0.8, 1.5))
            pwr = float(rng.uniform(0.85, 1.0)) if in_burst else 0.3
            slack = float(rng.uniform(2.5, 5.0))
            pref = None
        elif kind == WorkloadKind.PERIODIC:
            dt = 1.5
            work = 2.4
            pwr = 0.75 if (task_id % 3 != 0) else 0.95
            slack = 4.0
            pref = None
        elif kind == WorkloadKind.PHASE_CHANGING:
            phase = int(t // 25.0) % 3
            if phase == 0:
                dt, work, pwr = float(rng.uniform(0.25, 0.5)), float(rng.uniform(2.0, 4.0)), 0.92
            elif phase == 1:
                dt, work, pwr = float(rng.uniform(0.8, 1.5)), float(rng.uniform(1.0, 2.0)), 0.40
            else:
                dt, work, pwr = float(rng.uniform(0.4, 0.9)), float(rng.uniform(2.5, 4.5)), 0.72
            slack = float(rng.uniform(3.0, 6.0))
            pref = None
        elif kind == WorkloadKind.ADVERSARIAL_HOTSPOT:
            dt = float(rng.uniform(0.25, 0.55))
            work = float(rng.uniform(2.5, 4.5))
            pwr = float(rng.uniform(0.9, 1.0))
            slack = float(rng.uniform(3.5, 6.0))
            # Concentrate preferred affinity on central tiles
            center = num_tiles // 2 - (1 if num_tiles >= 4 else 0)
            pref = int(center + (task_id % 2))
        else:
            raise ValueError(f"Unsupported synthetic workload kind: {kind}")

        tasks.append(
            TaskSpec(
                task_id=task_id,
                arrival_s=round(t, 4),
                work_units=work,
                power_scale=pwr,
                deadline_s=round(t + work + slack, 4),
                priority=int(rng.integers(1, 4)),
                preferred_tile=pref,
            )
        )
        task_id += 1
        t += dt

    return WorkloadTrace(kind=kind, seed=seed, duration_s=duration_s, tasks=tasks)


def load_replayed_trace(parquet_path: str | Path, duration_s: float | None = None) -> WorkloadTrace:
    """Convert a recorded telemetry Parquet file into a WorkloadTrace for replay."""
    df = pd.read_parquet(parquet_path)
    if df.empty:
        return WorkloadTrace(kind=WorkloadKind.REPLAYED, seed=0, duration_s=0.0, tasks=[])

    t0 = float(df["timestamp_s"].iloc[0])
    tasks: list[TaskSpec] = []
    for idx, row in df.iterrows():
        rel_t = float(row["timestamp_s"]) - t0
        if duration_s is not None and rel_t >= duration_s:
            break
        util = float(np.clip(row.get("cpu_util", 50.0) / 100.0, 0.1, 1.0))
        tasks.append(
            TaskSpec(
                task_id=int(idx),
                arrival_s=round(rel_t, 4),
                work_units=1.5 + 2.0 * util,
                power_scale=util,
                deadline_s=round(rel_t + 5.0, 4),
                priority=1,
            )
        )
    total_dur = duration_s if duration_s is not None else (float(df["timestamp_s"].iloc[-1]) - t0)
    return WorkloadTrace(kind=WorkloadKind.REPLAYED, seed=0, duration_s=total_dur, tasks=tasks)
