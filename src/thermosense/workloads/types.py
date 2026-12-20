"""Workload trace data structures and workload types."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class WorkloadKind(StrEnum):
    """Supported synthetic and replayed workload profiles."""

    CPU_BOUND = "cpu_bound"
    MEMORY_BOUND = "memory_bound"
    BURSTY = "bursty"
    PERIODIC = "periodic"
    PHASE_CHANGING = "phase_changing"
    ADVERSARIAL_HOTSPOT = "adversarial_hotspot"
    REPLAYED = "replayed"


@dataclass
class TaskSpec:
    """Single compute task with power profile, deadline, and priority."""

    task_id: int
    arrival_s: float
    work_units: float
    power_scale: float  # Multiplier on tile utilization/activity (0.2 - 1.0)
    deadline_s: float
    priority: int = 1
    preferred_tile: int | None = None


@dataclass
class WorkloadTrace:
    """Ordered sequence of tasks over a simulation horizon."""

    kind: WorkloadKind
    seed: int
    duration_s: float
    tasks: list[TaskSpec]
