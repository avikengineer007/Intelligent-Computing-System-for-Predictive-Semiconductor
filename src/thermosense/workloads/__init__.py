"""Synthetic and replayed workload trace generators."""

from thermosense.workloads.generator import generate_workload, load_replayed_trace
from thermosense.workloads.types import TaskSpec, WorkloadKind, WorkloadTrace

__all__ = [
    "TaskSpec",
    "WorkloadKind",
    "WorkloadTrace",
    "generate_workload",
    "load_replayed_trace",
]
