"""Closed-loop control engine and sandboxed real-hardware worker runner."""

from __future__ import annotations

import argparse
import contextlib
import multiprocessing as mp
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import psutil

from thermosense.config import load_config
from thermosense.logging_utils import RunLogger
from thermosense.scheduler import (
    ActiveTaskInfo,
    BaseScheduler,
    CoolestCoreScheduler,
    SchedulerState,
)
from thermosense.telemetry import TelemetryCollector


def _sandbox_worker_loop(stop_event: Any, active_flag: Any) -> None:
    """Bounded synthetic CPU work loop inside a ThermoSense-owned child process."""
    x = 1.0001
    while not stop_event.is_set():
        if active_flag.value:
            for _ in range(50_000):
                x = (x * 1.000001) % 1000.0
        else:
            time.sleep(0.05)


class SandboxedWorkerPool:
    """Manages ThermoSense-spawned child workers; affinity is only set on these children."""

    def __init__(self, num_workers: int = 2, allow_actuation: bool = False) -> None:
        self.num_workers = max(1, min(num_workers, psutil.cpu_count(logical=True) or 2))
        self.allow_actuation = allow_actuation
        self._ctx = mp.get_context("spawn")
        self._stop_event = self._ctx.Event()
        self._active_flags: list[Any] = []
        self._procs: list[Any] = []

    def start(self) -> None:
        if not self.allow_actuation or self._procs:
            return
        for _ in range(self.num_workers):
            flag = self._ctx.Value("b", True)
            p = self._ctx.Process(
                target=_sandbox_worker_loop,
                args=(self._stop_event, flag),
                daemon=True,
            )
            p.start()
            self._active_flags.append(flag)
            self._procs.append(p)

    def pin_worker(self, worker_idx: int, core_idx: int) -> None:
        """Pin ONLY a ThermoSense-owned worker process to a logical CPU core."""
        if not self.allow_actuation or worker_idx >= len(self._procs):
            return
        proc = self._procs[worker_idx]
        if proc.is_alive() and proc.pid is not None:
            num_cores = psutil.cpu_count(logical=True) or 1
            safe_core = int(core_idx) % num_cores
            with contextlib.suppress(Exception):
                psutil.Process(proc.pid).cpu_affinity([safe_core])

    def stop(self) -> None:
        self._stop_event.set()
        for p in self._procs:
            p.join(timeout=1.5)
            if p.is_alive():
                p.terminate()
        self._procs.clear()
        self._active_flags.clear()


@dataclass
class RuntimeReport:
    """Summary of a closed-loop real-hardware (read-only or sandboxed) run."""

    steps: int
    allow_actuation: bool
    watchdog_triggers: int
    max_observed_temp_c: float
    avg_decision_latency_ms: float
    events: list[str]


class ClosedLoopRuntime:
    """Real-time observe -> forecast -> decide -> actuate -> log loop."""

    def __init__(
        self,
        scheduler: BaseScheduler,
        allow_actuation: bool = False,
        control_period_s: float = 0.5,
        watchdog_temp_c: float = 95.0,
        num_workers: int = 2,
    ) -> None:
        self.scheduler = scheduler
        self.fallback = CoolestCoreScheduler(default_dvfs=0, hysteresis_c=2.0)
        self.allow_actuation = allow_actuation
        self.control_period_s = max(0.1, float(control_period_s))
        self.watchdog_temp_c = float(watchdog_temp_c)
        self.pool = SandboxedWorkerPool(num_workers=num_workers, allow_actuation=allow_actuation)
        self.collector = TelemetryCollector()

    def run(
        self,
        duration_s: float = 5.0,
        run_logger: RunLogger | None = None,
    ) -> RuntimeReport:
        """Execute the closed-loop runtime for `duration_s` seconds."""
        num_cores = min(4, psutil.cpu_count(logical=True) or 2)
        rows = 2 if num_cores >= 4 else 1
        cols = max(1, num_cores // rows)
        n_tiles = rows * cols

        self.pool.start()
        events: list[str] = []
        latencies_ms: list[float] = []
        watchdog_triggers = 0
        max_temp = 0.0
        steps = 0

        synthetic_tasks = [
            ActiveTaskInfo(
                task_id=i,
                remaining_work=duration_s,
                power_scale=0.8,
                deadline_s=duration_s + 5.0,
                priority=1,
                assigned_tile=i % n_tiles,
            )
            for i in range(self.pool.num_workers)
        ]

        try:
            t_start = time.perf_counter()
            while (time.perf_counter() - t_start) < duration_s:
                t_tick = time.perf_counter()
                sample = self.collector.sample()
                obs_temp = (
                    sample.gpu_temp_c
                    if sample.gpu_temp_c is not None
                    else (sample.cpu_temp_c if sample.cpu_temp_c is not None else 45.0)
                )
                max_temp = max(max_temp, float(obs_temp))
                temps_arr = np.full(n_tiles, float(obs_temp), dtype=np.float64)
                util_arr = np.full(n_tiles, sample.cpu_util / 100.0, dtype=np.float64)

                state = SchedulerState(
                    time_s=t_tick - t_start,
                    temps_c=temps_arr,
                    utilization=util_arr,
                    current_dvfs=np.ones(n_tiles, dtype=int),
                    active_tasks=synthetic_tasks,
                    queued_tasks=[],
                    num_tiles=n_tiles,
                    rows=rows,
                    cols=cols,
                )

                t0 = time.perf_counter()
                if obs_temp >= self.watchdog_temp_c:
                    decision = self.fallback.decide(state, None)
                    watchdog_triggers += 1
                    msg = f"t={state.time_s:.2f}s WATCHDOG fallback (temp={obs_temp:.1f}C)"
                    events.append(msg)
                else:
                    decision = self.scheduler.decide(state, None)
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)

                if self.allow_actuation:
                    for w_idx, task in enumerate(synthetic_tasks):
                        target_core = decision.assignments.get(task.task_id, w_idx)
                        task.assigned_tile = target_core
                        self.pool.pin_worker(w_idx, target_core)

                if run_logger is not None:
                    run_logger.logger.info(
                        "step=%d obs_temp=%.1fC cpu_util=%.1f%% actuation=%s",
                        steps,
                        obs_temp,
                        sample.cpu_util,
                        self.allow_actuation,
                    )
                steps += 1
                sleep_for = self.control_period_s - (time.perf_counter() - t_tick)
                if sleep_for > 0:
                    time.sleep(sleep_for)
        finally:
            self.pool.stop()
            self.collector.close()

        report = RuntimeReport(
            steps=steps,
            allow_actuation=self.allow_actuation,
            watchdog_triggers=watchdog_triggers,
            max_observed_temp_c=max_temp,
            avg_decision_latency_ms=float(np.mean(latencies_ms)) if latencies_ms else 0.0,
            events=events,
        )
        if run_logger is not None:
            run_logger.log_metrics(
                {
                    "steps": report.steps,
                    "allow_actuation": report.allow_actuation,
                    "watchdog_triggers": report.watchdog_triggers,
                    "max_observed_temp_c": report.max_observed_temp_c,
                    "avg_decision_latency_ms": report.avg_decision_latency_ms,
                }
            )
        return report


def main() -> int:
    parser = argparse.ArgumentParser(description="ThermoSense Closed-Loop Runtime")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--duration", type=float, default=5.0)
    parser.add_argument(
        "--allow-actuation",
        action="store_true",
        help="Allow pinning ThermoSense-owned sandboxed worker processes (read-only if omitted)",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    allow = bool(args.allow_actuation)
    logger = RunLogger(cfg, run_name="runtime_sandbox" if allow else "runtime_readonly")
    rt = ClosedLoopRuntime(
        scheduler=CoolestCoreScheduler(),
        allow_actuation=allow,
        control_period_s=cfg.scheduler.control_period_s,
        watchdog_temp_c=cfg.safety.watchdog_temp_c,
    )
    report = rt.run(duration_s=args.duration, run_logger=logger)
    print(f"Runtime finished: {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
