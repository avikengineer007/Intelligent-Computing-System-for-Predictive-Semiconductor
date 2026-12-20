"""Read-only hardware telemetry collector (NVML, psutil, optional WMI) with Parquet logging."""

from __future__ import annotations

import contextlib
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd
import psutil

try:
    import pynvml  # type: ignore[import-untyped]
except ImportError:
    pynvml = None


@dataclass
class TelemetrySample:
    """Single read-only hardware telemetry snapshot."""

    timestamp_s: float
    cpu_util: float
    cpu_freq_mhz: float | None
    cpu_temp_c: float | None
    gpu_temp_c: float | None
    gpu_power_w: float | None
    gpu_util: float | None
    gpu_clock_mhz: float | None
    num_cpu_cores: int


class TelemetryCollector:
    """Read-only system telemetry collector with graceful sensor degradation."""

    def __init__(self, gpu_index: int = 0) -> None:
        self.gpu_index = gpu_index
        self._nvml_handle = None
        self._init_nvml()

    def _init_nvml(self) -> None:
        if pynvml is None:
            return
        try:
            pynvml.nvmlInit()
            if pynvml.nvmlDeviceGetCount() > self.gpu_index:
                self._nvml_handle = pynvml.nvmlDeviceGetHandleByIndex(self.gpu_index)
        except Exception:
            self._nvml_handle = None

    def close(self) -> None:
        """Release NVML handle if initialized."""
        if pynvml is not None and self._nvml_handle is not None:
            with contextlib.suppress(Exception):
                pynvml.nvmlShutdown()
            self._nvml_handle = None

    def _read_cpu_temp(self) -> float | None:
        temps_fn = getattr(psutil, "sensors_temperatures", None)
        if temps_fn is None:
            return None
        try:
            sensors = temps_fn()
            for key in ("coretemp", "k10temp", "cpu_thermal", "acpitz"):
                if key in sensors and sensors[key]:
                    return float(sensors[key][0].current)
            for entries in sensors.values():
                if entries:
                    return float(entries[0].current)
        except Exception:
            return None
        return None

    def _read_gpu(self) -> tuple[float | None, float | None, float | None, float | None]:
        if self._nvml_handle is None or pynvml is None:
            return None, None, None, None
        temp = power = util = clock = None
        with contextlib.suppress(Exception):
            temp = float(
                pynvml.nvmlDeviceGetTemperature(self._nvml_handle, pynvml.NVML_TEMPERATURE_GPU)
            )
        with contextlib.suppress(Exception):
            power = float(pynvml.nvmlDeviceGetPowerUsage(self._nvml_handle)) / 1000.0
        with contextlib.suppress(Exception):
            u = pynvml.nvmlDeviceGetUtilizationRates(self._nvml_handle)
            util = float(u.gpu)
        with contextlib.suppress(Exception):
            clock = float(pynvml.nvmlDeviceGetClockInfo(self._nvml_handle, pynvml.NVML_CLOCK_SM))
        return temp, power, util, clock

    def sample(self) -> TelemetrySample:
        """Capture one read-only telemetry sample."""
        ts = time.time()
        cpu_util = float(psutil.cpu_percent(interval=None))
        freq = psutil.cpu_freq()
        cpu_freq = float(freq.current) if freq is not None else None
        cpu_temp = self._read_cpu_temp()
        gpu_temp, gpu_power, gpu_util, gpu_clock = self._read_gpu()
        num_cores = psutil.cpu_count(logical=True) or 1

        return TelemetrySample(
            timestamp_s=ts,
            cpu_util=cpu_util,
            cpu_freq_mhz=cpu_freq,
            cpu_temp_c=cpu_temp,
            gpu_temp_c=gpu_temp,
            gpu_power_w=gpu_power,
            gpu_util=gpu_util,
            gpu_clock_mhz=gpu_clock,
            num_cpu_cores=num_cores,
        )

    def record(
        self,
        duration_s: float = 10.0,
        hz: float = 2.0,
        output_path: str | Path | None = None,
    ) -> pd.DataFrame:
        """Record telemetry at `hz` (1-10 Hz) and optionally write to Parquet."""
        period = 1.0 / max(0.5, min(hz, 20.0))
        # Prime cpu_percent
        psutil.cpu_percent(interval=None)
        rows: list[dict[str, object]] = []
        t_end = time.perf_counter() + duration_s

        while time.perf_counter() < t_end:
            t_tick = time.perf_counter()
            rows.append(asdict(self.sample()))
            sleep_for = period - (time.perf_counter() - t_tick)
            if sleep_for > 0:
                time.sleep(sleep_for)

        df = pd.DataFrame(rows)
        if output_path is not None:
            out = Path(output_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(out, index=False)
        return df
