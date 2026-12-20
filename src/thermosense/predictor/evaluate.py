"""Evaluation metrics for multi-horizon thermal forecasters."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from thermosense.predictor.dataset import ThermalDataset
from thermosense.predictor.models import BaseForecaster


@dataclass
class ForecasterMetrics:
    """Accuracy, hotspot recall, calibration, and CPU inference latency."""

    model: str
    mae_per_horizon: dict[int, float]
    rmse_per_horizon: dict[int, float]
    hotspot_recall_10s: float
    hotspot_recall_30s: float
    upper_coverage: float
    cpu_latency_ms: float


def evaluate_forecaster(model: BaseForecaster, test_ds: ThermalDataset) -> ForecasterMetrics:
    """Evaluate a trained forecaster on a held-out ThermalDataset."""
    pred, upper, _ = model.predict(test_ds.x_seq, test_ds.x_flat, test_ds.current_temps)
    y_true = test_ds.y_temps

    mae_h: dict[int, float] = {}
    rmse_h: dict[int, float] = {}
    for h_idx, h_sec in enumerate(test_ds.horizons_s):
        err = pred[:, h_idx, :] - y_true[:, h_idx, :]
        mae_h[h_sec] = float(np.mean(np.abs(err)))
        rmse_h[h_sec] = float(np.sqrt(np.mean(err**2)))

    def _hotspot_recall(h_sec: int, top_k: int = 2) -> float:
        if h_sec not in test_ds.horizons_s:
            return 0.0
        h_idx = test_ds.horizons_s.index(h_sec)
        true_top = np.argsort(y_true[:, h_idx, :], axis=1)[:, -top_k:]
        pred_top = np.argsort(pred[:, h_idx, :], axis=1)[:, -top_k:]
        hits = [
            len(set(t.tolist()) & set(p.tolist())) > 0
            for t, p in zip(true_top, pred_top, strict=True)
        ]
        return float(np.mean(hits))

    coverage = float(np.mean(y_true <= upper))

    # Measure single-decision CPU inference latency (median over 50 calls)
    x_s1 = test_ds.x_seq[:1]
    x_f1 = test_ds.x_flat[:1]
    c_t1 = test_ds.current_temps[:1]
    # Warmup
    for _ in range(5):
        model.predict(x_s1, x_f1, c_t1)
    latencies: list[float] = []
    for _ in range(50):
        t0 = time.perf_counter()
        model.predict(x_s1, x_f1, c_t1)
        latencies.append((time.perf_counter() - t0) * 1000.0)

    return ForecasterMetrics(
        model=model.name,
        mae_per_horizon=mae_h,
        rmse_per_horizon=rmse_h,
        hotspot_recall_10s=_hotspot_recall(10),
        hotspot_recall_30s=_hotspot_recall(30),
        upper_coverage=coverage,
        cpu_latency_ms=float(np.median(latencies)),
    )
