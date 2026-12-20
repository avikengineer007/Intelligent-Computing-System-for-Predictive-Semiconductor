"""ASTM E1049-85 4-point rainflow cycle counting for thermal histories."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RainflowCycle:
    """A single extracted thermal cycle or half-cycle."""

    range_c: float
    mean_c: float
    count: float  # 1.0 for full cycle, 0.5 for half cycle


def extract_reversals(series: np.ndarray, tol: float = 1e-9) -> np.ndarray:
    """Extract local extrema (peaks and valleys) from a 1D temperature series."""
    arr = np.asarray(series, dtype=np.float64).ravel()
    if arr.size <= 2:
        return arr.copy()

    # Collapse consecutive near-equal points
    dedup = [arr[0]]
    for val in arr[1:]:
        if abs(val - dedup[-1]) > tol:
            dedup.append(float(val))
    if len(dedup) <= 2:
        return np.asarray(dedup, dtype=np.float64)

    reversals = [dedup[0]]
    for i in range(1, len(dedup) - 1):
        d1 = dedup[i] - dedup[i - 1]
        d2 = dedup[i + 1] - dedup[i]
        if (d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0):
            reversals.append(dedup[i])
    reversals.append(dedup[-1])
    return np.asarray(reversals, dtype=np.float64)


def rainflow_count(series: np.ndarray) -> list[RainflowCycle]:
    """Count thermal cycles using the ASTM E1049-85 4-point rainflow algorithm."""
    reversals = extract_reversals(series)
    if reversals.size < 2:
        return []

    stack: list[float] = []
    cycles: list[RainflowCycle] = []

    for point in reversals:
        stack.append(float(point))
        while len(stack) >= 4:
            p0, p1, p2, p3 = stack[-4], stack[-3], stack[-2], stack[-1]
            r_prev = abs(p0 - p1)
            r_curr = abs(p1 - p2)
            r_next = abs(p2 - p3)
            if r_curr <= r_prev and r_curr <= r_next:
                cycles.append(
                    RainflowCycle(
                        range_c=r_curr,
                        mean_c=0.5 * (p1 + p2),
                        count=1.0,
                    )
                )
                # Remove the inner two points p1, p2
                stack.pop(-2)
                stack.pop(-2)
            else:
                break

    # Remaining points in stack form half-cycles
    for i in range(len(stack) - 1):
        p0, p1 = stack[i], stack[i + 1]
        cycles.append(
            RainflowCycle(
                range_c=abs(p1 - p0),
                mean_c=0.5 * (p0 + p1),
                count=0.5,
            )
        )
    return cycles
