# Architectural Decisions Log

## 2026-12-21 — Phase 0: Project Setup & Task Runner
- **Python packaging (`src/` layout + `pyproject.toml`)**: Standard PEP 621 `src/thermosense/` layout with `pytest` configured via `pythonpath = ["src"]` so tests work immediately without editable install issues, while still supporting `pip install -e .`.
- **Task runner (`tasks.py` + `Makefile`)**: Since `make` is not installed by default on Windows 11, `tasks.py` provides identical cross-platform commands (`python tasks.py check`, `test`, `lint`, `reproduce`) alongside `Makefile`.
- **Config & Safety defaults**: `safety.allow_actuation` defaults to `False` and `safety.watchdog_temp_c` defaults to `95.0` °C in `configs/default.yaml`, enforced by Pydantic validation.

## 2026-12-21 — Phase 4–5: Sys-ID & Translation-Invariant Forecasting
- **2-Node RC Sys-ID**: Added `fit_two_node_rc_from_curve` (die + heatsink) alongside 1-node `fit_rc_from_curve` because multi-layer silicon+heatsink dynamics exhibit two distinct time constants.
- **Relative Thermal Features**: `GRUForecaster` uses translation-invariant features (`T - T_amb`, `T_nbr - T`, `T_chip_mean - T`) so it generalizes across workloads with different baseline temperatures.

## 2026-12-21 — Phase 6–8: 4-State DVFS, MPC Hinge Cost, & Sandbox Isolation
- **4-State DVFS (`efficient` P-state)**: Added `efficient` (1.9 GHz, 0.86 V) at index 3 of `DEFAULT_DVFS_STATES` so MPC can shed ~35% power for ~20% speed loss without the 50% speed cliff of `low` (1.2 GHz), keeping throughput loss <= 5% while significantly reducing peak temp and cycling damage.
- **Deterministic MPC over RL**: Prioritized `MPCScheduler` and `PredictiveHeuristicScheduler` over PPO RL per the engineering rule to prefer simple, deterministic components first.
- **Sandboxed Worker Pool**: `SandboxedWorkerPool` uses `multiprocessing` `spawn` context and only calls `cpu_affinity` on its own child PIDs when `allow_actuation=True`.
