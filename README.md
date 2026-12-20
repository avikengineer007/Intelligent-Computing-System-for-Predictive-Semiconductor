# ThermoSense

**ThermoSense** is an intelligent computing system that predicts per-tile semiconductor thermal stress 1–30 s ahead and dynamically redistributes workload + DVFS to reduce peak temperature, spatial thermal gradients, and thermal cycling damage with minimal throughput loss.

## Architecture

```mermaid
flowchart LR
    W["workloads/ (Synthetic & Replayed Traces)"] --> R["runtime/ & eval/ (Closed-Loop Engine)"]
    C["chipsim/ (2-Layer RC Network + DVFS Power)"] --> R
    T["telemetry/ (Read-Only NVML/psutil + SysID)"] --> P["predictor/ (Persistence, ARX, LightGBM, GRU, Physics)"]
    R --> P
    P --> S["scheduler/ (Baselines, Predictive Heuristic, MPC)"]
    S --> R
    R --> M["stress/ (ASTM Rainflow + Coffin-Manson/Arrhenius)"]
    M --> D["dashboard/ (Streamlit Live & Post-Hoc UI)"]
```

## Quickstart

```bash
# 1. Install in editable mode
pip install -e ".[dev,ml,telemetry,dashboard]"

# 2. Run lint, formatting check, and full test suite
python tasks.py check

# 3. Reproduce all benchmarks, ablations, and plots (10 unseen test seeds)
python tasks.py reproduce

# 4. Launch interactive dashboard
streamlit run src/thermosense/dashboard/app.py
```

## Benchmark Results (10 Unseen Test Seeds: `100..109`)

Evaluated on `CPU_BOUND` and `ADVERSARIAL_HOTSPOT` workloads (4×4 heterogeneous floorplan, `GRUForecaster` trained strictly on seeds `0..1`):

| Policy | Peak Temp (°C) | Cycling Damage | Throughput (tasks/s) | Migrations |
| :--- | :---: | :---: | :---: | :---: |
| `round_robin` | 49.25 | 0.000503 | 2.003 | 0.00 |
| `least_loaded` | 50.50 | 0.000414 | 2.030 | 0.00 |
| `coolest_core` (best baseline) | 47.86 | 0.000349 | 2.010 | 19.70 |
| `reactive_dvfs` | 55.47 | 0.003403 | 2.067 | 387.70 |
| `predictive_heuristic` | 48.12 | 0.000335 | 1.976 | 12.75 |
| **`mpc` (ThermoSense)** | **47.11** | **0.000292** | **1.956 (-2.7%)** | **35.20** |

### Robustness Ablations (`MPCScheduler` on `ADVERSARIAL_HOTSPOT`)

| Condition | Peak Temp (°C) | Cycling Damage | Throughput (tasks/s) | Watchdog Triggers |
| :--- | :---: | :---: | :---: | :---: |
| `nominal_mpc` | 47.39 | 0.000240 | 2.229 | 0 |
| `uncertainty_off` | 47.34 | 0.000314 | 2.238 | 0 |
| `horizon_1s_only` | 45.94 | 0.000347 | 2.171 | 0 |
| `horizon_30s_only` | 46.08 | 0.000294 | 2.067 | 0 |
| `sensor_noise_1.5C` | 46.84 | 0.000270 | 2.219 | 0 |
| `sensor_dropout_20pct` | 46.37 | 0.000251 | 2.210 | 0 |
| `model_mismatch_20pct` | 46.44 | 0.000238 | 2.219 | 0 |

## Safety Guarantees
- **Read-Only Telemetry by Default**: Never modifies real hardware clocks, fan curves, power limits, or system process affinity.
- **Sandboxed Actuation**: Real-hardware mode only pins ThermoSense-spawned child worker processes when `--allow-actuation` is explicitly passed.
- **Emergency Watchdog**: Immediately hands control to `CoolestCoreScheduler(dvfs=0)` if measured or predicted temperature exceeds `safety.watchdog_temp_c`.

## Limitations
- **Lumped Floorplan & Power**: The simulator models a 2D 4×4–8×8 tile grid with a shared heatsink; real packages have 3D TIM/heat-spreader layers and per-cluster shared voltage rails.
- **Sudden Phase Changes**: On unannounced workload phase transitions (e.g., `phase_changing`), no purely historical forecaster can anticipate future step changes without application/queue hints.
- **Coffin-Manson Constants**: Fatigue damage uses configurable literature-inspired constants (`n = 2.0`, `E_a = 0.7 eV`) as a relative proxy rather than vendor-specific reliability qualification.

See [docs/METHODS_AND_SILICON.md](docs/METHODS_AND_SILICON.md) for the full methods note and silicon mapping.
