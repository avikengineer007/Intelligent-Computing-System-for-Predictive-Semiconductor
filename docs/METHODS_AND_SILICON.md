# Methods Note & Mapping to Real Silicon

## 1. Methodology Summary

### 1.1 Compact 2-Layer RC Thermal Network (`chipsim/`)
Each die tile $i \in \{1, \dots, N\}$ is modeled with thermal capacitance $C_i$, lateral conductance $g_{ij} = \frac{2}{R_{\text{lat},i} + R_{\text{lat},j}}$ to 4-connected neighbors, and vertical conductance $g_{v,i} = 1 / R_{\text{vert},i}$ to a shared heatsink node $(C_{\text{hs}}, T_{\text{hs}})$ coupled to ambient via fan-modulated $g_{\text{amb}}(\text{fan})$. The coupled ODE is integrated with unconditionally stable semi-implicit Euler at $\Delta t = 50\text{ ms}$. Power combines dynamic switching $P_{\text{dyn}} = C_{\text{eff}} V^2 f u$ and exponential leakage $P_{\text{leak}}(T) = P_0 \exp(\alpha(T - T_{\text{ref}}))$.

### 1.2 Thermal Stress & Fatigue Proxy (`stress/`)
- **Rainflow Counting**: ASTM E1049-85 4-point cycle extraction on each tile's temperature history yields cycle ranges $\Delta T_k$ and mean temperatures $T_{\text{mean},k}$.
- **Damage Accumulation**: Coffin-Manson fatigue ($N_f(\Delta T) = A_{\text{cm}} \Delta T^{-n}$) accelerated by Arrhenius factor $\exp\left(\frac{E_a}{k_B}\left(\frac{1}{T_{\text{ref}}} - \frac{1}{T_{\text{mean}}}\right)\right)$ is summed via Miner's rule alongside steady-state Arrhenius aging.

### 1.3 Multi-Horizon Forecasting (`predictor/`)
A compact GRU (`TinyThermalGRU`, <50k parameters, trained with PyTorch AMP on CUDA) takes a 10 s sliding window of translation-invariant per-tile features (`T - T_amb`, `dT`, `T_nbr - T`, `power`, `util`, `freq`, `T_chip_mean - T`) and predicts median ($\hat{T}_{50}$) and upper-quantile ($\hat{T}_{90}$) temperatures at 1, 5, 10, and 30 s horizons, calibrated via empirical validation residuals.

### 1.4 Predictive Control (`scheduler/`)
`MPCScheduler` combines forecast-aware task placement (with migration hysteresis) and coordinate-descent DVFS selection over 4 P-states (`low`, `efficient`, `nominal`, `turbo`) minimizing:
$$J = w_{\text{peak}} \max_i \hat{T}_i + w_{\text{excess}} \sum_i [\hat{T}_i - T_{\text{soft}}]_+ + w_{\text{grad}} \text{grad}(\hat{T}) + w_{\text{cyc}} \text{MSE}(\hat{T}, T) + w_{\text{tp}} L_{\text{tp}} + w_{\text{mig}} N_{\text{mig}} + w_{\text{dl}} R_{\text{dl}}$$

---

## 2. How This Maps to Real Silicon

| ThermoSense Component | Simulation Abstraction | Real Silicon Equivalent | What Changes Outside Simulation |
| :--- | :--- | :--- | :--- |
| **Temperature Sensors** | Exact per-tile $T_i$ (+ optional Gaussian noise & dropout) | On-die Digital Thermal Sensors (DTS), diode arrays, GPU NVML thermal diodes | Sensors have quantization (0.5–1 °C), placement offset from true hotspots, and 10–100 ms polling latency. |
| **Power & Activity** | Analytical $C V^2 f u + P_{\text{leak}}(T)$ | Hardware PMU counters (IPC, LLC misses, C-state residency), RAPL / NVML power | Power telemetry is package- or domain-level, not per-core; per-tile power must be dis-aggregated via linear regression on PMU events. |
| **DVFS & Power Gating** | Discrete 4-state $(V, f)$ per tile | Per-core/cluster P-states (`CPPC` / `ACPI` / `MSR_IA32_PERF_CTL`), C-states, clock/power gating | Voltage/frequency transitions take 10–100 µs and are often shared across core clusters (voltage domains) rather than per-tile. |
| **Workload Placement** | `assignments[task_id] -> tile` with hysteresis | OS scheduler (`sched_setaffinity` / Windows `SetProcessAffinityMask` / Linux `sched_ext`) | Real task migration incurs L1/L2 cache-warmth loss and TLB shootdowns; migration cost must reflect cache working-set size. |
| **Safety Watchdog** | Fallback to `CoolestCoreScheduler(dvfs=0)` above `watchdog_temp_c` | Hardware PROCHOT#, thermal trip points, firmware TjMax throttling | Hardware thermal trip is non-maskable and enforced in microcode/PMIC below OS control. |
