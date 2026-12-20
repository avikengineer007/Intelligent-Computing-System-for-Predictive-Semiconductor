# ThermoSense

**ThermoSense** is an intelligent computing system that predicts semiconductor thermal stress 1–30 s ahead and dynamically redistributes workload to reduce peak temperature, spatial thermal gradients, and thermal cycling damage with minimal throughput loss.

## Quickstart

```bash
# Run lint + formatting check + tests
python tasks.py check
# or on Unix/Git Bash with make:
make check
```

## Safety Guarantees
- Real-hardware telemetry is **read-only** by default.
- Workload actuation in real-hardware mode is restricted to sandboxed worker processes spawned by ThermoSense behind `--allow-actuation`.
- A thermal watchdog hands control back to the baseline reactive policy if measured or predicted temperature exceeds `safety.watchdog_temp_c`.
