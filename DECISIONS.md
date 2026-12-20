# Architectural Decisions Log

## 2026-12-21 — Phase 0: Project Setup & Task Runner
- **Python packaging (`src/` layout + `pyproject.toml`)**: Standard PEP 621 `src/thermosense/` layout with `pytest` configured via `pythonpath = ["src"]` so tests work immediately without editable install issues, while still supporting `pip install -e .`.
- **Task runner (`tasks.py` + `Makefile`)**: Since `make` is not installed by default on Windows 11, `tasks.py` provides identical cross-platform commands (`python tasks.py check`, `test`, `lint`, `reproduce`) alongside `Makefile`.
- **Config & Safety defaults**: `safety.allow_actuation` defaults to `False` and `safety.watchdog_temp_c` defaults to `95.0` °C in `configs/default.yaml`, enforced by Pydantic validation.
