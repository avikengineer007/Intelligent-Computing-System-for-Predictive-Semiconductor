"""Cross-platform task runner for ThermoSense (mirrors Makefile targets)."""

from __future__ import annotations

import argparse
import subprocess
import sys


def _run(cmd: list[str]) -> int:
    print(f"+ {' '.join(cmd)}")
    return subprocess.call(cmd)


def cmd_lint() -> int:
    rc = _run([sys.executable, "-m", "ruff", "check", "src", "tests", "tasks.py"])
    if rc != 0:
        return rc
    return _run([sys.executable, "-m", "ruff", "format", "--check", "src", "tests", "tasks.py"])


def cmd_format() -> int:
    rc = _run([sys.executable, "-m", "ruff", "check", "--fix", "src", "tests", "tasks.py"])
    if rc != 0:
        return rc
    return _run([sys.executable, "-m", "ruff", "format", "src", "tests", "tasks.py"])


def cmd_test() -> int:
    return _run([sys.executable, "-m", "pytest"])


def cmd_check() -> int:
    rc = cmd_lint()
    if rc != 0:
        return rc
    return cmd_test()


def cmd_reproduce() -> int:
    rc = cmd_check()
    if rc != 0:
        return rc
    return _run([sys.executable, "-m", "thermosense.eval.reproduce"])


def main() -> int:
    parser = argparse.ArgumentParser(description="ThermoSense task runner")
    parser.add_argument(
        "task",
        choices=["check", "lint", "format", "test", "reproduce"],
        help="Task to execute",
    )
    args = parser.parse_args()
    handlers = {
        "check": cmd_check,
        "lint": cmd_lint,
        "format": cmd_format,
        "test": cmd_test,
        "reproduce": cmd_reproduce,
    }
    return handlers[args.task]()


if __name__ == "__main__":
    raise SystemExit(main())
