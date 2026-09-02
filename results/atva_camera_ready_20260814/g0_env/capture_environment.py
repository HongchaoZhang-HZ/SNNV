#!/usr/bin/env python3
"""Capture a bounded, non-secret experiment environment record."""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


SAFE_ENV_KEYS = (
    "CONDA_DEFAULT_ENV",
    "CUDA_VISIBLE_DEVICES",
    "PYTHONHASHSEED",
    "VIRTUAL_ENV",
)


def run(command: list[str], cwd: Path) -> dict[str, object]:
    try:
        completed = subprocess.run(
            command, cwd=cwd, capture_output=True, text=True, timeout=30
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        return {"command": command, "error": str(error)}
    return {
        "command": command,
        "exit_code": completed.returncode,
        "stdout": completed.stdout.strip(),
        "stderr": completed.stderr.strip(),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()

    root = args.root.resolve()
    record = {
        "captured_at_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": {
            "version": platform.python_version(),
            "executable": sys.executable,
        },
        "selected_environment": {
            key: os.environ[key] for key in SAFE_ENV_KEYS if key in os.environ
        },
        "git_commit": run(["git", "rev-parse", "HEAD"], root),
        "git_status": run(["git", "status", "--short"], root),
        "python_packages": run(
            [sys.executable, "-m", "pip", "freeze", "--disable-pip-version-check"],
            root,
        ),
    }
    args.output.write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
