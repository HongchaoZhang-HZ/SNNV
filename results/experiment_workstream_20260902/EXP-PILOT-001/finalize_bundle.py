#!/usr/bin/env python3
"""Record the EXP-PILOT-001 environment and immutable file manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--repository", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    repository = args.repository.resolve()

    environment = {
        "schema_version": "snnv.exp-pilot-environment.v1",
        "experiment_id": "EXP-PILOT-001",
        "recorded_at": datetime.now(timezone.utc).isoformat(),
        "git_revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repository, text=True
        ).strip(),
        "platform": platform.platform(),
        "python": {"version": platform.python_version(), "executable": sys.executable},
        "packages": {
            name: metadata.version(name)
            for name in ("numpy", "torch", "torchvision", "z3-solver", "highspy")
        },
    }
    environment_path = root / "environment.json"
    environment_path.write_text(
        json.dumps(environment, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    excluded_names = {"artifact-manifest.sha256", "attempts.jsonl.lock"}
    paths = [
        path for path in root.rglob("*")
        if path.is_file()
        and path.name not in excluded_names
        and "__pycache__" not in path.parts
    ]
    manifest = "".join(
        f"{sha256(path)}  {path.relative_to(root).as_posix()}\n"
        for path in sorted(paths)
    )
    manifest_path = root / "artifact-manifest.sha256"
    manifest_path.write_text(manifest, encoding="utf-8")
    print(f"{manifest_path}: {len(paths)} files")


if __name__ == "__main__":
    main()
