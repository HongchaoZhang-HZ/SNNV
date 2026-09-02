#!/usr/bin/env python3
"""Bounded runner for a single experiment attempt.

Launches one explicitly provided experiment command in its own process group,
enforces a wall-clock timeout (SIGTERM, then SIGKILL after a grace period),
keeps stdout/stderr on disk, and writes a machine-readable attempt record plus
one append-only ledger line.

The runner is deliberately outside the science: it never inspects, rewrites or
re-runs the wrapped command, it never invokes a shell, and it never deletes an
output it captured -- failed attempts keep their logs and artifacts.

Usage:
    uv run python experiments/run_bounded_attempt.py \
        --config experiments/configs/exp2.json \
        -- python experiments/exp2_triangle_relaxation.py

The config is read-only and must be a JSON object with:

    run_id                  unique, filename-safe id for this attempt
    experiment_id           id of the experiment being attempted
    artifact_path           artifact the command is expected to produce
    timeout_seconds         positive wall-clock bound
    code_fingerprint        fingerprint of the code under test
    checkpoint_fingerprint  fingerprint of the checkpoint/data under test

Runner exit codes:
    0    attempt completed
    1    attempt failed (nonzero exit, killing signal, or missing artifact)
    2    usage or precondition error (nothing was launched)
    124  attempt timed out
"""

from __future__ import annotations

import argparse
import fcntl
import getpass
import hashlib
import json
import math
import os
import platform
import re
import signal
import socket
import subprocess
import sys
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1

STATUS_STARTED = "started"
STATUS_COMPLETED = "completed"
STATUS_FAILED = "failed"
STATUS_TIMEOUT = "timeout"
TERMINAL_STATUSES = frozenset({STATUS_COMPLETED, STATUS_FAILED, STATUS_TIMEOUT})

EXIT_COMPLETED = 0
EXIT_FAILED = 1
EXIT_USAGE = 2
EXIT_TIMEOUT = 124

_EXIT_BY_STATUS = {
    STATUS_COMPLETED: EXIT_COMPLETED,
    STATUS_FAILED: EXIT_FAILED,
    STATUS_TIMEOUT: EXIT_TIMEOUT,
}

DEFAULT_ATTEMPTS_DIR = Path(__file__).resolve().parent / "outputs" / "attempts"
DEFAULT_GRACE_SECONDS = 10.0
LEDGER_NAME = "attempts.jsonl"

# Bounded wait after SIGKILL so a wedged child can never hang the runner.
_KILL_WAIT_SECONDS = 5.0
_HASH_CHUNK_BYTES = 1 << 20
_RUN_ID_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9._-]*\Z")

_REQUIRED_STRING_FIELDS = (
    "run_id",
    "experiment_id",
    "artifact_path",
    "code_fingerprint",
    "checkpoint_fingerprint",
)
_REQUIRED_FIELDS = (*_REQUIRED_STRING_FIELDS, "timeout_seconds")


class RunnerError(Exception):
    """Precondition failure. Nothing was launched, so no attempt record exists."""


# ============================================================================
# Small helpers
# ============================================================================


def _utc_now() -> str:
    """Current UTC time as an ISO-8601 string."""
    return datetime.now(UTC).isoformat(timespec="microseconds")


def sha256_bytes(data: bytes) -> str:
    """SHA-256 hex digest of ``data``."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str | None:
    """SHA-256 hex digest of a regular file, or ``None`` if it cannot be read."""
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(_HASH_CHUNK_BYTES), b""):
                digest.update(chunk)
    except OSError:
        return None
    return digest.hexdigest()


def _size_bytes(path: Path) -> int | None:
    try:
        return path.stat().st_size
    except OSError:
        return None


def _signal_name(number: int) -> str | None:
    try:
        return signal.Signals(number).name
    except ValueError:
        return None


def _host_metadata() -> dict[str, Any]:
    try:
        user: str | None = getpass.getuser()
    except Exception:  # no passwd entry / no env: metadata must never break a run
        user = None
    return {
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "user": user,
    }


def _write_json_atomic(path: Path, payload: dict[str, Any], *, exclusive: bool) -> None:
    """Write ``payload`` so readers only ever see a complete record.

    With ``exclusive`` the write also claims the name: ``os.link`` is atomic and
    refuses to clobber an existing file, which is how a duplicate run id is
    rejected even against a concurrent runner.
    """
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    data = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    with tmp.open("w", encoding="utf-8") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    try:
        if exclusive:
            os.link(tmp, path)
        else:
            os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


# ============================================================================
# Command line and config
# ============================================================================


def split_command(argv: list[str]) -> tuple[list[str], list[str]]:
    """Split runner options from the wrapped command given after ``--``."""
    if "--" not in argv:
        raise RunnerError("the experiment command must be provided after '--'")
    separator = argv.index("--")
    command = argv[separator + 1 :]
    if not command:
        raise RunnerError("the experiment command after '--' must not be empty")
    return argv[:separator], command


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_bounded_attempt.py",
        description=(
            "Run one experiment command under a wall-clock bound and record the attempt."
        ),
    )
    parser.add_argument(
        "--config",
        required=True,
        type=Path,
        help="JSON attempt config; read only, never modified",
    )
    parser.add_argument(
        "--attempts-dir",
        type=Path,
        default=DEFAULT_ATTEMPTS_DIR,
        help=f"directory for attempt records and logs (default: {DEFAULT_ATTEMPTS_DIR})",
    )
    parser.add_argument(
        "--ledger",
        type=Path,
        default=None,
        help=f"append-only JSONL ledger (default: <attempts-dir>/{LEDGER_NAME})",
    )
    parser.add_argument(
        "--grace-seconds",
        type=float,
        default=DEFAULT_GRACE_SECONDS,
        help="seconds between SIGTERM and SIGKILL after a timeout "
        f"(default: {DEFAULT_GRACE_SECONDS})",
    )
    parser.add_argument(
        "--supersedes",
        default=None,
        help="run id of the prior terminal attempt this rerun replaces",
    )
    parser.add_argument(
        "--workdir",
        type=Path,
        default=None,
        help="working directory for the command and for relative artifact paths "
        "(default: the current directory)",
    )
    return parser


def load_config(path: Path) -> tuple[dict[str, Any], str]:
    """Read and validate the immutable attempt config; return it with its SHA-256."""
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise RunnerError(f"cannot read config {path}: {exc}") from exc
    try:
        config = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RunnerError(f"config {path} is not valid UTF-8 JSON: {exc}") from exc
    if not isinstance(config, dict):
        raise RunnerError(f"config {path} must contain a JSON object")
    _validate_config(config, path)
    return config, sha256_bytes(raw)


def _validate_config(config: dict[str, Any], path: Path) -> None:
    missing = [field for field in _REQUIRED_FIELDS if field not in config]
    if missing:
        raise RunnerError(f"config {path} is missing required field(s): {', '.join(missing)}")

    for field in _REQUIRED_STRING_FIELDS:
        value = config[field]
        if not isinstance(value, str) or not value.strip():
            raise RunnerError(f"config field '{field}' must be a non-empty string")

    if not _RUN_ID_RE.fullmatch(config["run_id"]):
        raise RunnerError(
            f"config field 'run_id' must match {_RUN_ID_RE.pattern} so it is safe as a filename"
        )

    timeout = config["timeout_seconds"]
    if (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or not math.isfinite(timeout)
        or timeout <= 0
    ):
        raise RunnerError("config field 'timeout_seconds' must be a positive, finite number")


# ============================================================================
# Attempt records and ledger
# ============================================================================


class AttemptStore:
    """Attempt records and logs on disk, plus the append-only JSONL ledger."""

    def __init__(self, attempts_dir: Path, ledger_path: Path) -> None:
        self.attempts_dir = attempts_dir
        self.ledger_path = ledger_path

    def prepare(self) -> None:
        self.attempts_dir.mkdir(parents=True, exist_ok=True)
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)

    def record_path(self, run_id: str) -> Path:
        return self.attempts_dir / f"{run_id}.json"

    def stdout_path(self, run_id: str) -> Path:
        return self.attempts_dir / f"{run_id}.stdout.log"

    def stderr_path(self, run_id: str) -> Path:
        return self.attempts_dir / f"{run_id}.stderr.log"

    def read_record(self, run_id: str) -> dict[str, Any] | None:
        path = self.record_path(run_id)
        try:
            raw = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return None
        except OSError as exc:
            raise RunnerError(f"cannot read attempt record {path}: {exc}") from exc
        try:
            record = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise RunnerError(f"attempt record {path} is not valid JSON: {exc}") from exc
        if not isinstance(record, dict):
            raise RunnerError(f"attempt record {path} must contain a JSON object")
        return record

    def claim(self, record: dict[str, Any]) -> None:
        """Atomically create the ``started`` record, refusing a reused run id."""
        run_id = record["run_id"]
        path = self.record_path(run_id)
        try:
            _write_json_atomic(path, record, exclusive=True)
        except FileExistsError:
            raise RunnerError(
                f"run id '{run_id}' already has an attempt record at {path}; "
                "a rerun needs a new run id (name the prior attempt with --supersedes)"
            ) from None

    def finalize(self, record: dict[str, Any]) -> None:
        _write_json_atomic(self.record_path(record["run_id"]), record, exclusive=False)

    def append_ledger(self, record: dict[str, Any]) -> None:
        """Append one JSON line under an exclusive lock, so runners cannot interleave."""
        line = json.dumps(record, sort_keys=True) + "\n"
        lock_path = self.ledger_path.with_name(self.ledger_path.name + ".lock")
        lock_fd = os.open(lock_path, os.O_CREAT | os.O_WRONLY, 0o644)
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX)
            ledger_fd = os.open(
                self.ledger_path, os.O_CREAT | os.O_WRONLY | os.O_APPEND, 0o644
            )
            try:
                os.write(ledger_fd, line.encode("utf-8"))
                os.fsync(ledger_fd)
            finally:
                os.close(ledger_fd)
        finally:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
            os.close(lock_fd)


def check_supersedes(store: AttemptStore, run_id: str, supersedes: str | None) -> None:
    """A rerun may only supersede a prior attempt that already reached a terminal state."""
    if supersedes is None:
        return
    if not _RUN_ID_RE.fullmatch(supersedes):
        raise RunnerError(f"--supersedes '{supersedes}' is not a valid run id")
    if supersedes == run_id:
        raise RunnerError("--supersedes must name a prior run id, not this attempt's run id")
    prior = store.read_record(supersedes)
    if prior is None:
        raise RunnerError(
            f"--supersedes '{supersedes}' has no attempt record in {store.attempts_dir}"
        )
    status = prior.get("status")
    if status not in TERMINAL_STATUSES:
        raise RunnerError(
            f"--supersedes '{supersedes}' is in state '{status}'; only a terminal attempt "
            f"({', '.join(sorted(TERMINAL_STATUSES))}) can be superseded"
        )


# ============================================================================
# Process-group control
# ============================================================================


def _child_pgid(proc: subprocess.Popen[bytes]) -> int:
    try:
        return os.getpgid(proc.pid)
    except OSError:
        # start_new_session=True makes the child its own process-group leader.
        return proc.pid


def _signal_group(pgid: int, sig: signal.Signals) -> None:
    if pgid == os.getpgrp():  # never signal the runner's own group
        return
    try:
        os.killpg(pgid, sig)
    except OSError:  # group already gone, or not ours to signal
        pass


def _wait_bounded(proc: subprocess.Popen[bytes], timeout: float) -> int | None:
    try:
        return proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        return None


def terminate_group(
    proc: subprocess.Popen[bytes], pgid: int, grace_seconds: float
) -> int | None:
    """SIGTERM the whole process group, then SIGKILL it after the grace period.

    The direct child is reaped only after the SIGKILL. Waiting on it first would
    let stragglers (a grandchild still in the group) survive the escalation once
    their parent exits, and would release the process-group id we still intend
    to signal.
    """
    _signal_group(pgid, signal.SIGTERM)
    time.sleep(grace_seconds)
    _signal_group(pgid, signal.SIGKILL)
    return _wait_bounded(proc, max(grace_seconds, _KILL_WAIT_SECONDS))


# ============================================================================
# Attempt execution
# ============================================================================


def classify(
    *, timed_out: bool, exit_code: int | None, artifact_exists: bool, interrupted: bool
) -> tuple[str, str | None]:
    """Map an observed outcome onto the attempt status and its reason."""
    if timed_out:
        return STATUS_TIMEOUT, "wall_clock_timeout"
    if interrupted:
        return STATUS_FAILED, "runner_interrupted"
    if exit_code is None:
        return STATUS_FAILED, "exit_status_unavailable"
    if exit_code < 0:
        return STATUS_FAILED, f"terminated_by_signal_{_signal_name(-exit_code) or -exit_code}"
    if exit_code != 0:
        return STATUS_FAILED, f"nonzero_exit_{exit_code}"
    if not artifact_exists:
        return STATUS_FAILED, "missing_artifact"
    return STATUS_COMPLETED, None


def _finalize(
    record: dict[str, Any],
    store: AttemptStore,
    *,
    timed_out: bool,
    exit_code: int | None,
    duration_seconds: float,
    interrupted: bool = False,
) -> dict[str, Any]:
    """Complete the record, persist it atomically, and append it to the ledger.

    Captured stdout, stderr and artifacts are only hashed here, never removed:
    the outputs of a failed attempt are evidence.
    """
    record["finished_at"] = _utc_now()
    record["duration_seconds"] = round(duration_seconds, 6)
    record["timed_out"] = timed_out
    record["exit_code"] = exit_code
    if exit_code is not None and exit_code < 0:
        record["signal_number"] = -exit_code
        record["signal_name"] = _signal_name(-exit_code)

    stdout_path = Path(record["stdout_path"])
    stderr_path = Path(record["stderr_path"])
    record["stdout_sha256"] = sha256_file(stdout_path)
    record["stdout_bytes"] = _size_bytes(stdout_path)
    record["stderr_sha256"] = sha256_file(stderr_path)
    record["stderr_bytes"] = _size_bytes(stderr_path)

    artifact = Path(record["artifact_path"])
    record["artifact_exists"] = artifact.exists()
    if artifact.is_file():
        record["artifact_sha256"] = sha256_file(artifact)
        record["artifact_bytes"] = _size_bytes(artifact)

    record["status"], record["failure_reason"] = classify(
        timed_out=timed_out,
        exit_code=exit_code,
        artifact_exists=record["artifact_exists"],
        interrupted=interrupted,
    )

    store.finalize(record)
    store.append_ledger(record)
    return record


def run_attempt(
    *,
    config: dict[str, Any],
    config_path: Path,
    config_sha256: str,
    command: list[str],
    store: AttemptStore,
    grace_seconds: float,
    supersedes: str | None,
    workdir: Path,
) -> dict[str, Any]:
    """Run one attempt end to end and return its terminal record."""
    run_id = config["run_id"]
    timeout_seconds = float(config["timeout_seconds"])
    if store.read_record(run_id) is not None:
        raise RunnerError(
            f"run id '{run_id}' already has an attempt record at "
            f"{store.record_path(run_id)}; a rerun needs a new run id "
            "(name the prior attempt with --supersedes)"
        )
    artifact_path = (workdir / config["artifact_path"]).resolve()
    if artifact_path.exists():
        raise RunnerError(
            f"artifact path {artifact_path} already exists; each attempt requires a fresh "
            "artifact path so a stale result cannot be recorded as newly completed"
        )
    stdout_path = store.stdout_path(run_id)
    stderr_path = store.stderr_path(run_id)

    record: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "experiment_id": config["experiment_id"],
        "status": STATUS_STARTED,
        "supersedes": supersedes,
        "command": list(command),
        "shell": False,
        "config_path": str(config_path.resolve()),
        "config_sha256": config_sha256,
        "config": config,
        "code_fingerprint": config["code_fingerprint"],
        "checkpoint_fingerprint": config["checkpoint_fingerprint"],
        "timeout_seconds": timeout_seconds,
        "grace_seconds": grace_seconds,
        "started_at": _utc_now(),
        "finished_at": None,
        "duration_seconds": None,
        "timed_out": False,
        "exit_code": None,
        "signal_number": None,
        "signal_name": None,
        "failure_reason": None,
        "stdout_path": str(stdout_path),
        "stdout_sha256": None,
        "stdout_bytes": None,
        "stderr_path": str(stderr_path),
        "stderr_sha256": None,
        "stderr_bytes": None,
        "artifact_path": str(artifact_path),
        "artifact_exists": False,
        "artifact_sha256": None,
        "artifact_bytes": None,
        "record_path": str(store.record_path(run_id)),
        "ledger_path": str(store.ledger_path),
        "host": _host_metadata(),
        "process": {
            "runner_pid": os.getpid(),
            "runner_pgid": os.getpgrp(),
            "child_pid": None,
            "child_pgid": None,
            "workdir": str(workdir),
        },
    }

    store.claim(record)

    started = time.monotonic()
    try:
        with stdout_path.open("wb") as out_handle, stderr_path.open("wb") as err_handle:
            proc = subprocess.Popen(  # argv list, never a shell
                command,
                cwd=str(workdir),
                stdin=subprocess.DEVNULL,
                stdout=out_handle,
                stderr=err_handle,
                start_new_session=True,  # own session and process group
                shell=False,
            )
    except OSError as exc:
        record["process"]["launch_error"] = str(exc)
        return _finalize(
            record,
            store,
            timed_out=False,
            exit_code=None,
            duration_seconds=time.monotonic() - started,
        )

    pgid = _child_pgid(proc)
    record["process"]["child_pid"] = proc.pid
    record["process"]["child_pgid"] = pgid

    try:
        exit_code = proc.wait(timeout=timeout_seconds)
        timed_out = False
    except subprocess.TimeoutExpired:
        timed_out = True
        exit_code = terminate_group(proc, pgid, grace_seconds)
    except BaseException:
        # The runner itself was interrupted: never leave the child process group
        # running or the attempt record stuck in 'started'.
        exit_code = terminate_group(proc, pgid, grace_seconds)
        _finalize(
            record,
            store,
            timed_out=False,
            exit_code=exit_code,
            duration_seconds=time.monotonic() - started,
            interrupted=True,
        )
        raise

    return _finalize(
        record,
        store,
        timed_out=timed_out,
        exit_code=exit_code,
        duration_seconds=time.monotonic() - started,
    )


# ============================================================================
# Entry point
# ============================================================================


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    try:
        runner_argv, command = split_command(raw_argv)
    except RunnerError as exc:
        print(f"run_bounded_attempt: {exc}", file=sys.stderr)
        return EXIT_USAGE

    args = build_parser().parse_args(runner_argv)

    try:
        if args.grace_seconds < 0 or not math.isfinite(args.grace_seconds):
            raise RunnerError("--grace-seconds must be a non-negative, finite number")
        workdir = (args.workdir if args.workdir is not None else Path.cwd()).resolve()
        if not workdir.is_dir():
            raise RunnerError(f"--workdir {workdir} is not a directory")

        config, config_sha256 = load_config(args.config)
        attempts_dir = args.attempts_dir.resolve()
        ledger_path = (
            args.ledger.resolve() if args.ledger is not None else attempts_dir / LEDGER_NAME
        )
        store = AttemptStore(attempts_dir, ledger_path)
        store.prepare()
        check_supersedes(store, config["run_id"], args.supersedes)

        record = run_attempt(
            config=config,
            config_path=args.config,
            config_sha256=config_sha256,
            command=command,
            store=store,
            grace_seconds=args.grace_seconds,
            supersedes=args.supersedes,
            workdir=workdir,
        )
    except RunnerError as exc:
        print(f"run_bounded_attempt: {exc}", file=sys.stderr)
        return EXIT_USAGE

    print(
        f"run_bounded_attempt: {record['run_id']} {record['status']} "
        f"exit={record['exit_code']} duration={record['duration_seconds']}s "
        f"record={record['record_path']}"
    )
    return _EXIT_BY_STATUS[record["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
