"""CLI-level tests for the bounded experiment attempt runner.

Every test drives ``experiments/run_bounded_attempt.py`` as a real subprocess
with short-lived local child processes and temporary directories, so the
process-group, timeout and ledger behaviour is exercised end to end.
"""

from __future__ import annotations

import hashlib
import json
import os
import signal
import subprocess
import sys
import textwrap
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import pytest

from experiments import run_bounded_attempt as runner

RUNNER = Path(runner.__file__)

# Child programs. Kept tiny so the suite stays fast.
WRITE_ARTIFACT = """
import sys
from pathlib import Path

Path("artifact.txt").write_text(sys.argv[1], encoding="utf-8")
print("child stdout " + sys.argv[1])
print("child stderr " + sys.argv[1], file=sys.stderr)
"""

NO_ARTIFACT = """
print("finished without writing anything")
"""

FAIL_WITH_CODE = """
import sys

print("partial results", file=sys.stderr)
sys.exit(int(sys.argv[1]))
"""

SLEEP_FOREVER = """
import time

time.sleep(600)
"""

# Ignores SIGTERM, so only the escalation to SIGKILL can stop it.
STUBBORN_GRANDCHILD = """
import signal
import sys
import time
from pathlib import Path

signal.signal(signal.SIGTERM, signal.SIG_IGN)
Path(sys.argv[1]).write_text("ready", encoding="utf-8")
time.sleep(600)
"""

STUBBORN_PARENT = """
import signal
import subprocess
import sys
import time
from pathlib import Path

signal.signal(signal.SIGTERM, signal.SIG_IGN)
ready = Path(sys.argv[2])
child = subprocess.Popen([sys.executable, sys.argv[1], str(ready)])
while not ready.exists():
    time.sleep(0.01)
print(child.pid, flush=True)
time.sleep(600)
"""

ECHO_ARGV = """
import sys

print("|".join(sys.argv[1:]))
"""


@dataclass(frozen=True)
class Env:
    """Temporary layout shared by the runner invocations of one test."""

    root: Path
    work: Path
    attempts: Path

    @property
    def ledger(self) -> Path:
        return self.attempts / runner.LEDGER_NAME

    def record(self, run_id: str) -> dict:
        return json.loads((self.attempts / f"{run_id}.json").read_text(encoding="utf-8"))

    def record_exists(self, run_id: str) -> bool:
        return (self.attempts / f"{run_id}.json").exists()

    def ledger_lines(self) -> list[str]:
        if not self.ledger.exists():
            return []
        return self.ledger.read_text(encoding="utf-8").splitlines()

    def ledger_records(self) -> list[dict]:
        return [json.loads(line) for line in self.ledger_lines()]


@pytest.fixture
def env(tmp_path: Path) -> Env:
    work = tmp_path / "work"
    work.mkdir()
    return Env(root=tmp_path, work=work, attempts=tmp_path / "attempts")


def write_script(env: Env, name: str, body: str) -> Path:
    path = env.root / name
    path.write_text(textwrap.dedent(body), encoding="utf-8")
    return path


def write_config(env: Env, run_id: str, **overrides) -> Path:
    config = {
        "run_id": run_id,
        "experiment_id": "exp-bounded-attempt",
        "artifact_path": "artifact.txt",
        "timeout_seconds": 60.0,
        "code_fingerprint": "code-0123456789abcdef",
        "checkpoint_fingerprint": "ckpt-fedcba9876543210",
    }
    config.update(overrides)
    path = env.root / f"{run_id}.config.json"
    path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def invoke(
    env: Env,
    config_path: Path,
    command: list[str],
    *,
    options: list[str] | None = None,
    grace: str = "0.2",
    separator: bool = True,
) -> subprocess.CompletedProcess[str]:
    argv = [
        sys.executable,
        str(RUNNER),
        "--config",
        str(config_path),
        "--attempts-dir",
        str(env.attempts),
        "--workdir",
        str(env.work),
        "--grace-seconds",
        grace,
        *(options or []),
    ]
    if separator:
        argv.append("--")
    argv.extend(command)
    return subprocess.run(argv, capture_output=True, text=True, timeout=180)


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def wait_until_gone(pid: int, timeout: float = 10.0) -> bool:
    """Poll until ``pid`` no longer exists, so we can assert group cleanup."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        except PermissionError:  # reparented and owned by someone else: still alive
            pass
        time.sleep(0.02)
    return False


def test_success_with_artifact_is_completed(env: Env) -> None:
    script = write_script(env, "write_artifact.py", WRITE_ARTIFACT)
    config = write_config(env, "run-success")

    result = invoke(env, config, [sys.executable, str(script), "payload"])

    assert result.returncode == runner.EXIT_COMPLETED, result.stderr
    record = env.record("run-success")
    assert record["status"] == runner.STATUS_COMPLETED
    assert record["failure_reason"] is None
    assert record["exit_code"] == 0
    assert record["timed_out"] is False
    assert record["signal_number"] is None
    assert record["supersedes"] is None
    assert record["schema_version"] == runner.SCHEMA_VERSION
    assert record["experiment_id"] == "exp-bounded-attempt"
    assert record["command"] == [sys.executable, str(script), "payload"]
    assert record["code_fingerprint"] == "code-0123456789abcdef"
    assert record["checkpoint_fingerprint"] == "ckpt-fedcba9876543210"
    assert record["started_at"] and record["finished_at"]
    assert record["duration_seconds"] >= 0.0
    assert record["host"]["hostname"]
    assert record["process"]["child_pid"] > 0
    assert record["process"]["child_pgid"] > 0
    assert record["process"]["workdir"] == str(env.work.resolve())

    # The command ran in the workdir, so the relative artifact landed there.
    artifact = env.work / "artifact.txt"
    assert record["artifact_path"] == str(artifact.resolve())
    assert record["artifact_exists"] is True
    assert artifact.read_text(encoding="utf-8") == "payload"

    assert "child stdout payload" in Path(record["stdout_path"]).read_text(encoding="utf-8")
    assert "child stderr payload" in Path(record["stderr_path"]).read_text(encoding="utf-8")

    ledger = env.ledger_records()
    assert len(ledger) == 1
    assert ledger[0] == record


def test_zero_exit_without_artifact_is_failed(env: Env) -> None:
    script = write_script(env, "no_artifact.py", NO_ARTIFACT)
    config = write_config(env, "run-no-artifact")

    result = invoke(env, config, [sys.executable, str(script)])

    assert result.returncode == runner.EXIT_FAILED, result.stderr
    record = env.record("run-no-artifact")
    assert record["status"] == runner.STATUS_FAILED
    assert record["failure_reason"] == "missing_artifact"
    assert record["exit_code"] == 0
    assert record["artifact_exists"] is False
    assert record["artifact_sha256"] is None
    assert record["artifact_bytes"] is None
    assert env.ledger_records()[0]["status"] == runner.STATUS_FAILED


def test_preexisting_artifact_is_refused_without_launch(env: Env) -> None:
    script = write_script(env, "write_artifact.py", WRITE_ARTIFACT)
    artifact = env.work / "artifact.txt"
    artifact.write_text("retained evidence", encoding="utf-8")
    config = write_config(env, "run-stale-artifact")

    result = invoke(env, config, [sys.executable, str(script), "replacement"])

    assert result.returncode == runner.EXIT_USAGE
    assert "each attempt requires a fresh artifact path" in result.stderr
    assert artifact.read_text(encoding="utf-8") == "retained evidence"
    assert not env.record_exists("run-stale-artifact")
    assert env.ledger_lines() == []


def test_nonzero_exit_is_failed_and_keeps_outputs(env: Env) -> None:
    script = write_script(env, "fail.py", FAIL_WITH_CODE)
    config = write_config(env, "run-nonzero")

    result = invoke(env, config, [sys.executable, str(script), "3"])

    assert result.returncode == runner.EXIT_FAILED, result.stderr
    record = env.record("run-nonzero")
    assert record["status"] == runner.STATUS_FAILED
    assert record["exit_code"] == 3
    assert record["failure_reason"] == "nonzero_exit_3"
    assert record["timed_out"] is False

    # Output of a failed attempt is evidence and must survive.
    stderr_log = Path(record["stderr_path"])
    assert stderr_log.exists()
    assert "partial results" in stderr_log.read_text(encoding="utf-8")
    assert Path(record["stdout_path"]).exists()


def test_missing_executable_is_failed(env: Env) -> None:
    config = write_config(env, "run-launch-error")

    result = invoke(env, config, [str(env.root / "does-not-exist")])

    assert result.returncode == runner.EXIT_FAILED, result.stderr
    record = env.record("run-launch-error")
    assert record["status"] == runner.STATUS_FAILED
    assert record["failure_reason"] == "exit_status_unavailable"
    assert record["process"]["child_pid"] is None
    assert record["process"]["launch_error"]


def test_timeout_terminates_with_sigterm_first(env: Env) -> None:
    script = write_script(env, "sleep.py", SLEEP_FOREVER)
    config = write_config(env, "run-timeout", timeout_seconds=0.6)

    started = time.monotonic()
    result = invoke(env, config, [sys.executable, str(script)])
    elapsed = time.monotonic() - started

    assert result.returncode == runner.EXIT_TIMEOUT, result.stderr
    record = env.record("run-timeout")
    assert record["status"] == runner.STATUS_TIMEOUT
    assert record["timed_out"] is True
    assert record["failure_reason"] == "wall_clock_timeout"
    assert record["exit_code"] == -signal.SIGTERM
    assert record["signal_number"] == int(signal.SIGTERM)
    assert record["signal_name"] == "SIGTERM"
    assert record["timeout_seconds"] == 0.6
    assert record["duration_seconds"] >= 0.6
    assert elapsed < 60.0  # the bound is enforced, not merely recorded
    assert env.ledger_records()[0]["status"] == runner.STATUS_TIMEOUT


def test_timeout_kills_the_whole_process_group(env: Env) -> None:
    grandchild = write_script(env, "stubborn_grandchild.py", STUBBORN_GRANDCHILD)
    parent = write_script(env, "stubborn_parent.py", STUBBORN_PARENT)
    ready = env.root / "grandchild-ready"
    config = write_config(env, "run-group", timeout_seconds=2.0)

    result = invoke(
        env,
        config,
        [sys.executable, str(parent), str(grandchild), str(ready)],
        grace="0.3",
    )

    assert result.returncode == runner.EXIT_TIMEOUT, result.stderr
    record = env.record("run-group")
    assert record["status"] == runner.STATUS_TIMEOUT
    # Both processes ignore SIGTERM, so only the group-wide SIGKILL ends them.
    assert record["exit_code"] == -signal.SIGKILL
    assert record["signal_name"] == "SIGKILL"

    stdout_log = Path(record["stdout_path"]).read_text(encoding="utf-8").strip()
    assert stdout_log, "the child never reported its grandchild pid"
    grandchild_pid = int(stdout_log)
    assert grandchild_pid != record["process"]["child_pid"]
    assert wait_until_gone(grandchild_pid), (
        f"grandchild {grandchild_pid} outlived the attempt: the process group was not cleaned up"
    )


def test_concurrent_attempts_write_whole_ledger_lines(env: Env) -> None:
    run_ids = [f"run-concurrent-{index}" for index in range(6)]
    # A large config field makes every ledger line far bigger than a pipe
    # buffer, so unlocked concurrent appends would tear.
    configs = {
        run_id: write_config(env, run_id, artifact_path=f"{run_id}.txt", filler="x" * 20000)
        for run_id in run_ids
    }
    artifact_script = write_script(
        env,
        "write_named_artifact.py",
        """
        import sys
        from pathlib import Path

        Path(sys.argv[1]).write_text("payload", encoding="utf-8")
        """,
    )

    def launch(run_id: str) -> subprocess.CompletedProcess[str]:
        return invoke(
            env,
            configs[run_id],
            [sys.executable, str(artifact_script), f"{run_id}.txt"],
        )

    with ThreadPoolExecutor(max_workers=len(run_ids)) as pool:
        results = list(pool.map(launch, run_ids))

    for run_id, result in zip(run_ids, results):
        assert result.returncode == runner.EXIT_COMPLETED, f"{run_id}: {result.stderr}"

    lines = env.ledger_lines()
    assert len(lines) == len(run_ids)
    assert env.ledger.read_text(encoding="utf-8").endswith("\n")
    records = [json.loads(line) for line in lines]  # every line parses on its own
    assert sorted(record["run_id"] for record in records) == sorted(run_ids)
    assert {record["status"] for record in records} == {runner.STATUS_COMPLETED}
    for record in records:
        assert record["config"]["filler"] == "x" * 20000


def test_duplicate_run_id_is_refused(env: Env) -> None:
    script = write_script(env, "write_artifact.py", WRITE_ARTIFACT)
    config = write_config(env, "run-once")
    assert invoke(env, config, [sys.executable, str(script), "first"]).returncode == 0
    original = env.record("run-once")

    repeat = invoke(env, config, [sys.executable, str(script), "second"])

    assert repeat.returncode == runner.EXIT_USAGE
    assert "run-once" in repeat.stderr
    assert "new run id" in repeat.stderr
    assert env.record("run-once") == original  # the prior attempt is untouched
    assert (env.work / "artifact.txt").read_text(encoding="utf-8") == "first"
    assert len(env.ledger_lines()) == 1


def test_duplicate_run_id_is_refused_even_with_supersedes(env: Env) -> None:
    script = write_script(env, "write_artifact.py", WRITE_ARTIFACT)
    config = write_config(env, "run-reuse")
    assert invoke(env, config, [sys.executable, str(script), "first"]).returncode == 0

    repeat = invoke(
        env,
        config,
        [sys.executable, str(script), "second"],
        options=["--supersedes", "run-reuse"],
    )

    assert repeat.returncode == runner.EXIT_USAGE
    assert len(env.ledger_lines()) == 1


def test_rerun_with_new_run_id_supersedes_a_terminal_attempt(env: Env) -> None:
    script = write_script(env, "write_artifact.py", WRITE_ARTIFACT)
    first = write_config(env, "run-attempt-1")
    assert invoke(env, first, [sys.executable, str(script), "first"]).returncode == 0

    second = write_config(env, "run-attempt-2")
    second_workdir = env.root / "second-workdir"
    second_workdir.mkdir()
    result = invoke(
        env,
        second,
        [sys.executable, str(script), "second"],
        options=[
            "--supersedes",
            "run-attempt-1",
            "--workdir",
            str(second_workdir),
        ],
    )

    assert result.returncode == runner.EXIT_COMPLETED, result.stderr
    record = env.record("run-attempt-2")
    assert record["supersedes"] == "run-attempt-1"
    assert record["status"] == runner.STATUS_COMPLETED
    assert env.record("run-attempt-1")["status"] == runner.STATUS_COMPLETED
    assert len(env.ledger_lines()) == 2


def test_supersedes_requires_a_known_terminal_attempt(env: Env) -> None:
    script = write_script(env, "write_artifact.py", WRITE_ARTIFACT)
    unknown = invoke(
        env,
        write_config(env, "run-unknown-prior"),
        [sys.executable, str(script), "payload"],
        options=["--supersedes", "never-ran"],
    )
    assert unknown.returncode == runner.EXIT_USAGE
    assert "never-ran" in unknown.stderr
    assert not env.record_exists("run-unknown-prior")

    # A still-running attempt cannot be superseded.
    env.attempts.mkdir(parents=True, exist_ok=True)
    (env.attempts / "run-in-flight.json").write_text(
        json.dumps({"run_id": "run-in-flight", "status": runner.STATUS_STARTED}),
        encoding="utf-8",
    )
    in_flight = invoke(
        env,
        write_config(env, "run-after-in-flight"),
        [sys.executable, str(script), "payload"],
        options=["--supersedes", "run-in-flight"],
    )
    assert in_flight.returncode == runner.EXIT_USAGE
    assert runner.STATUS_STARTED in in_flight.stderr
    assert not env.record_exists("run-after-in-flight")
    assert env.ledger_lines() == []


def test_sha256_fields_match_the_hashed_content(env: Env) -> None:
    script = write_script(env, "write_artifact.py", WRITE_ARTIFACT)
    config = write_config(env, "run-hashes")

    result = invoke(env, config, [sys.executable, str(script), "hashed-payload"])

    assert result.returncode == runner.EXIT_COMPLETED, result.stderr
    record = env.record("run-hashes")
    assert record["config_sha256"] == sha256_of(config)
    assert record["config_path"] == str(config.resolve())
    assert record["stdout_sha256"] == sha256_of(Path(record["stdout_path"]))
    assert record["stderr_sha256"] == sha256_of(Path(record["stderr_path"]))
    assert record["artifact_sha256"] == sha256_of(env.work / "artifact.txt")
    assert record["artifact_sha256"] == hashlib.sha256(b"hashed-payload").hexdigest()
    assert record["artifact_bytes"] == len(b"hashed-payload")
    assert record["stdout_bytes"] == Path(record["stdout_path"]).stat().st_size
    assert record["stderr_bytes"] == Path(record["stderr_path"]).stat().st_size
    assert env.ledger_records()[0]["config_sha256"] == record["config_sha256"]


def test_command_must_be_given_after_a_separator(env: Env) -> None:
    script = write_script(env, "write_artifact.py", WRITE_ARTIFACT)
    config = write_config(env, "run-no-separator")

    missing = invoke(
        env, config, [sys.executable, str(script), "payload"], separator=False
    )
    assert missing.returncode == runner.EXIT_USAGE
    assert "after '--'" in missing.stderr

    empty = invoke(env, config, [])
    assert empty.returncode == runner.EXIT_USAGE
    assert "must not be empty" in empty.stderr

    assert not env.record_exists("run-no-separator")
    assert env.ledger_lines() == []


def test_command_is_not_interpreted_by_a_shell(env: Env) -> None:
    script = write_script(env, "echo_argv.py", ECHO_ARGV)
    config = write_config(env, "run-no-shell")
    injection = "$(touch pwned); echo *"

    result = invoke(env, config, [sys.executable, str(script), injection])

    assert result.returncode == runner.EXIT_FAILED  # no artifact: the child only echoes
    record = env.record("run-no-shell")
    assert record["shell"] is False
    assert record["command"][-1] == injection
    assert injection in Path(record["stdout_path"]).read_text(encoding="utf-8")
    assert not (env.work / "pwned").exists()
    assert not (env.root / "pwned").exists()
