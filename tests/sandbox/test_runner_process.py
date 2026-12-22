"""Tests for parsing a job and starting its process in redgreen_lm.sandbox.runner."""

import dataclasses
import errno
import json
import os
import resource
import signal
import subprocess
import sys
from pathlib import Path
from typing import Any
from unittest import mock

import pytest
from fake_ids import job_user

from redgreen_lm.sandbox import api, runner
from redgreen_lm.sandbox.api import ENV_ALLOWLIST, SandboxJob, SandboxLimits

__all__ = ["job_user"]  # fixtures


def make_job(argv: list[str], limits: dict[str, Any] | None = None, **fields: Any) -> SandboxJob:
    return SandboxJob(
        image="base", argv=tuple(argv), limits=SandboxLimits(**(limits or {})), **fields
    )


def job_data(job: SandboxJob) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(job.model_dump_json())
    return data


# --- parse_job ---------------------------------------------------------------------------


def test_copies_match_the_host() -> None:
    assert runner.ENV_ALLOWLIST == ENV_ALLOWLIST
    assert set(runner.LIMIT_FIELDS) == set(SandboxLimits.model_fields)
    assert {
        name: getattr(api, f"{name.upper()}_CEILING") for name in runner.LIMIT_FIELDS
    } == runner.LIMIT_CEILINGS


def test_parse_job_reads_a_host_job() -> None:
    sandbox_job = make_job(
        ["sh", "-c", "true"],
        {"timeout_s": 2.5},
        cwd="src",
        files={"src/a": "x"},
        env={"LANG": "C.UTF-8"},
        outputs=["out"],
    )
    job = runner.parse_job(sandbox_job.model_dump_json().encode())
    assert job.argv == ("sh", "-c", "true")
    assert job.cwd == "src"
    assert job.files == {"src/a": "x"}
    assert job.env == {"LANG": "C.UTF-8"}
    assert job.outputs == ("out",)
    assert job.limits.timeout_s == 2.5
    assert job.limits.cpu_s == sandbox_job.limits.cpu_s


def test_parse_job_accepts_an_integer_timeout_and_missing_optional_fields() -> None:
    data = job_data(make_job(["true"]))
    data["limits"]["timeout_s"] = 3
    for key in ("image", "cwd", "files", "env", "outputs"):
        del data[key]
    job = runner.parse_job(json.dumps(data).encode())
    assert job.limits.timeout_s == 3.0
    assert isinstance(job.limits.timeout_s, float)
    assert (job.cwd, job.files, job.env, job.outputs) == (None, {}, {}, ())


BAD_FIELDS: list[tuple[str, Any]] = [
    ("argv", None),
    ("argv", "sh"),
    ("argv", []),
    ("argv", [""]),
    ("argv", ["a\0b"]),
    ("argv", ["sh", 1]),
    ("cwd", 1),
    ("cwd", "/etc"),
    ("cwd", ".."),
    ("cwd", "a/../.."),
    ("cwd", "\ud800"),
    ("files", {"/etc/x": "x"}),
    ("files", {"../x": "x"}),
    ("files", {"a": "\ud800"}),
    ("argv", ["sh", "\udfff"]),
    ("env", {"LANG": "\ud800"}),
    ("files", []),
    ("files", {"a": 1}),
    ("env", {"HOME": "/x"}),
    ("env", {"LANG": "C\0"}),
    ("env", {"LANG": 1}),
    ("outputs", "a"),
    ("outputs", [1]),
    ("limits", None),
    ("limits", {}),
    ("unknown", 1),
]
BAD_LIMITS: list[tuple[str, Any]] = [
    ("cpu_s", True),
    ("cpu_s", 1.0),
    ("cpu_s", "1"),
    ("memory_mb", 0),
    ("processes", -1),
    ("timeout_s", 0.0),
    ("timeout_s", True),
    ("timeout_s", float("inf")),
    ("timeout_s", float("nan")),
    ("timeout_s", 1e308),
    ("timeout_s", 600.000001),
    ("timeout_s", 10**400),
    ("cpu_s", 2**64 - 1),
    ("output_bytes", 10**400),
    ("output_bytes", 8_388_609),
    ("extra", 1),
]


@pytest.mark.parametrize(("key", "value"), BAD_FIELDS)
def test_parse_job_rejects_bad_fields(key: str, value: Any) -> None:
    data = job_data(make_job(["true"]))
    data[key] = value
    with pytest.raises(ValueError):  # noqa: PT011 - each case has its own message
        runner.parse_job(json.dumps(data).encode())


@pytest.mark.parametrize(("key", "value"), BAD_LIMITS)
def test_parse_job_rejects_bad_limits(key: str, value: Any) -> None:
    data = job_data(make_job(["true"]))
    data["limits"][key] = value
    with pytest.raises(ValueError, match="limit"):
        runner.parse_job(json.dumps(data).encode())


def test_parse_job_rejects_a_missing_limit() -> None:
    data = job_data(make_job(["true"]))
    del data["limits"]["disk_mb"]
    with pytest.raises(ValueError, match="limits must have exactly"):
        runner.parse_job(json.dumps(data).encode())


DEEP = b'{"argv": ' + b"[" * 200_000 + b"]" * 200_000 + b"}"


@pytest.mark.parametrize("data", [b"", b"{", b"[]", b"null", b"\xff", DEEP])
def test_parse_job_rejects_what_is_not_an_object(data: bytes) -> None:
    with pytest.raises(ValueError):  # noqa: PT011 - JSON, UTF-8 and shape errors alike
        runner.parse_job(data)


# --- helpers -----------------------------------------------------------------------------


def test_child_env_passes_nothing_from_the_runner(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RUNNER_CANARY", "secret")
    job = runner.parse_job(make_job(["env"], env={"TZ": "UTC"}).model_dump_json().encode())
    assert runner.child_env(job, Path("/sandbox/work")) == {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "HOME": "/sandbox/work",
        "TZ": "UTC",
    }


def test_child_rlimits() -> None:
    job = runner.parse_job(
        make_job(["true"], {"cpu_s": 7, "file_mb": 3}).model_dump_json().encode()
    )
    assert runner.child_rlimits(job.limits) == [
        (resource.RLIMIT_CPU, (7, 7)),
        (resource.RLIMIT_FSIZE, (3 * 1_048_576, 3 * 1_048_576)),
        (resource.RLIMIT_CORE, (0, 0)),
    ]


@pytest.mark.parametrize(
    ("exc", "code"),
    [
        (FileNotFoundError(2, "x"), 127),
        (NotADirectoryError(20, "x"), 127),
        (PermissionError(13, "x"), 126),
        (OSError(8, "x"), 126),
    ],
)
def test_exec_exit_code(exc: OSError, code: int) -> None:
    assert runner.exec_exit_code(exc) == code


def test_exit_status() -> None:
    assert runner.exit_status(3 << 8) == (3, None)
    assert runner.exit_status(signal.SIGKILL) == (None, 9)
    with pytest.raises(ValueError, match="neither"):
        runner.exit_status(0x7F | (signal.SIGSTOP << 8))


def test_drain_keeps_the_first_bytes_and_discards_the_rest() -> None:
    read_fd, write_fd = os.pipe()
    try:
        os.set_blocking(read_fd, False)
        capture = runner.Capture(5)
        os.write(write_fd, b"\xffbcdefghij")
        assert not runner.drain(read_fd, capture)
        assert capture.truncated
        os.write(write_fd, b"more")
        os.close(write_fd)
        assert runner.drain(read_fd, capture)
        assert capture.text() == "�bcde"
    finally:
        os.close(read_fd)


def test_drain_stops_after_its_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runner, "DRAIN_BYTES", 8)
    read_fd, write_fd = os.pipe()
    try:
        os.set_blocking(read_fd, False)
        capture = runner.Capture(100)
        os.write(write_fd, b"x" * 20)
        assert not runner.drain(read_fd, capture)
        assert bytes(capture.data) == b"x" * 8
    finally:
        os.close(read_fd)
        os.close(write_fd)


def test_drain_refuses_a_blocking_fd() -> None:
    read_fd, write_fd = os.pipe()
    os.close(write_fd)  # at EOF, so a drain without the check returns instead of hanging
    try:
        with pytest.raises(ValueError, match="blocking"):
            runner.drain(read_fd, runner.Capture(1))
    finally:
        os.close(read_fd)


def test_capture_exactly_at_the_limit_is_not_truncated() -> None:
    capture = runner.Capture(3)
    capture.add(b"abc")
    capture.add(b"")
    assert (capture.text(), capture.truncated) == ("abc", False)


def test_read_oom_kills(tmp_path: Path) -> None:
    events = tmp_path / "memory.events"
    assert runner.read_oom_kills(events) is None
    events.write_text("low 0\nhigh 0\nmax 4\noom 2\noom_kill 1\noom_group_kill 0\n")
    assert runner.read_oom_kills(events) == 1
    for text in (
        "low 0\n",
        "oom_kill x\n",
        "oom_kill -1\n",
        "oom_kill \u00b2\n",
        "oom_kill \u0661\n",
    ):
        events.write_text(text)
        assert runner.read_oom_kills(events) is None


# --- spawn -------------------------------------------------------------------------------

PROBE = """
import json, os, resource, sys
with open("/proc/self/oom_score_adj") as adj:
    oom = adj.read().strip()
print(json.dumps({
    "env": dict(os.environ),
    "cwd": os.getcwd(),
    "stdin": sys.stdin.read(),
    "fds": sorted(int(fd) for fd in os.listdir("/proc/self/fd")),
    "rlimits": [resource.getrlimit(r) for r in
                (resource.RLIMIT_CPU, resource.RLIMIT_FSIZE, resource.RLIMIT_CORE)],
    "oom": oom,
    "leader": os.getsid(0) == os.getpid() == os.getpgid(0),
}))
print("err", file=sys.stderr)
"""


def parsed(job: SandboxJob) -> runner.Job:
    return runner.parse_job(job.model_dump_json().encode())


def read_all(fd: int) -> bytes:
    data = b""
    while chunk := os.read(fd, 65536):
        data += chunk
    return data


def finish(process: runner.Process) -> tuple[bytes, bytes, tuple[int | None, int | None]]:
    """Read both pipes to EOF, then reap the process as the runner's reaper would."""
    try:
        assert not os.get_blocking(process.stdout)
        assert not os.get_blocking(process.stderr)
        os.set_blocking(process.stdout, True)
        os.set_blocking(process.stderr, True)
        stdout, stderr = read_all(process.stdout), read_all(process.stderr)
        pid, status = os.waitpid(process.pid, 0)
        assert pid == process.pid
        return stdout, stderr, process.reaped(status)
    finally:
        process.close()


def test_spawn_starts_the_job_with_a_minimal_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RUNNER_CANARY", "secret")
    (tmp_path / "src").mkdir()
    job = make_job(
        [sys.executable, "-I", "-c", PROBE],
        {"cpu_s": 7, "file_mb": 3},
        cwd="src",
        env={"LANG": "C.UTF-8", "PYTHONHASHSEED": "0"},  # LANG: no locale coercion
    )
    # Inheritable fds the job must not get: a stdin with data in it, and one more.
    read_fd, write_fd = os.pipe()
    os.write(write_fd, b"inherited stdin")
    os.close(write_fd)
    saved_stdin = os.dup(0)
    leaked = os.open(tmp_path, os.O_RDONLY)
    os.set_inheritable(leaked, True)
    try:
        os.dup2(read_fd, 0)
        process = runner.spawn(parsed(job), tmp_path)
    finally:
        os.dup2(saved_stdin, 0)
        for fd in (saved_stdin, read_fd, leaked):
            os.close(fd)
    assert isinstance(process, runner.Process)
    stdout, stderr, status = finish(process)
    assert (status, stderr) == ((0, None), b"err\n")
    probe = json.loads(stdout)
    assert probe["env"] == {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "HOME": str(tmp_path),
        "LANG": "C.UTF-8",
        "PYTHONHASHSEED": "0",
    }
    assert probe["cwd"] == str(tmp_path / "src")
    assert probe["stdin"] == ""
    assert {0, 1, 2} <= set(probe["fds"]) <= {0, 1, 2, 3}  # 3 is the listing itself
    assert probe["rlimits"] == [[7, 7], [3 * 1_048_576] * 2, [0, 0]]
    assert probe["oom"] == "1000"
    assert probe["leader"]  # its own session and process group


@pytest.mark.parametrize(
    ("argv", "code"), [(["no-such-command-x"], 127), (["/etc/passwd/x"], 127), (["./f"], 126)]
)
def test_spawn_exec_errors_are_results(tmp_path: Path, argv: list[str], code: int) -> None:
    (tmp_path / "f").write_text("#!/bin/sh\n")
    assert runner.spawn(parsed(make_job(argv)), tmp_path) == runner.ExecFailed(code)


def test_spawn_argv0_spelling_the_cwd_is_an_exec_failure(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    for job in (make_job([str(tmp_path)]), make_job([str(tmp_path / "src")], cwd="src")):
        assert runner.spawn(parsed(job), tmp_path) == runner.ExecFailed(126)


@pytest.mark.parametrize("cwd", ["/etc", "../x", "a/../.."])
def test_spawn_checks_cwd_itself(tmp_path: Path, cwd: str) -> None:
    job = dataclasses.replace(parsed(make_job(["true"])), cwd=cwd)
    with pytest.raises(ValueError, match="not a normalised relative path"):
        runner.spawn(job, tmp_path)


def test_spawn_raises_for_a_missing_cwd(tmp_path: Path) -> None:
    with pytest.raises(subprocess.SubprocessError):
        runner.spawn(parsed(make_job(["true"], cwd="missing")), tmp_path)


@pytest.mark.skipif(os.geteuid() == 0, reason="root can search any directory")
def test_spawn_raises_for_an_unsearchable_cwd(tmp_path: Path) -> None:
    (tmp_path / "closed").mkdir(mode=0o600)
    try:
        with pytest.raises(subprocess.SubprocessError):
            runner.spawn(parsed(make_job(["true"], cwd="closed")), tmp_path)
    finally:
        (tmp_path / "closed").chmod(0o700)


def test_spawn_raises_when_the_runner_is_out_of_files(tmp_path: Path) -> None:
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (0, hard))
    try:
        with pytest.raises(OSError, match="Too many open files"):
            runner.spawn(parsed(make_job(["true"])), tmp_path)
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))


def test_spawn_raises_when_the_fork_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    error = OSError(errno.ENOMEM, "fork")
    monkeypatch.setattr(subprocess, "Popen", mock.Mock(side_effect=error))
    with pytest.raises(OSError, match="fork") as caught:
        runner.spawn(parsed(make_job(["true"])), tmp_path)
    assert caught.value is error


def test_spawn_lets_the_job_die_of_a_signal(tmp_path: Path) -> None:
    process = runner.spawn(parsed(make_job(["sh", "-c", "kill -TERM $$"])), tmp_path)
    assert isinstance(process, runner.Process)
    assert finish(process)[2] == (None, signal.SIGTERM)
