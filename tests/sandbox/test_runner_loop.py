"""Tests for the wait loop and the entrypoint of redgreen_lm.sandbox.runner."""

import contextlib
import io
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any, BinaryIO
from unittest import mock

import pytest
from fake_ids import job_user
from test_runner_process import make_job, parsed

from redgreen_lm.sandbox import runner
from redgreen_lm.sandbox.api import SandboxJob, SandboxResult

__all__ = ["job_user"]  # fixtures

UNSHARE = ["unshare", "-rpf", "--mount-proc"]


def check_reply(job: SandboxJob, reply: dict[str, Any]) -> SandboxResult:
    result = SandboxResult.model_validate({**reply, "job_id": job.job_id})
    assert result.answers(job) or result.error is not None
    return result


def events_file(folder: Path) -> Path:
    (events := folder / "memory.events").write_text("oom_kill 0\n")
    return events


def test_container_only_parts() -> None:
    assert os.getppid() in runner.remaining_pids()
    assert os.getpid() not in runner.remaining_pids()
    with mock.patch.object(os, "kill") as kill, pytest.raises(RuntimeError, match="PID 1"):
        runner.kill_everything()
    kill.assert_not_called()


def test_reap_returns_every_exited_child() -> None:
    pids = [os.posix_spawn("/bin/sh", ["sh", "-c", "exit 4"], {}) for _ in range(4)]
    until = time.monotonic() + 5
    while time.monotonic() < until and not all(
        Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] == "Z" for pid in pids
    ):
        time.sleep(0.01)
    reaped = dict(runner.reap())
    assert {pid: os.waitstatus_to_exitcode(reaped[pid]) for pid in pids} == dict.fromkeys(pids, 4)


def test_reap_main_keeps_the_first_status() -> None:
    with mock.patch.object(runner, "reap", return_value=[(12345, 0)]):
        assert runner._reap_main(runner.Process(12345, -1, -1, mock.Mock()), (3, None)) == (3, None)


def test_set_undumpable() -> None:
    code = (
        "import ctypes; from redgreen_lm.sandbox import runner; runner._set_undumpable(); "
        "print(ctypes.CDLL(None).prctl(3, 0, 0, 0, 0))"  # PR_GET_DUMPABLE
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, check=True)
    assert done.stdout == b"0\n"


def test_main_resets_sigint_and_refuses_unless_pid_1(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    saved = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        assert runner.main(["--root", str(tmp_path)]) == 2
        assert signal.getsignal(signal.SIGINT) == signal.SIG_DFL
    finally:
        signal.signal(signal.SIGINT, saved)
    assert capsys.readouterr() == ("", "runner: refusing to run unless PID 1 of a container\n")
    assert list(tmp_path.iterdir()) == []


@pytest.fixture
def container(monkeypatch: pytest.MonkeyPatch) -> Iterator[mock.Mock]:
    groups: list[int] = []
    real_spawn = runner.spawn

    def spawn(job: runner.Job, workspace: Path) -> runner.Process | runner.ExecFailed:
        process = real_spawn(job, workspace)
        if isinstance(process, runner.Process):
            groups.append(process.pid)
        return process

    def kill_everything() -> None:
        for group in groups:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(group, signal.SIGKILL)

    monkeypatch.setattr(runner, "spawn", spawn)
    monkeypatch.setattr(runner, "remaining_pids", list)
    killer = mock.Mock(side_effect=kill_everything)
    monkeypatch.setattr(runner, "kill_everything", killer)
    yield killer
    kill_everything()


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    seen: list[str] = []
    for name in ("reaped", "close"):
        real = getattr(runner.Process, name)

        def spy(self: runner.Process, *args: int, _name: str = name, _real: Any = real) -> Any:
            seen.append(_name)
            return _real(self, *args)

        monkeypatch.setattr(runner.Process, name, spy)
    return seen


def run_in_process(job: SandboxJob, tmp_path: Path, **kwargs: Any) -> SandboxResult:
    workspace = tmp_path / "work"
    workspace.mkdir(exist_ok=True)
    if "memory_events" not in kwargs:
        kwargs["memory_events"] = events_file(tmp_path)
    fd = os.open(workspace, os.O_RDONLY | os.O_DIRECTORY)
    try:
        return check_reply(job, runner.run_job(parsed(job), workspace, fd, **kwargs))
    finally:
        os.close(fd)


def serve(root: Path, stdin: bytes | BinaryIO) -> dict[str, object]:
    stdin = io.BytesIO(stdin) if isinstance(stdin, bytes) else stdin
    return runner.serve(root, stdin, memory_events=events_file(root.parent))


@pytest.mark.usefixtures("container")
def test_run_job_reply_is_a_result(tmp_path: Path, calls: list[str]) -> None:
    (tmp_path / "work").mkdir()
    (tmp_path / "work/o").write_text("data")
    job = make_job(
        ["sh", "-c", "echo out; echo err >&2; exit 3"], {"output_bytes": 1}, outputs=["o", "p"]
    )
    result = run_in_process(job, tmp_path)
    assert (result.exit_code, result.signal, result.stdout, result.stderr) == (3, None, "o", "e")
    assert (result.stdout_truncated, result.stderr_truncated) == (True, True)
    assert (result.outputs, result.missing_outputs) == ({"o": "data"}, ("p",))
    assert (result.timed_out, result.oom_killed) == (False, False)
    assert calls == ["reaped", "close"]


@pytest.mark.usefixtures("container")
def test_run_job_start_failures(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "work").mkdir()
    (tmp_path / "work/o").write_text("data")
    result = run_in_process(make_job(["no-such-command-x"], outputs=["o"]), tmp_path)
    assert (result.exit_code, result.signal, result.stdout, result.stderr) == (127, None, "", "")
    assert result.outputs == {"o": "data"}
    for exc in (OSError(24, "x"), subprocess.SubprocessError("x")):
        monkeypatch.setattr(runner, "spawn", mock.Mock(side_effect=exc))
        assert run_in_process(make_job(["true"]), tmp_path).error == "spawn_error"


@pytest.mark.usefixtures("container")
def test_run_job_times_out_unless_oom_killed_first(tmp_path: Path) -> None:
    started = time.monotonic()
    result = run_in_process(make_job(["sleep", "100"], {"timeout_s": 0.3}), tmp_path)
    assert (result.timed_out, result.oom_killed, result.signal) == (True, False, signal.SIGKILL)
    assert time.monotonic() - started < 5
    events = tmp_path / "memory.events"
    events.write_text("oom 0\noom_kill 0\n")
    # The job bumps the counter itself, then is killed at the deadline.
    job = make_job(["sh", "-c", f"echo 'oom_kill 1' > {events}; sleep 100"], {"timeout_s": 1})
    result = run_in_process(job, tmp_path, memory_events=events)
    assert (result.oom_killed, result.timed_out, result.signal) == (True, False, signal.SIGKILL)


@pytest.mark.usefixtures("container")
def test_run_job_counts_an_end_seen_after_the_deadline_as_late(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = runner._drain_ready
    calls = []

    def held_up(*args: Any) -> None:
        calls.append(1)
        if len(calls) == 1:
            time.sleep(0.5)  # the job ends meanwhile; the runner looks only after the deadline
        real(*args)

    monkeypatch.setattr(runner, "_drain_ready", held_up)
    result = run_in_process(make_job(["true"], {"timeout_s": 0.2}), tmp_path)
    assert (result.timed_out, result.exit_code, result.signal) == (True, 0, None)


@pytest.mark.usefixtures("container")
def test_run_job_reports_a_kill_it_cannot_explain_as_an_error(tmp_path: Path) -> None:
    missing = tmp_path / "no-such-file"

    def run(script: str, events: Path = missing, **limits: float) -> SandboxResult:
        return run_in_process(
            make_job(["sh", "-c", script], limits), tmp_path, memory_events=events
        )

    assert run("kill -KILL $$").error == "unknown_kill"
    # With the counter, or with any other end, the reply is the job's own result.
    counted = run("kill -KILL $$", events_file(tmp_path))
    assert (counted.error, counted.signal, counted.oom_killed) == (None, signal.SIGKILL, False)
    for code in (3, 137):  # 137 is also how a shell reports a killed child
        assert (run(f"exit {code}").error, run(f"exit {code}").exit_code) == (None, code)
    assert run("kill -TERM $$").signal == signal.SIGTERM
    late = run("sleep 100", timeout_s=0.3)
    assert (late.error, late.timed_out, late.signal) == (None, True, signal.SIGKILL)


@pytest.mark.usefixtures("container")
def test_run_job_reads_the_oom_baseline_before_the_spawn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    events = tmp_path / "memory.events"
    events.write_text("oom_kill 0\n")
    spawn = runner.spawn

    def bump_then_spawn(job: runner.Job, workspace: Path) -> runner.Process | runner.ExecFailed:
        events.write_text("oom_kill 1\n")
        return spawn(job, workspace)

    monkeypatch.setattr(runner, "spawn", bump_then_spawn)
    result = run_in_process(make_job(["true"]), tmp_path, memory_events=events)
    assert (result.exit_code, result.oom_killed) == (0, True)


@pytest.mark.usefixtures("container")
def test_run_job_errors_when_processes_survive_the_kill(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: list[str]
) -> None:
    monkeypatch.setattr(runner, "remaining_pids", lambda: [99999])
    monkeypatch.setattr(runner, "KILL_WAIT_S", 0.2)
    result = run_in_process(make_job(["sleep", "100"], {"timeout_s": 0.2}), tmp_path)
    assert (result.error, result.timed_out) == ("kill_failed", False)
    assert calls == ["reaped", "close"]


@pytest.mark.usefixtures("container")
def test_run_job_drains_the_pipes_to_eof_within_a_bound(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The background sleep holds stdout open after the stand-in sees no process left.
    monkeypatch.setattr(runner, "DRAIN_BYTES", 16)
    monkeypatch.setattr(runner, "KILL_WAIT_S", 0.3)
    started = time.monotonic()
    result = run_in_process(make_job(["sh", "-c", "head -c 4000 /dev/zero; sleep 30 &"]), tmp_path)
    assert (result.exit_code, len(result.stdout), result.stdout_truncated) == (0, 4000, False)
    assert time.monotonic() - started < 5


@pytest.mark.usefixtures("container")
def test_run_job_drains_while_the_job_runs(tmp_path: Path) -> None:
    # Far more than a pipe holds: the job blocks unless the loop drains as it waits.
    job = make_job(["head", "-c", "300000", "/dev/zero"], {"output_bytes": 10, "timeout_s": 5})
    result = run_in_process(job, tmp_path)
    assert (result.exit_code, result.timed_out, result.stdout_truncated) == (0, False, True)


@pytest.mark.usefixtures("container")
@pytest.mark.parametrize(
    "script",
    [
        'echo x > o; cd /; rm -rf "$HOME"',
        'cd /; mv "$HOME" "$HOME.x"; mkdir "$HOME"; echo x > "$HOME/o"',
    ],
)
def test_run_job_collects_through_the_open_workspace(tmp_path: Path, script: str) -> None:
    result = run_in_process(make_job(["sh", "-c", script], outputs=["o"]), tmp_path)
    assert (result.exit_code, result.error, result.missing_outputs) == (0, None, ("o",))


LONG = make_job(["true"]).model_dump_json().encode()


@pytest.mark.parametrize("data", [b"not json\n", b'{"argv": ["true"]}\n', b"\xff\n", b"", LONG])
def test_serve_replies_bad_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, data: bytes
) -> None:
    monkeypatch.setattr(runner, "MAX_JOB_BYTES", len(LONG) - 1)
    (root := tmp_path / "root").mkdir()
    assert serve(root, data)["error"] == "bad_job"
    assert list(root.iterdir()) == []


def test_serve_does_not_count_the_wait_for_the_job(tmp_path: Path) -> None:
    def slow_readline(size: int) -> bytes:
        time.sleep(0.3)
        return b"not json\n"

    stream = mock.Mock(readline=slow_readline)
    (root := tmp_path / "root").mkdir()
    reply = serve(root, stream)
    assert (reply["error"], float(str(reply["duration_ms"])) < 200) == ("bad_job", True)


@pytest.mark.usefixtures("container")
def test_serve_accepts_a_job_of_the_limit_and_bounds_the_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runner, "MAX_JOB_BYTES", len(LONG))
    (root := tmp_path / "root").mkdir()
    stream = mock.Mock(wraps=io.BytesIO(LONG))
    assert serve(root, stream).get("exit_code") == 0
    assert stream.readline.call_args_list == [mock.call(len(LONG) + 1)]


def test_serve_replies_workspace_error(tmp_path: Path) -> None:
    data = make_job(["true"]).model_dump_json().encode()
    (tmp_path / "root/work").mkdir(parents=True)
    assert serve(tmp_path / "root", data)["error"] == "workspace_error"
    assert serve(tmp_path / "missing", data)["error"] == "workspace_error"
    clash = json.dumps({**json.loads(data), "files": {"a": ""}, "cwd": "a"}).encode()
    (tmp_path / "clash").mkdir()
    assert serve(tmp_path / "clash", clash)["error"] == "workspace_error"


def test_serve_replies_runner_error_after_cleaning_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: list[str], container: mock.Mock
) -> None:
    monkeypatch.setattr(runner, "remaining_pids", mock.Mock(side_effect=RuntimeError))
    job = make_job(["true"])
    (root := tmp_path / "root").mkdir()
    assert check_reply(job, serve(root, job.model_dump_json().encode())).error == "runner_error"
    assert (calls, container.call_count) == (["reaped", "close"], 1)
    assert sorted(p.name for p in root.iterdir()) == ["tmp", "var-tmp", "work"]


@pytest.fixture(scope="module")
def unshare() -> None:
    if not shutil.which("unshare") or subprocess.run([*UNSHARE, "true"]).returncode != 0:
        # Set where namespaces are known to be enabled, so the tests cannot skip quietly there.
        if os.environ.get("REQUIRE_USERNS") == "1":
            pytest.fail("REQUIRE_USERNS is set, but user and PID namespaces are not available")
        pytest.skip("unshare or user and PID namespaces are not available")


# A user namespace of ``unshare -r`` maps only uid 0 and denies setgroups, so the runner's id
# switches cannot run there; the prelude replaces them before ``main``.
PID1 = """
import contextlib, importlib.util, sys
spec = importlib.util.spec_from_file_location("runner", sys.argv[1])
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)
runner.as_job_user, runner.become_job_user = contextlib.nullcontext, lambda: None
runner.os.chown = lambda *args: None
sys.exit(runner.main(sys.argv[2:]))
"""


def run_pid1(job: SandboxJob | bytes, root: Path) -> dict[str, Any]:
    data = job if isinstance(job, bytes) else job.model_dump_json().encode() + b"\n"
    root.mkdir()
    argv = [*UNSHARE, sys.executable, "-I", "-S", "-c", PID1, runner.__file__, "--root", str(root)]
    done = subprocess.run(
        argv, input=data, capture_output=True, timeout=60, check=True, start_new_session=True
    )
    assert done.stdout.count(b"\n") == 1
    reply: dict[str, Any] = json.loads(done.stdout)
    if isinstance(job, SandboxJob):
        assert check_reply(job, reply).error is None
    return reply


@pytest.mark.usefixtures("unshare")
def test_unshare_replies(tmp_path: Path) -> None:
    reply = run_pid1(make_job(["sh", "-c", "echo out; echo err >&2; exit 3"]), tmp_path / "a")
    assert (reply["exit_code"], reply["stdout"], reply["stderr"]) == (3, "out\n", "err\n")
    reply = run_pid1(make_job(["sh", "-c", "kill -TERM $$"]), tmp_path / "b")
    assert (reply["exit_code"], reply["signal"]) == (None, signal.SIGTERM)
    # As PID 1 the runner must not die of, or be interrupted by, a signal from the job.
    reply = run_pid1(make_job(["sh", "-c", "kill -INT 1; kill -TERM 1; echo ok"]), tmp_path / "c")
    assert (reply["exit_code"], reply["stdout"]) == (0, "ok\n")
    reply = run_pid1(b"{}\n", tmp_path / "d")
    assert (reply["error"], set(reply)) == ("bad_job", {"error", "duration_ms"})
    reply = run_pid1(make_job(["sh", "-c", "sleep 1 &"], {"timeout_s": 10}), tmp_path / "e")
    assert (reply["exit_code"], reply["timed_out"], reply["duration_ms"] >= 900) == (0, False, True)


@pytest.mark.usefixtures("unshare")
def test_unshare_timeout_kills_every_process(tmp_path: Path) -> None:
    started = time.monotonic()
    reply = run_pid1(make_job(["sleep", "100"], {"timeout_s": 1}), tmp_path / "a")
    assert (reply["timed_out"], reply["signal"]) == (True, signal.SIGKILL)
    assert time.monotonic() - started < 5
    # A process that left the session is waited for, then killed, too.
    job = make_job(["sh", "-c", "setsid sleep 100 & sleep 0.1"], {"timeout_s": 1})
    reply = run_pid1(job, tmp_path / "b")
    assert (reply["exit_code"], reply["timed_out"]) == (0, True)
