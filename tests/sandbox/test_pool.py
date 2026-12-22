"""Tests for redgreen_lm.sandbox.pool, against a stand-in docker CLI and, once, real Docker."""

import json
import math
import os
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from redgreen_lm.sandbox import images, pool
from redgreen_lm.sandbox.api import SandboxJob, SandboxLimits, SandboxResult
from redgreen_lm.sandbox.pool import DockerSandbox
from redgreen_lm.sandbox.runner import MAX_JOB_BYTES

FAKE = (sys.executable, "-I", "-S", str(Path(__file__).with_name("fake_docker.py")))
ID = "sha256:" + "ab" * 32
NAME = "rg-sbx-0123456789abcdef"
BIG = {"big.txt": "x" * 1_048_576}
MP = pytest.MonkeyPatch


def expected(disk: str, memory: str, pids: str, cpus: str) -> list[str]:
    return [
        "run", "-i", "--name", NAME, "--label", "redgreen-lm.sandbox=1", "--pull", "never",
        "--init=false", "--cgroupns", "private", "--runtime", "runc", "--network", "none",
        "--read-only", "--cap-drop", "ALL", "--cap-add", "SETUID", "--cap-add", "SETGID",
        "--cap-add", "CHOWN", "--cap-add", "SYS_RESOURCE",
        "--security-opt", "no-new-privileges", "--security-opt", "seccomp=builtin",
        "--user", "0:0", "--ipc", "none",
        "--tmpfs", f"/sandbox:size={disk}m,nosuid,nodev,noexec,uid=0,gid=0,mode=0755",
        "--memory", f"{memory}m", "--memory-swap", f"{memory}m", "--pids-limit", pids,
        "--cpus", cpus, "--ulimit", "core=0", "--ulimit", "msgqueue=0",
        "--ulimit", "nofile=1024", "--log-driver", "none", "--hostname", "sandbox", ID,
    ]  # fmt: skip


def job(*argv: str, image: str = "python", outputs: tuple[str, ...] = (), **kw: Any) -> SandboxJob:
    files = kw.pop("files", {})
    return SandboxJob(
        image=image, argv=argv, files=files, outputs=outputs, limits=SandboxLimits(**kw)
    )


class Resolver:
    def __init__(self, hook: Callable[[], object] = list, **answers: str | Exception) -> None:
        self.answers, self.calls, self.locked = answers, list[str](), list[bool]()
        self.hook = hook

    def __call__(self, name: str) -> str:
        self.hook()
        self.calls.append(name)
        self.locked.append(pool._RESOLVE_LOCK.locked())
        answer = self.answers.get(name, ID)
        if isinstance(answer, Exception):
            raise answer
        return answer


def sandbox(resolve: Resolver | None = None, **kw: Any) -> DockerSandbox:
    return DockerSandbox(docker=FAKE, resolve=resolve or Resolver(), **{"spares": 0, **kw})


@pytest.fixture
def log(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "log"
    path.touch()
    monkeypatch.setenv("FAKE_DOCKER_LOG", str(path))
    return path


def calls(log: Path, sweep: bool = False) -> list[list[str]]:
    logged = [json.loads(line) for line in log.read_text().splitlines()]
    return [call for call in logged if sweep or call[0] != "ps"]


@pytest.fixture
def clients(monkeypatch: MP) -> list[subprocess.Popen[bytes]]:
    """Records each docker run client, to check that it was reaped and its pipes closed."""
    recorded: list[subprocess.Popen[bytes]] = []

    class Recording(subprocess.Popen[bytes]):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            if kwargs.get("stdin") == subprocess.PIPE:
                recorded.append(self)

    monkeypatch.setattr(subprocess, "Popen", Recording)
    return recorded


def cleaned(clients: list[subprocess.Popen[bytes]]) -> list[tuple[bool, bool, bool]]:
    return [(c.returncode is not None, c.stdin.closed, c.stdout.closed) for c in clients]  # type: ignore[union-attr]


def test_container_argv_is_exact() -> None:
    argv = pool.container_argv(("docker",), NAME, ID, SandboxLimits(), cpus=1.0)
    assert argv == ["docker", *expected("256", "1090", "65", "1.00")]
    limits = SandboxLimits(memory_mb=100, output_bytes=1_048_577, processes=7, disk_mb=9)
    assert pool.container_argv((), NAME, ID, limits, cpus=0.5) == expected("9", "167", "8", "0.50")


REFUSED = [(NAME, "sha256:" + "AB" * 32), (NAME, ID + "0"), (NAME, ID + "\n"), ("rg-sbx-x", ID)]


@pytest.mark.parametrize(("name", "image_id"), [*REFUSED, (NAME, "py:x"), (NAME + "0", ID)])
def test_container_argv_refuses(name: str, image_id: str) -> None:
    with pytest.raises(ValueError, match="not a"):
        pool.container_argv(("docker",), name, image_id, SandboxLimits(), cpus=1.0)


def test_a_normal_job_runs_in_its_own_container_then_is_removed(log: Path, clients: Any) -> None:
    jobs = [job("ok", outputs=("a",)), job("ok", "2")]
    results = sandbox().run(jobs)
    assert results[0] == SandboxResult(
        job_id=jobs[0].job_id, exit_code=0, stdout="hi", duration_ms=1.5, missing_outputs=("a",)
    )
    assert results[1].job_id == jobs[1].job_id
    logged = calls(log)
    names = [call[3] for call in logged[::2]]
    assert names[0] != names[1]
    assert logged == [
        call
        for name, one in zip(names, jobs, strict=True)
        for call in (pool.container_argv((), name, ID, one.limits, cpus=1.0), ["rm", "-f", name])
    ]
    assert cleaned(clients) == [(True, True, True)] * 2


def test_only_the_validated_copy_runs(log: Path) -> None:
    one = job("echo", files={"a.txt": "1"})
    [result] = sandbox(Resolver(hook=lambda: one.files.update({"a.txt": "2"}))).run([one])
    assert result.stdout == '{"a.txt": "1"}'


def test_a_job_longer_than_the_runner_accepts_is_refused(log: Path, monkeypatch: MP) -> None:
    one = job("ok")
    monkeypatch.setattr(pool, "MAX_JOB_BYTES", len(one.model_dump_json()) + 1)
    assert sandbox().run([one])[0].error is None
    monkeypatch.setattr(pool, "MAX_JOB_BYTES", len(one.model_dump_json()))
    with pytest.raises(ValueError, match="longer"):
        sandbox().run([one])
    assert [call[0] for call in calls(log)] == ["run", "rm"]


LAX = ["str-exit-code", "int-timed-out", "int-stdout", "bool-duration"]
BAD = ["garbage", "list", "two-lines", "no-newline", "trailing", "with-job-id", "extra-key"]


@pytest.mark.parametrize(
    "mode",
    [*BAD, "wrong-outputs", "invalid", "not-utf8", "no-outputs", "error-listed", *LAX],
)
def test_a_bad_reply_is_an_error(log: Path, mode: str) -> None:
    one = job(mode, outputs=("a",))
    [result] = sandbox().run([one])
    assert (result.error, result.answers(one)) == ("bad_reply", True)


def test_an_error_reply_is_returned_with_every_output_missing(log: Path) -> None:
    one = job("bad-job", outputs=("a", "b"))
    [result] = sandbox().run([one])
    error = SandboxResult(job_id=one.job_id, error="bad_job", duration_ms=0.5)
    assert result == error.model_copy(update={"missing_outputs": ("a", "b")})


def test_the_reply_size_cap_is_exact(log: Path) -> None:
    limits: dict[str, Any] = {"outputs": ("a",), "output_bytes": 1, "output_file_bytes": 1}
    exact, huge = job("exact", "71698", **limits), job("huge", "71699", **limits)
    assert pool.reply_cap(exact) == 71_698
    ok, bad = sandbox().run([exact, huge])
    assert (ok.error, len(ok.stdout) > 71_000, bad.error) == (None, True, "bad_reply")


def test_reading_stops_one_byte_past_the_cap(log: Path, monkeypatch: MP) -> None:
    sizes: list[int] = []
    monkeypatch.setattr(pool, "_parse", lambda j, data: sizes.append(len(data)))
    flood = job("flood", output_bytes=1)
    assert sandbox().run([flood])[0].error == "bad_reply"
    assert sizes == [pool.reply_cap(flood) + 1]


def test_no_reply_is_an_error_named_by_docker(log: Path, monkeypatch: MP) -> None:
    lost_job, oom_job = job("silent-exit", outputs=("a",)), job("flagged", outputs=("a", "b"))
    lost, oom, failed = sandbox().run([lost_job, oom_job, job("exit-125")])
    assert (lost.error, lost.answers(lost_job)) == ("worker_lost", True)
    assert (oom.error, oom.signal, oom.oom_killed, oom.answers(oom_job)) == (
        "worker_oom",
        None,
        False,
        True,
    )
    assert failed.error == "docker_error"
    assert [call[0] for call in calls(log)[6:]] == ["run", "rm"]  # no inspect after 125
    name = calls(log)[3][3]
    inspect = ["inspect", "--format", "{{.State.OOMKilled}}", name]
    assert calls(log)[4:6] == [inspect, ["rm", "-f", name]]
    monkeypatch.setenv("FAKE_DOCKER_INSPECT", "fail")
    assert sandbox().run([oom_job])[0].error == "worker_lost"


def test_a_runner_ended_by_sigkill_is_out_of_memory_without_asking_docker(log: Path) -> None:
    # Docker can miss the kernel's event and leave its flag unset, as "killed" does.
    killed_job = job("killed", outputs=("a",))
    [killed] = sandbox().run([killed_job])
    assert (killed.error, killed.oom_killed, killed.answers(killed_job)) == (
        "worker_oom",
        False,
        True,
    )
    assert [call[0] for call in calls(log)] == ["run", "rm"]


@pytest.mark.parametrize("mode", ["terminated", "client-killed"])
def test_a_runner_ended_by_another_signal_is_left_to_docker(log: Path, mode: str) -> None:
    [ended] = sandbox().run([job(mode)])
    assert ended.error == "worker_lost"
    assert [call[0] for call in calls(log)] == ["run", "inspect", "rm"]


def test_a_container_that_exits_without_reading_is_lost(log: Path, monkeypatch: MP) -> None:
    monkeypatch.setenv("FAKE_DOCKER_RUN", "exit")
    assert sandbox().run([job("ok", files=BIG)])[0].error == "worker_lost"


@pytest.mark.parametrize("mode", ["no-read", "partial-read", "hang"])
def test_the_watchdog_ends_a_stuck_container(
    log: Path, monkeypatch: MP, clients: Any, mode: str
) -> None:
    monkeypatch.setattr(pool, "GRACE_S", 0.5)
    monkeypatch.setenv("FAKE_DOCKER_RUN", mode)
    start = time.monotonic()
    [result] = sandbox().run([job(mode, files=BIG, timeout_s=0.5)])
    assert time.monotonic() - start < 10
    assert (result.error, result.duration_ms >= 1000) == ("sandbox_timeout", True)
    assert calls(log)[-1] == ["rm", "-f", calls(log)[0][3]]
    assert cleaned(clients) == [(True, True, True)]


def test_a_bad_job_stops_the_batch_before_anything_runs(log: Path) -> None:
    first, changed, broken = job("ok"), job("ok", "2"), job("ok", "3")
    changed.files["x"] = "y"
    broken.files["../x"] = "y"
    resolve = Resolver()
    for second in (changed, broken, job("ok", image="other")):
        with pytest.raises(ValueError, match=r"changed|validation|unknown"):
            sandbox(resolve).run([first, second])
    assert (log.read_text(), resolve.calls) == ("", [])


@pytest.mark.parametrize(
    "answer",
    [images.ImageError("no"), OSError("no"), "sha256:" + "ab" * 31, ID + "\n", "other:latest"],
)
def test_an_image_error_fails_only_that_images_jobs(
    log: Path, monkeypatch: MP, answer: str | Exception
) -> None:
    monkeypatch.setattr(images, "FOLDERS", {"python": Path(), "other": Path()})
    resolve = Resolver(other=answer)
    other = job("ok", image="other", outputs=("a",))
    jobs = [job("ok"), other, job("ok"), other]
    results = sandbox(resolve).run(jobs)
    assert [r.error for r in results] == [None, "image_error", None, "image_error"]
    assert all(r.answers(j) for r, j in zip(results, jobs, strict=True))
    assert (resolve.calls, resolve.locked) == (["python", "other"], [True, True])
    assert [call[0] for call in calls(log)] == ["run", "rm", "run", "rm"]


def test_a_missing_docker_is_an_error_for_each_job(log: Path) -> None:
    jobs = [job("ok", outputs=("a",)), job("ok")]
    results = DockerSandbox(docker=("/nonexistent/docker",), resolve=Resolver()).run(jobs)
    errors = [(r.error, r.answers(j)) for r, j in zip(results, jobs, strict=True)]
    assert errors == [("docker_error", True)] * 2


def test_an_unexpected_failure_is_an_error_and_an_interrupt_propagates(
    log: Path, monkeypatch: MP, clients: Any
) -> None:
    def fail(*args: object) -> None:
        raise failure

    monkeypatch.setattr(pool, "_parse", fail)
    failure: BaseException = RuntimeError()
    assert sandbox().run([job("ok")])[0].error == "sandbox_error"
    failure = KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt):
        sandbox().run([job("ok")])
    assert calls(log)[-1] == ["rm", "-f", calls(log)[-2][3]]
    assert cleaned(clients) == [(True, True, True)] * 2


@pytest.mark.parametrize(
    "cpus", [0.0, -1.0, 0.001, 0.009, 2 / 3, math.nan, math.inf, (os.cpu_count() or 1) + 0.01]
)
def test_cpus_must_fit_the_host(cpus: float) -> None:
    DockerSandbox(cpus=float(os.cpu_count() or 1))
    DockerSandbox(cpus=0.01)
    with pytest.raises(ValueError, match="cpus"):
        DockerSandbox(cpus=cpus)


@pytest.mark.parametrize(
    ("wire", "extra"),
    [
        (b"x" * 1_048_576, 3),
        ("é".encode() + b"x" * 1_048_574, 9),
        ("😀".encode() + b"x" * 1_048_572, 9),
        (b"x" * 349_525, 0),
    ],
)
def test_runner_decoding_allowance(wire: bytes, extra: int) -> None:
    argv = pool.container_argv((), NAME, ID, SandboxLimits(), cpus=1.0, job_data=wire)
    assert argv[argv.index("--memory") + 1] == f"{1090 + extra}m"
    assert argv[argv.index("--memory-swap") + 1] == f"{1090 + extra}m"


def test_runner_refuses_oversized_wire_data() -> None:
    with pytest.raises(ValueError, match="too long"):
        pool.container_argv(
            (),
            NAME,
            ID,
            SandboxLimits(),
            cpus=1.0,
            job_data=b"x" * (MAX_JOB_BYTES + 1),
        )


@pytest.mark.parametrize(("prefix", "extra"), [("", 3), ("é", 9), ("😀", 9)])
def test_run_sizes_the_container_for_the_wire_job(log: Path, prefix: str, extra: int) -> None:
    one = job("ok", files={"a": prefix + "x" * 1_048_576})
    assert sandbox().run([one])[0].error is None
    argv = calls(log)[0]
    assert argv[argv.index("--memory") + 1] == f"{1090 + extra}m"


def test_worker_serialization_failure_does_not_lose_the_batch(log: Path, monkeypatch: MP) -> None:
    original = SandboxJob.model_dump_json

    def serialize(self: SandboxJob, *args: Any, **kwargs: Any) -> str:
        if self.argv == ("broken",):
            raise MemoryError("cannot serialize")
        return original(self, *args, **kwargs)

    # Image resolution runs after boundary validation, before the workers start.
    resolver = Resolver(hook=lambda: monkeypatch.setattr(SandboxJob, "model_dump_json", serialize))
    jobs = [job("broken"), job("ok")]
    failed, good = sandbox(resolver).run(jobs)
    assert failed.answers(jobs[0])
    assert failed.error == "sandbox_error"
    assert good.answers(jobs[1])
    assert (good.error, good.exit_code) == (None, 0)
    assert [call[0] for call in calls(log)] == ["run", "rm"]
