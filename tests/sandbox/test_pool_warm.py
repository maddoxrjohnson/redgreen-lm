"""Tests for the workers, warm spares, sweep and runtime of redgreen_lm.sandbox.pool."""

import os
import secrets
import signal
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from test_pool import FAKE, ID, MP, Resolver, calls, clients, job, log, sandbox

from redgreen_lm.sandbox import images, pool
from redgreen_lm.sandbox.api import SandboxJob
from redgreen_lm.sandbox.pool import DockerSandbox

__all__ = ["clients", "log"]  # fixtures
OTHER_ID = "sha256:" + "cd" * 32


def wait_spares(warm: DockerSandbox, count: int | None = None) -> int:
    def settled() -> bool:
        return not warm._refills and count in (None, len(warm._spares))

    end = time.monotonic() + 10
    while not settled() and time.monotonic() < end:
        time.sleep(0.01)
    assert settled()
    return len(warm._spares)


def runs(log: Path) -> list[list[str]]:
    return [call for call in calls(log) if call[0] == "run"]


def removed(log: Path) -> list[str]:
    return [call[2] for call in calls(log) if call[:2] == ["rm", "-f"]]


@pytest.fixture
def started(monkeypatch: MP) -> list[str]:
    """Records the name of every container the pool starts, warm or cold."""
    names: list[str] = []
    start = DockerSandbox._start

    def record(warm: DockerSandbox, key: tuple[str, ...]) -> pool._Container:
        container = start(warm, key)
        names.append(container.name)
        return container

    monkeypatch.setattr(DockerSandbox, "_start", record)
    return names


def test_workers_run_jobs_at_the_same_time(log: Path, monkeypatch: MP) -> None:
    spans: list[tuple[float, float]] = []
    run_one = DockerSandbox._run_one

    def timed(warm: DockerSandbox, one: SandboxJob, image_id: str) -> Any:
        begin = time.monotonic()
        result = run_one(warm, one, image_id)
        spans.append((begin, time.monotonic()))
        return result

    monkeypatch.setattr(DockerSandbox, "_run_one", timed)
    sandbox(workers=2).run([job("nap"), job("nap", "2")])
    assert max(begin for begin, _ in spans) < min(end for _, end in spans)


def test_results_stay_in_position_under_concurrency(log: Path) -> None:
    jobs = [job(m, outputs=("a",)) for m in ("garbage", "ok", "silent-exit", "bad-job", "nap")]
    results = sandbox(workers=2).run(jobs)
    assert [r.error for r in results] == ["bad_reply", None, "worker_lost", "bad_job", None]
    assert all(r.answers(j) for r, j in zip(results, jobs, strict=True))


@pytest.mark.parametrize(
    "other",
    [{"output_bytes": 1}, {"processes": 7}, {"disk_mb": 9}, {"image": "other"}],
)
def test_a_job_takes_a_warm_spare_of_its_exact_command_line(
    log: Path, monkeypatch: MP, started: list[str], other: dict[str, Any]
) -> None:
    monkeypatch.setattr(images, "FOLDERS", {"python": Path(), "other": Path()})
    odd = job("whoami", **other)
    with sandbox(Resolver(other=OTHER_ID), spares=1) as warm:
        first = warm.run([job("whoami")])[0].stdout
        wait_spares(warm, 1)
        spare = warm._spares[0][1].name
        assert warm.run([job("whoami", "2")])[0].stdout == spare
        wait_spares(warm, 1)
        cold = warm.run([odd])[0].stdout
        wait_spares(warm, 1)
        assert len({first, spare, cold}) == 3
        argv = next(call for call in runs(log) if call[3] == cold)
        image_id = OTHER_ID if odd.image == "other" else ID
        assert argv == pool.container_argv((), cold, image_id, odd.limits, cpus=1.0)
        newest = warm._spares[0][1].name  # the oldest spare (the default one) was evicted
        assert warm.run([job("whoami", "2", **other)])[0].stdout == newest
        wait_spares(warm, 1)
    assert (len(started), sorted(removed(log))) == (6, sorted(started))  # 2 cold, 4 spares


def test_a_dead_spare_is_removed_and_the_job_starts_cold(log: Path, started: list[str]) -> None:
    with sandbox(spares=1) as warm:
        warm.run([job("ok")])
        wait_spares(warm, 1)
        dead = warm._spares[0][1]
        dead.client.kill()
        dead.client.wait()
        assert warm.run([job("whoami")])[0].stdout not in ("", dead.name)
        assert dead.name in removed(log)
        wait_spares(warm, 1)
    assert sorted(removed(log)) == sorted(started)


def test_close_removes_every_spare_once_and_is_final(log: Path, clients: Any) -> None:
    with sandbox(workers=2, spares=2) as warm:
        warm.run([job("ok"), job("ok", output_bytes=1)])  # two command lines: two spares
        wait_spares(warm, 2)
        spares = {container.name for _, container in warm._spares}
        idle = [container.client for _, container in warm._spares]
    assert (warm._spares, spares <= set(removed(log))) == ([], True)
    assert [client.returncode for client in idle] == [1, 1]  # stdin closed, not killed
    count = len(calls(log))
    warm.close()
    assert len(calls(log)) == count
    assert all(c.returncode is not None and c.stdin.closed for c in clients)
    with pytest.raises(RuntimeError, match="closed"):
        warm.run([job("ok")])


def test_a_refill_that_cannot_start_loses_nothing(log: Path, monkeypatch: MP) -> None:
    real = threading.Thread.start

    def failing(thread: threading.Thread) -> None:
        if getattr(thread, "_target", None) != warm._refill:
            return real(thread)
        monkeypatch.setattr(threading.Thread, "start", real)
        raise RuntimeError("can't start new thread")

    with sandbox(spares=1) as warm:
        warm.run([job("ok")])
        wait_spares(warm, 1)
        spare = warm._spares[0][1].name
        monkeypatch.setattr(threading.Thread, "start", failing)
        assert warm.run([job("whoami")])[0].stdout == spare
        assert (warm._refills, warm._spares) == (set(), [])
    assert spare in removed(log)


def test_the_deadline_starts_when_the_container_is_acquired(log: Path, monkeypatch: MP) -> None:
    monkeypatch.setattr(pool, "GRACE_S", 0.2)
    start = DockerSandbox._start

    def slow(warm: DockerSandbox, key: tuple[str, ...]) -> pool._Container:
        time.sleep(0.6)
        return start(warm, key)

    monkeypatch.setattr(DockerSandbox, "_start", slow)
    assert sandbox().run([job("ok", timeout_s=0.2)])[0].error is None


def test_a_refill_that_ends_after_close_removes_its_own_spare(log: Path, monkeypatch: MP) -> None:
    gate, start, started = threading.Event(), DockerSandbox._start, list[pool._Container]()

    def gated(warm: DockerSandbox, key: tuple[str, ...]) -> pool._Container:
        gate.wait(10)
        started.append(start(warm, key))
        return started[-1]

    monkeypatch.setattr(DockerSandbox, "_start", gated)
    warm = sandbox(spares=1)
    gate.set()
    warm.run([job("ok")])
    wait_spares(warm, 1)
    gate.clear()
    warm.run([job("ok", "2")])  # its refill now waits at the gate
    closer = threading.Thread(target=warm.close)
    closer.start()
    end = time.monotonic() + 10
    while not warm._closed and time.monotonic() < end:
        time.sleep(0.01)
    gate.set()
    closer.join(10)
    assert (warm._spares, len(started), sorted(removed(log))) == (
        [],
        3,
        sorted(c.name for c in started),
    )
    assert all(c.client.returncode is not None for c in started)
    assert started[2].client.returncode == 1  # the late spare was retired, not killed


def test_an_interrupt_starts_no_pending_job(log: Path) -> None:
    def interrupt_once_napping() -> None:
        end = time.monotonic() + 10
        while not runs(log) and time.monotonic() < end:
            time.sleep(0.01)
        os.kill(os.getpid(), signal.SIGINT)

    threading.Thread(target=interrupt_once_napping).start()
    with pytest.raises(KeyboardInterrupt):
        sandbox().run([job("nap"), job("ok", "2"), job("ok", "3")])
    assert [call[0] for call in calls(log)] == ["run", "woke", "rm"]


def test_the_sweep_removes_only_stopped_containers_once(log: Path, monkeypatch: MP) -> None:
    monkeypatch.setenv("FAKE_DOCKER_PS", "0123456789ab\nnot-an-id\n" + "f" * 64 + " ABCDEF012345")
    warm = sandbox()
    warm.run([job("ok")])
    warm.run([job("ok")])
    status = ["--filter", "status=exited", "--filter", "status=dead"]
    ps = ["ps", "-aq", "--filter", "label=redgreen-lm.sandbox=1", *status]
    assert calls(log, sweep=True)[:3] == [ps, ["rm", "-f", "0123456789ab", "f" * 64], runs(log)[0]]
    assert [call[0] for call in calls(log, sweep=True)].count("ps") == 1


def test_the_runtime_is_runc_or_a_listed_runsc(log: Path, monkeypatch: MP) -> None:
    sandbox(runtime="runc")
    monkeypatch.setenv("FAKE_DOCKER_INFO", '{"runc": {}, "runsc": {}, "nvidia": {}, "kata": {}}')
    for bad in ("nvidia", "kata", "Runsc", "-x", ""):  # listed or not, only runc and runsc
        with pytest.raises(ValueError, match="runtime"):
            sandbox(runtime=bad)
        with pytest.raises(ValueError, match="runtime"):
            pool.container_argv((), pool._KEY_NAME, ID, job("x").limits, cpus=1.0, runtime=bad)
    assert calls(log) == []
    for info in ('{"runc": {}}', "not json", '["runsc"]', '!{"runsc": {}}'):
        monkeypatch.setenv("FAKE_DOCKER_INFO", info)
        with pytest.raises(ValueError, match="runtime"):
            sandbox(runtime="runsc")
    monkeypatch.setenv("FAKE_DOCKER_INFO", '{"runc": {}, "runsc": {}}')
    name = sandbox(runtime="runsc").run([one := job("whoami")])[0].stdout
    argv = pool.container_argv((), name, ID, one.limits, cpus=1.0, runtime="runsc")
    assert (runs(log), argv[argv.index("--runtime") + 1]) == ([argv], "runsc")
    assert calls(log).count(["info", "--format", "{{json .Runtimes}}"]) == 5


@pytest.mark.parametrize(
    ("workers", "spares"), [(0, 0), ((os.cpu_count() or 1) + 1, 0), (1, -1), (1, 2), (2, 3)]
)
def test_workers_and_spares_must_fit(workers: int, spares: int) -> None:
    assert DockerSandbox(workers=os.cpu_count() or 1)._max_spares == 0
    DockerSandbox(workers=1, spares=0)
    with pytest.raises(ValueError, match="workers"):
        DockerSandbox(workers=workers, spares=spares, docker=FAKE, resolve=Resolver())


def test_real_docker_runs_jobs_warm_and_cold_and_removes_every_container(monkeypatch: MP) -> None:
    try:
        subprocess.run(["docker", "info"], capture_output=True, timeout=30, check=True)
    except (OSError, subprocess.SubprocessError):
        pytest.skip("Docker is not available")
    names, taken, token_hex, take = (
        list[str](),
        list[str | None](),
        secrets.token_hex,
        DockerSandbox._take,
    )

    def record(n: int) -> str:
        names.append(token_hex(n))
        return names[-1]

    def took(warm: DockerSandbox, key: tuple[str, ...]) -> pool._Container | None:
        spare = take(warm, key)
        taken.append(None if spare is None else spare.name)
        return spare

    monkeypatch.setattr(secrets, "token_hex", record)
    monkeypatch.setattr(DockerSandbox, "_take", took)
    test = {"test_ok.py": "def test_ok():\n    assert True\n"}
    one = job("python3", "-m", "pytest", "-q", "-p", "no:cacheprovider", files=test)
    with DockerSandbox(workers=2, spares=1) as warm:
        results = warm.run([one, one])
        wait_spares(warm, 1)
        spare = warm._spares[0][1].name
        results += warm.run([one])
    assert taken[-1] == spare
    for result in results:
        assert (result.exit_code, "1 passed" in result.stdout) == (0, True), result
    ps = ["docker", "ps", "-aq", *[f"--filter=name=rg-sbx-{name}" for name in names]]
    assert len(names) >= 4
    assert subprocess.run(ps, capture_output=True, text=True, timeout=60).stdout == ""
