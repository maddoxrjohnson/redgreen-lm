"""The mutant runner: statuses, targets and the baseline run."""

import os
import subprocess
from collections.abc import Callable, Iterator, Sequence
from typing import Any

import pytest

from redgreen_lm.common.hashing import content_id
from redgreen_lm.mutation.runner import Target, _job, _run, mutant_status, run_baseline
from redgreen_lm.sandbox.api import SandboxJob, SandboxLimits, SandboxResult
from redgreen_lm.sandbox.pool import DockerSandbox

TASK, INPUT = content_id({"task": 1}), content_id({"input": 1})
CODE = "N = 1 if True else 1\n"
FILES = {"n.py": CODE, "test_n.py": "from n import N\n\ndef test_n():\n    assert N == 1\n"}
ENV = {"PYTHONDONTWRITEBYTECODE": "1", "PYTHONHASHSEED": "0"}
Outcome = Callable[[str, int], dict[str, Any]]


def passing(source: str, call: int) -> dict[str, Any]:
    return {"exit_code": 0}


class Fake:
    """A sandbox whose results depend on the target file's text and the call number."""

    def __init__(self, outcome: Outcome = passing) -> None:
        self.outcome = outcome
        self.calls: list[list[SandboxJob]] = []

    def run(self, jobs: Sequence[SandboxJob]) -> list[SandboxResult]:
        self.calls.append(list(jobs))
        return [
            SandboxResult.model_validate(
                {"job_id": job.job_id, "duration_ms": 2000.0}
                | self.outcome(job.files["n.py"], len(self.calls))
            )
            for job in jobs
        ]


def target(**kw: Any) -> Target:
    return Target(**{"task_id": TASK, "input_id": INPUT, "files": FILES, "path": "n.py", **kw})


@pytest.mark.parametrize(
    ("ending", "status"),
    [
        ({"exit_code": 0}, "survived"),
        ({"exit_code": 1}, "killed"),
        *[({"exit_code": code}, "runtime_error") for code in (2, 3, 4, 5, 127)],
        ({"signal": 9}, "runtime_error"),
        ({"signal": 9, "oom_killed": True}, "runtime_error"),
        ({"exit_code": 0, "oom_killed": True}, "runtime_error"),
        ({"signal": 9, "timed_out": True}, "timeout"),
        ({"exit_code": 0, "timed_out": True}, "timeout"),
        ({"error": "worker_lost"}, "error"),
    ],
)
def test_status(ending: dict[str, Any], status: str) -> None:
    assert mutant_status(SandboxResult(job_id=TASK, duration_ms=1.0, **ending)) == status


@pytest.mark.parametrize(
    ("ending", "reason", "calls"),
    [
        ({"exit_code": 0}, None, 1),
        ({"exit_code": 1}, "tests_failed", 1),
        ({"exit_code": 5}, "no_tests", 1),
        ({"exit_code": 2}, "runtime_error", 1),
        ({"signal": 9}, "runtime_error", 1),
        ({"signal": 9, "oom_killed": True}, "runtime_error", 1),
        ({"signal": 9, "timed_out": True}, "timeout", 1),
        ({"error": "worker_lost"}, "error", 2),
    ],
)
def test_baseline_reason(ending: dict[str, Any], reason: str | None, calls: int) -> None:
    fake = Fake(lambda source, call: ending)
    baseline = run_baseline(fake, target())
    assert (baseline.reason, baseline.passed, len(fake.calls)) == (reason, reason is None, calls)


def test_baseline_job_and_retry() -> None:
    fake = Fake(lambda source, call: {"error": "worker_lost"} if call == 1 else {"exit_code": 0})
    baseline = run_baseline(fake, target(), SandboxLimits(timeout_s=9.0))
    assert baseline.passed
    assert baseline.result.exit_code == 0
    limits = SandboxLimits(timeout_s=9.0)
    argv = ("python", "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider")
    job = SandboxJob(image="python", argv=argv, files=FILES, env=ENV, limits=limits)
    assert fake.calls == [[job], [job]]
    assert baseline.job == job


@pytest.mark.parametrize(
    ("timeout_s", "cpu_s", "expected"), [(90.0, 10, 90), (9.0, 60, 60), (9.5, 1, 10)]
)
def test_job_cpu_covers_timeout(timeout_s: float, cpu_s: int, expected: int) -> None:
    limits = SandboxLimits(timeout_s=timeout_s, cpu_s=cpu_s)
    assert run_baseline(Fake(), target(), limits).job.limits.cpu_s == expected


def test_run_retries_only_errors_in_place() -> None:
    a, b = _job(target(), CODE, SandboxLimits()), _job(target(), "N = 1\n", SandboxLimits())

    ok: dict[str, Any] = {"exit_code": 0}
    # Per call, the ending of each job by position: only the second ``a`` errors, once.
    ends = [[ok, ok, {"error": "worker_lost"}], [ok]]

    class Positional(Fake):
        def run(self, jobs: Sequence[SandboxJob]) -> list[SandboxResult]:
            self.calls.append(list(jobs))
            call = len(self.calls)
            return [
                SandboxResult.model_validate(
                    {"job_id": job.job_id, "duration_ms": 10.0 * call + n} | end
                )
                for n, (job, end) in enumerate(zip(jobs, ends[call - 1], strict=True))
            ]

    sandbox = Positional()
    results = _run(sandbox, [a, b, a])
    assert sandbox.calls == [[a, b, a], [a]]
    assert [r.duration_ms for r in results] == [10.0, 11.0, 20.0]


@pytest.mark.parametrize(("duration_ms", "timeout_s"), [(0.0, 5.0), (2000.0, 8.0), (1e6, 600.0)])
def test_mutant_timeout(duration_ms: float, timeout_s: float) -> None:
    baseline = run_baseline(
        Fake(lambda source, call: {"exit_code": 0, "duration_ms": duration_ms}), target()
    )
    assert baseline.mutant_timeout_s == timeout_s


@pytest.mark.parametrize(
    ("bad", "message"),
    [
        ({"path": "missing.py"}, "not one of the files"),
        ({"argv": ()}, "argv"),
        ({"argv": "pytest"}, "argv must be a tuple or list"),
        ({"files": {**FILES, "n.py": b"N = 1\n"}}, "'n.py' is not text"),
        ({"files": {**FILES, "n.py": None}}, "'n.py' is not text"),
        ({"task_id": "sha256:abc"}, "task_id is not a content id"),
        ({"input_id": TASK.upper()}, "input_id is not a content id"),
        ({"input_id": INPUT + "\n"}, "input_id is not a content id"),
        ({"files": {**FILES, "n.py": "\ufeff" + CODE}}, "'n.py' does not compile"),
        ({"files": {**FILES, "n.py": "N = (\n"}}, "'n.py' does not compile"),
        ({"image": "python:3"}, "image"),
        ({"files": {**FILES, "n.py/x": ""}}, "also a directory"),
    ],
)
def test_target_rejects(bad: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        target(**bad)


def test_target_files_are_a_frozen_copy() -> None:
    files = dict(FILES)
    made = Target(task_id=TASK, input_id=INPUT, files=files, path="n.py")
    files["n.py"] = "changed"
    assert made.files == FILES
    with pytest.raises(TypeError):
        made.files["n.py"] = "changed"  # type: ignore[index]


def test_target_hashes_and_stores_argv_as_tuple() -> None:
    made = target(argv=["python", "-m", "pytest"])
    assert made.argv == ("python", "-m", "pytest")
    assert hash(made) == hash(target(argv=("python", "-m", "pytest")))


class Broken(Fake):
    def __init__(self, change: Callable[[list[SandboxResult]], list[SandboxResult]]) -> None:
        super().__init__()
        self.change = change

    def run(self, jobs: Sequence[SandboxJob]) -> list[SandboxResult]:
        return self.change(super().run(jobs))


@pytest.mark.parametrize(
    "change",
    [
        lambda results: results + results,
        lambda results: [],
        lambda results: [r.model_copy(update={"job_id": TASK}) for r in results],
    ],
)
def test_protocol_breaks_raise(
    change: Callable[[list[SandboxResult]], list[SandboxResult]],
) -> None:
    with pytest.raises(RuntimeError):
        run_baseline(Broken(change), target())


class FlakyThenBroken(Broken):
    """Errors on the first call, then breaks the protocol on the retry."""

    def run(self, jobs: Sequence[SandboxJob]) -> list[SandboxResult]:
        self.outcome = lambda source, call: (
            {"error": "worker_lost"} if call == 1 else passing(source, call)
        )
        results = Fake.run(self, jobs)
        return results if len(self.calls) == 1 else self.change(results)


@pytest.mark.parametrize(
    "change",
    [
        lambda results: results + results,
        lambda results: [r.model_copy(update={"job_id": TASK}) for r in results],
    ],
)
def test_retry_protocol_breaks_raise(
    change: Callable[[list[SandboxResult]], list[SandboxResult]],
) -> None:
    with pytest.raises(RuntimeError):
        run_baseline(FlakyThenBroken(change), target())


def test_sandbox_value_error_propagates() -> None:
    def refuse(results: list[SandboxResult]) -> list[SandboxResult]:
        raise ValueError("unknown image")

    with pytest.raises(ValueError, match="unknown image"):
        run_baseline(Broken(refuse), target())


CLAMP = "def clamp(x):\n    return x if x > 0 else 0\n"
CLAMP_TEST = "from m import clamp\n\ndef test_clamp():\n    assert clamp(5) == 5\n"
CLAMP_TEST += "    assert clamp(-3) == 0\n"


@pytest.fixture(scope="module")
def docker() -> Iterator[DockerSandbox]:
    try:
        subprocess.run(["docker", "info"], capture_output=True, timeout=30, check=True)
    except (OSError, subprocess.SubprocessError):
        # Set where Docker is known to run, so the test cannot skip quietly there.
        if os.environ.get("REQUIRE_DOCKER") == "1":
            pytest.fail("REQUIRE_DOCKER is set, but Docker is not available")
        pytest.skip("Docker is not available")
    with DockerSandbox(workers=min(2, os.cpu_count() or 1)) as sandbox:
        yield sandbox


def test_real_baseline(docker: DockerSandbox) -> None:
    passing = Target(TASK, INPUT, {"m.py": CLAMP, "test_m.py": CLAMP_TEST}, "m.py")
    failing = Target(
        TASK, INPUT, {"m.py": CLAMP.replace("> 0", "> 9"), "test_m.py": CLAMP_TEST}, "m.py"
    )
    empty = Target(TASK, INPUT, {"m.py": CLAMP, "test_m.py": "# no tests\n"}, "m.py")
    broken = Target(
        TASK,
        INPUT,
        {"m.py": CLAMP, "test_m.py": CLAMP_TEST.replace("clamp\n", "nope\n", 1)},
        "m.py",
    )
    baselines = [run_baseline(docker, t) for t in (passing, failing, empty, broken)]
    assert [b.reason for b in baselines] == [None, "tests_failed", "no_tests", "runtime_error"]
    assert baselines[3].result.exit_code == 2
