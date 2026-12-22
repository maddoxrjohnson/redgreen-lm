"""The mutant runner: statuses, targets, the baseline run and the mutant runs."""

import os
import subprocess
import sys
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

import pytest

from redgreen_lm.common.hashing import content_id
from redgreen_lm.common.jsonl import read_records, write_records
from redgreen_lm.common.records import OUTPUT_TAIL_CHARS, MutantRunRecord
from redgreen_lm.mutation.engine import mutate
from redgreen_lm.mutation.equivalence import bytecode_verdicts
from redgreen_lm.mutation.runner import (
    DEFAULT_ARGV,
    Target,
    _job,
    _run,
    mutant_status,
    run_baseline,
    run_mutants,
)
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


@pytest.mark.parametrize("config", ["", "[pytest]\naddopts = -x\n"])
@pytest.mark.parametrize("test_files", [1, 2])
@pytest.mark.parametrize(
    ("code", "status"),
    [("N = 1\n", "survived"), ("N = 2\n", "killed"), ("N = {}[1]\n", "runtime_error")],
)
def test_default_command_tells_a_crash_from_a_failure(
    tmp_path: Path, code: str, status: str, test_files: int, config: str
) -> None:
    (tmp_path / "pytest.ini").write_text(config, encoding="utf-8")
    (tmp_path / "n.py").write_text(code, encoding="utf-8")
    for number in range(test_files):
        (tmp_path / f"test_{number}.py").write_text(FILES["test_n.py"], encoding="utf-8")
    done = subprocess.run([sys.executable, *DEFAULT_ARGV[1:]], cwd=tmp_path, env=ENV, check=False)
    ending = SandboxResult(job_id=TASK, duration_ms=1.0, exit_code=done.returncode)
    assert mutant_status(ending) == status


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
    argv = ("python", "-m", "pytest", "-q", "--maxfail=0", "-p", "no:cacheprovider")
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


@pytest.mark.filterwarnings("error")
def test_target_accepts_code_the_compiler_warns_about() -> None:
    code = "N = 1\nif N is 1:\n    pass\n"
    assert target(files={**FILES, "n.py": code}).files["n.py"] == code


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


# The text of each distinct mutant of CODE -> its tests' exit code, in ``mutate`` order.
EXITS = {"pass\n": 2, "N = 2 if True else 1\n": 1, "N = 1 if False else 1\n": 0}
# operator, start column, end column, original, replacement, verdict, status; likewise in order.
MUTANTS: list[tuple[Any, ...]] = [
    ("statement", 1, 21, "N = 1 if True else 1", "pass", "distinct", "runtime_error"),
    ("constant", 5, 6, "1", "2", "distinct", "killed"),
    ("constant", 10, 14, "True", "False", "distinct", "survived"),
    ("negated_condition", 10, 14, "True", "not (True)", "duplicate", None),
    ("constant", 20, 21, "1", "2", "equivalent", None),
]


def by_exit(source: str, call: int) -> dict[str, Any]:
    return {"exit_code": EXITS.get(source, 0), "stdout": source, "stderr": "E\n"}


def mutant_job(source: str, **limits: Any) -> SandboxJob:
    argv = ("python", "-m", "pytest", "-q", "--maxfail=0", "-p", "no:cacheprovider")
    files = {**FILES, "n.py": source}
    chosen = SandboxLimits(**{"timeout_s": 8.0, **limits})
    return SandboxJob(image="python", argv=argv, files=files, env=ENV, limits=chosen)


@pytest.mark.parametrize(("batch", "sizes"), [(1, [1, 1, 1]), (2, [2, 1]), (3, [3]), (10, [3])])
def test_mutant_jobs_and_records(batch: int, sizes: list[int]) -> None:
    fake = Fake(by_exit)
    records = list(run_mutants(fake, target(), run_baseline(fake, target()), batch=batch))
    jobs = [mutant_job(source) for source in EXITS]
    assert [len(call) for call in fake.calls[1:]] == sizes
    assert [job for call in fake.calls[1:] for job in call] == jobs
    ran: list[dict[str, Any]] = [
        {"duration_ms": 2000.0, "output_tail": source + "E\n", "job_id": job.job_id}
        for source, job in zip(EXITS, jobs, strict=True)
    ]
    assert records == [
        MutantRunRecord(
            task_id=TASK,
            input_id=INPUT,
            path="n.py",
            operator=operator,
            start_line=1,
            start_column=start,
            end_line=1,
            end_column=end,
            original=original,
            replacement=replacement,
            verdict=verdict,
            status=status,
            **run,
        )
        for (operator, start, end, original, replacement, verdict, status), run in zip(
            MUTANTS, [*ran, {}, {}], strict=True
        )
    ]


@pytest.mark.parametrize("batch", [1, 2, 4])
def test_mutants_that_do_not_run_keep_their_place(batch: int) -> None:
    # Dropping "n = 0" leaves "nonlocal n" unbound, a compile error.
    code = "def f():\n    n = 0\n    def g():\n        nonlocal n\n        n = 1\n    return g\n"
    code += CODE + "M = 0\n"
    mixed = target(files={**FILES, "n.py": code})
    fake = Fake(by_exit)
    records = list(run_mutants(fake, mixed, run_baseline(fake, mixed), batch=batch))
    mutants = mutate(code)
    verdicts = [verdict.value for verdict in bytecode_verdicts(code, mutants)]
    assert verdicts[0] == "compile_error"
    assert verdicts[-3:] == ["equivalent", "distinct", "distinct"]
    # Eight distinct mutants: the others do not count towards a batch.
    assert [len(call) for call in fake.calls[1:]] == [batch] * (8 // batch)
    assert [r.verdict for r in records] == verdicts
    assert [r.output_tail for r in records] == [
        mutant.source + "E\n" if verdict == "distinct" else ""
        for mutant, verdict in zip(mutants, verdicts, strict=True)
    ]
    spans = [(r.start_line, r.start_column, r.end_line, r.end_column) for r in records]
    assert spans[0] == (2, 1, 3, 1)  # a removed statement's whole line
    assert spans == [(m.start.line, m.start.column, m.end.line, m.end.column) for m in mutants]


@pytest.mark.parametrize(("operators", "verdicts"), [([], set()), (["arithmetic"], {"equivalent"})])
def test_no_distinct_mutant_means_no_job(operators: list[str], verdicts: set[str]) -> None:
    # The sum is in a branch that never runs, so the compiler drops it.
    code = target(files={**FILES, "n.py": "N = 1 if True else x + 1\n"})
    fake = Fake()
    records = list(run_mutants(fake, code, run_baseline(fake, code), operators=operators))
    assert {r.verdict for r in records} == verdicts
    assert len(fake.calls) == 1


def test_records_can_be_written_as_they_come(tmp_path: Path) -> None:
    fake = Fake(lambda source, call: {"exit_code": 0, "stdout": "\0\x1b[31m\u2028\ufeffé\n"})
    records = list(run_mutants(fake, target(), run_baseline(fake, target())))
    path = tmp_path / "runs.jsonl"
    assert write_records(path, run_mutants(fake, target(), run_baseline(fake, target()))) == 5
    assert list(read_records(path, MutantRunRecord)) == records


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        ({"timeout_s": 3.0, "cpu_s": 1}, {"cpu_s": 8}),
        ({"timeout_s": 90.0, "cpu_s": 10}, {"cpu_s": 90}),
        ({"memory_mb": 512, "output_bytes": 9}, {"memory_mb": 512, "output_bytes": 9}),
    ],
)
def test_mutants_inherit_the_baseline_limits(
    given: dict[str, Any], expected: dict[str, Any]
) -> None:
    fake = Fake()
    baseline = run_baseline(fake, target(), SandboxLimits(**given))
    list(run_mutants(fake, target(), baseline, batch=3))
    assert fake.calls[1] == [mutant_job(source, **expected) for source in EXITS]


def test_only_the_errored_jobs_of_a_batch_retry_once() -> None:
    first, second, third = EXITS

    def outcome(source: str, call: int) -> dict[str, Any]:
        if source == first or (source == second and call == 2):
            return {"error": "worker_lost", "duration_ms": call * 1000.0}
        return by_exit(source, call) | {"duration_ms": call * 1000.0}

    fake = Fake(outcome)
    records = list(run_mutants(fake, target(), run_baseline(fake, target()), batch=3))
    jobs = [mutant_job(source, timeout_s=6.5) for source in (first, second, third)]
    assert fake.calls[1:] == [jobs, jobs[:2]]
    assert [(r.status, r.duration_ms, r.job_id) for r in records[:3]] == [
        ("error", 3000.0, jobs[0].job_id),
        ("killed", 3000.0, jobs[1].job_id),
        ("survived", 2000.0, jobs[2].job_id),
    ]


def test_batches_run_on_demand_and_stop_when_closed() -> None:
    fake = Fake(by_exit)
    records = run_mutants(fake, target(), run_baseline(fake, target()))
    assert len(fake.calls) == 1
    assert next(records).status == "runtime_error"
    assert len(fake.calls) == 2
    assert next(records).status == "killed"
    assert len(fake.calls) == 3
    records.close()
    assert list(records) == []
    assert len(fake.calls) == 3


def test_only_the_chosen_operators_run() -> None:
    fake = Fake(by_exit)
    records = list(
        run_mutants(fake, target(), run_baseline(fake, target()), operators=["constant"])
    )
    assert [r.operator for r in records] == ["constant"] * 3
    assert len(fake.calls) == 3


@pytest.mark.parametrize(
    ("ran", "ending", "options", "message"),
    [
        ({}, {"exit_code": 0}, {"batch": 0}, "batch must be at least 1"),
        ({}, {"exit_code": 0}, {"operators": ["nope"]}, "unknown operator names: 'nope'"),
        ({}, {"exit_code": 1}, {}, "did not pass: tests_failed"),
        ({}, {"error": "worker_lost"}, {}, "did not pass: error"),
        ({"files": {**FILES, "test_n.py": ""}}, {"exit_code": 0}, {}, "not of this target"),
        ({"files": {**FILES, "n.py": "N = 1\n"}}, {"exit_code": 0}, {}, "not of this target"),
        ({"argv": ("pytest",)}, {"exit_code": 0}, {}, "not of this target"),
    ],
)
def test_run_mutants_refuses_at_the_call(
    ran: dict[str, Any], ending: dict[str, Any], options: dict[str, Any], message: str
) -> None:
    baseline = run_baseline(Fake(lambda source, call: ending), target(**ran))
    fake = Fake()
    with pytest.raises(ValueError, match=message):
        run_mutants(fake, target(), baseline, **options)
    assert fake.calls == []


@pytest.mark.parametrize("over", [0, 1])
def test_output_tail_keeps_the_last_characters(over: int) -> None:
    stdout, stderr = "ab" + "c" * (OUTPUT_TAIL_CHARS - 4 + over), "é\U0001f600"
    fake = Fake(lambda source, call: {"exit_code": 0, "stdout": stdout, "stderr": stderr})
    record = next(run_mutants(fake, target(), run_baseline(fake, target())))
    assert record.output_tail == stdout[over:] + stderr
    assert len(record.output_tail) == OUTPUT_TAIL_CHARS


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


def test_real_mutants(docker: DockerSandbox) -> None:
    clamp = Target(TASK, INPUT, {"m.py": CLAMP, "test_m.py": CLAMP_TEST}, "m.py")
    baseline = run_baseline(docker, clamp)
    assert baseline.passed, baseline.result.stdout + baseline.result.stderr
    operators = ("changed_return", "comparison_boundary")
    records = list(run_mutants(docker, clamp, baseline, operators=operators, batch=2))
    assert [(r.replacement, r.verdict, r.status) for r in records] == [
        ("None", "distinct", "killed"),
        (">=", "distinct", "survived"),
    ]
    assert "1 failed" in records[0].output_tail
    assert "1 passed" in records[1].output_tail
