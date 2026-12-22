"""Run a target's tests against each of its mutants, one sandbox job per distinct mutant.

A target is code, its tests and the file of it to mutate. ``run_baseline`` runs the tests on the
unmutated code: a target whose own tests do not pass cannot judge any mutant, and a passing
baseline's duration sets each mutant's timeout. ``run_mutants`` then runs them on each mutant
that ``bytecode_verdicts`` finds distinct, and gives one ``MutantRunRecord`` per mutant.
``mutant_status`` maps the result of a run to the status it gives a mutant. Every job that ends
in a sandbox error is retried once.
"""

import math
from collections.abc import Generator, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Literal

from redgreen_lm.common.hashing import is_content_id
from redgreen_lm.common.records import OUTPUT_TAIL_CHARS, MutantRunRecord, MutantStatus
from redgreen_lm.mutation.engine import mutate
from redgreen_lm.mutation.equivalence import Verdict, bytecode_verdicts
from redgreen_lm.mutation.source import Mutant, quiet_compiler
from redgreen_lm.sandbox.api import (
    TIMEOUT_S_CEILING,
    Sandbox,
    SandboxJob,
    SandboxLimits,
    SandboxResult,
)

DEFAULT_ARGV = ("python", "-m", "pytest", "-q", "--maxfail=0", "-p", "no:cacheprovider")
"""The test command: pytest, running every test and writing no cache.

``--maxfail=0`` undoes an ``-x`` in the target's own pytest settings: with that flag and two or
more test files, pytest exits 1 for a file that it cannot import, so a crash would look like a
failing test. The tests after a failing one run too, and the job ends as they do if one of them
crashes the process or runs into the timeout.
"""

JOB_ENV = MappingProxyType({"PYTHONDONTWRITEBYTECODE": "1", "PYTHONHASHSEED": "0"})
"""Environment of every job, so runs are repeatable."""

TIMEOUT_FACTOR = 1.5
"""Factor applied to the baseline run's duration in each mutant's timeout."""

TIMEOUT_MARGIN_S = 5.0
"""Seconds added to the scaled baseline duration in each mutant's timeout."""

BaselineReason = Literal["tests_failed", "no_tests", "timeout", "runtime_error", "error"]
"""Why the unmutated code's tests did not pass."""


@dataclass(frozen=True)
class Target:
    """Code and its tests, and the file of it to mutate.

    Attributes:
        task_id: Content id of the task.
        input_id: ``TaskRecord.input_id`` of the task.
        files: Workspace path to text of every file the tests need, the code included; stored
            as a read-only copy.
        path: The file to mutate; one of ``files``.
        argv: The test command, run in the workspace root. Its exit codes must mean what those
            of ``DEFAULT_ARGV`` do.
        image: Short name of the sandbox image.

    Raises:
        ValueError: if ``argv`` is not a tuple or list, an id is not a content id, ``path`` is
            not in ``files`` or is not text that compiles as Python, or the files, command or
            image would not make a valid ``SandboxJob``.
    """

    task_id: str
    input_id: str
    files: Mapping[str, str] = field(hash=False)
    path: str
    argv: tuple[str, ...] = DEFAULT_ARGV
    image: str = "python"

    def __post_init__(self) -> None:
        """Copy ``files`` read-only and check the target before any job runs."""
        if not isinstance(self.argv, tuple | list):
            raise ValueError("argv must be a tuple or list of strings")
        object.__setattr__(self, "files", MappingProxyType(dict(self.files)))
        object.__setattr__(self, "argv", tuple(self.argv))
        for name in ("task_id", "input_id"):
            if not is_content_id(getattr(self, name)):
                raise ValueError(f"{name} is not a content id")
        if self.path not in self.files:
            raise ValueError(f"path {self.path!r} is not one of the files")
        if not isinstance(self.files[self.path], str):
            raise ValueError(f"path {self.path!r} is not text")
        try:
            with quiet_compiler():
                compile(self.files[self.path], self.path, "exec", optimize=0, dont_inherit=True)
        except (SyntaxError, ValueError) as error:
            raise ValueError(f"path {self.path!r} does not compile: {error}") from error
        _job(self, self.files[self.path], SandboxLimits())


@dataclass(frozen=True)
class Baseline:
    """The run of a target's unmutated code.

    Attributes:
        job: The job that ran.
        result: Its result, after at most one retry of a sandbox error.
    """

    job: SandboxJob
    result: SandboxResult

    @property
    def reason(self) -> BaselineReason | None:
        """Why the tests did not pass, or None if they passed.

        As ``mutant_status``, except that exit 1 is ``tests_failed`` and exit 5 ``no_tests``.
        """
        match mutant_status(self.result):
            case "survived":
                return None
            case "killed":
                return "tests_failed"
            case "runtime_error":
                return "no_tests" if self.result.exit_code == 5 else "runtime_error"
            case other:
                return other

    @property
    def passed(self) -> bool:
        """Whether the tests exited 0 without timing out, running out of memory or a signal."""
        return self.reason is None

    @property
    def mutant_timeout_s(self) -> float:
        """Timeout of each mutant: 1.5 times the baseline run plus 5 s, at most the ceiling."""
        seconds = TIMEOUT_FACTOR * self.result.duration_ms / 1000 + TIMEOUT_MARGIN_S
        return min(seconds, TIMEOUT_S_CEILING)


def mutant_status(result: SandboxResult) -> MutantStatus:
    """Return the status a run's result gives a mutant.

    A sandbox error is ``error``; a timeout is ``timeout``, even when the job was then killed by
    a signal; OOM or a signal is ``runtime_error``; exit 0 is ``survived``; exit 1 (a failing
    test) is ``killed``; any other exit, such as a collection error, is ``runtime_error``. A
    few crashes also exit 1: one inside a fixture, one of a module that pytest itself imports,
    and one at import when the target's pytest settings go on after collection errors.
    """
    if result.error is not None:
        return "error"
    if result.timed_out:
        return "timeout"
    if result.oom_killed or result.signal is not None:
        return "runtime_error"
    if result.exit_code == 0:
        return "survived"
    return "killed" if result.exit_code == 1 else "runtime_error"


def run_baseline(sandbox: Sandbox, target: Target, limits: SandboxLimits | None = None) -> Baseline:
    """Run the target's tests on its unmutated code, retrying a sandbox error once.

    Args:
        sandbox: The sandbox to run in.
        target: The code and its tests.
        limits: Limits of the run; the sandbox defaults when None. Mutants inherit them, with
            the timeout replaced by ``Baseline.mutant_timeout_s``. ``cpu_s`` is raised to at
            least the timeout, rounded up, so a busy loop ends as a timeout, not a CPU kill.

    Raises:
        ValueError: if the files do not fit the limits, such as ``disk_mb``, or, from
            ``sandbox.run``, if the sandbox cannot run the job.
        RuntimeError: if the sandbox breaks its protocol: the wrong number of results, or a
            result that does not answer its job.
    """
    job = _job(target, target.files[target.path], limits or SandboxLimits())
    return Baseline(job, _run(sandbox, [job])[0])


def run_mutants(
    sandbox: Sandbox,
    target: Target,
    baseline: Baseline,
    *,
    operators: Iterable[str] | None = None,
    batch: int = 1,
) -> Generator[MutantRunRecord]:
    """Return one record per mutant of the target file, in ``mutate`` order, produced as it runs.

    Only ``distinct`` mutants run; the others get a record without a job. Up to ``batch`` jobs
    go to the sandbox in each call, so a sandbox with several workers can run them at once;
    each batch's records come out before the next batch is submitted, so closing the iterator
    early submits no more jobs. The jobs of a batch that end in a sandbox error are retried
    once, together.

    Args:
        sandbox: The sandbox to run in.
        target: The code and its tests.
        baseline: ``run_baseline`` of this target; it must have passed. Mutants inherit its
            limits, as ``run_baseline`` describes.
        operators: Mutation operator families, as for ``mutate``; None means every family.
        batch: Most jobs per ``sandbox.run`` call.

    Raises:
        TypeError: here, if ``operators`` is a single string or holds anything but strings.
        ValueError: here, if ``batch`` is below 1, the baseline did not pass or is not of this
            target, or ``operators`` names an unknown family; while iterating, if a mutant's
            files do not fit the limits or the sandbox cannot run a job.
        RuntimeError: while iterating, if the sandbox breaks its protocol, as for
            ``run_baseline``.
    """
    if batch < 1:
        raise ValueError(f"batch must be at least 1, not {batch}")
    if not baseline.passed:
        raise ValueError(f"the baseline did not pass: {baseline.reason}")
    source = target.files[target.path]
    if baseline.job.job_id != _job(target, source, baseline.job.limits).job_id:
        raise ValueError("the baseline is not of this target")
    mutants = mutate(source, operators)
    verdicts = bytecode_verdicts(source, mutants)
    limits = baseline.job.limits.model_copy(update={"timeout_s": baseline.mutant_timeout_s})
    return _records(sandbox, target, zip(mutants, verdicts, strict=True), limits, batch)


def _records(
    sandbox: Sandbox,
    target: Target,
    mutants: Iterable[tuple[Mutant, Verdict]],
    limits: SandboxLimits,
    batch: int,
) -> Generator[MutantRunRecord]:
    """Yield the records of ``run_mutants``, running each batch as it fills."""
    queued: list[tuple[Mutant, Verdict]] = []
    jobs: list[SandboxJob] = []
    for mutant, verdict in mutants:
        queued.append((mutant, verdict))
        if verdict is Verdict.DISTINCT:
            jobs.append(_job(target, mutant.source, limits))
        if len(jobs) == batch:
            yield from _flush(sandbox, target, queued, jobs)
            queued, jobs = [], []
    yield from _flush(sandbox, target, queued, jobs)


def _flush(
    sandbox: Sandbox,
    target: Target,
    queued: Sequence[tuple[Mutant, Verdict]],
    jobs: Sequence[SandboxJob],
) -> Iterator[MutantRunRecord]:
    """Run the jobs of the distinct mutants, if any, and yield a record per mutant, in order."""
    results = iter(_run(sandbox, jobs) if jobs else [])
    for mutant, verdict in queued:
        result = next(results) if verdict is Verdict.DISTINCT else None
        yield _record(target, mutant, verdict, result)


def _job(target: Target, source: str, limits: SandboxLimits) -> SandboxJob:
    """Return the job that runs the target's tests with ``source`` as the target file.

    ``cpu_s`` is raised to at least ``timeout_s``, rounded up, and never lowered: the sandbox
    kills a process at its CPU limit by a signal, which would hide a timeout as a runtime error.
    """
    limits = limits.model_copy(update={"cpu_s": max(limits.cpu_s, math.ceil(limits.timeout_s))})
    return SandboxJob(
        image=target.image,
        argv=target.argv,
        files={**target.files, target.path: source},
        env=dict(JOB_ENV),
        limits=limits,
    )


def _run(sandbox: Sandbox, jobs: Sequence[SandboxJob]) -> list[SandboxResult]:
    """Run the jobs, then once more those that ended in a sandbox error; results by position."""
    results = _checked(jobs, sandbox.run(jobs))
    again = [index for index, result in enumerate(results) if result.error is not None]
    if again:
        retried = _checked([jobs[i] for i in again], sandbox.run([jobs[i] for i in again]))
        for index, result in zip(again, retried, strict=True):
            results[index] = result
    return results


def _checked(jobs: Sequence[SandboxJob], results: Sequence[SandboxResult]) -> list[SandboxResult]:
    """Return the results as a list; RuntimeError unless each, by position, answers its job."""
    if len(results) != len(jobs):
        raise RuntimeError(f"the sandbox returned {len(results)} results for {len(jobs)} jobs")
    for job, result in zip(jobs, results, strict=True):
        if not result.answers(job):
            raise RuntimeError(f"result {result.job_id} does not answer job {job.job_id}")
    return list(results)


def _record(
    target: Target, mutant: Mutant, verdict: Verdict, result: SandboxResult | None
) -> MutantRunRecord:
    """Return the record of a mutant, with the run fields set when it ran."""
    return MutantRunRecord(
        task_id=target.task_id,
        input_id=target.input_id,
        path=target.path,
        operator=mutant.operator,
        start_line=mutant.start.line,
        start_column=mutant.start.column,
        end_line=mutant.end.line,
        end_column=mutant.end.column,
        original=mutant.original,
        replacement=mutant.replacement,
        verdict=verdict.value,
        status=mutant_status(result) if result else None,
        duration_ms=result.duration_ms if result else None,
        output_tail=(result.stdout + result.stderr)[-OUTPUT_TAIL_CHARS:] if result else "",
        job_id=result.job_id if result else None,
    )
