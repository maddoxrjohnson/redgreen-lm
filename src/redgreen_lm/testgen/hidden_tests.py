"""Make training examples from a record's own tests: some are shown, the target is among the rest.

The shown tests miss some mutants of the code. The target is a few of the withheld tests, which
together kill every one of those that any usable withheld test kills. No model writes a target. What
a model is given says nothing about mutants. The usual traces of withheld tests are kept out of it:
gaps in the numbers of the tests, and imports and values that only withheld tests use.
"""

import ast
import re
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from itertools import chain, combinations, zip_longest
from typing import Literal

from redgreen_lm.common.hashing import content_id
from redgreen_lm.common.records import MutantRunRecord, TaskRecord
from redgreen_lm.mutation.runner import Baseline, Target, run_baseline
from redgreen_lm.mutation.source import quiet_compiler
from redgreen_lm.sandbox.api import Sandbox, SandboxLimits
from redgreen_lm.sandbox.testlint import lint_test
from redgreen_lm.testgen.corpus.base import (
    CODE_PATH,
    TESTS_PATH,
    CorpusRecord,
    bound_names,
)
from redgreen_lm.testgen.suite import (
    VERBOSE_ARGV,
    drop_unused_imports,
    keep_tests,
    kills,
    list_tests,
    rename_tests,
)

RECIPE = "hidden_tests"
"""Name of the recipe in the gold answer of its examples."""

MAX_SHOWN = 4
"""Most tests that are shown. It keeps the number of choices small for a long file."""

REPEATS = 3
"""How often a choice must hold in a row, as some mutants make the code random."""

LIMITS = SandboxLimits(timeout_s=120)
"""Limits of the tests on the real code.

A few records take about 30 s. The timeout is far above that, so that a busy machine does not decide
which records can be used.
"""


@dataclass(frozen=True)
class Choice:
    """Which tests of a record are shown and which are the target.

    Attributes:
        shown: Names of the shown tests, in the order of the file.
        target: Names of the target tests, likewise.
        killed: The runs of the mutants that the shown tests miss and the target kills.
    """

    shown: tuple[str, ...]
    target: tuple[str, ...]
    killed: tuple[MutantRunRecord, ...]


def all_tests(record: CorpusRecord) -> Target:
    """Return the target whose mutant runs ``choose`` needs: the record with all its tests."""
    return Target(record.id, record.id, record.files, CODE_PATH, VERBOSE_ARGV)


def run_tests(sandbox: Sandbox, target: Target, limits: SandboxLimits = LIMITS) -> Baseline:
    """Return the run of a target's tests on its code as it is.

    Raises:
        RuntimeError: if the sandbox failed, twice in a row. That says nothing about the code, so
            it must not count as a result.
    """
    found = run_baseline(sandbox, target, limits)
    if found.result.error is not None:
        raise RuntimeError(f"the sandbox failed on {target.task_id}: {found.result.error}")
    return found


def choose(record: CorpusRecord, runs: Iterable[MutantRunRecord]) -> Iterator[Choice]:
    """Yield the choices for a record, at most one for each target.

    A mutant counts as missed if every shown test is known to pass on it. A test can be in a
    target only if it passes ``lint_test``, which also judges the tests that a model writes. A
    choice is left out if its shown file would keep something that only withheld tests read, such
    as an expected value, or if a test that gets a new number has the old one in its text.

    One test, two tests and so on are shown in turn, beginning with a number that depends on the
    record. Which ones are shown is in the order of a hash.

    Args:
        record: The record.
        runs: The runs of its mutants, from ``run_mutants`` on ``all_tests(record)``.

    Raises:
        ValueError: if a run is not of this record.
    """
    names = list_tests(record.tests)
    with quiet_compiler():
        safe = [name for name in names if not lint_test(_file(record, [name]))]
    unread = _unread(record.tests)
    found: list[tuple[MutantRunRecord, dict[str, bool]]] = []
    for run in runs:
        _check(record, run)
        found.append((run, kills(run)))
    seen: set[tuple[str, ...]] = set()
    for shown in _subsets(record, names):
        missed = [one for one in found if all(one[1].get(name) is False for name in shown)]
        hits = {
            name: {run for run, killing in missed if killing.get(name)}
            for name in safe
            if name not in shown
        }
        target = _cover(hits)
        if not target or target in seen:
            continue
        killed = set().union(*(hits[name] for name in target))
        choice = Choice(shown, target, tuple(run for run, _ in missed if run in killed))
        if _unread(_file(record, shown)) <= unread and not _old_numbers(record, choice):
            seen.add(target)
            yield choice


def confirmed(sandbox: Sandbox, record: CorpusRecord, choice: Choice) -> bool:
    """Return whether a choice also holds when its two files run on their own.

    Both must pass on the real code, the target ``REPEATS`` times. On every mutant in ``killed``
    the shown tests must pass and the target must not, also ``REPEATS`` times.

    Raises:
        ValueError: if a run in ``killed`` is not of this record.
        RuntimeError: if the sandbox failed, as for ``run_tests``.
    """
    shown, target = _files(record, choice)
    mutants = [_mutated(record, run) for run in choice.killed]

    def run(code: str, tests: str, limits: SandboxLimits = LIMITS) -> Baseline:
        files = {CODE_PATH: code, TESTS_PATH: tests}
        return run_tests(sandbox, Target(record.id, record.id, files, CODE_PATH), limits)

    timeout_s = 0.0
    for tests in (shown, *[target] * REPEATS):
        real = run(record.code, tests)
        if not real.passed:
            return False
        timeout_s = max(timeout_s, real.mutant_timeout_s)
    limits = SandboxLimits(timeout_s=timeout_s)
    return all(
        run(code, shown, limits).passed
        and run(code, target, limits).reason in ("tests_failed", "timeout", "runtime_error")
        for code in mutants * REPEATS
    )


def example(
    record: CorpusRecord, choice: Choice, split: Literal["train", "validation"], lineage: str
) -> TaskRecord:
    """Return a choice as a training example.

    ``gold["kills"]`` holds the ``mutant_id`` that each killed mutant has in runs for this task,
    whose ``input_id`` is that of the task.

    Args:
        record: The record.
        choice: One of its choices.
        split: The split of the record.
        lineage: The cluster of the record.
    """
    shown, target = _files(record, choice)
    task = TaskRecord(
        track="test_generation",
        dataset=record.dataset,
        split=split,
        lineage=lineage,
        license=record.license,
        inputs={
            "description": record.description,
            "entry_point": record.entry_point,
            "code": record.code,
            "tests": shown,
        },
        meta={"record": record.id, "source_id": record.source_id, "source_url": record.source_url},
    )
    ids = [run.model_copy(update={"input_id": task.input_id}).mutant_id for run in choice.killed]
    return task.model_copy(update={"gold": {"recipe": RECIPE, "tests": target, "kills": [*ids]}})


def _file(record: CorpusRecord, names: Iterable[str]) -> str:
    """Return a test file with only the named tests of a record and the imports they need."""
    return drop_unused_imports(keep_tests(record.tests, tuple(names)))


def _files(record: CorpusRecord, choice: Choice) -> tuple[str, str]:
    """Return the file with the shown tests and the file with the target, with new numbers."""
    new = _numbers(record, choice)
    shown, target = (
        rename_tests(_file(record, part), {name: new[name] for name in part if name in new})
        for part in (choice.shown, choice.target)
    )
    return shown, target


def _numbers(record: CorpusRecord, choice: Choice) -> dict[str, str]:
    """Return the new names of the numbered tests of a choice, by old name.

    Tests that are numbered from 0 or 1 without a gap get new numbers, first the shown ones and
    then the target. Otherwise the gaps in the shown file would tell which tests are withheld.
    """
    series: dict[str, dict[str, int]] = {}
    for name in list_tests(record.tests):
        if found := re.fullmatch(r"(.*\D)(0|[1-9]\d*)", name):
            series.setdefault(found[1], {})[name] = int(found[2])
    new: dict[str, str] = {}
    for stem, numbers in series.items():
        first = min(numbers.values())
        if first < 2 and max(numbers.values()) - first == len(numbers) - 1:
            used = [name for name in (*choice.shown, *choice.target) if name in numbers]
            new |= {name: f"{stem}{n}" for n, name in enumerate(used, start=first)}
    return new


def _old_numbers(record: CorpusRecord, choice: Choice) -> bool:
    """Return whether a test with a new number has the old one in its text, as in "Case 4"."""
    for name, new in _numbers(record, choice).items():
        if name != new:
            text = rename_tests(_file(record, [name]), {name: new})
            old = re.sub(r".*\D", "", name)
            word = rf"(case|example|input|sample|scenario|test)[\W_]*{old}\b"
            if re.search(word, text, re.IGNORECASE):
                return True
    return False


def _unread(source: str) -> set[str]:
    """Return what a test file defines and never reads.

    That is the names bound at its top level and, with a dot before them, those bound in the body of
    a class and the attributes that are set on ``self`` or ``cls``. Only changing something is not
    reading it: setting one of its attributes or items, or calling a method for no result.
    """
    with quiet_compiler():
        module = ast.parse(source)
    changed: set[ast.expr] = set()
    for node in ast.walk(module):
        base: ast.expr | None = None
        if isinstance(node, ast.Attribute | ast.Subscript) and not isinstance(node.ctx, ast.Load):
            base = node.value
        elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            base = node.value.func.value if isinstance(node.value.func, ast.Attribute) else None
        while base:
            changed.add(base)
            base = base.value if isinstance(base, ast.Attribute | ast.Subscript) else None
    defined, read = bound_names(module), set[str]()
    for node in ast.walk(module):
        if isinstance(node, ast.ClassDef):
            defined |= {f".{name}" for name in bound_names(ast.Module(node.body, []))}
        elif isinstance(node, ast.Name | ast.Attribute):
            name = node.id if isinstance(node, ast.Name) else f".{node.attr}"
            if isinstance(node.ctx, ast.Load):
                if node not in changed:
                    read.add(name)
            elif isinstance(node, ast.Attribute) and ast.unparse(node.value) in ("self", "cls"):
                defined.add(name)
    return defined - read


def _subsets(record: CorpusRecord, names: tuple[str, ...]) -> list[tuple[str, ...]]:
    """Return the choices of shown tests for a record, in the order that ``choose`` describes."""
    by_size = [
        sorted(
            combinations(names, size),
            key=lambda shown: content_id({"record": record.id, "shown": [*shown]}),
        )
        for size in range(1, min(len(names) - 1, MAX_SHOWN) + 1)
    ]
    if by_size:
        first = int(record.id[-8:], 16) % len(by_size)
        by_size = by_size[first:] + by_size[:first]
    return [shown for shown in chain.from_iterable(zip_longest(*by_size)) if shown]


def _cover(hits: Mapping[str, set[MutantRunRecord]]) -> tuple[str, ...]:
    """Return a few of the tests that kill all that any of them kills, in the given order.

    Takes the test that kills the most of what is left, the first one if several do, until
    nothing is left.
    """
    left = {name: set(runs) for name, runs in hits.items()}
    chosen: set[str] = set()
    while any(left.values()):
        best = max(left, key=lambda name: len(left[name]))
        chosen.add(best)
        done = left[best]
        left = {name: runs - done for name, runs in left.items()}
    return tuple(name for name in hits if name in chosen)


def _check(record: CorpusRecord, run: MutantRunRecord) -> None:
    """Raise ValueError unless a run is of the record's code."""
    if run.task_id != record.id or run.path != CODE_PATH:
        raise ValueError(f"run {run.id} is not of record {record.id}")


def _mutated(record: CorpusRecord, run: MutantRunRecord) -> str:
    """Return the code of a record with the change of a run."""
    _check(record, run)
    lines = record.code.split("\n")

    def offset(line: int, column: int) -> int:
        return sum(len(text) + 1 for text in lines[: line - 1]) + column - 1

    start = offset(run.start_line, run.start_column)
    end = offset(run.end_line, run.end_column)
    if record.code[start:end] != run.original:
        raise ValueError(f"run {run.id} does not fit the code of record {record.id}")
    return record.code[:start] + run.replacement + record.code[end:]
