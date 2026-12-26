"""Comparing surviving mutants with the real code, on a fake sandbox and once on a real one."""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from redgreen_lm.common.hashing import content_id
from redgreen_lm.common.jsonl import read_records, write_records
from redgreen_lm.common.records import MutantRunRecord
from redgreen_lm.mutation.engine import mutate
from redgreen_lm.sandbox.api import SandboxJob, SandboxResult
from redgreen_lm.sandbox.pool import DockerSandbox
from redgreen_lm.testgen import fuzz_mutants
from redgreen_lm.testgen.corpus.base import CODE_PATH, CorpusRecord
from redgreen_lm.testgen.fuzz import HASH_SEED, INPUTS, TIME_ZONE, NoAnswer, Outcome
from redgreen_lm.testgen.fuzz_mutants import FuzzedMutant, FuzzRecord, fuzz_survivors
from redgreen_lm.testgen.hidden_tests import mutated

CODE = "def f(n):\n    if n is ...:\n        return 1\n    return abs(n) + 0\n"
TESTS = "from solution import f\n\ndef test_f():\n    assert f(3) == 3 and f(-2) == 2\n"
RECORD = CorpusRecord(
    dataset="d", source_id="7", source_url="https://example.com/d", license="MIT",
    description="Do it.", code=CODE, tests=TESTS, entry_point="f",
)  # fmt: skip


def survivor(original: str, replacement: str) -> MutantRunRecord:
    """The run of a mutant that has another text in the place of one that the code has once."""
    assert CODE.count(original) == 1
    before = CODE[: CODE.index(original)]
    start, end = (
        (text.count("\n") + 1, len(text) - text.rfind("\n")) for text in (before, before + original)
    )
    return MutantRunRecord(
        task_id=RECORD.id, input_id=RECORD.id, path=CODE_PATH, operator="constant",
        start_line=start[0], start_column=start[1], end_line=end[0], end_column=end[1],
        original=original, replacement=replacement, verdict="distinct", status="survived",
        duration_ms=1.0, job_id=content_id(replacement),
    )  # fmt: skip


LAST = survivor("+ 0", "+ 1")
BRANCH = survivor("return 1", "return 2")
BOTH = survivor("return 1\n    return abs(n) + 0", "return 3")


def row(text: str = "int:0", lines: Sequence[int] = (2, 4), **changes: Any) -> dict[str, Any]:
    fields = {"kind": "returned", "text": text, "source": None, "changed": None, "printed": ""}
    return {**fields, "lines": lines, "hidden": False, **changes}


SLOW = row(kind="timeout", text="", lines=())
ROWS = [row(), row("a"), row("b"), row("c"), row(), row("int:1", (2, 3))]
"""What the real code does. Nothing is compared on the inputs 1 to 3."""
STORED = [Outcome(**one) if at in (0, 4, 5) else None for at, one in enumerate(ROWS)]
TEXTS = [f"([{n}], {{}})" for n in range(6)]
SHORT = [row(), SLOW, SLOW, SLOW]
NO_ANSWER = {"exit_code": 1, "stderr": "lost"}


def other(*places: int, **changes: Any) -> list[Any]:
    """The rows with another outcome in these places, or with only these fields changed there."""
    changes = changes or {"text": "other", "lines": (2, 4)}
    return [one | changes if at in places else one for at, one in enumerate(ROWS)]


class Fake:
    """A sandbox that gives the runs of a code their results in order, and then ``ROWS``.

    A result is the outcomes or, as a dict, fields of the ``SandboxResult``.
    """

    def __init__(self, results: dict[str, list[Any]] | None = None) -> None:
        self.results = results or {}
        self.jobs: list[SandboxJob] = []

    @property
    def codes(self) -> list[str]:
        return [job.files[CODE_PATH] for job in self.jobs]

    def run(self, jobs: Sequence[SandboxJob]) -> list[SandboxResult]:
        (job,) = jobs
        left = self.results.get(job.files[CODE_PATH], [])[self.codes.count(job.files[CODE_PATH]) :]
        self.jobs.append(job)
        found = left[0] if left else ROWS
        if isinstance(found, dict):
            fields = {"missing_outputs": job.outputs, **found}
        else:
            fields = {"exit_code": 0, "outputs": {job.outputs[0]: json.dumps(found)}}
        return [SandboxResult.model_validate({"job_id": job.job_id, "duration_ms": 1.0} | fields)]


@pytest.fixture(autouse=True)
def stored(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Gives the real code its stored outcomes without a run, except in the real test."""
    if "sandbox" not in request.fixturenames:
        found = [*zip(TEXTS, STORED, strict=True)]
        monkeypatch.setattr(fuzz_mutants, "behaviour", Mock(return_value=found))


AGAIN, THERE = "a difference was not there again", "the real code also gave another outcome there"
UNRUN = "no input runs a changed line"
HIDING = "the outcomes do not show all that the function does"
SLOWLY, LOST = "too many inputs were slow", "no answer: exit 1: lost"


@pytest.mark.parametrize(
    ("run", "tries", "control", "expected"),
    [
        (LAST, [ROWS], ROWS, "same"),
        (LAST, [other(1, 2, 3)], ROWS, "same"),
        (LAST, [other(0, 1, 5), other(1, 4, 5)], ROWS, (5,)),
        (LAST, [other(5, 0), other(0, 5)], other(1), (0, 5)),
        (LAST, [other(0), ROWS], ROWS, AGAIN),
        (LAST, [other(0), other(4)], ROWS, AGAIN),
        (LAST, [other(0), NO_ANSWER], ROWS, LOST),
        (LAST, [NO_ANSWER], ROWS, LOST),
        # What a run did not reach is no difference, but it leaves a doubt.
        (LAST, [SHORT], ROWS, SLOWLY),
        (LAST, [other(4), SHORT], ROWS, SLOWLY),
        (LAST, [[row("other"), *SHORT[1:]]] * 2, ROWS, (0,)),
        (LAST, [[SLOW, SLOW, SLOW]] * 2, ROWS, (0,)),
        # An input that the last run of the real code drops neither tells apart nor runs a line.
        (LAST, [other(0, 4), other(0, 4)], other(4), (0,)),
        (LAST, [other(4), other(4)], other(4), THERE),
        (LAST, [other(4), ROWS], other(4), AGAIN),
        (BRANCH, [ROWS], ROWS, "same"),
        (BRANCH, [ROWS], other(5), UNRUN),
        (BRANCH, [other(0), other(0)], other(5), (0,)),
        (BOTH, [ROWS], other(5), "same"),
        (BOTH, [ROWS], other(0, 4), "same"),
        (LAST, [other(4, changed="a")] * 2, ROWS, (4,)),
        (LAST, [other(4, printed="a")] * 2, other(0, printed="a"), (4,)),
        (LAST, [other(4, printed="a")] * 2, other(4, printed="a"), THERE),
        # What the mutant hides counts only where an outcome does.
        (LAST, [other(4, hidden=True)], ROWS, HIDING),
        (LAST, [other(1, 4, hidden=True)], other(4), "same"),
        (LAST, [[row("other", hidden=True), *ROWS[1:]]] * 2, ROWS, (0,)),
    ],
)
def test_the_verdict_on_a_mutant(
    run: MutantRunRecord, tries: list[Any], control: list[Any], expected: str | tuple[int, ...]
) -> None:
    code = mutated(RECORD, run)
    fake = Fake({code: tries, CODE: [control]})
    found = fuzz_survivors(fake, RECORD, [run])
    (mutant,) = found.mutants
    assert mutant.mutant_id == run.mutant_id
    assert (mutant.inputs or mutant.reason or mutant.verdict) == expected
    assert fake.codes == [code] * len(tries) + [CODE]
    assert (found.record_id, found.inputs) == (RECORD.id, tuple(TEXTS))
    rows = zip(control, ROWS, STORED, strict=True)
    assert found.outcomes == tuple(real if one == was else None for one, was, real in rows)


def test_what_the_real_code_hides_leaves_a_doubt(monkeypatch: pytest.MonkeyPatch) -> None:
    found = [*zip(TEXTS, [*STORED[:5], Outcome(**row("int:1", (2, 3), hidden=True))], strict=True)]
    monkeypatch.setattr(fuzz_mutants, "behaviour", Mock(return_value=found))
    for control, expected in ((ROWS, HIDING), (other(5), None)):
        found_now = fuzz_survivors(Fake({CODE: [control]}), RECORD, [LAST])
        assert found_now.mutants[0].reason == expected


def test_the_line_after_a_removed_one_is_not_changed() -> None:
    code = "def f(n):\n    if n is ...:\n        n = 1\n        n = 2\n    return n\n"
    one = RECORD.model_copy(update={"code": code})
    (first, _) = mutate(code, ["statement"])
    assert (first.start.line, first.end.line, first.end.column) == (3, 4, 1)
    run = LAST.model_copy(update={
        "task_id": one.id, "start_line": 3, "start_column": first.start.column, "end_line": 4,
        "end_column": 1, "original": first.original, "replacement": first.replacement,
    })  # fmt: skip
    for lines, expected in (((2, 4), UNRUN), ((2, 3, 4), None)):
        found = [("([1], {})", Outcome(**row(lines=lines)))]
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(fuzz_mutants, "behaviour", Mock(return_value=found))
            fake = Fake({code: [[row()]], mutated(one, run): [[row()]]})
            assert fuzz_survivors(fake, one, [run]).mutants[0].reason == expected


def test_each_mutant_gets_all_inputs_and_the_real_code_comes_last() -> None:
    runs = [BRANCH, LAST, BOTH]
    codes = [mutated(RECORD, run) for run in runs]
    fake = Fake({codes[1]: [other(0), other(0)]})
    found = fuzz_survivors(fake, RECORD, runs)
    assert [one.mutant_id for one in found.mutants] == [run.mutant_id for run in runs]
    assert [one.verdict for one in found.mutants] == ["same", "told_apart", "same"]
    assert fake.codes == [codes[0], codes[1], codes[1], codes[2], CODE]
    settings = [json.loads(job.files["fuzz.json"]) for job in fake.jobs]
    assert [one["inputs"] for one in settings] == [TEXTS] * 5
    assert [one["max_slow"] for one in settings] == [3] * 4 + [INPUTS]
    seeds = {(job.env["PYTHONHASHSEED"], job.env["TZ"]) for job in fake.jobs}
    assert seeds == {(str(HASH_SEED), TIME_ZONE)}


@pytest.mark.parametrize(
    ("answer", "reason"),
    [
        ([], "there are no inputs"),
        ([*zip(TEXTS, [None] * 6, strict=True)], "the real code has no outcome that is the same"),
        (NoAnswer("timeout: "), "no answer of the real code: timeout"),
    ],
)
def test_no_mutant_runs_without_an_outcome_to_compare_with(
    answer: Any, reason: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(fuzz_mutants, "behaviour", Mock(side_effect=[answer]))
    fake = Fake()
    found = fuzz_survivors(fake, RECORD, [LAST, BRANCH])
    assert fake.jobs == []
    assert all((one.reason or "").startswith(reason) for one in found.mutants)
    assert not any(found.outcomes)


@pytest.mark.parametrize(
    ("control", "reason"),
    [
        (NO_ANSWER, "no answer of the real code: exit 1: lost"),
        (other(0, 4, 5), "the real code has no outcome that is the same in each run"),
    ],
)
def test_no_outcome_counts_if_the_real_code_does_not_repeat_any(control: Any, reason: str) -> None:
    fake = Fake({mutated(RECORD, LAST): [other(0), other(0)], CODE: [control]})
    found = fuzz_survivors(fake, RECORD, [LAST, BRANCH])
    assert found.outcomes == (None,) * 6
    assert [(one.verdict, one.reason) for one in found.mutants] == [("unclear", reason)] * 2


@pytest.mark.parametrize("code", [mutated(RECORD, LAST), CODE])
def test_a_sandbox_that_fails_gives_no_verdict(code: str) -> None:
    lost = {"error": "worker_lost"}
    with pytest.raises(RuntimeError, match="worker_lost"):
        fuzz_survivors(Fake({code: [lost, lost]}), RECORD, [LAST])
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(fuzz_mutants, "behaviour", Mock(side_effect=RuntimeError("worker_lost")))
        with pytest.raises(RuntimeError, match="worker_lost"):
            fuzz_survivors(Fake(), RECORD, [LAST])


def test_a_run_of_another_record_is_refused() -> None:
    with pytest.raises(ValueError, match="is not of record"):
        fuzz_survivors(Fake(), RECORD, [LAST.model_copy(update={"task_id": content_id("other")})])


@pytest.mark.parametrize(
    "fields",
    [
        {"verdict": "told_apart"}, {"verdict": "same", "inputs": (0,)}, {"verdict": "unclear"},
        {"verdict": "unclear", "reason": "a", "inputs": (0,)}, {"verdict": "unclear", "reason": ""},
        {"verdict": "told_apart", "inputs": (0,), "reason": "a"}, {"verdict": "other"},
        {"verdict": "told_apart", "inputs": (-1,)}, {"verdict": "same", "reason": "a"},
        {"verdict": "same", "mutant_id": "a"}, {"verdict": "same", "more": 1},
        {"verdict": "told_apart", "inputs": (1, 0)}, {"verdict": "told_apart", "inputs": (0, 0)},
    ],
)  # fmt: skip
def test_a_verdict_goes_with_its_own_fields(fields: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        FuzzedMutant(**{"mutant_id": LAST.mutant_id, **fields})


def fuzz_record(inputs: int, *told: int) -> FuzzRecord:
    mutant = FuzzedMutant(mutant_id=LAST.mutant_id, verdict="told_apart", inputs=told)
    return FuzzRecord(
        record_id=RECORD.id, inputs=tuple(TEXTS[:inputs]), outcomes=tuple(STORED), mutants=(mutant,)
    )


def test_a_mutant_differs_only_where_there_is_an_outcome() -> None:
    assert fuzz_record(6, 0, 5).mutants[0].inputs == (0, 5)
    for told in ((1,), (0, 1), (6,)):
        with pytest.raises(ValidationError, match="has no outcome to differ from"):
            fuzz_record(6, *told)
    with pytest.raises(ValidationError, match="as many outcomes as inputs"):
        fuzz_record(5, 0)
    same = FuzzedMutant(mutant_id=LAST.mutant_id, verdict="same")
    with pytest.raises(ValidationError, match="without any outcome"):
        FuzzRecord(record_id=RECORD.id, inputs=("",), outcomes=(None,), mutants=(same,))


def test_a_record_is_read_as_it_was_written(tmp_path: Path) -> None:
    full = Outcome(kind="raised", text="é", source="1", changed="a", printed="b", lines=(1, 2),
                   hidden=True)  # fmt: skip
    before = fuzz_record(6, 0).model_copy(update={"outcomes": (*STORED[:5], full)})
    assert write_records(tmp_path / "fuzz.jsonl", [before]) == 1
    (after,) = read_records(tmp_path / "fuzz.jsonl", FuzzRecord)
    assert after.model_dump() == before.model_dump()  # which has the fields that == leaves out


@pytest.fixture
def sandbox(docker: None) -> Any:
    with DockerSandbox() as pool:
        yield pool


def test_a_real_run(sandbox: DockerSandbox) -> None:
    found = fuzz_survivors(sandbox, RECORD, [LAST, survivor("+ 0", "- 0"), BRANCH])
    assert [one.verdict for one in found.mutants] == ["told_apart", "same", "unclear"]
    assert found.mutants[2].reason == UNRUN
    assert found.inputs[:2] == ("([3], {})", "([-2], {})")
    assert found.mutants[0].inputs[:2] == (0, 1)
    assert [one and (one.text, one.lines) for one in found.outcomes[:1]] == [("int:3", (2, 4))]
