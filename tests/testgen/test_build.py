"""Building the training data in stages, on small made-up datasets."""

import gc
import os
import queue
import signal
import threading
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import Executor, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from redgreen_lm.common.jsonl import read_records, write_records
from redgreen_lm.common.records import MutantRunRecord, TaskRecord
from redgreen_lm.sandbox.api import SandboxJob, SandboxResult
from redgreen_lm.testgen import build
from redgreen_lm.testgen.build import (
    MAX_EXAMPLES,
    in_splits,
    main,
    make_fuzz,
    make_hidden_tests,
    make_runs,
    make_splits,
)
from redgreen_lm.testgen.corpus.base import CODE_PATH, TESTS_PATH, Corpus, CorpusRecord
from redgreen_lm.testgen.corpus.clusters import cluster
from redgreen_lm.testgen.corpus.splits import Place, SplitRecord
from redgreen_lm.testgen.fuzz_mutants import FuzzedMutant, FuzzRecord
from redgreen_lm.testgen.hidden_tests import REPEATS
from redgreen_lm.testgen.suite import list_tests

IMPORT = "from solution import f\n"


def record(
    dataset: str, source_id: str, calls: Sequence[int] = (0, 5, 9), about: str | None = None
) -> CorpusRecord:
    """A record with one test for each call; no two source ids have words or code in common."""
    rows = "".join(f"    if n == {n}:\n        return '{source_id}{n}'\n" for n in calls)
    tests = "".join(
        f"\ndef test_{number}():\n    assert f({n}) == '{source_id}{n}'\n"
        for number, n in enumerate(calls, start=1)
    )
    unlike = "".join(f"    n.x{source_id}{part}\n" for part in range(12))
    return CorpusRecord(
        dataset=dataset, source_id=source_id, source_split="train",
        source_url="https://example.com/d", license="MIT", description=about or f"about{source_id}",
        code=f"def f(n):\n{rows}    return ''\n\ndef other(n):\n{unlike}",
        tests=IMPORT + tests, entry_point="f",
    )  # fmt: skip


def outcomes(job: SandboxJob) -> dict[str, bool]:
    """Whether each test of a job passes, found by running it here. Only for code of this file."""
    names: dict[str, Any] = {}
    exec(job.files[CODE_PATH], names)
    exec(job.files[TESTS_PATH].replace(IMPORT, ""), names)
    found = {}
    for name in list_tests(job.files[TESTS_PATH]):
        try:
            names[name]()
            found[name] = True
        except AssertionError:
            found[name] = False
    return found


type Change = Callable[[SandboxJob, int], dict[str, Any] | None]


class Fake:
    """A sandbox that runs the tests here, unless ``change`` gives another result.

    ``change`` gets the job and how often the same job ran before. No calls are recorded.
    """

    def __init__(self, change: Change = lambda job, before: None) -> None:
        self.change = change
        self.jobs: list[SandboxJob] = []
        self.lock = threading.Lock()

    def run(self, jobs: Sequence[SandboxJob]) -> list[SandboxResult]:
        return [self.one(job) for job in jobs]

    def one(self, job: SandboxJob) -> SandboxResult:
        with self.lock:
            before = self.jobs.count(job)
            self.jobs.append(job)
        fields = self.change(job, before)
        if fields is None and job.outputs == ("calls.json",):
            fields = {"exit_code": 0, "outputs": {"calls.json": "[]"}}
        if fields is None:
            found = outcomes(job)
            lines = [
                f"{TESTS_PATH}::{name} {'PASSED' if passed else 'FAILED'} [ 50%]"
                for name, passed in found.items()
            ]
            fields = {"exit_code": int(not all(found.values())), "stdout": "\n".join(lines)}
        return SandboxResult.model_validate({"job_id": job.job_id, "duration_ms": 1.0} | fields)


@pytest.fixture
def executor() -> Iterator[Executor]:
    with ThreadPoolExecutor(4) as pool:
        yield pool


def row(one: CorpusRecord, place: Place) -> SplitRecord:
    return SplitRecord(
        record_id=one.id, dataset=one.dataset, source_id=one.source_id, place=place,
        lineage=f"cluster of {one.source_id}",
    )  # fmt: skip


def is_for(job: SandboxJob, one: CorpusRecord) -> bool:
    """Whether a job runs all tests of a record, on its code or on a mutant of it."""
    return job.files[TESTS_PATH] == one.tests


def test_a_record_passes_only_if_its_tests_pass_every_time(
    executor: Executor, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    human = record("humaneval", "h")
    good, never = (record("mbpp", name, about="the same words") for name in ("good", "never"))
    late, slow = (record("mbpp", name) for name in ("late", "slow"))
    records = [human, good, never, late, slow]
    seen: dict[str, bool] = {}

    def assign(given: Sequence[CorpusRecord], passed: dict[str, bool]) -> dict[str, Place]:
        assert list(given) == records
        seen.update(passed)
        return {one.id: "train" if passed.get(one.id) else "failed" for one in given}

    def change(job: SandboxJob, before: int) -> dict[str, Any] | None:
        if is_for(job, never) or (is_for(job, late) and before == REPEATS - 1):
            return {"exit_code": 1}
        return {"signal": 9, "timed_out": True} if is_for(job, slow) else None

    monkeypatch.setattr(build, "assign", assign)
    sandbox = Fake(change)
    found = make_splits(sandbox, executor, records)
    assert seen == {good.id: True, never.id: False, late.id: False, slow.id: False}
    clusters = cluster(records)
    assert clusters[good.id] == clusters[never.id]
    places: list[Place] = ["failed", "train", "failed", "failed", "failed"]
    assert found == [
        SplitRecord(
            record_id=one.id, dataset=one.dataset, source_id=one.source_id, place=place,
            lineage=clusters[one.id],
        )
        for one, place in zip(records, places, strict=True)
    ]  # fmt: skip
    counts = [sum(is_for(job, one) for job in sandbox.jobs) for one in records]
    assert counts == [0, REPEATS, 1, REPEATS, 1]
    assert {(job.limits.timeout_s, job.limits.cpu_s) for job in sandbox.jobs} == {(120.0, 120)}
    assert capsys.readouterr().err.splitlines() == [
        "mbpp never does not pass its tests: tests_failed",
        "mbpp late does not pass its tests: tests_failed",
        "mbpp slow does not pass its tests: timeout",
        "places: {'failed': 4, 'train': 1}",
    ]


def test_every_mutant_of_a_record_has_a_run_unless_its_own_tests_fail(
    executor: Executor, capsys: pytest.CaptureFixture[str]
) -> None:
    one, bad, other = (record("mbpp", name) for name in ("one", "bad", "other"))
    sandbox = Fake(lambda job, before: {"exit_code": 1} if is_for(job, bad) else None)
    runs = make_runs(sandbox, executor, [one, bad, other])
    ids = [run.task_id for run in runs]
    assert ids == sorted(ids, key=[one.id, other.id].index)
    assert min(Counter(ids).values()) > 3
    assert {"killed", "survived"} <= {run.status for run in runs}
    real = [job for job in sandbox.jobs if job.files[CODE_PATH] in (one.code, other.code)]
    assert [job.limits.timeout_s for job in real] == [120.0] * 2
    said = capsys.readouterr().err.splitlines()
    assert said[0] == "mbpp bad has no runs: tests_failed"
    assert said[1].startswith("mutants: {")


def test_a_sandbox_that_fails_is_no_result_of_a_record(executor: Executor) -> None:
    one, other = record("mbpp", "one"), record("mbpp", "other")
    runs = make_runs(Fake(), executor, [one, other])
    lost = {"error": "worker_lost"}

    def on_real_code(job: SandboxJob, before: int) -> dict[str, Any] | None:
        return lost if job.files[CODE_PATH] == other.code else None

    def on_a_mutant(job: SandboxJob, before: int) -> dict[str, Any] | None:
        mutant = "other9" in job.files[TESTS_PATH] and job.files[CODE_PATH] != other.code
        return lost if mutant else None

    with pytest.raises(RuntimeError, match=f"the sandbox failed on {other.id}: worker_lost"):
        make_splits(Fake(on_real_code), executor, [one, other])
    with pytest.raises(RuntimeError, match=f"the sandbox failed on {other.id}: worker_lost"):
        make_runs(Fake(on_real_code), executor, [one, other])
    with pytest.raises(RuntimeError, match=f"the sandbox failed on mutant .* of {other.id}"):
        make_runs(Fake(on_a_mutant), executor, [one, other])
    rows = [(one, row(one, "train")), (other, row(other, "train"))]
    for change in (on_real_code, on_a_mutant):
        with pytest.raises(RuntimeError, match=f"the sandbox failed on {other.id}: worker_lost"):
            make_hidden_tests(Fake(change), executor, rows, runs)


def test_a_record_gives_a_few_examples_in_its_split(
    executor: Executor, capsys: pytest.CaptureFixture[str]
) -> None:
    many, few = record("mbpp", "many", range(6)), record("mbpp", "few", (0, 5))
    bare = record("mbpp", "bare")
    rows = [(many, row(many, "train")), (few, row(few, "validation")), (bare, row(bare, "train"))]
    runs = make_runs(Fake(), executor, [many, few])
    capsys.readouterr()
    found = make_hidden_tests(Fake(), executor, rows, runs)
    assert [(one.meta["source_id"], one.split, one.lineage) for one in found] == [
        *[("many", "train", "cluster of many")] * MAX_EXAMPLES,
        *[("few", "validation", "cluster of few")] * 2,
    ]
    assert capsys.readouterr().err.splitlines() == [
        "1 of 3 records have no runs",
        f"examples: {{'train': {MAX_EXAMPLES}, 'validation': 2}}, from 2 records",
        f"refused: 0 of {MAX_EXAMPLES + 2}",
    ]


def test_a_refused_example_is_left_out_and_the_next_takes_its_place(
    executor: Executor, capsys: pytest.CaptureFixture[str]
) -> None:
    one = record("mbpp", "one", range(6))
    rows = [(one, row(one, "train"))]
    runs = make_runs(Fake(), executor, [one])
    usual = make_hidden_tests(Fake(), executor, rows, runs)
    assert usual[1].gold is not None
    unstable = usual[1].gold["tests"]
    capsys.readouterr()

    def change(job: SandboxJob, before: int) -> dict[str, Any] | None:
        return {"exit_code": 1} if job.files[TESTS_PATH] == unstable else None

    found = make_hidden_tests(Fake(change), executor, rows, runs)
    assert len(found) == MAX_EXAMPLES
    assert [usual[0], usual[2]] == found[:2]
    assert found[2] not in usual
    assert capsys.readouterr().err.splitlines() == [
        "mbpp one: 1 refused",
        f"examples: {{'train': {MAX_EXAMPLES}}}, from 1 records",
        f"refused: 1 of {MAX_EXAMPLES + 1}",
    ]


def test_a_run_of_a_record_in_no_split_is_refused(executor: Executor) -> None:
    one, other = record("mbpp", "one"), record("mbpp", "other")
    runs = make_runs(Fake(), executor, [other])
    with pytest.raises(ValueError, match="is of no record for training or validation"):
        make_hidden_tests(Fake(), executor, [(one, row(one, "train"))], runs)
    with pytest.raises(ValueError, match="is of no record for training or validation"):
        make_fuzz(Fake(), executor, [one], runs)


def test_the_record_with_the_most_survivors_is_the_first_to_be_fuzzed(
    executor: Executor, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    few, none, many, some = (record("mbpp", name) for name in ("few", "none", "many", "some"))
    runs = make_runs(Fake(), executor, [few, none, many, some])
    capsys.readouterr()
    given: list[MutantRunRecord] = []
    for one, count in ((few, 1), (none, 0), (many, 3), (some, 2)):
        mine = [run for run in runs if run.task_id == one.id]
        for status in ("killed", "timeout", *["survived"] * count):
            given.append(mine.pop().model_copy(update={"status": status}))
    started: list[str] = []

    def survivors(sandbox: Fake, one: CorpusRecord, some: Sequence[MutantRunRecord]) -> FuzzRecord:
        started.append(one.id)
        assert some == [run for run in given if run.task_id == one.id and run.status == "survived"]
        mutants = [
            FuzzedMutant(mutant_id=run.mutant_id, verdict="unclear", reason="why") for run in some
        ]
        return FuzzRecord(record_id=one.id, inputs=(), outcomes=(), mutants=tuple(mutants))

    monkeypatch.setattr(build, "fuzz_survivors", survivors)
    with ThreadPoolExecutor(1) as single:
        found = make_fuzz(Fake(), single, [few, none, many, some], given)
    assert started == [many.id, some.id, few.id]
    assert [one.record_id for one in found] == [few.id, many.id, some.id]
    assert capsys.readouterr().err.splitlines() == [
        *(f"mbpp {name} cannot be compared: 'why'" for name in ("many", "some", "few")),
        "survivors: {'unclear': 6}, from 3 records",
    ]


def test_only_records_for_training_and_validation_are_used() -> None:
    places: tuple[Place, ...] = ("train", "validation", "test", "near_test", "failed")
    rows = {place: record("mbpp", place.replace("_", "")) for place in places}
    splits = [row(one, place) for place, one in rows.items()]
    assert in_splits(rows.values(), splits[::-1]) == [
        (rows["train"], splits[0]), (rows["validation"], splits[1]),
    ]  # fmt: skip
    for records, some in ((list(rows.values())[1:], splits), (rows.values(), splits[1:])):
        with pytest.raises(ValueError, match="made from other records"):
            in_splits(records, some)


class FakeDocker(Fake):
    """Stands in for ``DockerSandbox``; its class attributes are set by the fixture."""

    made: list["FakeDocker"]
    first: Callable[["FakeDocker"], None] | None
    """Called for each job of the first MBPP record, if set. Other jobs then wait for the end."""

    def __init__(self) -> None:
        super().__init__()
        self.closed = threading.Event()
        self.started = threading.Event()
        self.in_time = queue.SimpleQueue[bool]()
        self.made.append(self)

    def __enter__(self) -> "FakeDocker":
        return self

    def __exit__(self, *exc: object) -> None:
        self.closed.set()

    def one(self, job: SandboxJob) -> SandboxResult:
        if self.closed.is_set():
            raise RuntimeError("the sandbox is closed")
        if first := type(self).first:
            if "'m00'" in job.files[TESTS_PATH]:
                assert self.started.wait(10)
                first(self)
            else:
                self.started.set()
                self.in_time.put(self.closed.wait(10))
        return super().one(job)


@pytest.fixture
def small(monkeypatch: pytest.MonkeyPatch) -> Iterator[type[FakeDocker]]:
    """Puts small datasets and the fake sandbox in the place of the real ones."""
    big = [record("bigcodebench", f"b{n}") for n in range(103)]
    datasets = {
        "load_humaneval": [record("humaneval", "h")],
        "load_mbpp": [record("mbpp", f"m{n}") for n in range(4)],
        "load_bigcodebench": big,
    }

    def loader(records: list[CorpusRecord]) -> Callable[[Path], Corpus]:
        def load(directory: Path) -> Corpus:
            assert directory.name == "datasets"
            return Corpus(tuple(records), {"x": "a reason"})

        return load

    for name, records in datasets.items():
        monkeypatch.setattr(build, name, loader(records))
    monkeypatch.setattr(FakeDocker, "made", [], raising=False)
    monkeypatch.setattr(FakeDocker, "first", None, raising=False)
    monkeypatch.setattr(build, "DockerSandbox", FakeDocker)
    handler = signal.getsignal(signal.SIGTERM)
    yield FakeDocker
    signal.signal(signal.SIGTERM, handler)


def test_the_stages_run_one_after_another(
    small: type[FakeDocker], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    for stage in ("splits", "runs", "hidden-tests", "fuzz"):
        main([stage, str(tmp_path), "--workers", "4"])
    names = ("splits.jsonl", "runs.jsonl", "hidden_tests.jsonl", "fuzz.jsonl")
    assert sorted(path.name for path in tmp_path.iterdir()) == sorted(names)
    splits = list(read_records(tmp_path / names[0], SplitRecord))
    assert Counter(one.place for one in splits) == {"test": 101, "train": 5, "validation": 2}
    kept = {one.record_id: one for one in splits if one.place != "test"}
    runs = list(read_records(tmp_path / names[1], MutantRunRecord))
    assert {run.task_id for run in runs} == kept.keys()
    examples = list(read_records(tmp_path / names[2], TaskRecord))
    assert {one.meta["record"] for one in examples} == kept.keys()
    for one in examples:
        source = kept[str(one.meta["record"])]
        assert (one.split, one.lineage) == (source.place, source.lineage)
    fuzzed = {one.record_id: one for one in read_records(tmp_path / names[3], FuzzRecord)}
    survived = Counter(run.task_id for run in runs if run.status == "survived")
    assert {key: len(one.mutants) for key, one in fuzzed.items()} == survived
    assert all(sandbox.closed.is_set() for sandbox in small.made)
    said = capsys.readouterr().err
    assert "BigCodeBench: 103 records, 1 rows cannot be used" in said
    assert "50 of 107 records" in said
    assert f"{len(examples)} lines in {tmp_path / names[2]}" in said


def test_a_stage_does_not_start_out_of_order_or_twice(
    small: type[FakeDocker], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def refused(*args: str) -> str:
        with pytest.raises(SystemExit):
            main([args[0], str(tmp_path), *args[1:]])
        return capsys.readouterr().err

    assert "splits.jsonl is missing" in refused("runs")
    write_records(tmp_path / "splits.jsonl", [])
    assert "splits.jsonl exists" in refused("splits")
    assert "runs.jsonl is missing" in refused("hidden-tests")
    write_records(tmp_path / "runs.jsonl", [])
    assert "hidden_tests.jsonl is missing" in refused("fuzz")
    assert "--workers must be at least 1" in refused("fuzz", "--workers", "0")
    assert "invalid choice" in refused("other")
    assert small.made == []


def fail(sandbox: FakeDocker) -> None:
    raise RuntimeError("no more")


@pytest.fixture
def no_collections() -> Iterator[None]:
    """Pauses the garbage collector.

    Hypothesis has it call a function, and an interrupt that comes during such a call is lost.
    """
    gc.disable()
    yield
    gc.enable()


def terminate(sandbox: FakeDocker) -> None:
    os.kill(os.getpid(), signal.SIGTERM)
    sandbox.closed.wait(10)


@pytest.mark.parametrize(("first", "error"), [(fail, RuntimeError), (terminate, KeyboardInterrupt)])
def test_a_stage_that_is_stopped_ends_soon_and_writes_nothing(
    no_collections: None,
    small: type[FakeDocker],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    first: Callable[[FakeDocker], None],
    error: type[BaseException],
) -> None:
    monkeypatch.setattr(small, "first", staticmethod(first))
    with pytest.raises(error):
        main(["splits", str(tmp_path), "--workers", "2"])
    assert list(tmp_path.iterdir()) == []
    # The sandbox closed during the first run of the other record that was in work. The pool does
    # not wait for a thread that it was just starting, so the answer can come a little later.
    assert small.made[0].in_time.get(timeout=15)
