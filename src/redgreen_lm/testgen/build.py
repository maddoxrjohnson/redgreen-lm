"""Build the training data for test generation, one stage at a time.

Run ``python -m redgreen_lm.testgen.build STAGE DIR`` for each stage, in this order. A stage reads
what the ones before it wrote, and writes its own file to ``DIR`` when all of it is done, so a
stage that fails or is stopped writes nothing:

- ``splits`` writes ``splits.jsonl``: where each corpus record goes, as a ``SplitRecord``.
- ``runs`` writes ``runs.jsonl``: a ``MutantRunRecord`` for each mutant of the records for training
  and validation, run against all tests of the record.
- ``hidden-tests`` writes ``hidden_tests.jsonl``: examples from ``hidden_tests``, as ``TaskRecord``.
- ``fuzz`` writes ``fuzz.jsonl``: a ``FuzzRecord`` for each record with mutants that survive all its
  tests, with the inputs that tell them apart from the real code.

A file that exists is never replaced. The datasets are downloaded to ``DIR/datasets``. All of their
code runs in the sandbox, which needs Docker. No test of HumanEval is run.
"""

import argparse
import os
import signal
import sys
from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from concurrent.futures import Executor, ThreadPoolExecutor
from pathlib import Path

from redgreen_lm.common.jsonl import read_records, write_records
from redgreen_lm.common.records import MutantRunRecord, Record, TaskRecord
from redgreen_lm.mutation.runner import run_mutants
from redgreen_lm.sandbox.api import Sandbox
from redgreen_lm.sandbox.pool import DockerSandbox
from redgreen_lm.testgen.corpus.base import CorpusRecord
from redgreen_lm.testgen.corpus.bigcodebench import load_bigcodebench
from redgreen_lm.testgen.corpus.clusters import cluster
from redgreen_lm.testgen.corpus.humaneval import load_humaneval
from redgreen_lm.testgen.corpus.mbpp import load_mbpp
from redgreen_lm.testgen.corpus.splits import TEST, SplitRecord, assign
from redgreen_lm.testgen.fuzz_mutants import FuzzRecord, fuzz_survivors
from redgreen_lm.testgen.hidden_tests import (
    REPEATS,
    all_tests,
    choose,
    confirmed,
    example,
    run_tests,
)

STAGES = {
    "splits": "splits.jsonl", "runs": "runs.jsonl", "hidden-tests": "hidden_tests.jsonl",
    "fuzz": "fuzz.jsonl",
}  # fmt: skip
"""The file that each stage writes."""

MAX_EXAMPLES = 3
"""Most examples of one record, so that records with many tests do not outweigh the others."""

PROGRESS = 50
"""Number of records between two lines about the progress."""


def make_splits(
    sandbox: Sandbox, executor: Executor, records: Sequence[CorpusRecord]
) -> list[SplitRecord]:
    """Return the place and the cluster of each record.

    A record passes if all its tests pass ``REPEATS`` times in a row. The others are reported.

    Raises:
        RuntimeError: if the sandbox failed, as for ``run_tests``.
    """

    def check(record: CorpusRecord) -> str | None:
        target = all_tests(record)
        reasons = (run_tests(sandbox, target).reason for _ in range(REPEATS))
        return next(filter(None, reasons), None)

    checked = [one for one in records if one.dataset != TEST]
    passed: dict[str, bool] = {}
    for one, reason in _each(executor.map(check, checked), checked):
        passed[one.id] = reason is None
        if reason:
            _say(f"{one.dataset} {one.source_id} does not pass its tests: {reason}")
    places, clusters = assign(records, passed), cluster(records)
    _say(f"places: {dict(Counter(places.values()))}")
    return [
        SplitRecord(
            record_id=one.id,
            dataset=one.dataset,
            source_id=one.source_id,
            place=places[one.id],
            lineage=clusters[one.id],
        )
        for one in records
    ]


def make_runs(
    sandbox: Sandbox, executor: Executor, records: Sequence[CorpusRecord]
) -> list[MutantRunRecord]:
    """Return the runs of all mutants of each record against all its tests.

    A record whose tests do not pass on the real code this time has no runs, and is reported.

    Raises:
        RuntimeError: if the sandbox failed on the real code or on a mutant, twice in a row.
    """

    def run(record: CorpusRecord) -> list[MutantRunRecord] | str:
        target = all_tests(record)
        baseline = run_tests(sandbox, target)
        if baseline.reason:
            return baseline.reason
        found = []
        for one in run_mutants(sandbox, target, baseline):
            if one.status == "error":
                raise RuntimeError(f"the sandbox failed on mutant {one.mutant_id} of {record.id}")
            found.append(one)
        return found

    runs: list[MutantRunRecord] = []
    for one, found in _each(executor.map(run, records), records):
        if isinstance(found, str):
            _say(f"{one.dataset} {one.source_id} has no runs: {found}")
        else:
            runs += found
    _say(f"mutants: {dict(Counter(run.status or run.verdict for run in runs))}")
    return runs


def make_hidden_tests(
    sandbox: Sandbox,
    executor: Executor,
    records: Sequence[tuple[CorpusRecord, SplitRecord]],
    runs: Iterable[MutantRunRecord],
) -> list[TaskRecord]:
    """Return at most ``MAX_EXAMPLES`` examples of each record, all of them confirmed.

    The next choice takes the place of one that is refused. How many are is reported.

    Args:
        sandbox: The sandbox to run in.
        executor: Works on several records at once.
        records: The records for training and validation, from ``in_splits``.
        runs: What ``make_runs`` returned for them.

    Raises:
        ValueError: if a run is of none of the records.
        RuntimeError: if the sandbox failed, as for ``run_tests``.
    """
    by_record = _by_record([one for one, _ in records], runs)
    if bare := sum(not some for some in by_record.values()):
        _say(f"{bare} of {len(records)} records have no runs")

    def make(item: tuple[CorpusRecord, SplitRecord]) -> tuple[list[TaskRecord], int]:
        record, row = item
        assert row.place == "train" or row.place == "validation"
        found: list[TaskRecord] = []
        refused = 0
        for choice in choose(record, by_record[record.id]):
            if confirmed(sandbox, record, choice):
                found.append(example(record, choice, row.place, row.lineage))
            else:
                refused += 1
            if len(found) == MAX_EXAMPLES:
                break
        return found, refused

    examples: list[TaskRecord] = []
    refusals = 0
    for (one, _), (found, refused) in _each(executor.map(make, records), records):
        examples += found
        refusals += refused
        if refused:
            _say(f"{one.dataset} {one.source_id}: {refused} refused")
    used = len({str(one.meta["record"]) for one in examples})
    _say(f"examples: {dict(Counter(one.split for one in examples))}, from {used} records")
    _say(f"refused: {refusals} of {refusals + len(examples)}")
    return examples


def make_fuzz(
    sandbox: Sandbox,
    executor: Executor,
    records: Sequence[CorpusRecord],
    runs: Iterable[MutantRunRecord],
) -> list[FuzzRecord]:
    """Return what ``fuzz_survivors`` finds out about each record with mutants that survived.

    They are in the order of ``records``. Those without an outcome to compare with are reported.

    Args:
        sandbox: The sandbox to run in.
        executor: Works on several records at once.
        records: The records for training and validation.
        runs: What ``make_runs`` returned for them.

    Raises:
        ValueError: if a run is of none of the records.
        RuntimeError: if the sandbox failed, as for ``fuzz_survivors``.
    """
    survivors = {
        key: [run for run in some if run.status == "survived"]
        for key, some in _by_record(records, runs).items()
    }
    kept = [one for one in records if survivors[one.id]]
    # The most work first, as each record keeps one worker busy to its end.
    order = sorted(kept, key=lambda one: -len(survivors[one.id]))
    rows = executor.map(lambda one: fuzz_survivors(sandbox, one, survivors[one.id]), order)
    found: dict[str, FuzzRecord] = {}
    for one, row in _each(rows, order):
        found[one.id] = row
        if not any(row.outcomes):
            _say(f"{one.dataset} {one.source_id} cannot be compared: {row.mutants[0].reason!r}")
    verdicts = Counter(mutant.verdict for row in found.values() for mutant in row.mutants)
    _say(f"survivors: {dict(verdicts)}, from {len(found)} records")
    return [found[one.id] for one in kept]


def in_splits(
    records: Iterable[CorpusRecord], splits: Iterable[SplitRecord]
) -> list[tuple[CorpusRecord, SplitRecord]]:
    """Return the records for training and validation, each with its line of the splits file.

    Raises:
        ValueError: if the splits were made from other records.
    """
    rows = {row.record_id: row for row in splits}
    found = {one.id: one for one in records}
    if rows.keys() != found.keys():
        raise ValueError("the splits were made from other records; make them again")
    return [
        (one, rows[key]) for key, one in found.items() if rows[key].place in ("train", "validation")
    ]


def main(argv: Sequence[str] | None = None) -> None:
    """Run one stage."""
    parser = argparse.ArgumentParser(
        prog="python -m redgreen_lm.testgen.build",
        description="Build the training data for test generation, one stage at a time.",
    )
    parser.add_argument("stage", choices=STAGES, help="the stage to run; they go in this order")
    parser.add_argument("directory", type=Path, help="where the files of all stages are")
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, (os.cpu_count() or 1) // 2),
        help="number of records to work on at once (default: %(default)s)",
    )
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    files = {stage: args.directory / name for stage, name in STAGES.items()}
    target = files[args.stage]
    if target.exists():
        parser.error(f"{target} exists; move it away to make it again")
    for needed in list(files.values())[: list(files).index(args.stage)]:
        if not needed.exists():
            parser.error(f"{needed} is missing; run the stages in order")

    data = args.directory / "datasets"
    records: list[CorpusRecord] = []
    for name, load in (
        ("HumanEval", load_humaneval),
        ("MBPP", load_mbpp),
        ("BigCodeBench", load_bigcodebench),
    ):
        corpus = load(data)
        records += corpus.records
        _say(f"{name}: {len(corpus.records)} records, {len(corpus.skipped)} rows cannot be used")
    made: Sequence[Record]
    # So that the containers are also removed if the process is told to end.
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    # The sandbox closes first, so after an interrupt the records in work stop at their next run. An
    # error ends the stage in the same way, but only once the records before it are done.
    with ThreadPoolExecutor(args.workers) as executor, DockerSandbox() as sandbox:
        if args.stage == "splits":
            made = make_splits(sandbox, executor, records)
        else:
            kept = in_splits(records, read_records(files["splits"], SplitRecord))
            if args.stage == "runs":
                made = make_runs(sandbox, executor, [one for one, _ in kept])
            else:
                runs = read_records(files["runs"], MutantRunRecord)
                if args.stage == "hidden-tests":
                    made = make_hidden_tests(sandbox, executor, kept, runs)
                else:
                    made = make_fuzz(sandbox, executor, [one for one, _ in kept], runs)
    _say(f"{write_records(target, made)} lines in {target}")


def _by_record(
    records: Iterable[CorpusRecord], runs: Iterable[MutantRunRecord]
) -> dict[str, list[MutantRunRecord]]:
    """Return the runs of each record, by its id. A run of no record is a ``ValueError``."""
    found: dict[str, list[MutantRunRecord]] = {one.id: [] for one in records}
    for run in runs:
        if run.task_id not in found:
            raise ValueError(f"run {run.id} is of no record for training or validation")
        found[run.task_id].append(run)
    return found


def _each[R, T](results: Iterable[T], items: Sequence[R]) -> Iterator[tuple[R, T]]:
    """Yield each item with its result, and report the progress."""
    for count, pair in enumerate(zip(items, results, strict=True), start=1):
        yield pair
        if count % PROGRESS == 0:
            _say(f"{count} of {len(items)} records")


def _say(text: str) -> None:
    """Write a line about the work to standard error."""
    print(text, file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
