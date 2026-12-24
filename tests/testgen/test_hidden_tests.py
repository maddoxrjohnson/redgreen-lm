"""Making training examples from the tests that a record already has."""

from collections.abc import Callable, Iterator, Sequence
from itertools import combinations
from typing import Any

import pytest

from redgreen_lm.common.hashing import content_id
from redgreen_lm.common.records import MutantRunRecord
from redgreen_lm.mutation.runner import run_baseline, run_mutants
from redgreen_lm.sandbox.api import SandboxJob, SandboxResult
from redgreen_lm.sandbox.pool import DockerSandbox
from redgreen_lm.testgen.corpus.base import CODE_PATH, TESTS_PATH, CorpusRecord
from redgreen_lm.testgen.hidden_tests import (
    MAX_SHOWN,
    RECIPE,
    REPEATS,
    Choice,
    all_tests,
    choose,
    confirmed,
    example,
)
from redgreen_lm.testgen.suite import list_tests

CODE = "# é\ndef f(n):\n    return 'é' and n + 1\n"


def record(
    tests: str, code: str = CODE, entry_point: str = "f", description: str = "Add one."
) -> CorpusRecord:
    return CorpusRecord(
        dataset="d", source_id="7", source_url="https://example.com/d", license="MIT",
        description=description, code=code, tests=tests, entry_point=entry_point,
    )  # fmt: skip


def with_tests(count: int, description: str = "Add one.") -> CorpusRecord:
    """A record with this many tests, called test_1 and so on."""
    tests = "".join(
        f"\ndef test_{n}():\n    assert f({n}) == {n + 1}\n" for n in range(1, count + 1)
    )
    return record("import os\nfrom solution import f\n" + tests, description=description)


def mutant(of: CorpusRecord, number: int, killers: Sequence[int], count: int) -> MutantRunRecord:
    """The run of a mutant that puts a number for the 1 in the code and that some tests kill."""
    lines = [
        f"{TESTS_PATH}::test_{n} {'FAILED' if n in killers else 'PASSED'}  [ 50%]"
        for n in range(1, count + 1)
    ]
    return MutantRunRecord(
        task_id=of.id, input_id=of.id, path=CODE_PATH, operator="constant", start_line=3,
        start_column=24, end_line=3, end_column=25, original="1", replacement=str(number),
        verdict="distinct", status="killed" if killers else "survived", duration_ms=1.0,
        job_id=content_id({"n": number}), output_tail="\n".join(lines),
    )  # fmt: skip


def by_shown(of: CorpusRecord, runs: Sequence[MutantRunRecord]) -> dict[tuple[str, ...], Choice]:
    return {choice.shown: choice for choice in choose(of, runs)}


def test_the_target_kills_what_the_shown_tests_miss() -> None:
    one = with_tests(2)
    runs = [mutant(one, 5, [1], 2), mutant(one, 6, [2], 2), mutant(one, 7, [1, 2], 2),
            mutant(one, 8, [], 2)]  # fmt: skip
    assert by_shown(one, runs) == {
        ("test_1",): Choice(("test_1",), ("test_2",), (runs[1],)),
        ("test_2",): Choice(("test_2",), ("test_1",), (runs[0],)),
    }


def test_each_target_comes_once_and_only_with_something_to_kill() -> None:
    one = with_tests(4)
    choices = list(choose(one, [mutant(one, 5, [4], 4), mutant(one, 6, [], 4)]))
    assert [choice.target for choice in choices] == [("test_4",)]
    assert "test_4" not in choices[0].shown
    assert list(choose(one, [mutant(one, 6, [], 4)])) == []
    assert list(choose(one, [])) == []


def test_the_target_is_small_and_covers_everything() -> None:
    one = with_tests(6)
    # 5 kills the most, then only 2 or 3 is needed, and 4 and 6 add nothing.
    killers = [[4, 5], [5, 6], [5], [2, 3], [2, 3]]
    runs = [mutant(one, 5 + n, some, 6) for n, some in enumerate(killers)]
    choices = {choice.target: choice for choice in choose(one, runs)}
    assert max(map(len, choices)) == 2
    choice = choices["test_2", "test_5"]
    shown = {int(name.removeprefix("test_")) for name in choice.shown}
    assert shown <= {1, 4, 6}
    assert choice.killed == tuple(
        run for run, some in zip(runs, killers, strict=True) if not shown & set(some)
    )


def test_a_mutant_counts_as_missed_only_if_every_shown_test_is_known_to_pass() -> None:
    one = with_tests(3)
    run = mutant(one, 5, [3], 3)
    hidden = run.output_tail.replace(f"{TESTS_PATH}::test_1 PASSED", f"{TESTS_PATH}::test_1 text")
    choices = list(choose(one, [run.model_copy(update={"output_tail": hidden})]))
    assert [(choice.shown, choice.target) for choice in choices] == [(("test_2",), ("test_3",))]


def test_an_unsafe_test_can_be_shown_but_is_no_target() -> None:
    tests = "import os\nfrom solution import f\n\ndef test_1():\n    assert os.sep and f(1) == 2\n"
    one = record(tests + "\ndef test_2():\n    assert f(2) == 3\n")
    runs = [mutant(one, 5, [1], 2), mutant(one, 6, [2], 2)]
    assert by_shown(one, runs) == {("test_1",): Choice(("test_1",), ("test_2",), (runs[1],))}


@pytest.mark.filterwarnings("error")
def test_odd_escapes_in_the_tests_give_no_warning() -> None:
    one = with_tests(2)
    one = record(one.tests.replace("f(2)", r"'\d' and f(2)").replace("f(1)", r"'\d' and f(1)"))
    assert set(by_shown(one, [mutant(one, 5, [2], 2)])) == {("test_1",)}


def test_at_most_a_few_tests_are_shown_and_one_is_left() -> None:
    for count in (1, 2, 3, 7):
        one = with_tests(count)
        runs = [
            mutant(one, 5 + n, some, count)
            for n, some in enumerate(
                some
                for size in range(1, count + 1)
                for some in combinations(range(1, count + 1), size)
            )
        ]
        sizes = {len(choice.shown) for choice in choose(one, runs)}
        assert sizes <= set(range(1, min(count - 1, MAX_SHOWN) + 1))
        assert count < 3 or len(sizes) > 1


def test_the_numbers_of_shown_tests_take_turns_in_an_order_of_the_record() -> None:
    firsts, singles = set(), set()
    for description in "abcdefgh":
        one = with_tests(5, description)
        runs = [mutant(one, 5 + n, [n], 5) for n in range(1, 6)]
        # Each test is the only one to kill some mutant, so every choice of shown tests is used.
        shown = [choice.shown for choice in choose(one, runs)]
        assert shown == [choice.shown for choice in choose(one, runs[::-1])]
        assert len(set(shown)) == len(shown) == 5 + 10 + 10 + 5
        sizes = [len(some) for some in shown]
        assert sorted(sizes[:4]) == [1, 2, 3, 4]
        assert sizes[:20] == sizes[:4] * 5
        firsts.add(sizes[0])
        singles.add(tuple(some for some in shown if len(some) == 1))
    assert len(firsts) > 1
    assert len(singles) > 1


REST = """
class TestF(unittest.TestCase):
    LIMIT = 3

    def setUp(self):
        self.start = 1
        self.expected = 3
        self.log = unittest
        self.log.last = 3

    @classmethod
    def setUpClass(cls):
        cls.shared = 3

    def tearDown(self):
        self.log.clear()

    def check(self, n):
        assert n < self.LIMIT

    def test_1(self):
        self.check(f(self.start))

    def test_2(self):
        assert f(2) == 3
"""


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("f(2) == 3", "f(2) == self.expected"),
        ("f(2) == 3", "f(2) == HIDDEN"),
        ("f(2) == 3", "f(2) == hidden()"),
        ("f(2) == 3", "self.other(f(2))"),
        ("f(2) == 3", "f(2) == self.SECRET"),
        ("f(2) == 3", "f(2) == self.shared"),
        ("f(2) == 3", "f(2) == LIST[0]"),
        ("f(2) == 3", "f(2) == TREE.left.right"),
        ("f(2) == 3", "f(2) == self.log.last"),
    ],
)
def test_tests_are_not_shown_beside_what_only_withheld_tests_read(old: str, new: str) -> None:
    # What is only changed outside the tests, as LIST and TREE here, is not read there.
    head = "import unittest\nfrom solution import f\n\nHIDDEN = 3\n\ndef hidden():\n    return 3\n"
    head += "\nLIST = []\nLIST.append(3)\nLIST[0] = 3\nTREE = f\nTREE.left = f\n"
    head += "TREE.left.right = 3\n"
    more = "\n    SECRET = 3\n\n    def other(self, n):\n        assert n == 3\n"
    plain = record(head + REST + more)
    leaking = record(head + (REST + more).replace(old, new))
    for one, expected in ((plain, True), (leaking, False)):
        tail = (
            f"{TESTS_PATH}::TestF::test_1 PASSED [ 50%]\n{TESTS_PATH}::TestF::test_2 FAILED [ 9%]"
        )
        run = mutant(one, 5, [2], 2).model_copy(update={"output_tail": tail})
        assert (("TestF::test_1",) in by_shown(one, [run])) == expected


@pytest.mark.parametrize(
    ("number", "text", "expected"),
    [
        (2, "Test case 2 failed", False),
        (2, "INPUT 2", False),
        (2, "example#2", False),
        (2, "test_2", False),
        (1, "Test case 1 failed", False),
        (2, "Test case 20", True),
        (2, "Test case 1", True),
        (2, "2 items", True),
    ],
)
def test_a_test_with_its_old_number_in_its_text_is_not_renumbered(
    number: int, text: str, expected: bool
) -> None:
    line = f"f({number}) == {number + 1}"
    one = record(with_tests(2).tests.replace(line, f"{line}, {text!r}"))
    # With test_2 shown and test_1 as the target, both get a new number. The other way, none does.
    assert (("test_2",) in by_shown(one, [mutant(one, 5, [1], 2)])) == expected
    assert ("test_1",) in by_shown(one, [mutant(one, 5, [2], 2)])


def test_runs_of_another_record_or_file_are_refused() -> None:
    one = with_tests(2)
    for run in (
        mutant(with_tests(3), 5, [1], 2),
        mutant(one, 5, [1], 2).model_copy(update={"path": TESTS_PATH}),
    ):
        with pytest.raises(ValueError, match="is not of record"):
            list(choose(one, [run]))
        with pytest.raises(ValueError, match="is not of record"):
            confirmed(Fake(as_chosen), one, Choice(("test_1",), ("test_2",), (run,)))


class Fake:
    """A sandbox that decides by the code and by which tests are in the file."""

    def __init__(self, outcome: Callable[[str, tuple[str, ...], int], dict[str, Any]]) -> None:
        self.outcome = outcome
        self.jobs: list[SandboxJob] = []

    def run(self, jobs: Sequence[SandboxJob]) -> list[SandboxResult]:
        results = []
        for job in jobs:
            self.jobs.append(job)
            names = list_tests(job.files[TESTS_PATH])
            fields = self.outcome(job.files[CODE_PATH], names, len(self.jobs))
            results.append(
                SandboxResult.model_validate({"job_id": job.job_id, "duration_ms": 4000.0} | fields)
            )
        return results


MISSED = CODE.replace("1", "6")
"""The code of the second mutant of ``one_choice``."""


def as_chosen(code: str, names: tuple[str, ...], call: int) -> dict[str, Any]:
    return {"exit_code": int(code != CODE and names == ("test_2",))}


def one_choice() -> tuple[CorpusRecord, Choice]:
    one = with_tests(2)
    runs = (mutant(one, 5, [2], 2), mutant(one, 6, [2], 2))
    return one, Choice(("test_1",), ("test_2",), runs)


def test_a_choice_that_holds_is_confirmed_by_runs_of_both_files() -> None:
    def outcome(code: str, names: tuple[str, ...], call: int) -> dict[str, Any]:
        # The slowest run on the real code sets the time for the mutants.
        return as_chosen(code, names, call) | {"duration_ms": 8000.0 if call == 3 else 4000.0}

    sandbox = Fake(outcome)
    assert confirmed(sandbox, *one_choice())
    shown, target, first = ("test_1",), ("test_2",), CODE.replace("1", "5")
    assert [(job.files[CODE_PATH], list_tests(job.files[TESTS_PATH])) for job in sandbox.jobs] == [
        (CODE, shown), *[(CODE, target)] * REPEATS,
        *[(first, shown), (first, target), (MISSED, shown), (MISSED, target)] * REPEATS,
    ]  # fmt: skip
    assert [job.limits.timeout_s for job in sandbox.jobs] == [120.0] * (1 + REPEATS) + [
        17.0
    ] * 4 * REPEATS


def test_the_files_that_are_confirmed_are_those_of_the_example() -> None:
    one = with_tests(3)
    choice = Choice(("test_3",), ("test_1",), (mutant(one, 5, [1], 3),))
    sandbox = Fake(as_chosen)
    assert confirmed(sandbox, one, choice)
    task = example(one, choice, "train", "cluster")
    assert task.gold is not None
    shown, target = task.inputs["tests"], task.gold["tests"]
    assert "f(3)" in str(shown)
    assert [job.files[TESTS_PATH] for job in sandbox.jobs] == [
        shown, *[target] * REPEATS, *[shown, target] * REPEATS,
    ]  # fmt: skip


def test_a_mutant_of_several_lines_is_put_in_place() -> None:
    one = record(with_tests(2).tests, "def f(n):\n    return (n +\n        1)  # one\n")
    run = mutant(one, 5, [2], 2).model_copy(
        update={
            "start_line": 2, "start_column": 13, "end_line": 3, "end_column": 10,
            "original": "n +\n        1", "replacement": "n",
        }
    )  # fmt: skip
    sandbox = Fake(as_chosen)
    assert not confirmed(sandbox, one, Choice(("test_1",), ("test_2",), (run,)))
    sandbox = Fake(lambda code, names, call: {"exit_code": 0})
    assert not confirmed(sandbox, one, Choice(("test_1",), ("test_2",), (run,)))
    assert sandbox.jobs[-1].files[CODE_PATH] == "def f(n):\n    return (n)  # one\n"


@pytest.mark.parametrize(
    ("code", "names", "result"),
    [
        (CODE, ("test_1",), {"exit_code": 1}),
        (CODE, ("test_2",), {"exit_code": 1}),
        (MISSED, ("test_1",), {"exit_code": 1}),
        (MISSED, ("test_2",), {"exit_code": 0}),
        (MISSED, ("test_2",), {"exit_code": 5}),
    ],
)
def test_a_choice_that_does_not_hold_is_refused(
    code: str, names: tuple[str, ...], result: dict[str, Any]
) -> None:
    def outcome(ran: str, listed: tuple[str, ...], call: int) -> dict[str, Any]:
        return result if (ran, listed) == (code, names) else as_chosen(ran, listed, call)

    assert not confirmed(Fake(outcome), *one_choice())


@pytest.mark.parametrize("code", [CODE, MISSED])
@pytest.mark.parametrize("names", [("test_1",), ("test_2",)])
def test_a_sandbox_that_fails_is_no_refusal(code: str, names: tuple[str, ...]) -> None:
    def outcome(ran: str, listed: tuple[str, ...], call: int) -> dict[str, Any]:
        failed = (ran, listed) == (code, names)
        return {"error": "worker_lost"} if failed else as_chosen(ran, listed, call)

    with pytest.raises(RuntimeError, match=r"the sandbox failed on sha256:.*: worker_lost"):
        confirmed(Fake(outcome), *one_choice())


def test_a_target_that_fails_once_on_the_real_code_is_refused() -> None:
    def outcome(code: str, names: tuple[str, ...], call: int) -> dict[str, Any]:
        return {"exit_code": 1} if call == 1 + REPEATS else as_chosen(code, names, call)

    assert not confirmed(Fake(outcome), *one_choice())


@pytest.mark.parametrize("last", [-1, 0])
def test_a_mutant_whose_result_changes_once_is_refused(last: int) -> None:
    choice = one_choice()
    sandbox = Fake(as_chosen)
    assert confirmed(sandbox, *choice)
    calls = len(sandbox.jobs)

    def outcome(code: str, names: tuple[str, ...], call: int) -> dict[str, Any]:
        # The last run of the shown tests fails, or the last run of the target passes.
        wrong = {"exit_code": 0 if last == 0 else 1}
        return wrong if call == calls + last else as_chosen(code, names, call)

    assert not confirmed(Fake(outcome), *choice)


@pytest.mark.parametrize("result", [{"signal": 9, "timed_out": True}, {"exit_code": 2}])
def test_a_hang_or_a_crash_is_a_kill(result: dict[str, Any]) -> None:
    def outcome(code: str, names: tuple[str, ...], call: int) -> dict[str, Any]:
        return result if code != CODE and names == ("test_2",) else {"exit_code": 0}

    assert confirmed(Fake(outcome), *one_choice())


def test_a_run_of_other_code_is_refused() -> None:
    one, choice = one_choice()
    moved = choice.killed[0].model_copy(update={"start_column": 14, "end_column": 15})
    with pytest.raises(ValueError, match="does not fit the code"):
        confirmed(Fake(as_chosen), one, Choice(choice.shown, choice.target, (moved,)))


def test_an_example_has_the_shown_file_and_the_target_but_no_mutant() -> None:
    one, choice = one_choice()
    task = example(one, choice, "validation", "cluster")
    head = "from solution import f\n\n"
    assert task.model_dump(exclude={"id"}) == {
        "schema_version": 1,
        "kind": "task",
        "track": "test_generation",
        "dataset": "d",
        "split": "validation",
        "lineage": "cluster",
        "license": "MIT",
        "inputs": {
            "description": "Add one.",
            "entry_point": "f",
            "code": CODE,
            "tests": head + "def test_1():\n    assert f(1) == 2\n",
        },
        "gold": {
            "recipe": RECIPE,
            "tests": head + "def test_2():\n    assert f(2) == 3\n",
            "kills": [
                run.model_copy(update={"input_id": task.input_id}).mutant_id
                for run in choice.killed
            ],
        },
        "meta": {"record": one.id, "source_id": "7", "source_url": "https://example.com/d"},
    }


def files(one: CorpusRecord, shown: Sequence[str], target: Sequence[str]) -> list[tuple[str, ...]]:
    """The names of the tests in the two files of an example."""
    task = example(one, Choice(tuple(shown), tuple(target), ()), "train", "cluster")
    assert task.gold is not None
    return [list_tests(str(part["tests"])) for part in (task.inputs, task.gold)]


def test_numbered_tests_get_new_numbers_without_a_gap() -> None:
    one = with_tests(5)
    assert files(one, ["test_2", "test_5"], ["test_1", "test_4"]) == [
        ("test_1", "test_2"), ("test_3", "test_4"),
    ]  # fmt: skip
    task = example(one, Choice(("test_3",), ("test_1",), ()), "train", "cluster")
    assert str(task.inputs["tests"]).endswith("def test_1():\n    assert f(3) == 4\n")


def test_only_whole_series_get_new_numbers() -> None:
    names = [
        "test_case_0", "test_case_1", "test_case_2", "test_base64", "test_sha1", "test_sha256",
        "test_01", "test_02", "test_utf7", "test_utf8", "test1", "test2", "test_other",
    ]  # fmt: skip
    one = record("from solution import f\n" + "".join(f"def {n}(): f(1)\n" for n in names))
    assert files(one, names[2:8] + names[9:10] + names[11:12], names[:1] + names[12:]) == [
        ("test_case_0", *names[3:8], "test_utf8", "test1"), ("test_case_1", "test_other"),
    ]  # fmt: skip


CLAMP = "def clamp(n):\n    if n > 9:\n        return 9\n    return n\n"
CLAMP_TESTS = """\
from solution import clamp

def test_small():
    assert clamp(3) == 3

def test_large():
    assert clamp(20) == 9
"""


@pytest.fixture(scope="module")
def sandbox(docker: None) -> Iterator[DockerSandbox]:
    with DockerSandbox() as pool:
        yield pool


def test_real_runs(sandbox: DockerSandbox) -> None:
    one = record(CLAMP_TESTS, CLAMP, "clamp")
    target = all_tests(one)
    operators = ["constant", "changed_return"]
    runs = list(run_mutants(sandbox, target, run_baseline(sandbox, target), operators=operators))
    choices = by_shown(one, runs)
    assert set(choices) == {("test_small",), ("test_large",)}
    small = choices["test_small",]
    assert small.target == ("test_large",)
    # Both tests miss the change of the 9 in line 2.
    assert [(run.start_line, run.replacement) for run in small.killed] == [(3, "10")]
    assert confirmed(sandbox, one, small)
    assert not confirmed(sandbox, one, Choice(small.target, small.shown, small.killed))
