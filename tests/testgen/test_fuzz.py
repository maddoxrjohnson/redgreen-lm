"""Recording the calls of a record, making inputs from them, and comparing runs on them."""

import ast
import copy
import json
import os
import subprocess
import sys
from collections.abc import Callable, Iterator, Sequence
from typing import Any

import pytest
from pydantic import ValidationError

from redgreen_lm.sandbox.api import (
    OUTPUT_FILE_BYTES_CEILING,
    TIMEOUT_S_CEILING,
    SandboxJob,
    SandboxResult,
)
from redgreen_lm.sandbox.pool import DockerSandbox
from redgreen_lm.testgen import fuzz_replay
from redgreen_lm.testgen.corpus.base import CorpusRecord
from redgreen_lm.testgen.fuzz import (
    CANDIDATE_S,
    CANDIDATES,
    HASH_SEED,
    INPUT_S,
    INPUTS,
    OTHER_HASH_SEED,
    OTHER_TIME_ZONE,
    TIME_ZONE,
    NoAnswer,
    Outcome,
    _Varier,
    behaviour,
    make_inputs,
    recorded_calls,
    replay,
)

Answer = Callable[[SandboxJob], dict[str, Any]]


def record(code: str = "def f(*args):\n    return args\n", tests: str = "") -> CorpusRecord:
    return CorpusRecord(
        dataset="d", source_id="7", source_url="https://example.com/d", license="MIT",
        description="Do it.", code=code, tests=tests or "from solution import f\n", entry_point="f",
    )  # fmt: skip


class Fake:
    """A sandbox that answers each job with the fields that a function gives for it."""

    def __init__(self, answer: Answer) -> None:
        self.answer = answer
        self.jobs: list[SandboxJob] = []

    def run(self, jobs: Sequence[SandboxJob]) -> list[SandboxResult]:
        self.jobs += jobs
        return [
            SandboxResult.model_validate(
                {"job_id": job.job_id, "duration_ms": 1.0, "exit_code": 0} | self.answer(job)
            )
            for job in jobs
        ]


class Silent(Fake):
    """A sandbox that gives no result at all."""

    def run(self, jobs: Sequence[SandboxJob]) -> list[SandboxResult]:
        return []


def writing(text: str) -> Fake:
    """A sandbox in which each job writes this text to its output."""
    return Fake(lambda job: {"outputs": {job.outputs[0]: text}})


def row(**changes: Any) -> dict[str, Any]:
    fields = {"kind": "returned", "text": "int:1", "source": "1", "changed": None, "printed": ""}
    return {**fields, "lines": [1], "hidden": False, **changes}


def test_recorded_calls_are_the_different_usable_ones_in_order() -> None:
    texts = [
        "([2], {})", "([1], {'a': {'y', 'x'}})", "([2], {})", "([2],{ })",
        "([1], {'a': {'x', 'y'}})", "([(1,), ()], {})",
    ]  # fmt: skip
    assert recorded_calls(writing(json.dumps(texts)), record()) == (
        "([2], {})", "([1], {'a': {'x', 'y'}})", "([(1,), ()], {})",
    )  # fmt: skip


def test_random_names_of_temporary_files_are_replaced() -> None:
    texts = [
        "(['/tmp/tmpab_c1234/x', '/tmp/tmpzzzzzzzz'], {})",
        "(['/tmp/tmpzzzzzzzz', 'tmpzzzzzzzz', '/tmp/tmpfile_name'], {})",
    ]
    assert recorded_calls(writing(json.dumps(texts)), record()) == (
        "(['/tmp/tmp00000000/x', '/tmp/tmp00000001'], {})",
        "(['/tmp/tmp00000001', 'tmpzzzzzzzz', '/tmp/tmpfile_name'], {})",
    )


BAD_CALLS = [
    "([f()], {})", "([1], {}", "[[1], {}]", "([1], {}, 2)", "((1,), {})", "([1], {2: 3})", "7",
    "([{[]}], {})", "([1e999], {})", "(" * 4_000, "([" + "-" * 4_900 + "1], {})", "([1\0], {})",
    f"(['{'a' * 5_000}'], {{}})", f"([0x{'f' * 4_900}], {{}})", f"([{'9' * 4_500}], {{}})",
]  # fmt: skip


@pytest.mark.parametrize("text", BAD_CALLS)
def test_text_that_is_not_a_usable_call_is_left_out(text: str) -> None:
    calls = recorded_calls(writing(json.dumps([text, "([1], {})"])), record())
    assert calls == ("([1], {})",)
    assert make_inputs(record(), [text], 5) == ()


@pytest.mark.parametrize(
    "text", ["", "[", "{}", "[1, 1]", "null", "[" * 100_000, '["\\ud800"]', json.dumps([row(), 1]),
             json.dumps([row(kind="other")]), json.dumps([row(text="a" * 5_000)]),
             json.dumps([row(printed=None)]), json.dumps([row(lines=["a", "b"])]),
             json.dumps([row(lines=[0])]), json.dumps([row(lines=[True])]),
             json.dumps([row(hidden=1)]),
             *(json.dumps([{key: value for key, value in row().items() if key != gone}])
               for gone in ("lines", "hidden"))]
)  # fmt: skip
def test_output_of_the_wrong_form_is_no_answer(text: str) -> None:
    with pytest.raises(NoAnswer, match="form") as calls:
        recorded_calls(writing(text), record())
    with pytest.raises(NoAnswer, match="form") as outcomes:
        replay(writing(text), "", "f", ["([1], {})"] * 2)
    for found in (calls, outcomes):
        cause = found.value.__cause__
        assert isinstance(cause, ValidationError)
        assert cause.error_count() == 1  # it stops there, as there can be millions


def test_only_slow_inputs_make_the_outcomes_fewer() -> None:
    quick, slow = row(), row(kind="timeout")
    for rows, fits in [
        ([quick] * 3, True), ([slow, quick, slow], True), ([slow, slow], True), ([quick], False),
        ([quick] * 4, False), ([slow], False), ([], False), ([slow, slow, quick, quick], False),
    ]:  # fmt: skip
        sandbox = writing(json.dumps(rows))
        if fits:
            assert len(replay(sandbox, "", "f", ["([1], {})"] * 3, max_slow=2)) == len(rows)
        else:
            with pytest.raises(NoAnswer, match="for 3 inputs"):
                replay(sandbox, "", "f", ["([1], {})"] * 3, max_slow=2)
    with pytest.raises(NoAnswer, match="2 outcomes for 3 inputs"):
        replay(writing(json.dumps([slow, quick])), "", "f", ["([1], {})"] * 3, max_slow=1)


def failing(times: int) -> Fake:
    """A sandbox that fails on its first jobs and then runs one that finds nothing."""

    def answer(job: SandboxJob) -> dict[str, Any]:
        if len(fake.jobs) <= times:
            return {"error": "lost", "exit_code": None, "missing_outputs": job.outputs}
        return {"outputs": {job.outputs[0]: "[]"}}

    fake = Fake(answer)
    return fake


def test_an_error_of_the_sandbox_is_retried_once() -> None:
    calls: list[Callable[[Fake], object]] = [
        lambda fake: recorded_calls(fake, record()),
        lambda fake: replay(fake, "", "f", []),
    ]
    for call in calls:
        once, twice = failing(1), failing(2)
        assert call(once) == ()
        assert len(once.jobs) == 2
        with pytest.raises(RuntimeError, match="lost"):
            call(twice)
        assert len(twice.jobs) == 2
    other = SandboxJob(image="python", argv=("true",))
    for fake in (Fake(lambda _: {"job_id": other.job_id}), Silent(lambda _: {})):
        with pytest.raises(RuntimeError, match="did not answer"):
            replay(fake, "", "f", [])


@pytest.mark.parametrize(
    ("ending", "how"),
    [
        ({"timed_out": True}, "timeout"), ({"oom_killed": True}, "out of memory"),
        ({"exit_code": 1, "stderr": "ImportError"}, "exit 1: ImportError"),
        ({"exit_code": None, "signal": 9}, "signal 9"),
    ],
)  # fmt: skip
def test_a_job_without_output_is_no_answer(ending: dict[str, Any], how: str) -> None:
    fake = Fake(lambda job: {"missing_outputs": job.outputs} | ending)
    with pytest.raises(NoAnswer, match=how):
        recorded_calls(fake, record())
    with pytest.raises(NoAnswer, match=how):
        replay(fake, "", "f", ["([1], {})"])
    assert len(fake.jobs) == 2


CALLS = (
    "([3, 'ab', [1, 2], {'x', 'y', 'z'}, {'k': (1, 2.5)}], {'flag': True})",
    "([5, 'cd', [], {'v', 'w'}, {}], {'flag': False})",
)


def test_inputs_start_with_the_calls_and_are_different_literals() -> None:
    inputs = make_inputs(record("def f(a):\n    return a == 777\n"), CALLS, 300)
    assert inputs[:2] == CALLS
    assert len(inputs) == len(set(inputs)) == 300
    calls = [ast.literal_eval(text) for text in inputs]
    assert any("777" in text for text in inputs)  # a constant of the code
    kinds = [[type(value) for value in (*args, *kwargs.values())] for args, kwargs in calls]
    same = sum(kind == kinds[0] for kind in kinds)
    assert 240 <= same < 300
    assert make_inputs(record(), CALLS, 1) == CALLS[:1]


def test_inputs_do_not_depend_on_the_hash_seed() -> None:
    script = (
        "from redgreen_lm.testgen.corpus.base import CorpusRecord\n"
        "from redgreen_lm.testgen.fuzz import make_inputs\n"
        f"one = CorpusRecord.model_validate_json({record().model_dump_json()!r})\n"
        f"print(make_inputs(one, {CALLS!r}, 200))\n"
    )
    found = {
        subprocess.run(
            [sys.executable, "-c", script], env={**os.environ, "PYTHONHASHSEED": seed},
            capture_output=True, text=True, check=True,
        ).stdout
        for seed in ("0", "1", "2")
    }  # fmt: skip
    assert found == {f"{make_inputs(record(), CALLS, 200)}\n"}


def test_few_possible_inputs_or_odd_values_do_not_stop_it() -> None:
    assert make_inputs(record(), ["([], {})"], 50) == ("([], {})",)
    assert make_inputs(record(), [], 50) == ()
    assert 1 < len(make_inputs(record("def f(a):\n    pass\n"), ["([True], {})"], 1_000)) < 1_000
    huge = f"([{'9' * 4_299}, 1e308, {{1, (2, 3)}}], {{}})"
    inputs = make_inputs(record("def f(a):\n    return 1e999\n"), [huge], 200)
    assert len(inputs) == 200
    assert not any("inf" in text or "nan" in text for text in inputs)


def test_a_change_leaves_the_call_as_it_is() -> None:
    call = ast.literal_eval(CALLS[0])
    before = copy.deepcopy(call)
    varier = _Varier(record(), [call])
    for _ in range(500):
        varier.call(call)
        assert call == before


def outcome(**changes: Any) -> Outcome:
    return Outcome(**row(**changes))


def three_runs(odd: dict[tuple[int, int], dict[str, Any]]) -> Fake:
    """A sandbox with odd outcomes for some candidates, by run (0 for all runs) and candidate."""
    candidates: list[str] = []

    def answer(job: SandboxJob) -> dict[str, Any]:
        if "calls.json" in job.outputs:
            return {"outputs": {"calls.json": '["([1], {})"]'}}
        inputs = json.loads(job.files["fuzz.json"])["inputs"]
        candidates.extend([] if candidates else inputs)
        run = len(fake.jobs) - 1
        rows = [
            row(source=str(run), lines=[run]) | odd.get((0, at), {}) | odd.get((run, at), {})
            for at in map(candidates.index, inputs)
        ]
        return {"outputs": {"outcomes.json": json.dumps(rows)}}

    fake = Fake(answer)
    return fake


def test_only_outcomes_that_three_runs_agree_on_are_given() -> None:
    late = {"kind": "timeout"}
    raised = {"kind": "raised", "text": "KeyError"}
    fake = three_runs({
        (1, 0): late, (1, 9): late, (2, 3): late, (3, 4): {"text": "other"},
        (0, 5): {"kind": "crashed"}, (0, 6): {"kind": "unclear"}, (0, 7): raised,
    })  # fmt: skip
    found = behaviour(fake, record())
    runs = [json.loads(job.files["fuzz.json"]) for job in fake.jobs[1:]]
    candidates = runs[0]["inputs"]
    inputs = [text for at, text in enumerate(candidates) if at not in (0, 9)][:INPUTS]
    assert [text for text, _ in found] == runs[1]["inputs"] == runs[2]["inputs"] == inputs
    given = dict(found)
    assert [at for at in range(20) if given.get(candidates[at], 0) is None] == [3, 4, 5, 6]
    assert given[candidates[7]] == outcome(**raised)
    assert given[candidates[8]] == outcome()
    assert {(one.source, one.lines) for one in given.values() if one} == {("2", (2,))}
    assert [(run["seconds"], run["max_slow"]) for run in runs] == [
        (CANDIDATE_S, CANDIDATES), (INPUT_S, INPUTS), (INPUT_S, INPUTS),
    ]  # fmt: skip
    seeds = [(job.env["PYTHONHASHSEED"], job.env["TZ"]) for job in fake.jobs[1:]]
    usual = (str(HASH_SEED), TIME_ZONE)
    assert seeds == [usual, usual, (str(OTHER_HASH_SEED), OTHER_TIME_ZONE)]


@pytest.mark.parametrize("run", [1, 2])
def test_nothing_is_given_for_a_function_that_depends_on_chance(run: int) -> None:
    found = behaviour(three_runs({(run, 3): {"text": "other"}}), record())
    assert len(found) == INPUTS
    assert {one for _, one in found} == {None}


def test_jobs_have_room_for_the_slowest_run() -> None:
    fake = three_runs({})
    behaviour(fake, record())
    assert fake.jobs[0].limits.timeout_s == 120
    for job in fake.jobs[1:]:
        run = json.loads(job.files["fuzz.json"])
        assert job.limits.timeout_s > len(run["inputs"]) * run["seconds"] + 30
        assert job.limits.cpu_s >= job.limits.timeout_s
        assert job.limits.memory_mb * 1_048_576 > fuzz_replay.MEMORY_BYTES
    assert {job.limits.output_file_bytes for job in fake.jobs} == {OUTPUT_FILE_BYTES_CEILING}
    many = writing(json.dumps([row()] * 1_000))
    assert len(replay(many, "", "f", ["([1], {})"] * 1_000)) == 1_000
    assert many.jobs[0].limits.timeout_s == TIMEOUT_S_CEILING


def test_no_behaviour_without_calls_or_quick_inputs() -> None:
    assert behaviour(writing("[]"), record()) == ()
    assert (
        behaviour(three_runs({(1, at): {"kind": "timeout"} for at in range(300)}), record()) == ()
    )


@pytest.fixture(scope="module")
def sandbox(docker: None) -> Iterator[DockerSandbox]:
    with DockerSandbox() as pool:
        yield pool


CODE = """\
import datetime
import os
import shutil

def f(what, n=0):
    if what == "hang":
        while True:
            pass
    if what == "set":
        return list({"a", "b", "c", "d", "e", "f", "g", "h"})
    if what == "date":
        return str(datetime.date.today())
    if what == "delete":
        shutil.rmtree(os.getcwd())
        shutil.rmtree(os.path.dirname(os.path.abspath(__file__)), ignore_errors=True)
        return "deleted"
    return f(what[1:], n + 1) if what else n
"""
TESTS = """\
import os
from solution import f

def test_f(tmp_path):
    os.chdir(tmp_path)
    assert f("abc") == 3
    assert f("set") and f("date") and f("abc", n=2) == 5
    f(object())

def test_not_run():
    raise SystemExit(f("delete"))

def test_hang():
    import threading
    threading.Thread(target=f, args=("hang",), daemon=True).start()
"""


def test_a_real_run(sandbox: DockerSandbox) -> None:
    one = record(CODE, TESTS)
    calls = recorded_calls(sandbox, one)
    assert calls == (
        "(['abc'], {})", "(['set'], {})", "(['date'], {})", "(['abc'], {'n': 2})",
        "(['delete'], {})", "(['hang'], {})",
    )  # fmt: skip
    found = dict(behaviour(sandbox, one))
    assert len(found) == INPUTS
    assert "(['hang'], {})" not in found
    assert found["(['abc'], {})"] == outcome(text="int:3")
    assert found["(['delete'], {})"] == outcome(text="str:'deleted'")
    assert found["(['set'], {})"] is None
    assert found["(['date'], {})"] is None
    assert sum(one is not None for one in found.values()) > INPUTS / 2
    with pytest.raises(NoAnswer, match=r"(?s)exit 1: .*No module named 'missing'"):
        replay(sandbox, "import missing\n", "f", calls)
    ended = replay(sandbox, CODE, "f", [calls[0], calls[5], calls[0]], max_slow=1)
    assert [one.kind for one in ended] == ["returned", "timeout"]
