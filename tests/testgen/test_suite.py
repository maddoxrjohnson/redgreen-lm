"""Taking single tests out of a pytest file and reading which of them kill a mutant."""

from collections.abc import Iterator
from itertools import combinations
from typing import Any

import pytest

from redgreen_lm.common.hashing import content_id
from redgreen_lm.common.records import OUTPUT_TAIL_CHARS, MutantRunRecord
from redgreen_lm.mutation.runner import Target, mutant_status, run_baseline, run_mutants
from redgreen_lm.sandbox.pool import DockerSandbox
from redgreen_lm.testgen.corpus.base import CODE_PATH, TESTS_PATH
from redgreen_lm.testgen.suite import (
    VERBOSE_ARGV,
    drop_unused_imports,
    keep_tests,
    kills,
    list_tests,
    rename_tests,
)

ID = content_id({"task": 1})

HEAD = """\
import unittest
from solution import half
# about the helper
def helper():
    return 1

"""
FIRST = """\
# about the first test
@unittest.skipIf(False, "no")
# still about it
def test_first():
    assert half(2) == 1  # one

"""
CLASS = """\
class Cases(unittest.TestCase):
    '''Tests of half.'''
    # about setUp
    def setUp(self):
        self.two = 2
"""
EMPTY = """\

    # about empty

    # more about it
    def test_empty(self):
        text = '''
# not a comment
'''
        self.assertEqual(text, text)
"""
ASYNC = """\
    async def test_async(self):
        pass
"""
TAIL = """\

class TestPlain:
    def test_first(self): pass

class Other:
    def test_hidden(self): pass

if __name__ == "__main__":
    unittest.main()
"""
SOURCE = HEAD + FIRST + CLASS + EMPTY + ASYNC + TAIL
NAMES = ("test_first", "Cases::test_empty", "Cases::test_async", "TestPlain::test_first")


def test_tests_are_listed_as_pytest_names_them() -> None:
    assert list_tests(SOURCE) == NAMES
    assert list_tests("def test_a(): pass\ndef test_b(): pass\ndef test_a(): pass\n") == (
        "test_a",
        "test_b",
    )
    assert list_tests("def testing(): pass\ndef a_test(): pass\nx = 1\n") == ("testing",)


@pytest.mark.parametrize("base", ["TestCase", "unittest.TestCase", "IsolatedAsyncioTestCase"])
def test_a_class_has_tests_by_its_name_or_its_base(base: str) -> None:
    assert list_tests(f"class A({base}):\n    def test_a(self): pass\n") == ("A::test_a",)
    assert list_tests(f"class A(B, {base}):\n    def test_a(self): pass\n") == ("A::test_a",)
    for other in ("A(B)", "Table(B)", "MyTest(B)", "tests(B)", f"A({base}Mixin)"):
        assert list_tests(f"class {other}:\n    def test_a(self): pass\n") == ()


@pytest.mark.parametrize(
    ("names", "kept"),
    [
        (NAMES, SOURCE),
        (NAMES[1:], HEAD.rstrip("\n") + "\n\n" + CLASS + EMPTY + ASYNC + TAIL),
        ((NAMES[0], *NAMES[2:]), HEAD + FIRST + CLASS + ASYNC + TAIL),
        ((*NAMES[:2], NAMES[3]), HEAD + FIRST + CLASS + EMPTY + TAIL),
        ((NAMES[0], NAMES[3]), HEAD + FIRST.rstrip("\n") + "\n" + TAIL),
        (NAMES[:3], SOURCE.replace("\nclass TestPlain:\n    def test_first(self): pass\n", "")),
    ],
)
def test_the_other_tests_are_cut_out(names: tuple[str, ...], kept: str) -> None:
    assert keep_tests(SOURCE, names) == kept


def test_every_choice_leaves_a_file_with_just_those_tests() -> None:
    for size in range(len(NAMES) + 1):
        for names in combinations(NAMES, size):
            assert list_tests(keep_tests(SOURCE, names)) == names


def test_repeated_names_go_together() -> None:
    source = "def test_a(): pass\ndef test_b(): pass\ndef test_a(): pass\n"
    assert keep_tests(source, ["test_a"]) == source.replace("def test_b(): pass\n", "")
    assert keep_tests(source, ["test_b"]) == "def test_b(): pass\n"


def test_a_test_at_the_start_or_end_of_a_file() -> None:
    source = "# first\ndef test_a(): pass\n# second\ndef test_b(): pass"
    assert keep_tests(source, ["test_b"]) == "# second\ndef test_b(): pass"
    assert keep_tests(source, ["test_a"]) == "# first\ndef test_a(): pass"
    assert keep_tests(source, []) == ""


def test_comments_at_the_end_of_a_body_go_with_it() -> None:
    first = "def test_a():\n    pass\n\n    # assert f(1) == 2\n  # and\n"
    second = "\n# about b\ndef test_b(): pass\n"
    assert keep_tests(first + second, ["test_b"]) == second
    assert keep_tests(first + second, ["test_a"]) == "def test_a():\n    pass\n"


def test_comments_at_the_end_of_a_method_go_with_it() -> None:
    method = "    def test_a(self):\n        pass\n        # one\n"
    other = "    # two\n    def test_b(self): pass\n"
    source = "class TestA:\n" + method + other + "# three\n"
    assert keep_tests(source, ["TestA::test_b"]) == "class TestA:\n" + other + "# three\n"
    assert keep_tests("class TestA:\n" + method + "    # two\n# three\n", []) == "# three\n"


@pytest.mark.parametrize(
    "above", ["x = '''\n# text '''\n", "x = 1 \\\n\n", "@(\n    unittest.skip)\n"]
)
def test_a_file_that_cutting_lines_would_break_is_refused(above: str) -> None:
    source = f"def test_a(): pass\n{above}def test_b(): pass\ndef test_c(): pass\n"
    assert keep_tests(source, ["test_b", "test_c"]) == source.split("\n", 1)[1]
    with pytest.raises(ValueError, match="cannot cut tests"):
        keep_tests(source, ["test_a", "test_c"])


def test_unknown_names_are_refused() -> None:
    with pytest.raises(ValueError, match="no such tests: helper, test_x"):
        keep_tests(SOURCE, ["test_x", "test_first", "helper"])


@pytest.mark.parametrize(
    ("line", "left"),
    [
        ("import os", ""),
        ("import os  # for the files", ""),
        ("import used", None),
        ("import used  # why", None),
        ("from a import (\n    used,\n)", None),
        ("import used.inner", None),
        ("import os\nimport re", ""),
        ("import os\nimport used\nimport re, sys", "import used\n"),
        ("import other.used", ""),
        ("import os as used", None),
        ("import used as os", ""),
        ("import os, used, re", "import used\n"),
        ("from a.b import c", ""),
        ("from . import (  # both\n    c as used,\n    used as c,\n)", "from . import c as used\n"),
        ("from a import *", None),
        ("from __future__ import annotations", None),
        ("import os; import used", None),
        ("import used; from a import (\n    b)", None),
        ("from a import (\n    b); import used", None),
        ("x = 1; import os", None),
        ("if True:\n    import os", None),
        ("import written", ""),
    ],
)
def test_unused_imports_are_dropped(line: str, left: str | None) -> None:
    rest = "# about it\n\ndef test_a():\n    written = used.f('os')\n"
    expected = f"{line}\n" if left is None else left
    assert drop_unused_imports(f"{line}\n{rest}") == expected + rest


def test_tests_get_new_names() -> None:
    names = {"test_first": "test_2", "Cases::test_async": "Cases::test_empty_text"}
    text = SOURCE.replace("def test_first():", "def test_2():")
    text = text.replace("def test_async(", "def test_empty_text(")
    assert rename_tests(SOURCE, names) == text
    assert rename_tests(SOURCE, {}) == SOURCE
    # Two names can change places, and all definitions of a name change.
    source = "def test_a(): pass\ndef test_b(): test_a\ndef test_a(): pass\n"
    assert rename_tests(source, {"test_a": "test_b", "test_b": "test_a"}) == (
        "def test_b(): pass\ndef test_a(): test_a\ndef test_b(): pass\n"
    )
    assert rename_tests("def   test_a(): 'def f'\n", {"test_a": "test_b"}) == (
        "def   test_b(): 'def f'\n"
    )


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("test_other", "test_x"),
        ("helper", "test_x"),
        ("test_first", "first"),
        ("test_first", "Cases::test_x"),
        ("Cases::test_empty", "test_x"),
        ("Cases::test_empty", "Cases::test_async"),
    ],
)
def test_names_that_do_not_fit_are_refused(old: str, new: str) -> None:
    with pytest.raises(ValueError, match="cannot rename"):
        rename_tests(SOURCE, {old: new})


def test_a_name_that_is_not_beside_its_def_is_refused() -> None:
    with pytest.raises(ValueError, match="cannot rename"):
        rename_tests("def \\\n  test_a(): pass\n", {"test_a": "test_b"})


@pytest.mark.filterwarnings("error")
def test_odd_escapes_give_no_warning() -> None:
    source = "import os\ndef test_a(): '\\.'\ndef test_b(): pass\n"
    assert drop_unused_imports(keep_tests(source, ["test_a"])) == "def test_a(): '\\.'\n"


def run_record(status: str | None, *lines: str) -> MutantRunRecord:
    """The record of a mutant whose run ended with these lines of output, or that did not run."""
    fields: dict[str, Any] = {
        "task_id": ID, "input_id": ID, "path": CODE_PATH, "operator": "o", "start_line": 1,
        "start_column": 1, "end_line": 1, "end_column": 2, "original": "a", "replacement": "b",
        "verdict": "equivalent",
    }  # fmt: skip
    if status:
        fields |= {"verdict": "distinct", "status": status, "duration_ms": 1.0, "job_id": ID}
    return MutantRunRecord(**fields, output_tail="\n".join(lines))


def line(name: str, outcome: str = "") -> str:
    """A line of pytest's verbose output."""
    return f"{TESTS_PATH}::{name} {outcome}" + (f"{'[ 50%]':>20}" if outcome else "")


def test_failed_tests_kill_and_passed_ones_do_not() -> None:
    run = run_record(
        "killed",
        "collected 5 items",
        "",
        line("test_a", "PASSED"),
        line("C::test_b", "FAILED"),
        line("test_c", "ERROR"),
        line("test_d", "SKIPPED (why)"),
        line("test_e", "XFAIL"),
        "",
        "= 2 failed, 1 passed =",
    )
    assert kills(run) == {"test_a": False, "C::test_b": True, "test_c": True}


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        ("timeout", {"test_a": False, "test_b": True}),
        ("runtime_error", {"test_a": False, "test_b": True}),
        ("killed", {"test_a": False}),
        ("survived", {"test_a": False}),
        ("error", {"test_a": False}),
    ],
)
def test_the_last_test_without_an_outcome_hung_or_crashed(
    status: str, expected: dict[str, bool]
) -> None:
    assert kills(run_record(status, line("test_a", "PASSED"), line("test_b"))) == expected


@pytest.mark.parametrize("status", ["timeout", "runtime_error"])
def test_a_hang_or_crash_after_the_last_test_can_be_the_doing_of_any(status: str) -> None:
    run = run_record(status, line("test_a", "PASSED"), line("test_b", "FAILED"))
    assert kills(run) == {"test_b": True}


@pytest.mark.parametrize(
    "last", ["PASSED", "FAILED", "SKIPPED", "SKIPPED (not [1%] now)", "XFAIL (why)", "XPASS"]
)
def test_an_error_in_a_teardown_can_be_the_doing_of_any_test_before_it(last: str) -> None:
    run = run_record(
        "killed",
        line("C::test_a", "PASSED"),
        line("C::test_b", "FAILED"),
        line("C::test_c", last),
        line("C::test_c", "ERROR"),
        line("test_d", "PASSED"),
    )
    failed = {"C::test_c": True} if last == "FAILED" else {}
    assert kills(run) == {"C::test_b": True, "test_d": False} | failed


def test_an_error_in_a_setup_says_nothing_about_the_tests_before_it() -> None:
    run = run_record("killed", line("test_a", "PASSED"), line("test_b", "ERROR"))
    assert kills(run) == {"test_a": False, "test_b": True}


@pytest.mark.parametrize("outcome", ["PASSED", "FAILED"])
def test_a_failed_subtest_kills(outcome: str) -> None:
    lines = [line("test_a", "PASSED"), line("test_b"), line("test_b"), line("test_b", outcome)]
    assert kills(run_record("killed", *lines)) == {"test_a": False, "test_b": True}


@pytest.mark.parametrize("printed", ["ERROR: no such file", "FAILED", "PASSED [50]", "text"])
def test_what_the_code_prints_is_not_an_outcome(printed: str) -> None:
    run = run_record("killed", line("test_a") + printed, "PASSED [ 50%]", line("test_b", "FAILED"))
    assert kills(run) == {"test_b": True}


def test_an_earlier_test_without_an_outcome_is_left_out() -> None:
    run = run_record("timeout", line("test_a"), line("test_b", "PASSED"), line("test_c"))
    assert kills(run) == {"test_b": False, "test_c": True}


def test_lines_that_are_cut_off_or_of_other_files_are_left_out() -> None:
    cut = line("C::test_a", "FAILED")[5:]
    other = line("test_b", "FAILED").replace(TESTS_PATH, "test_other.py")
    assert kills(run_record("killed", cut, other, line("test_c", "FAILED"))) == {"test_c": True}
    assert kills(run_record("runtime_error", "ERROR test_solution.py")) == {}


def test_a_mutant_that_did_not_run_tells_nothing() -> None:
    assert kills(run_record(None)) == {}


CODE = """\
def last_digit(n):
    while n > 9:
        n = n - 10
    return n
"""
TESTS = """\
import unittest
from solution import last_digit

def test_small():
    assert last_digit(3) == 3

class Cases(unittest.TestCase):
    def test_large(self):
        self.assertEqual(last_digit(25), 5)

    def test_zero(self):
        self.assertEqual(last_digit(0), 0)
"""


@pytest.fixture(scope="module")
def sandbox(docker: None) -> Iterator[DockerSandbox]:
    with DockerSandbox() as pool:
        yield pool


def test_real_output(sandbox: DockerSandbox) -> None:
    target = Target(ID, ID, {CODE_PATH: CODE, TESTS_PATH: TESTS}, CODE_PATH, VERBOSE_ARGV)
    baseline = run_baseline(sandbox, target)
    assert baseline.passed, baseline.result.stdout + baseline.result.stderr
    runs = run_mutants(sandbox, target, baseline, operators=["arithmetic", "changed_return"])
    found = {(run.original, run.replacement, run.status): kills(run) for run in runs}
    assert found == {
        ("-", "+", "timeout"): {"test_small": False, "Cases::test_large": True},
        ("n", "None", "killed"): dict.fromkeys(list_tests(TESTS), True),
    }


ODD = """\
import sys
import unittest
import warnings

class TestTornDown(unittest.TestCase):
    @classmethod
    def tearDownClass(cls):
        raise ValueError

    def test_a(self): pass
    @unittest.skip("not now")
    def test_b(self): pass

class TestSubtests(unittest.TestCase):
    def test_c(self):
        for i in range(3):
            with self.subTest(i=i):
                self.assertEqual(i, 1)

    def test_d(self):
        for i in range(3):
            with self.subTest(i=i):
                self.assertEqual(i, i)

def test_loud():
    raise ValueError("long\\n" * 2000)

def test_warning():
    warnings.warn("long\\n" * 2000)

def test_printing():
    print("ERROR: text", file=sys.__stdout__)

def test_last(): pass
"""


def real_run(sandbox: DockerSandbox, tests: str) -> MutantRunRecord:
    """The record of a real run of some tests, as if the code were a mutant."""
    files = {CODE_PATH: CODE, TESTS_PATH: tests}
    result = run_baseline(sandbox, Target(ID, ID, files, CODE_PATH, VERBOSE_ARGV)).result
    output = result.stdout + result.stderr
    return run_record(mutant_status(result), output[-OUTPUT_TAIL_CHARS:])


def test_real_output_of_odd_tests(sandbox: DockerSandbox) -> None:
    run = real_run(sandbox, ODD)
    assert run.status == "killed"
    # test_a could be what broke the teardown, and what test_printing writes ends up between its
    # name and its outcome. So nothing is known about them.
    assert kills(run) == {
        "TestSubtests::test_c": True,
        "TestSubtests::test_d": False,
        "test_loud": True,
        "test_warning": False,
        "test_last": False,
    }


def test_real_output_of_a_crash(sandbox: DockerSandbox) -> None:
    run = real_run(sandbox, "import os\ndef test_a(): pass\ndef test_b(): os.abort()\n")
    assert run.status == "runtime_error"
    assert kills(run) == {"test_a": False, "test_b": True}
