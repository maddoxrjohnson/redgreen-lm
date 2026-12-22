"""The MBPP reader, on made-up rows in MBPP's format."""

import json
from pathlib import Path
from typing import Any

import pytest

from redgreen_lm.common.hashing import file_sha256
from redgreen_lm.testgen.corpus import mbpp
from redgreen_lm.testgen.corpus.download import PinnedFile
from redgreen_lm.testgen.corpus.mbpp import MBPP, load_mbpp, parse_mbpp


def row(**changes: Any) -> str:
    """One line of a file in MBPP's format, with some fields changed."""
    fields: dict[str, Any] = {
        "text": "Write a function to double a number.",
        "code": "def double(n):\r\n  return n * 2 ",
        "task_id": 601,
        "test_setup_code": "",
        "test_list": ["assert double(1) == 2", "assert double(0) == 0 "],
        "challenge_test_list": [],
    }
    return json.dumps(fields | changes) + "\n"


def test_row_becomes_a_record() -> None:
    corpus = parse_mbpp(row())
    assert corpus.skipped == {}
    (record,) = corpus.records
    assert record.model_dump(exclude={"id"}) == {
        "schema_version": 1,
        "kind": "corpus",
        "meta": {},
        "dataset": "mbpp",
        "source_id": "601",
        "source_split": "train",
        "source_url": MBPP.url,
        "license": "CC-BY-4.0",
        "description": "Write a function to double a number.",
        "code": "def double(n):\n  return n * 2\n",
        "tests": (
            "from solution import double\n"
            "\n\ndef test_1():\n    assert double(1) == 2\n"
            "\n\ndef test_2():\n    assert double(0) == 0\n"
        ),
        "entry_point": "double",
    }


def test_challenge_tests_follow_and_repeated_asserts_are_dropped() -> None:
    first, second, third = (f"assert double({n}) == {2 * n}" for n in (1, 2, 3))
    text = row(test_list=[first, second, f" {first} "], challenge_test_list=[third, second])
    tests = parse_mbpp(text).records[0].tests
    assert [line.strip() for line in tests.splitlines() if "assert" in line] == [
        first, second, third,
    ]  # fmt: skip
    assert [line for line in tests.splitlines() if line.startswith("def")] == [
        "def test_1():", "def test_2():", "def test_3():",
    ]  # fmt: skip


def test_setup_code_runs_after_the_imports() -> None:
    code = "import sys\r\nfrom math import pi as PI\r\nLIMIT = 3\r\nclass Box:\r\n  size = 1\r\n"
    code += "def _size(box):\r\n  return box.size + LIMIT\r"
    record = parse_mbpp(
        row(
            code=code,
            test_setup_code="box = Box() \r\nbox.size = 2",
            test_list=["assert _size(box) == 5 < sys.maxsize", "assert _size(box) > PI"],
        )
    ).records[0]
    assert record.entry_point == "_size"
    assert record.tests.startswith(
        "from solution import Box, PI, _size, sys\n"
        "\nbox = Box() \nbox.size = 2\n"
        "\n\ndef test_1():\n"
    )


@pytest.mark.parametrize(
    ("code", "test", "imports"),
    [
        ("LIMIT = len('abc')", "assert double(len([1])) == 2", "double"),
        ("SQUARES = [i * i for i in range(3)]", "assert [double(i) for i in (1, 2)]", "double"),
        ("LOW, (HIGH, *REST) = 1, (2, 3)", "assert double(LOW) + HIGH > REST[0]",
         "HIGH, LOW, REST, double"),
        ("\"Doc.\"\nif True:\n  double = 1", "assert double(1) == 2", "double"),
        ("import os.path", "assert double(1) < len(os.sep) + 9", "double, os"),
        ("LOW = HIGH = 1", "assert double(LOW) > HIGH", "HIGH, LOW, double"),
        ("SEEN = {}\nSEEN[len('a')] = 1", "assert double(len([1])) not in SEEN", "SEEN, double"),
    ],
)  # fmt: skip
def test_only_names_that_the_code_defines_are_imported(code: str, test: str, imports: str) -> None:
    code += "\ndef double(n):\n  return n * 2"
    record = parse_mbpp(row(code=code, test_list=[test])).records[0]
    assert record.tests.partition("\n")[0] == f"from solution import {imports}"


def test_names_used_only_by_a_challenge_test_are_imported() -> None:
    code = "BIG = 9\ndef double(n):\n  return n * 2"
    record = parse_mbpp(row(code=code, challenge_test_list=["assert double(BIG) == 18"])).records[0]
    assert record.tests.startswith("from solution import BIG, double\n")


@pytest.mark.filterwarnings("error")
def test_warnings_about_valid_rows_are_silent() -> None:
    code = "def double(n):\n  return n * 2 or '\\.'"
    assert parse_mbpp(row(code=code, test_list=["assert double(0) == '\\.'"])).skipped == {}


def test_generated_tests_pass_on_the_code_and_fail_on_a_wrong_one() -> None:
    code = "class Box:\r\n  pass\rdef sum(box, items):\r\n  return box.start + len(items)"
    tests = ["assert sum(box, [1,\n2]) == 12", "assert sum(box, []) == 10"]
    text = row(code=code, test_setup_code="box = Box()\r\nbox.start = 10", test_list=tests)
    record = parse_mbpp(text).records[0]
    assert _failing(record.files) == []
    wrong = record.code.replace("len(items)", "0")
    assert _failing(record.files | {"solution.py": wrong}) == ["test_1"]


def _failing(files: dict[str, str]) -> list[str]:
    """Run the tests of a record's files in this process and return the names that fail."""
    solution: dict[str, Any] = {}
    exec(files["solution.py"], solution)
    imports, _, rest = files["test_solution.py"].partition("\n")
    names = imports.removeprefix("from solution import ").split(", ")
    module = {name: solution[name] for name in names}
    exec(rest, module)
    failing = []
    for name in [name for name in module if name.startswith("test_")]:
        try:
            module[name]()
        except AssertionError:
            failing.append(name)
    return failing


@pytest.mark.parametrize(
    ("task_id", "split"),
    [(1, "prompt"), (10, "prompt"), (11, "test"), (510, "test"), (511, "validation"),
     (600, "validation"), (601, "train"), (974, "train")],
)  # fmt: skip
def test_splits_are_those_of_the_dataset(task_id: int, split: str) -> None:
    assert parse_mbpp(row(task_id=task_id)).records[0].source_split == split


def test_function_that_looks_like_a_test_is_skipped() -> None:
    odd = row(
        task_id=19,
        code="def test_double(n):\n  return n * 2",
        test_list=["assert test_double(1) == 2"],
    )
    corpus = parse_mbpp(row() + odd + row(task_id=602))
    assert [record.source_id for record in corpus.records] == ["601", "602"]
    assert corpus.skipped == {"19": "pytest might collect test_double as a test"}


@pytest.mark.parametrize(
    ("code", "test", "name"),
    [
        ("def testify(n): 0", "assert testify(1)", "testify"),
        ("class TestBox: 0\ndef double(n): 0", "assert double(TestBox)", "TestBox"),
        ("from unittest import TestCase as TestBase\ndef double(n): 0",
         "assert double(TestBase)", "TestBase"),
    ],
)  # fmt: skip
def test_any_import_that_looks_like_a_test_is_skipped(code: str, test: str, name: str) -> None:
    corpus = parse_mbpp(row(code=code, test_list=[test]))
    assert corpus.records == ()
    assert corpus.skipped == {"601": f"pytest might collect {name} as a test"}


def test_only_a_line_feed_ends_a_row() -> None:
    line = row(text="a\u2028b").replace("\\u2028", "\u2028")
    assert parse_mbpp(line).records[0].description == "a\u2028b"


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"task_id": 975}, "task_id"),
        ({"task_id": 0}, "task_id"),
        ({"code": "def double(n:"}, "was never closed"),
        ({"test_list": ["assert double(1) =="]}, "invalid syntax"),
        ({"test_list": ["double(1)"]}, "is not one assert"),
        ({"test_list": ["assert double(1)\nassert double(2)"]}, "is not one assert"),
        ({"challenge_test_list": ["double(1)"]}, "is not one assert"),
        ({"test_list": ["assert double(1)", "assert True"]}, "the same one function"),
        ({"test_list": [], "test_setup_code": "y = double(1)"}, "the same one function"),
        ({"code": "def double(n): 0\ndef half(n): 0",
          "test_list": ["assert double(1)", "assert half(1)"]}, "the same one function"),
        ({"code": "def double(n): 0\ndef half(n): 0", "test_list": ["assert double(half(2))"]},
         "the same one function"),
        ({"code": "class double:\n  pass"}, "the same one function"),
        ({"task_id": 600}, "task id 600 is repeated"),
        ({"task_id": "601"}, "task_id"),
        ({"text": None}, "text"),
        ({"extra": 1}, "extra"),
    ],
)  # fmt: skip
def test_row_of_another_shape_is_refused(changes: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=f"(?s)^MBPP line 2: .*{message}"):
        parse_mbpp(row(task_id=600) + row(**changes) + row(task_id=602))


@pytest.mark.parametrize("text", ["", "\n", row() + "\n"])
def test_blank_line_is_refused(text: str) -> None:
    with pytest.raises(ValueError, match=r"^MBPP line [12]: "):
        parse_mbpp(text)


def test_load_reads_only_the_pinned_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    text = row(text="caf\u00e9").replace("\\u00e9", "\u00e9")
    (tmp_path / "mbpp.jsonl").write_bytes(text.encode())
    with pytest.raises(ValueError, match="is not https://raw"):
        load_mbpp(tmp_path)
    monkeypatch.setattr(mbpp, "MBPP", PinnedFile(MBPP.url, file_sha256(tmp_path / "mbpp.jsonl")))
    assert load_mbpp(str(tmp_path)) == parse_mbpp(text)
    assert load_mbpp(tmp_path).records[0].description == "caf\u00e9"
