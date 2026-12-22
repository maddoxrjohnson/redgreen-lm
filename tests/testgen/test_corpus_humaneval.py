"""The HumanEval reader, on made-up rows in HumanEval's format."""

import gzip
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from redgreen_lm.common.hashing import file_sha256
from redgreen_lm.testgen.corpus import humaneval
from redgreen_lm.testgen.corpus.download import PinnedFile
from redgreen_lm.testgen.corpus.humaneval import HUMANEVAL, load_humaneval, parse_humaneval

PROMPT = (
    "import math\n\n\ndef double(n):\n    return n + n\n\n\n"
    'def area(side):\n    """ Return the area.\n    >>> area(2)\n    4\n    """\n'
)
SOLUTION = "    return side * side\n"
TEST = (
    "\n\nMETADATA = {'author': 'x'}\n\n\ndef check(candidate):\n"
    "    assert candidate(3) == 9\n    assert candidate(1) == 1\n\n"
)


def row(number: int = 7, **changes: Any) -> str:
    """One line of a file in HumanEval's format, with some fields changed."""
    fields: dict[str, Any] = {
        "task_id": f"HumanEval/{number}",
        "prompt": PROMPT,
        "entry_point": "area",
        "canonical_solution": SOLUTION,
        "test": TEST,
    }
    return json.dumps(fields | changes) + "\n"


def test_row_becomes_a_record() -> None:
    corpus = parse_humaneval(row())
    assert corpus.skipped == {}
    (record,) = corpus.records
    assert record.model_dump(exclude={"id"}) == {
        "schema_version": 1,
        "kind": "corpus",
        "meta": {},
        "dataset": "humaneval",
        "source_id": "HumanEval/7",
        "source_split": None,
        "source_url": HUMANEVAL.url,
        "license": "MIT",
        "description": "Return the area.\n>>> area(2)\n4",
        "code": PROMPT + SOLUTION,
        "tests": "from solution import area\n\n"
        + TEST.rstrip()
        + "\n\n\ndef test_check():\n    check(area)\n",
        "entry_point": "area",
    }


def test_rows_keep_the_order_of_the_file() -> None:
    corpus = parse_humaneval(row(8) + row(6))
    assert [record.source_id for record in corpus.records] == ["HumanEval/8", "HumanEval/6"]


@pytest.mark.parametrize(
    ("line", "names"),
    [
        ("assert candidate(double(1)) == 4", "area, double"),
        ("assert candidate(math.floor(2.5)) == 4", "area, math"),
        ("double = 2; assert candidate(double) == 4", "area, double"),
        ("assert candidate(len('ab')) == 4", "area"),
    ],
)
def test_helpers_that_the_tests_use_are_imported(line: str, names: str) -> None:
    (record,) = parse_humaneval(row(test=f"def check(candidate):\n    {line}\n")).records
    assert record.tests.startswith(f"from solution import {names}\n")


def test_generated_test_passes_on_the_code_and_fails_on_a_wrong_one(tmp_path: Path) -> None:
    test = TEST.rstrip() + "\n    assert candidate(double(1)) == 4\n"
    (record,) = parse_humaneval(row(test=test)).records
    assert _summary(tmp_path / "right", record.files) == "1 passed"
    wrong = record.code.replace("side * side", "side * 3")
    assert _summary(tmp_path / "wrong", record.files | {"solution.py": wrong}) == "1 failed"


def _summary(directory: Path, files: dict[str, str]) -> str:
    """Run pytest on files in a new directory and return its counts."""
    directory.mkdir()
    for path, text in files.items():
        (directory / path).write_text(text, encoding="utf-8")
    command = [sys.executable, "-m", "pytest", "-q", "--rootdir=.", "-c", os.devnull]
    run = subprocess.run(command, cwd=directory, capture_output=True, text=True, check=False)
    return run.stdout.splitlines()[-1].partition(" in ")[0]


@pytest.mark.parametrize(
    ("body", "description"),
    [
        ("    ''' Add.\n    One:\n      More.\n    '''\n", "Add.\nOne:\n  More."),
        ("    import math\n    '''Add.'''\n    '''Not this.'''\n", "Add."),
        ("    1\n    'Add.'\n", "Add."),
    ],
)
def test_description_is_the_first_string_of_the_entry_point(body: str, description: str) -> None:
    prompt = f"def other(n):\n    'Another.'\n\ndef area(side):\n{body}"
    assert parse_humaneval(row(prompt=prompt)).records[0].description == description


@pytest.mark.filterwarnings("error")
def test_warnings_about_valid_rows_are_silent() -> None:
    text = row(canonical_solution="    return '\\.'\n", test=TEST.rstrip() + "\n    '\\.'\n")
    assert len(parse_humaneval(text).records) == 1


def test_only_a_line_feed_ends_a_row() -> None:
    line = row(canonical_solution="    return 1  # a\u2028b").replace("\\u2028", "\u2028")
    assert parse_humaneval(line).records[0].code.endswith("# a\u2028b\n")


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"task_id": "HumanEval/"}, "task_id"),
        ({"task_id": "7"}, "task_id"),
        ({"task_id": "HumanEval/7x"}, "task_id"),
        ({"task_id": "xHumanEval/7"}, "task_id"),
        ({"number": 6}, "task id HumanEval/6 is repeated"),
        ({"extra": 1}, "extra"),
        ({"canonical_solution": None}, "canonical_solution"),
        ({"prompt": "def area(side:\n"}, "was never closed"),
        ({"test": "def check(candidate)"}, "expected ':'"),
        ({"test": "METADATA = {}"}, "the tests define no function 'check'"),
        ({"test": "async " + TEST.strip().partition("\n\n\n")[2]}, "define no function 'check'"),
        ({"test": TEST + "def area(side): 0"}, "the tests do not use 'area' of the code"),
        ({"entry_point": "missing"}, "the tests do not use 'missing' of the code"),
        ({"entry_point": "double"}, "no function 'double' with a description"),
        ({"entry_point": "math"}, "no function 'math' with a description"),
        ({"prompt": "class A:\n  def area(self): 'Add.'\ndef area(side):\n"}, "with a description"),
    ],
)
def test_row_of_another_shape_is_refused(changes: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=f"(?s)^HumanEval line 2: .*({message})"):
        parse_humaneval(row(6) + row(**changes) + row(8))


@pytest.mark.parametrize("text", ["", "\n", row() + "\n"])
def test_blank_line_is_refused(text: str) -> None:
    with pytest.raises(ValueError, match=r"^HumanEval line [12]: "):
        parse_humaneval(text)


def test_load_reads_only_the_pinned_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    text = row(canonical_solution="    return 1  # caf\u00e9").replace("\\u00e9", "\u00e9")
    path = tmp_path / "HumanEval.jsonl.gz"
    path.write_bytes(gzip.compress(text.encode()))
    with pytest.raises(ValueError, match="is not https://raw"):
        load_humaneval(tmp_path)
    monkeypatch.setattr(humaneval, "HUMANEVAL", PinnedFile(HUMANEVAL.url, file_sha256(path)))
    assert load_humaneval(str(tmp_path)) == parse_humaneval(text)
    assert load_humaneval(tmp_path).records[0].code.endswith("# caf\u00e9\n")
