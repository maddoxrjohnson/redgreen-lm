"""The BigCodeBench reader, on made-up rows in BigCodeBench's format."""

import gzip
import json
import os
import runpy
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from redgreen_lm.common.hashing import file_sha256
from redgreen_lm.testgen.corpus import bigcodebench
from redgreen_lm.testgen.corpus.bigcodebench import (
    BIGCODEBENCH,
    load_bigcodebench,
    parse_bigcodebench,
)
from redgreen_lm.testgen.corpus.download import PinnedFile

PROMPT = 'import os\nLIMIT = 3\n\ndef task_func(n):\n    """Add the limit.\n    """\n'
SOLUTION = "    return n + LIMIT"
TEST = (
    "import unittest\nclass TestCases(unittest.TestCase):\n    def test_one(self):\n"
    "        self.assertEqual(task_func(1), 4)"
)


def row(number: int = 7, **changes: Any) -> str:
    """One line of a file in BigCodeBench's format, with some fields changed."""
    fields: dict[str, Any] = {
        "task_id": f"BigCodeBench/{number}",
        "complete_prompt": PROMPT,
        "instruct_prompt": "Add the limit.",
        "canonical_solution": SOLUTION,
        "code_prompt": "import os\nLIMIT = 3\ndef task_func(n):\n",
        "test": TEST,
        "entry_point": "task_func",
        "doc_struct": json.dumps({"description": ["Add the", "limit."], "notes": []}),
        "libs": "['os']",
    }
    return json.dumps(fields | changes) + "\n"


def imports(**changes: Any) -> str:
    """The line that is put before the tests of a row with some fields changed."""
    (record,) = parse_bigcodebench(row(**changes)).records
    return record.tests.partition("\n")[0]


def test_row_becomes_a_record() -> None:
    corpus = parse_bigcodebench(row())
    assert corpus.skipped == {}
    (record,) = corpus.records
    assert record.model_dump(exclude={"id"}) == {
        "schema_version": 1,
        "kind": "corpus",
        "meta": {},
        "dataset": "bigcodebench",
        "source_id": "BigCodeBench/7",
        "source_split": None,
        "source_url": BIGCODEBENCH.url,
        "license": "Apache-2.0",
        "description": "Add the\nlimit.",
        "code": PROMPT + SOLUTION + "\n",
        "tests": "from solution import task_func\n\n" + TEST + "\n",
        "entry_point": "task_func",
    }


@pytest.mark.parametrize(
    ("before", "used", "names"),
    [
        ("", "os.sep, LIMIT", "LIMIT, os, task_func"),
        ("import os\nLIMIT = 4\n", "os.sep, LIMIT", "task_func"),
        ("from os import path as os\n", "os.sep, LIMIT", "LIMIT, task_func"),
        ("def LIMIT(): 0\nclass os: 0\n", "os, LIMIT", "task_func"),
        ("HELP = 1\n", "HELP, len, unknown", "task_func"),
    ],
)
def test_only_names_that_the_tests_lack_are_imported(before: str, used: str, names: str) -> None:
    assert imports(test=f"{before}{TEST}\n        print({used})") == f"from solution import {names}"


@pytest.mark.parametrize(
    ("line", "names"),
    [("SIZE: int = 3", "SIZE, task_func"), ("SIZE: int", "task_func")],
)
def test_annotated_constant_is_imported_if_it_has_a_value(line: str, names: str) -> None:
    code = f"{line}\n{PROMPT}"
    assert imports(complete_prompt=code, test=f"{TEST}\n        print(SIZE)") == (
        f"from solution import {names}"
    )


def test_name_bound_inside_a_test_is_still_imported() -> None:
    test = TEST + "\n    def test_two(self):\n        import os\n        print(os.sep)"
    assert imports(test=test) == "from solution import os, task_func"


def test_generated_tests_pass_on_the_code_and_fail_on_a_wrong_one(tmp_path: Path) -> None:
    test = TEST + "\n    def test_two(self):\n        self.assertEqual(task_func(0), LIMIT)"
    (record,) = parse_bigcodebench(row(test=test)).records
    assert _summary(tmp_path / "right", record.files) == "2 passed"
    wrong = record.code.replace("n + LIMIT", "3 - n")
    assert _summary(tmp_path / "wrong", record.files | {"solution.py": wrong}) == (
        "1 failed, 1 passed"
    )


def _summary(directory: Path, files: dict[str, str]) -> str:
    """Run pytest on files in a new directory and return its counts."""
    directory.mkdir()
    for path, text in files.items():
        (directory / path).write_text(text, encoding="utf-8")
    command = [sys.executable, "-m", "pytest", "-q", "--rootdir=.", "-c", os.devnull]
    run = subprocess.run(command, cwd=directory, capture_output=True, text=True, check=False)
    return run.stdout.splitlines()[-1].partition(" in ")[0]


@pytest.mark.parametrize(
    ("field", "text", "reason"),
    [
        ("complete_prompt", "import numpy as np\n" + PROMPT, "needs numpy"),
        ("complete_prompt", "from pandas.core import frame\n" + PROMPT, "needs pandas"),
        ("canonical_solution", "    import yaml, os.path, attr\n    return n", "needs attr, yaml"),
        ("test", TEST + "\n        from scipy import stats", "needs scipy"),
        ("test", "from . import helpers\n" + TEST, "needs ."),
        ("test", "from .json import loads\n" + TEST, "needs ."),
    ],
)
def test_row_that_needs_another_package_is_skipped(field: str, text: str, reason: str) -> None:
    corpus = parse_bigcodebench(row(6) + row(7, **{field: text}) + row(8))
    assert [record.source_id for record in corpus.records] == ["BigCodeBench/6", "BigCodeBench/8"]
    assert corpus.skipped == {"BigCodeBench/7": reason}


def test_missing_packages_of_code_and_tests_are_listed_together() -> None:
    text = row(complete_prompt="import pandas\n" + PROMPT, test="import numpy\n" + TEST)
    assert parse_bigcodebench(text).skipped == {"BigCodeBench/7": "needs numpy, pandas"}


@pytest.mark.parametrize("module", ["cgi", "os.path", "unittest.mock"])
def test_standard_library_is_that_of_the_sandbox(module: str) -> None:
    corpus = parse_bigcodebench(row(complete_prompt=f"import {module}\n" + PROMPT))
    assert len(corpus.records) == 1


def test_cgi_is_allowed_on_a_python_without_it(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "stdlib_module_names", sys.stdlib_module_names - {"cgi"})
    names = runpy.run_path(str(bigcodebench.__file__))["STANDARD_LIBRARY"]
    assert names - sys.stdlib_module_names == {"cgi"}


@pytest.mark.filterwarnings("error")
def test_warnings_about_valid_rows_are_silent() -> None:
    text = row(canonical_solution="    return n or '\\.'", test=TEST + "\n        print('\\.')")
    assert len(parse_bigcodebench(text).records) == 1


def test_only_a_line_feed_ends_a_row() -> None:
    line = row(canonical_solution=SOLUTION + "  # a\u2028b").replace("\\u2028", "\u2028")
    assert parse_bigcodebench(line).records[0].code.endswith("# a\u2028b\n")


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"task_id": "BigCodeBench/"}, "task_id"),
        ({"task_id": "7"}, "task_id"),
        ({"task_id": "BigCodeBench/7x"}, "task_id"),
        ({"task_id": "xBigCodeBench/7"}, "task_id"),
        ({"task_id": 7}, "task_id"),
        ({"number": 6}, "task id BigCodeBench/6 is repeated"),
        ({"complete_prompt": "def task_func(n:\n"}, "was never closed"),
        ({"test": "import"}, "Expected one or more names|invalid syntax"),
        ({"test": "import unittest"}, "the tests do not use 'task_func' of the code"),
        ({"test": "def task_func(n): 0\n" + TEST}, "the tests do not use 'task_func' of the code"),
        ({"entry_point": "missing"}, "the tests do not use 'missing' of the code"),
        ({"entry_point": "LIMIT", "test": "print(LIMIT)"}, "no top-level function 'LIMIT'"),
        ({"doc_struct": "{}"}, "description"),
        ({"doc_struct": json.dumps({"description": "Add."})}, "description"),
        ({"doc_struct": "Add."}, "doc_struct"),
        ({"canonical_solution": None}, "canonical_solution"),
    ],
)
def test_row_of_another_shape_is_refused(changes: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=f"(?s)^BigCodeBench line 2: .*({message})"):
        parse_bigcodebench(row(6) + row(**changes) + row(8))


@pytest.mark.parametrize("text", ["", "\n", row() + "\n"])
def test_blank_line_is_refused(text: str) -> None:
    with pytest.raises(ValueError, match=r"^BigCodeBench line [12]: "):
        parse_bigcodebench(text)


def test_load_reads_only_the_pinned_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    text = row(canonical_solution=SOLUTION + "  # caf\u00e9").replace("\\u00e9", "\u00e9")
    path = tmp_path / "BigCodeBench.jsonl.gz"
    path.write_bytes(gzip.compress(text.encode()))
    with pytest.raises(ValueError, match="is not https://github"):
        load_bigcodebench(tmp_path)
    pinned = PinnedFile(BIGCODEBENCH.url, file_sha256(path))
    monkeypatch.setattr(bigcodebench, "BIGCODEBENCH", pinned)
    assert load_bigcodebench(str(tmp_path)) == parse_bigcodebench(text)
    assert load_bigcodebench(tmp_path).records[0].code.endswith("# caf\u00e9\n")
