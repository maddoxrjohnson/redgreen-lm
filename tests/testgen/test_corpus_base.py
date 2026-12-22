"""Corpus records and the corpus a reader returns."""

from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from redgreen_lm.common.jsonl import read_records, write_records
from redgreen_lm.testgen.corpus.base import Corpus, CorpusRecord


def record(**changes: Any) -> CorpusRecord:
    """A small valid record with some fields changed."""
    fields: dict[str, Any] = {
        "dataset": "made-up", "source_id": "7", "source_url": "https://example.com/d.jsonl",
        "license": "MIT", "description": "Add one.", "entry_point": "inc",
        "code": "def inc(n):\n    return n + 1\n",
        "tests": "from solution import inc\n\n\ndef test_1():\n    assert inc(1) == 2\n",
    }  # fmt: skip
    return CorpusRecord(**(fields | changes))


def test_files_are_the_code_and_its_tests() -> None:
    one = record()
    assert one.files == {"solution.py": one.code, "test_solution.py": one.tests}


def test_id_is_pinned() -> None:
    assert record().id == (
        "sha256:3a8afd47298698f29b63f13106535ad8f2f2ff292974f3a23a80ca88bc864838"
    )
    assert record(source_split="train").id != record().id


def test_records_round_trip_through_a_file(tmp_path: Path) -> None:
    records = [record(), record(source_id="8", source_split="test")]
    write_records(tmp_path / "corpus.jsonl", records)
    assert list(read_records(tmp_path / "corpus.jsonl", CorpusRecord)) == records


@pytest.mark.parametrize("encoding", ["utf-8", "utf8", "U8"])
def test_utf8_declaration_is_allowed(encoding: str) -> None:
    code = f"# -*- coding: {encoding} -*-\ndef inc(n):\n    return '\u00e9'\n"
    assert record(code=code).code == code


def test_async_function_can_be_the_entry_point() -> None:
    assert record(code="async def inc(n):\n    return n + 1\n").entry_point == "inc"


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"code": "def inc(n):\r\n    return n + 1\r\n"}, "code has a carriage return"),
        ({"tests": "import solution\r"}, "tests has a carriage return"),
        ({"code": "def inc(n):\n"}, "code does not compile"),
        ({"code": "def inc(n):\n    return n + 1\nreturn\n"}, "code does not compile"),
        ({"code": "def inc(n):\n    return '\0'\n"}, "null bytes"),
        ({"tests": "def test_1(:\n"}, "tests does not compile"),
        ({"entry_point": "dec"}, "no top-level function 'dec'"),
        ({"code": "class inc:\n    pass\n"}, "no top-level function 'inc'"),
        ({"code": "class C:\n    def inc(self):\n        pass\n"}, "no top-level function"),
        ({"code": "# coding: nope\ndef inc(n): pass\n"}, "unknown encoding"),
        ({"code": "# coding: latin-1\ndef inc(n): pass\n"}, "declares the encoding iso"),
        ({"license": ""}, "at least 1 character"),
        ({"source_id": ""}, "at least 1 character"),
        ({"source_split": ""}, "at least 1 character"),
    ],
)
def test_unusable_record_is_refused(changes: dict[str, str], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        record(**changes)


@pytest.mark.filterwarnings("error")
def test_warnings_about_valid_code_are_silent() -> None:
    record(code="def inc(n):\n    return '\\.'\n")


def test_skipped_rows_are_copied_read_only() -> None:
    skipped = {"3": "no tests"}
    corpus = Corpus((record(),), skipped)
    skipped.clear()
    assert corpus.skipped == {"3": "no tests"}
    with pytest.raises(TypeError):
        corpus.skipped["4"] = "x"  # type: ignore[index]
