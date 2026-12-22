"""Read MBPP (Mostly Basic Python Problems) into corpus records.

MBPP has 974 short functions with three asserts each, and a few with harder extra ones. It was
published with "Program Synthesis with Large Language Models" (Austin et al., 2021) under
CC-BY-4.0. Each assert becomes one test function, so tests can be told apart by name.
"""

import ast
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, Field

from redgreen_lm.common.records import STRICT_CONFIG
from redgreen_lm.mutation.source import quiet_compiler
from redgreen_lm.testgen.corpus.base import (
    Corpus,
    CorpusRecord,
    bound_names,
    function_names,
    module_text,
    names_in,
)
from redgreen_lm.testgen.corpus.download import PinnedFile

MBPP = PinnedFile(
    url="https://raw.githubusercontent.com/google-research/google-research/"
    "f82046ba5aabbbb427dbfd38a254d26bff08b533/mbpp/mbpp.jsonl",
    sha256="sha256:ccf64ceae9c5403bf50a044cb6d505bfd2a2963ee58338ba268fd65beab92a9f",
)
"""The full dataset, not its hand-checked subset."""

SPLITS = ((10, "prompt"), (510, "test"), (600, "validation"), (974, "train"))
"""Last task id and name of each split that MBPP's authors defined."""


class _Row(BaseModel):
    """One line of the file."""

    model_config = STRICT_CONFIG

    task_id: Annotated[int, Field(ge=1, le=SPLITS[-1][0])]
    text: str
    code: str
    test_setup_code: str
    test_list: tuple[str, ...]
    challenge_test_list: tuple[str, ...]


def load_mbpp(directory: Path | str) -> Corpus:
    """Return MBPP as a corpus, downloading ``mbpp.jsonl`` into directory if it is not there.

    Raises:
        ValueError: if the file is not the pinned one.
        OSError: if the download fails or the file cannot be read or written.
    """
    return parse_mbpp(MBPP.fetch(Path(directory) / "mbpp.jsonl").read_bytes().decode("utf-8"))


def parse_mbpp(text: str) -> Corpus:
    """Return the rows of an MBPP file as a corpus.

    A row is skipped if pytest might collect something that its tests import as a test.

    Raises:
        ValueError: if a line is not a row of MBPP, with its number: a wrong field, a repeated
            task id, code or tests that do not compile, no tests, a test that is not one
            assert, or asserts that do not all use the same one function of the code.
    """
    records: list[CorpusRecord] = []
    skipped: dict[str, str] = {}
    seen: set[int] = set()
    for number, line in enumerate(text.removesuffix("\n").split("\n"), start=1):
        try:
            row = _Row.model_validate_json(line)
            if row.task_id in seen:
                raise ValueError(f"task id {row.task_id} is repeated")
            seen.add(row.task_id)
            names, entry_point = _tested(row)
            if collected := [name for name in names if name.startswith(("test", "Test"))]:
                skipped[str(row.task_id)] = f"pytest might collect {collected[0]} as a test"
            else:
                records.append(_record(row, names, entry_point))
        except (SyntaxError, ValueError) as error:
            raise ValueError(f"MBPP line {number}: {error}") from error
    return Corpus(tuple(records), skipped)


def _record(row: _Row, names: list[str], entry_point: str) -> CorpusRecord:
    """Return a row as a record whose tests import names from the code."""
    parts = [f"from solution import {', '.join(names)}\n"]
    if row.test_setup_code:
        parts.append(module_text(row.test_setup_code))
    # Some rows repeat an assert.
    asserts = dict.fromkeys(test.strip() for test in row.test_list + row.challenge_test_list)
    # Only the first line of an assert needs the indent; the others are inside its brackets.
    parts += [f"\ndef test_{n}():\n    {test}\n" for n, test in enumerate(asserts, start=1)]
    return CorpusRecord(
        dataset="mbpp",
        source_id=str(row.task_id),
        source_split=next(name for last, name in SPLITS if row.task_id <= last),
        source_url=MBPP.url,
        license="CC-BY-4.0",
        description=row.text,
        code=module_text(row.code),
        tests="\n".join(parts),
        entry_point=entry_point,
    )


def _tested(row: _Row) -> tuple[list[str], str]:
    """Return the names of the code that the tests use, sorted, and the one function in them."""
    with quiet_compiler():
        code = ast.parse(row.code)
        functions = function_names(code)
        used = names_in(ast.parse(row.test_setup_code))
        tested: list[set[str]] = []
        for test in row.test_list + row.challenge_test_list:
            body = ast.parse(test.strip()).body
            if len(body) != 1 or not isinstance(body[0], ast.Assert):
                raise ValueError(f"a test is not one assert: {test!r}")
            names = names_in(body[0])
            tested.append(names & functions)
            used |= names
    if not tested or len(tested[0]) != 1 or any(names != tested[0] for names in tested):
        raise ValueError(f"the asserts do not all use the same one function: {tested}")
    return sorted(used & bound_names(code)), tested[0].pop()
