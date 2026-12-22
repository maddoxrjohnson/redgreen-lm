"""Read BigCodeBench into corpus records.

BigCodeBench has 1,140 functions that call libraries, each with a ``unittest`` class. It was
published with "BigCodeBench: Benchmarking Code Generation with Diverse Function Calls and Complex
Instructions" (Zhuo et al., 2024) under Apache-2.0. Only the rows that need nothing beyond the
standard library become records.
"""

import ast
import gzip
import sys
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, Json

from redgreen_lm.mutation.source import quiet_compiler
from redgreen_lm.testgen.corpus.base import (
    Corpus,
    CorpusRecord,
    bound_names,
    module_text,
    names_in,
)
from redgreen_lm.testgen.corpus.download import PinnedFile

BIGCODEBENCH = PinnedFile(
    url="https://github.com/bigcode-project/bigcodebench-annotation/releases/download/v0.1.1/"
    "BigCodeBench.jsonl.gz",
    sha256="sha256:0df3d34c42c70f1eb46377a618be7774ff0da526553ae304e6648b7d77a32204",
)
"""Version 0.1.1 of the dataset, the last one published as JSON lines."""

STANDARD_LIBRARY = sys.stdlib_module_names | {"cgi"}
"""Modules that a row may import.

Python 3.13 removed ``cgi``. The sandbox still has it, and the corpus must not depend on which
Python reads the file.
"""


class _Description(BaseModel):
    """The part of a row's structured docstring that is used."""

    model_config = ConfigDict(strict=True)

    description: list[str]


class _Row(BaseModel):
    """The fields of one line of the file that are used."""

    model_config = ConfigDict(strict=True)

    task_id: Annotated[str, Field(pattern=r"^BigCodeBench/[0-9]+$")]
    complete_prompt: str
    canonical_solution: str
    test: str
    entry_point: str
    doc_struct: Json[_Description]


def load_bigcodebench(directory: Path | str) -> Corpus:
    """Return BigCodeBench as a corpus, downloading its file into directory if it is not there.

    Raises:
        ValueError: if the file is not the pinned one.
        OSError: if the download fails or the file cannot be read or written.
    """
    path = BIGCODEBENCH.fetch(Path(directory) / "BigCodeBench.jsonl.gz")
    return parse_bigcodebench(gzip.decompress(path.read_bytes()).decode("utf-8"))


def parse_bigcodebench(text: str) -> Corpus:
    """Return the rows of an unpacked BigCodeBench file as a corpus.

    A row is skipped if its code or its tests import anything beyond the standard library.

    Raises:
        ValueError: if a line is not a row of BigCodeBench, with its number: a wrong field, a
            repeated task id, or code or tests that are not valid Python. A row that is not
            skipped must also have tests that use the entry point of its code.
    """
    records: list[CorpusRecord] = []
    skipped: dict[str, str] = {}
    seen: set[str] = set()
    for number, line in enumerate(text.removesuffix("\n").split("\n"), start=1):
        try:
            row = _Row.model_validate_json(line)
            if row.task_id in seen:
                raise ValueError(f"task id {row.task_id} is repeated")
            seen.add(row.task_id)
            # The prompt ends with the docstring, and the solution is the rest of the function.
            source = row.complete_prompt + row.canonical_solution
            with quiet_compiler():
                code, tests = ast.parse(source), ast.parse(row.test)
            if missing := (_imported(code) | _imported(tests)) - STANDARD_LIBRARY:
                skipped[row.task_id] = f"needs {', '.join(sorted(missing))}"
            else:
                records.append(_record(row, source, _needed(code, tests, row.entry_point)))
        except (SyntaxError, ValueError) as error:
            raise ValueError(f"BigCodeBench line {number}: {error}") from error
    return Corpus(tuple(records), skipped)


def _record(row: _Row, source: str, names: list[str]) -> CorpusRecord:
    """Return a row as a record whose tests import names from the code."""
    return CorpusRecord(
        dataset="bigcodebench",
        source_id=row.task_id,
        source_url=BIGCODEBENCH.url,
        license="Apache-2.0",
        description="\n".join(row.doc_struct.description),
        code=module_text(source),
        tests=f"from solution import {', '.join(names)}\n\n{module_text(row.test)}",
        entry_point=row.entry_point,
    )


def _imported(module: ast.Module) -> set[str]:
    """Return the top-level modules that a module imports, also those inside its functions.

    A relative import is returned as ``.``, which is no module of the standard library.
    """
    imported: set[str] = set()
    for node in ast.walk(module):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imported.add("." if node.level or not node.module else node.module.split(".")[0])
    return imported


def _needed(code: ast.Module, tests: ast.Module, entry_point: str) -> list[str]:
    """Return the names that the tests use and only the code binds, sorted.

    The tests were written to run in the same module as the code, so many of them rely on its
    imports and constants.
    """
    needed = names_in(tests) & bound_names(code) - bound_names(tests)
    if entry_point not in needed:
        raise ValueError(f"the tests do not use {entry_point!r} of the code")
    return sorted(needed)
