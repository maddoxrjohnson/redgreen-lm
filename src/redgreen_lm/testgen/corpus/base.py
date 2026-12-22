"""Corpus records: one function of a public dataset, its reference tests and where it came from.

A corpus record is not yet a task. Which split it belongs to, which near-duplicates it has and
which of its tests a system may see are decided later, from the whole corpus.
"""

import ast
import codecs
import io
import tokenize
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal, Self

from pydantic import model_validator

from redgreen_lm.common.records import Name, Record
from redgreen_lm.mutation.source import quiet_compiler

CODE_PATH = "solution.py"
"""Workspace path of a record's code; its tests import the module ``solution``."""

TESTS_PATH = "test_solution.py"
"""Workspace path of a record's tests."""


class CorpusRecord(Record):
    """One function of a source dataset, with its reference tests.

    Attributes:
        dataset: Name of the dataset.
        source_id: Id of the row within the dataset.
        source_split: The dataset's own split of the row, when it has splits.
        source_url: Where the dataset file was downloaded from, pinned to a revision.
        license: SPDX license id of the row.
        description: What the function should do, in the dataset's words.
        code: Text of the module that defines the function, without carriage returns.
        tests: Text of a pytest file that imports the code as ``solution``, likewise.
        entry_point: Name of the function under test, defined at the top level of ``code``.
    """

    kind: Literal["corpus"] = "corpus"
    dataset: Name
    source_id: Name
    source_split: Name | None = None
    source_url: Name
    license: Name
    description: str
    code: Name
    tests: Name
    entry_point: Name

    @model_validator(mode="after")
    def _check_sources(self) -> Self:
        """Check that both files compile and that the code defines the entry point."""
        _compile("tests", self.tests)
        functions = {
            node.name for node in _compile("code", self.code).body if isinstance(node, FUNCTIONS)
        }
        if self.entry_point not in functions:
            raise ValueError(f"code defines no top-level function {self.entry_point!r}")
        return self

    @property
    def files(self) -> dict[str, str]:
        """Workspace path to text of the two files that run the reference tests."""
        return {CODE_PATH: self.code, TESTS_PATH: self.tests}


FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
"""Node types of function definitions."""


def _compile(name: str, text: str) -> ast.Module:
    """Return the syntax tree of a module's text, which must compile from a UTF-8 file."""
    if "\r" in text:
        raise ValueError(f"{name} has a carriage return")
    try:
        with quiet_compiler():
            tree = ast.parse(text)
            compile(tree, name, "exec", dont_inherit=True)
        encoding, _ = tokenize.detect_encoding(io.BytesIO(text.encode()).readline)
    except SyntaxError as error:
        raise ValueError(f"{name} does not compile: {error}") from error
    if codecs.lookup(encoding).name != "utf-8":
        raise ValueError(f"{name} declares the encoding {encoding}, not utf-8")
    return tree


@dataclass(frozen=True)
class Corpus:
    """What a reader made of one dataset file.

    Attributes:
        records: One record per usable row, in the order of the file.
        skipped: ``source_id`` to the reason, for each row that cannot be used; read-only.
    """

    records: tuple[CorpusRecord, ...]
    skipped: Mapping[str, str]

    def __post_init__(self) -> None:
        """Copy ``skipped`` read-only."""
        object.__setattr__(self, "skipped", MappingProxyType(dict(self.skipped)))
