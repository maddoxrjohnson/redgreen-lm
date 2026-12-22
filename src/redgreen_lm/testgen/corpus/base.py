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
        if self.entry_point not in function_names(_compile("code", self.code)):
            raise ValueError(f"code defines no top-level function {self.entry_point!r}")
        return self

    @property
    def files(self) -> dict[str, str]:
        """Workspace path to text of the two files that run the reference tests."""
        return {CODE_PATH: self.code, TESTS_PATH: self.tests}


def function_names(module: ast.Module) -> set[str]:
    """Return the names of the functions that a module defines at its top level."""
    return {
        node.name
        for node in module.body
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
    }


def bound_names(module: ast.Module) -> set[str]:
    """Return the names that a module's top-level definitions, imports and assignments bind.

    Names bound inside other statements, such as ``if``, are left out.
    """
    bound = function_names(module)
    for node in module.body:
        if isinstance(node, ast.ClassDef):
            bound.add(node.name)
        elif isinstance(node, ast.Import | ast.ImportFrom):
            bound.update((alias.asname or alias.name).split(".")[0] for alias in node.names)
        elif isinstance(node, ast.Assign):
            bound.update(*(names_in(target, ast.Store) for target in node.targets))
        elif isinstance(node, ast.AnnAssign) and node.value:  # without a value it binds nothing
            bound.update(names_in(node.target, ast.Store))
    return bound


def names_in(tree: ast.AST, context: type[ast.expr_context] = ast.expr_context) -> set[str]:
    """Return the names in a syntax tree, or only those in one context, such as ``ast.Store``."""
    return {
        node.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Name) and isinstance(node.ctx, context)
    }


def needed_names(code: ast.Module, tests: ast.Module, entry_point: str) -> list[str]:
    """Return the names that the tests use and only the code binds, sorted.

    For tests that were written to run in the same module as the code: some of them rely on its
    imports, constants and helpers.

    Raises:
        ValueError: if the entry point is not one of the names.
    """
    needed = names_in(tests) & bound_names(code) - bound_names(tests)
    if entry_point not in needed:
        raise ValueError(f"the tests do not use {entry_point!r} of the code")
    return sorted(needed)


def module_text(text: str) -> str:
    """Return text as a module: no carriage returns, and one line end at the end."""
    return text.replace("\r\n", "\n").replace("\r", "\n").rstrip() + "\n"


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
