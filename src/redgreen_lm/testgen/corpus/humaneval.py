"""Read HumanEval into corpus records.

HumanEval has 164 hand-written functions, each with a function that checks it. It was published
with "Evaluating Large Language Models Trained on Code" (Chen et al., 2021) under the MIT license.
It is a test set: its records must never be used for training or for tuning.
"""

import ast
import gzip
import inspect
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, Field

from redgreen_lm.common.records import STRICT_CONFIG
from redgreen_lm.mutation.source import quiet_compiler
from redgreen_lm.testgen.corpus.base import (
    Corpus,
    CorpusRecord,
    module_text,
    needed_names,
)
from redgreen_lm.testgen.corpus.download import PinnedFile

HUMANEVAL = PinnedFile(
    url="https://raw.githubusercontent.com/openai/human-eval/"
    "463c980b59e818ace59f6f9803cd92c749ceae61/data/HumanEval.jsonl.gz",
    sha256="sha256:b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef",
)


class _Row(BaseModel):
    """One line of the file."""

    model_config = STRICT_CONFIG

    task_id: Annotated[str, Field(pattern=r"^HumanEval/[0-9]+$")]
    prompt: str
    entry_point: str
    canonical_solution: str
    test: str


def load_humaneval(directory: Path | str) -> Corpus:
    """Return HumanEval as a corpus, downloading its file into directory if it is not there.

    Raises:
        ValueError: if the file is not the pinned one.
        OSError: if the download fails or the file cannot be read or written.
    """
    path = HUMANEVAL.fetch(Path(directory) / "HumanEval.jsonl.gz")
    return parse_humaneval(gzip.decompress(path.read_bytes()).decode("utf-8"))


def parse_humaneval(text: str) -> Corpus:
    """Return the rows of an unpacked HumanEval file as a corpus. No row is skipped.

    Raises:
        ValueError: if a line is not a row of HumanEval, with its number: a wrong field, a
            repeated task id, code or tests that are not valid Python, tests without a function
            ``check``, or an entry point that the code does not define or does not describe.
    """
    records: list[CorpusRecord] = []
    seen: set[str] = set()
    for number, line in enumerate(text.removesuffix("\n").split("\n"), start=1):
        try:
            row = _Row.model_validate_json(line)
            if row.task_id in seen:
                raise ValueError(f"task id {row.task_id} is repeated")
            seen.add(row.task_id)
            records.append(_record(row))
        except (SyntaxError, ValueError) as error:
            raise ValueError(f"HumanEval line {number}: {error}") from error
    return Corpus(tuple(records), {})


def _record(row: _Row) -> CorpusRecord:
    """Return a row as a record whose one test calls the row's ``check`` with the entry point."""
    # The prompt ends with the docstring, and the solution is the rest of the function.
    source = row.prompt + row.canonical_solution
    test = f"{module_text(row.test)}\n\ndef test_check():\n    check({row.entry_point})\n"
    with quiet_compiler():
        code, tests = ast.parse(source), ast.parse(test)
    if not any(isinstance(one, ast.FunctionDef) and one.name == "check" for one in tests.body):
        raise ValueError("the tests define no function 'check'")
    names = needed_names(code, tests, row.entry_point)
    return CorpusRecord(
        dataset="humaneval",
        source_id=row.task_id,
        source_url=HUMANEVAL.url,
        license="MIT",
        description=_description(code, row.entry_point),
        code=module_text(source),
        tests=f"from solution import {', '.join(names)}\n\n{test}",
        entry_point=row.entry_point,
    )


def _description(code: ast.Module, entry_point: str) -> str:
    """Return the first string that is a statement of the entry point.

    That is its docstring, except in one row, which has an import before it.
    """
    for function in code.body:
        if isinstance(function, ast.FunctionDef) and function.name == entry_point:
            for node in function.body:
                match node:
                    case ast.Expr(value=ast.Constant(value=str(text))):
                        return inspect.cleandoc(text)
    raise ValueError(f"the code has no function {entry_point!r} with a description")
