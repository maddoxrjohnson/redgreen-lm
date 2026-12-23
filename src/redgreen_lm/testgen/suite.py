"""Take single tests out of a pytest file, and tell which of them kill a mutant.

A test has the name that pytest gives it after the file, such as ``test_1``, or
``TestCases::test_empty`` for a method. Only functions and methods that the file itself defines are
found, not inherited ones or those inside other statements.
"""

import ast
import re
from collections import Counter
from collections.abc import Collection, Mapping
from typing import TypeGuard

from redgreen_lm.common.records import MutantRunRecord
from redgreen_lm.mutation.source import quiet_compiler
from redgreen_lm.testgen.corpus.base import TESTS_PATH, names_in

type _Test = ast.FunctionDef | ast.AsyncFunctionDef

VERBOSE_ARGV = (
    "python", "-m", "pytest", "-v", "--tb=no", "-rN", "--disable-warnings", "--maxfail=0",
    "-o", "verbosity_subtests=0", "-p", "no:faulthandler", "-p", "no:cacheprovider",
)  # fmt: skip
"""The test command whose output ``kills`` reads; its exit codes are those of ``DEFAULT_ARGV``.

In verbose mode pytest writes the name of a test before it runs it and the outcome after it. The
other options keep that apart from other output, and leave out what could push it out of the part
that is kept.
"""

_LINE = re.compile(
    rf"^{re.escape(TESTS_PATH)}::(\S+) +"
    r"(?:(PASSED|FAILED|ERROR|SKIPPED|XFAIL|XPASS)(?: \(.*\))? +\[ *\d+%\])?$",
    re.MULTILINE,
)
"""A line of verbose output: a test, and its outcome if that is known by then."""


def list_tests(source: str) -> tuple[str, ...]:
    """Return the names of the tests in a file, each once, in the order of the file.

    Raises:
        SyntaxError: if the source is not valid Python.
    """
    found = (name for node in _parse(source).body for name, _ in _tests(node))
    return tuple(dict.fromkeys(found))


def keep_tests(source: str, names: Collection[str]) -> str:
    """Return the file with only the named tests; the rest of its text stays as it is.

    A test goes with the comments and blank lines above it and the comments at the end of its
    body. A class goes when none of its tests is left. Whether the rest needs something that is
    gone, such as a class that it extends, only a run can tell.

    Args:
        source: The text of the file, without carriage returns.
        names: Names from ``list_tests``.

    Raises:
        SyntaxError: if the source is not valid Python.
        ValueError: if the file has no test of one of the names, or is laid out so that cutting
            whole lines would break it.
    """
    listed = list_tests(source)
    if unknown := set(names).difference(listed):
        raise ValueError(f"no such tests: {', '.join(sorted(unknown))}")
    dropped: list[_Test | ast.ClassDef] = []
    for node in _parse(source).body:
        if tests := _tests(node):
            out = [test for name, test in tests if name not in names]
            if isinstance(node, ast.ClassDef) and len(out) == len(tests):
                dropped.append(node)
            else:
                dropped += out
    lines = source.split("\n")
    for one in reversed(dropped):  # from the end, so that the line numbers stay right
        first = min(part.lineno for part in (one, *one.decorator_list)) - 1
        while first and re.match(r"\s*(#|$)", lines[first - 1]):
            first -= 1
        del lines[first : _last_line(one, lines)]
    text = "\n".join(lines)
    try:
        whole = list_tests(text) == tuple(name for name in listed if name in names)
    except SyntaxError:
        whole = False
    if not whole:
        raise ValueError("cannot cut tests out of this file by whole lines")
    return text


def rename_tests(source: str, names: Mapping[str, str]) -> str:
    """Return the file with new names for some of its tests; nothing else in it changes.

    Args:
        source: The text of the file, without carriage returns.
        names: Old name to new name. A method stays in its class.

    Raises:
        SyntaxError: if the source is not valid Python.
        ValueError: if the file has no test of one of the old names, if a new name is taken or is
            no name for a test, or if a name is not on the line of its ``def``.
    """
    lines = source.split("\n")
    for node in _parse(source).body:
        for name, test in _tests(node):
            if name in names:
                new = rf"\g<1>{names[name].split('::')[-1]}"
                lines[test.lineno - 1] = re.sub(
                    r"(\bdef\s+)\w+", new, lines[test.lineno - 1], count=1
                )
    text = "\n".join(lines)
    listed = list_tests(source)
    if not names.keys() <= set(listed) or list_tests(text) != tuple(
        names.get(name, name) for name in listed
    ):
        raise ValueError(f"cannot rename the tests of this file: {dict(names)}")
    return text


def drop_unused_imports(source: str) -> str:
    """Return the file without what it imports at its top level and never reads.

    Tests that were cut out leave such imports behind. A statement that keeps some of its names is
    written anew, on one line. One that shares a line with another statement stays as it is.

    Args:
        source: The text of the file, without carriage returns.

    Raises:
        SyntaxError: if the source is not valid Python.
    """
    module = _parse(source)
    used = names_in(module, ast.Load) | {"*"}
    ends = Counter(line for node in module.body for line in {node.lineno, node.end_lineno})
    lines = source.split("\n")
    for node in reversed(module.body):  # from the end, so that the line numbers stay right
        if not isinstance(node, ast.Import | ast.ImportFrom):
            continue
        if isinstance(node, ast.ImportFrom) and node.module == "__future__":
            continue
        names = [one for one in node.names if (one.asname or one.name).split(".")[0] in used]
        if len(names) < len(node.names) and ends[node.lineno] == ends[node.end_lineno] == 1:
            node.names = names
            lines[node.lineno - 1 : node.end_lineno] = [ast.unparse(node)] if names else []
    return "\n".join(lines)


def kills(run: MutantRunRecord) -> dict[str, bool]:
    """Return whether each test kills the mutant, for the tests that the run tells it of.

    The run must have used ``VERBOSE_ARGV`` on tests in ``TESTS_PATH``. A test kills a mutant if
    it fails on it, hangs or crashes the process. Left out are tests that did not get to run or
    were skipped, and those that passed when something went wrong after them that could be their
    doing: an error when a class or the module is torn down, or a hang or crash at the end. If
    the mutant cannot be imported, all tests are left out.
    """
    found: dict[str, bool] = {}
    ended: set[str] = set()
    lines = _LINE.findall(run.output_tail)
    for index, (name, outcome) in enumerate(lines):
        if not outcome:
            # pytest starts a new line for the outcome of a test after each of its failed subtests,
            # and then the test itself can pass.
            if any(late and other == name for other, late in lines[index + 1 :]):
                found[name] = True
        elif name in ended:  # the second outcome is an error when something was torn down
            found = _killing(found)
        else:
            ended.add(name)
            if outcome in ("PASSED", "FAILED", "ERROR"):
                found[name] = found.get(name, False) or outcome != "PASSED"
    if lines and run.status in ("timeout", "runtime_error"):
        name, outcome = lines[-1]
        found = _killing(found) if outcome else found | {name: True}
    return found


def _parse(source: str) -> ast.Module:
    """Return the syntax tree of a file, without warnings about its text."""
    with quiet_compiler():
        return ast.parse(source)


def _killing(found: dict[str, bool]) -> dict[str, bool]:
    """Return only the tests that kill."""
    return {name: True for name, killing in found.items() if killing}


def _last_line(node: ast.stmt, lines: list[str]) -> int:
    """Return the last line of a definition, with the comments at the end of its body."""
    last = node.end_lineno or node.lineno
    for number, line in enumerate(lines[last:], start=last + 1):
        text = line.lstrip()
        if text and (text[0] != "#" or len(line) - len(text) <= node.col_offset):
            break
        if text:
            last = number
    return last


def _tests(node: ast.stmt) -> list[tuple[str, _Test]]:
    """Return the name and definition of each test in a top-level statement of a file."""
    if _is_test(node):
        return [(node.name, node)]
    if isinstance(node, ast.ClassDef) and (
        node.name.startswith("Test")
        or any(ast.unparse(base).endswith("TestCase") for base in node.bases)
    ):
        return [(f"{node.name}::{inner.name}", inner) for inner in node.body if _is_test(inner)]
    return []


def _is_test(node: ast.stmt) -> TypeGuard[_Test]:
    """Return whether a definition is a test by its name."""
    return isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and node.name.startswith("test")
