"""Mutants that take whole statements out of the code, shared by the families that remove code."""

import ast
import re
from collections.abc import Callable

from redgreen_lm.mutation.source import Mutant, SourceText

# Blanks and line continuations, which can stand around a semicolon between two statements.
_BLANK = r"(?:[ \t\f]|\\(?:\r\n|\r|\n))*+"
_JOIN = re.compile(rf"{_BLANK};{_BLANK}")
# What can follow a statement on its logical line: a semicolon, a comment and the line ending.
_TAIL = re.compile(rf"{_BLANK}(?:;{_BLANK})?(?:#[^\r\n]*+)?(?:\r\n|\r|\n)?")
_DEFINITIONS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
_CONTINUATIONS = ("\\\r\n", "\\\n", "\\\r")


def removal_mutants(
    source: str, operator: str, removable: Callable[[ast.stmt], bool]
) -> tuple[Mutant, ...]:
    """Return one mutant per statement that ``removable`` selects, in source order.

    Statements are looked for in every body at every depth. The statement that is the only one
    of its body becomes ``pass``. One that shares its logical line through ``;`` goes with one
    neighbouring ``;``, so ``a; b; c`` becomes ``a; c``. Any other goes with its whole logical
    line: indentation, a trailing ``;``, a comment and the line ending. A statement over several
    lines goes with all of them.

    An ``elif`` branch and a decorated definition stay whatever ``removable`` says: an ``elif``
    cannot stand alone, and a decorated definition starts at ``def`` or ``class``, so its
    decorators would stay. Every mutant is then the original tree with exactly one selected
    statement removed or replaced by ``pass``. It parses, but it may not compile: removing the
    only binding of a name that an inner function declares ``nonlocal`` leaves that declaration
    with nothing to refer to.

    Raises:
        SyntaxError: if the source does not parse. Text that starts with a byte order mark does
            not; decode such files as ``utf-8-sig``.
    """
    text = SourceText(source)
    edits: list[tuple[int, tuple[int, int], str]] = []
    for node in ast.walk(ast.parse(source)):
        # Every field that holds statements is a body: "body", "orelse", "finalbody" and so on.
        for field in ast.iter_fields(node):
            match field:
                case (_, [ast.stmt(), *_] as body):
                    edits.extend(_body_edits(text, body, removable))
    return tuple(
        text.replace(operator, span, replacement) for _, span, replacement in sorted(edits)
    )


def _body_edits(
    text: SourceText, body: list[ast.stmt], removable: Callable[[ast.stmt], bool]
) -> list[tuple[int, tuple[int, int], str]]:
    """Return the start, the span to replace and the replacement of each removable statement."""
    source = text.text
    spans = [text.node_span(statement) for statement in body]
    edits = []
    for index, statement in enumerate(body):
        start, end = spans[index]
        if not removable(statement) or _stays(source, statement, start):
            continue
        if len(body) == 1:
            edits.append((start, (start, end), "pass"))
        elif index + 1 < len(body) and _JOIN.fullmatch(source, end, spans[index + 1][0]):
            edits.append((start, (start, spans[index + 1][0]), ""))
        elif index > 0 and _JOIN.fullmatch(source, spans[index - 1][1], start):
            edits.append((start, (spans[index - 1][1], end), ""))
        else:
            tail = _TAIL.match(source, end)
            assert tail is not None  # Every part of the pattern is optional.
            edits.append((start, (_line_start(source, start), tail.end()), ""))
    return edits


def _stays(source: str, statement: ast.stmt, start: int) -> bool:
    """Return whether the statement is an ``elif`` branch or a decorated definition."""
    if isinstance(statement, _DEFINITIONS):
        return bool(statement.decorator_list)
    return isinstance(statement, ast.If) and source.startswith("elif", start)


def _line_start(source: str, offset: int) -> int:
    """Return where the logical line starts that holds the statement at ``offset``.

    The statement is the first on its logical line, so only indentation and lines that hold
    nothing but a line continuation can come before it. A backslash after other text on its line
    ends a comment.
    """
    line = _blank_start(source, offset)
    while True:
        ending = next((end for end in _CONTINUATIONS if source.endswith(end, 0, line)), "")
        previous = _blank_start(source, line - len(ending))
        if not ending or (previous and source[previous - 1] not in "\r\n"):
            return line
        line = previous


def _blank_start(source: str, offset: int) -> int:
    """Return where the blanks start that end at ``offset``."""
    while offset and source[offset - 1] in " \t\f":
        offset -= 1
    return offset
