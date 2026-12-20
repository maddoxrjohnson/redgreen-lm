"""Removed statement mutants: each simple statement with an effect is taken out of the code."""

import ast
import re

from redgreen_lm.mutation.source import Mutant, SourceText

OPERATOR_NAME = "statement"
"""``Mutant.operator`` of every mutant this module makes."""

_REMOVED = (ast.Assign, ast.AugAssign, ast.Delete, ast.Break, ast.Continue)

# Blanks and line continuations, which can stand around a semicolon between two statements.
_BLANK = r"(?:[ \t\f]|\\(?:\r\n|\r|\n))*+"
_JOIN = re.compile(rf"{_BLANK};{_BLANK}")
# What can follow a statement on its logical line: a semicolon, a comment and the line ending.
_TAIL = re.compile(rf"{_BLANK}(?:;{_BLANK})?(?:#[^\r\n]*+)?(?:\r\n|\r|\n)?")
_CONTINUATIONS = ("\\\r\n", "\\\n", "\\\r")


def statement_mutants(source: str) -> tuple[Mutant, ...]:
    """Return one mutant per removable statement in the source, in source order.

    Removed are expression statements (calls, ``await``, ``yield`` and so on, but not a lone
    constant such as a docstring or ``...``), assignments of every kind that store a value,
    ``del``, ``break`` and ``continue``, in every body at every depth. Imports, ``pass``,
    ``return``, ``raise``, ``assert``, bare annotations, declarations and compound statements
    stay.

    The statement that is the only one of its body becomes ``pass``. One that shares its logical
    line through ``;`` goes with one neighbouring ``;``, so ``a; b; c`` becomes ``a; c``. Any
    other goes with its whole logical line: indentation, a trailing ``;``, a comment and the line
    ending.

    Every mutant parses, but it may not compile: removing the only binding of a name that an
    inner function declares ``nonlocal`` leaves that declaration with nothing to refer to.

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
                    edits.extend(_body_edits(text, body))
    return tuple(
        text.replace(OPERATOR_NAME, span, replacement) for _, span, replacement in sorted(edits)
    )


def _body_edits(text: SourceText, body: list[ast.stmt]) -> list[tuple[int, tuple[int, int], str]]:
    """Return the start, the span to replace and the replacement of each removable statement."""
    source = text.text
    spans = [text.node_span(statement) for statement in body]
    edits = []
    for index, statement in enumerate(body):
        if not _is_removed(statement):
            continue
        start, end = spans[index]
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


def _is_removed(statement: ast.stmt) -> bool:
    """Return whether the statement is one this family takes out."""
    if isinstance(statement, ast.Expr):
        return not isinstance(statement.value, ast.Constant)
    if isinstance(statement, ast.AnnAssign):
        return statement.value is not None
    return isinstance(statement, _REMOVED)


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
