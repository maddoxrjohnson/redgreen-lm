"""Logical mutants: each ``and`` becomes ``or``, and each ``or`` becomes ``and``."""

import ast
from itertools import pairwise

from redgreen_lm.mutation.source import Mutant, SourceText

OPERATOR_NAME = "logical"
"""``Mutant.operator`` of every mutant this module makes."""

# Each operator's symbol and its replacement.
_SWAPS: dict[type[ast.boolop], tuple[str, str]] = {
    ast.And: ("and", "or"),
    ast.Or: ("or", "and"),
}


def logical_mutants(source: str) -> tuple[Mutant, ...]:
    """Return one mutant per ``and`` and ``or`` in the source, in source order.

    Every operator of a chain gets its own mutant, and the symbol is swapped in place. ``and``
    binds tighter than ``or``, so ``a and b and c`` becomes ``a or (b and c)`` or
    ``(a and b) or c``, and ``a or b or c`` becomes ``(a and b) or c`` or ``a or (b and c)``.
    No parentheses are needed to keep an operand whole: ``a and b or c`` becomes ``a or b or c``
    or ``a and b and c``, which mean the same however the three operands are grouped.

    In a self-documenting f-string such as ``f"{a and b=}"`` the echoed text changes as well.

    Raises:
        SyntaxError: if the source does not parse. Text that starts with a byte order mark does
            not; decode such files as ``utf-8-sig``.
    """
    text = SourceText(source)
    edits: list[tuple[tuple[int, int], str]] = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.BoolOp):
            continue
        symbol, replacement = _SWAPS[type(node.op)]
        for left, right in pairwise(node.values):
            start, end = text.operator_span(left, symbol, right)
            # A number can touch the operator. "0and x" must not become "0or x", where "0o"
            # starts an octal number, nor "0x1or x" become "0x1and x", where "a" is a digit.
            space = " " if source[start - 1].isalnum() else ""
            edits.append(((start, end), space + replacement))
    return tuple(
        text.replace(OPERATOR_NAME, span, replacement) for span, replacement in sorted(edits)
    )
