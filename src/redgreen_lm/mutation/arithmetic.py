"""Arithmetic mutants: each arithmetic operator becomes a related one."""

import ast

from redgreen_lm.mutation.source import Mutant, SourceText

OPERATOR_NAME = "arithmetic"
"""``Mutant.operator`` of every mutant this module makes."""

# Each operator's symbol and its replacement. All but the power operator bind as tightly as
# their replacement, so swapping the symbol in place keeps the grouping of the expression.
_SWAPS: dict[type[ast.operator], tuple[str, str]] = {
    ast.Add: ("+", "-"),
    ast.Sub: ("-", "+"),
    ast.Mult: ("*", "/"),
    ast.Div: ("/", "*"),
    ast.FloorDiv: ("//", "/"),
    ast.Mod: ("%", "*"),
    ast.Pow: ("**", "*"),
}

_COLLECTIONS = (
    ast.JoinedStr,
    ast.List,
    ast.ListComp,
    ast.Tuple,
    ast.Set,
    ast.SetComp,
    ast.Dict,
    ast.DictComp,
)


def arithmetic_mutants(source: str) -> tuple[Mutant, ...]:
    """Return one mutant per arithmetic operator in the source, ordered by start position.

    ``+`` and ``-`` replace each other, and so do ``*`` and ``/``; ``//`` becomes ``/``, and
    ``%`` and ``**`` become ``*``. Augmented assignments such as ``+=`` change the same way.

    ``**`` binds tighter than ``*``, so its mutant replaces the whole expression and puts it in
    parentheses: ``x / a ** 2`` becomes ``x / (a * 2)``.

    An operator is skipped when an operand is a string, bytes or collection written out in the
    source, or the result of any binary operator but ``@`` on one, because with built-in types its
    replacement only raises ``TypeError``. The exception is formatting a single value:
    ``"%d" % n`` becomes ``"%d" * n``, which is valid for an integer. Unary, bitwise, shift and
    matrix operators are left alone.

    In a self-documenting f-string such as ``f"{a + b=}"`` the echoed text changes as well.

    Raises:
        SyntaxError: if the source does not parse. Text that starts with a byte order mark does
            not; decode such files as ``utf-8-sig``.
    """
    text = SourceText(source)
    edits: list[tuple[tuple[int, int], str]] = []
    collections: set[ast.AST] = set()
    # ast.walk yields parents before children. In reverse, the operands of "a" + b + c are
    # known to be strings by the time the outer operator is reached.
    for node in reversed(list(ast.walk(ast.parse(source)))):
        if isinstance(node, ast.BinOp):
            left, right, suffix = node.left, node.right, ""
        elif isinstance(node, ast.AugAssign):
            left, right, suffix = node.target, node.value, "="
        else:
            if _is_collection(node):
                collections.add(node)
            continue
        if isinstance(node.op, ast.MatMult):
            continue  # its result is never a built-in collection
        if left in collections or right in collections:
            collections.add(node)
            if right in collections or not isinstance(node.op, ast.Mod):
                continue
        if (symbols := _SWAPS.get(type(node.op))) is None:
            continue
        symbol, replacement = (part + suffix for part in symbols)
        start, end = text.operator_span(left, symbol, right)
        if symbol == "**":
            first, last = text.node_span(node)
            replacement = f"({source[first:start]}{replacement}{source[end:last]})"
            start, end = first, last
        edits.append(((start, end), replacement))
    return tuple(
        text.replace(OPERATOR_NAME, span, replacement) for span, replacement in sorted(edits)
    )


def _is_collection(node: ast.AST) -> bool:
    """Return whether the node writes out a string, bytes, list, tuple, set or dict."""
    if isinstance(node, ast.Constant):
        return isinstance(node.value, str | bytes)
    return isinstance(node, _COLLECTIONS)
