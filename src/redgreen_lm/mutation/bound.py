"""Bound mutants: each start and stop of a range or slice is off by one."""

import ast
import re

from redgreen_lm.mutation.source import Mutant, SourceText

OPERATOR_NAME = "bound"
"""``Mutant.operator`` of every mutant this module makes."""

# Expressions that bind at least as tightly as a binary minus, so that "+ 1" can follow them.
# Any other bound is put in parentheses first, which is always safe.
_TIGHT = (ast.Name, ast.Attribute, ast.Call, ast.Subscript, ast.Constant, ast.Await)
_TIGHT_OPERATORS = (
    ast.Add | ast.Sub | ast.Mult | ast.Div | ast.FloorDiv | ast.Mod | ast.MatMult | ast.Pow
)

_DECIMAL = re.compile(r"[+-]?[0-9][0-9_]*")


def bound_mutants(source: str) -> tuple[Mutant, ...]:
    """Return one mutant per start and stop of a range or slice, in source order.

    A start gets ``+ 1`` and a stop ``- 1``, so ``range(n)`` becomes ``range(n - 1)`` and
    ``xs[i:]`` becomes ``xs[i + 1:]``. Most often that leaves out one element. With a negative
    number as the step it is the other way round: ``range(n, -1, -1)`` becomes
    ``range(n - 1, -1, -1)`` or ``range(n, 0, -1)``. A decimal integer, with or without a sign
    directly before it, is replaced by its new value, so ``range(10)`` becomes ``range(9)``.
    Steps and bounds that are not written out are left alone.

    A bound that is an integer literal, or ends in adding or subtracting one, is skipped if the
    constant mutants include the same change: they turn ``xs[1:]`` into ``xs[2:]`` and
    ``xs[:n - 1]`` into ``xs[:n - 2]``. Other literals and generator expressions are skipped
    because they are not positions that can be off by one.

    Only calls of the plain name ``range`` count, whether or not it is the built-in one. Those
    with starred or keyword arguments are left alone.

    In a self-documenting f-string such as ``f"{xs[:n]=}"`` the echoed text changes as well.

    Raises:
        SyntaxError: if the source does not parse. Text that starts with a byte order mark does
            not; decode such files as ``utf-8-sig``.
    """
    text = SourceText(source)
    edits: list[tuple[tuple[int, int], str]] = []
    for node in ast.walk(ast.parse(source)):
        first, last, step = _bounds(node)
        signs = "-+" if _is_negative(step) else "+-"
        for bound, sign in zip((first, last), signs, strict=True):
            if bound is None or _is_skipped(bound, sign):
                continue
            start, end = text.node_span(bound)
            edits.append(((start, end), _shifted(bound, source[start:end], sign)))
    return tuple(
        text.replace(OPERATOR_NAME, span, replacement) for span, replacement in sorted(edits)
    )


def _bounds(node: ast.AST) -> tuple[ast.expr | None, ast.expr | None, ast.expr | None]:
    """Return the start, stop and step of a range or slice, with None for what is not there."""
    match node:
        case ast.Slice(lower=start, upper=stop, step=step):
            return start, stop, step
        case ast.Call(func=ast.Name(id="range"), args=args, keywords=[]):
            if any(isinstance(arg, ast.Starred) for arg in args):
                return None, None, None
            if len(args) == 1:
                return None, args[0], None
            if len(args) in (2, 3):
                return args[0], args[1], args[2] if len(args) == 3 else None
    return None, None, None


def _is_negative(step: ast.expr | None) -> bool:
    """Return whether the step is a literal with a minus sign."""
    return (
        isinstance(step, ast.UnaryOp)
        and isinstance(step.op, ast.USub)
        and isinstance(step.operand, ast.Constant)
    )


def _is_skipped(bound: ast.expr, sign: str) -> bool:
    """Return whether the bound cannot be off by one, or a constant mutant does the same."""
    match bound:
        case ast.GeneratorExp() | ast.JoinedStr():
            return True
        case ast.Constant():
            return sign == "+" or not _is_integer(bound)
        case ast.UnaryOp(op=ast.UAdd(), operand=last) | ast.BinOp(op=ast.Add(), right=last):
            return sign == "+" and _is_integer(last)
        case ast.UnaryOp(op=ast.USub(), operand=last) | ast.BinOp(op=ast.Sub(), right=last):
            return sign == "-" and _is_integer(last)
    return False


def _is_integer(node: ast.expr) -> bool:
    """Return whether the node is an integer literal; ``True`` and ``False`` are not."""
    return isinstance(node, ast.Constant) and type(node.value) is int


def _shifted(bound: ast.expr, written: str, sign: str) -> str:
    """Return the text of the bound with 1 added or taken away."""
    if _DECIMAL.fullmatch(written):
        return str(int(written) + int(f"{sign}1"))
    return f"{written} {sign} 1" if _is_tight(bound) else f"({written}) {sign} 1"


def _is_tight(bound: ast.expr) -> bool:
    """Return whether the bound keeps its grouping when ``+ 1`` or ``- 1`` follows it."""
    if isinstance(bound, ast.BinOp):
        return isinstance(bound.op, _TIGHT_OPERATORS)
    if isinstance(bound, ast.UnaryOp):
        return not isinstance(bound.op, ast.Not)
    return isinstance(bound, _TIGHT)
