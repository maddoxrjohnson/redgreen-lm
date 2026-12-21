"""Swapped argument mutants: two neighbouring positional arguments of a call change places."""

import ast
from itertools import pairwise

from redgreen_lm.mutation.source import Mutant, SourceText

OPERATOR_NAME = "swapped_arguments"
"""``Mutant.operator`` of every mutant this module makes."""


def swapped_argument_mutants(source: str) -> tuple[Mutant, ...]:
    """Return one mutant per pair of neighbouring positional arguments, swapped, in source order.

    The two arguments, without any parentheses around them, exchange places, and the text
    between them (the comma, whitespace, comments and their own parentheses) stays:
    ``f(a, b, c)`` gives ``f(b, a, c)`` and ``f(a, c, b)``, and ``f((a), b)`` gives
    ``f((b), a)``. A ``yield`` or ``yield from`` is written as ``(yield ...)`` where it moves
    to, since a call needs it in parentheses: ``f((yield), x)`` becomes ``f((x), (yield))``.
    Calls are changed at every depth, including decorators, nested calls and the expressions
    inside f-strings. In a self-documenting f-string such as ``f"{g(a, b)=}"`` the echoed text
    changes as well.

    A pair is left alone when either argument is starred (``*a``) or when both have the same
    tree, the ``u`` prefix of a string aside (``f(x, (x))``, ``f(1, 0x1)``, ``f(u'a', 'a')``),
    since swapping them would change nothing. Keyword arguments and ``**kw`` never move, and
    class bases, subscripts and operands are not calls.

    Every mutant parses.

    Raises:
        SyntaxError: if the source does not parse. Text that starts with a byte order mark does
            not; decode such files as ``utf-8-sig``.
    """
    text = SourceText(source)
    edits: list[tuple[tuple[int, int], str]] = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Call):
            continue
        for first, second in pairwise(node.args):
            if isinstance(first, ast.Starred) or isinstance(second, ast.Starred):
                continue
            if _same_tree(first, second):
                continue
            (start, first_end), (second_start, end) = text.node_span(first), text.node_span(second)
            moved_first = _moved(first, source[start:first_end])
            moved_second = _moved(second, source[second_start:end])
            between = source[first_end:second_start]
            edits.append(((start, end), moved_second + between + moved_first))
    return tuple(
        text.replace(OPERATOR_NAME, span, replacement) for span, replacement in sorted(edits)
    )


def _moved(argument: ast.expr, written: str) -> str:
    """Return the text of an argument as written at its new place."""
    if isinstance(argument, ast.Yield | ast.YieldFrom):
        return f"({written})"
    return written


def _same_tree(first: ast.AST, second: ast.AST) -> bool:
    """Return whether two trees are equal apart from positions and the ``u`` prefix of strings.

    The walk keeps its own stack: an argument can be nested too deeply for ``ast.dump``, which
    recurses once per level.
    """
    pending: list[tuple[object, object]] = [(first, second)]
    while pending:
        left, right = pending.pop()
        if type(left) is not type(right):
            return False
        if isinstance(left, ast.AST):
            names = [name for name in left._fields if name != "kind"]
            pending.extend((getattr(left, name), getattr(right, name)) for name in names)
        elif isinstance(left, list) and isinstance(right, list):
            if len(left) != len(right):
                return False
            pending.extend(zip(left, right, strict=True))
        elif left != right:
            return False
    return True
