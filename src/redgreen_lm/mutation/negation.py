"""Negated-condition mutants: each equality, identity, membership or truth test is inverted."""

import ast
from itertools import pairwise

from redgreen_lm.mutation.source import Mutant, SourceText

OPERATOR_NAME = "negated_condition"
"""``Mutant.operator`` of every mutant this module makes."""

# Each operator's symbol and the symbol of its opposite.
_OPPOSITES: dict[type[ast.cmpop], tuple[str, str]] = {
    ast.Eq: ("==", "!="),
    ast.NotEq: ("!=", "=="),
    ast.Is: ("is", "is not"),
    ast.IsNot: ("is not", "is"),
    ast.In: ("in", "not in"),
    ast.NotIn: ("not in", "in"),
}


def negated_condition_mutants(source: str) -> tuple[Mutant, ...]:
    """Return one mutant per condition that can be negated, ordered by start position.

    ``==`` and ``!=`` replace each other, and so do ``is`` and ``is not``, and ``in`` and
    ``not in``, wherever they appear. Every operator of a chained comparison gets its own mutant.

    The test of an ``if``, ``elif``, ``while``, ``assert`` or conditional expression, of a
    comprehension filter or of a ``case`` guard becomes ``not (...)``, unless the whole test is a
    comparison. Comparisons that only order their operands, such as ``a < b``, are left alone.

    In a self-documenting f-string such as ``f"{a == b=}"`` the echoed text changes as well.

    Raises:
        SyntaxError: if the source does not parse. Text that starts with a byte order mark does
            not; decode such files as ``utf-8-sig``.
    """
    text = SourceText(source)
    edits: list[tuple[tuple[int, int], str]] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Compare):
            operands = pairwise([node.left, *node.comparators])
            for op, (left, right) in zip(node.ops, operands, strict=True):
                if symbols := _OPPOSITES.get(type(op)):
                    edits.append((text.operator_span(left, symbols[0], right), symbols[1]))
        for test in _tests(node):
            if isinstance(test, ast.Compare):
                continue
            start, end = text.node_span(test)
            # In "if-x:" the keyword touches the test and would run into the "not".
            space = " " if source[start - 1].isalnum() else ""
            edits.append(((start, end), f"{space}not ({source[start:end]})"))
    return tuple(
        text.replace(OPERATOR_NAME, span, replacement) for span, replacement in sorted(edits)
    )


def _tests(node: ast.AST) -> list[ast.expr]:
    """Return the expressions the node evaluates only for their truth value to choose a path."""
    if isinstance(node, ast.If | ast.While | ast.Assert | ast.IfExp):
        return [node.test]
    if isinstance(node, ast.comprehension):
        return node.ifs
    if isinstance(node, ast.match_case) and node.guard is not None:
        return [node.guard]
    return []
