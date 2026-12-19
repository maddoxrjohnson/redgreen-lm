"""Comparison boundary mutants: each ordering operator gains or loses its equality case."""

import ast
from itertools import pairwise

from redgreen_lm.mutation.source import Mutant, SourceText

OPERATOR_NAME = "comparison_boundary"
"""``Mutant.operator`` of every mutant this module makes."""

# Each ordering operator's symbol and the symbol of its boundary neighbour.
_BOUNDARY: dict[type[ast.cmpop], tuple[str, str]] = {
    ast.Lt: ("<", "<="),
    ast.LtE: ("<=", "<"),
    ast.Gt: (">", ">="),
    ast.GtE: (">=", ">"),
}


def comparison_boundary_mutants(source: str) -> tuple[Mutant, ...]:
    """Return one mutant per ordering operator in the source, in source order.

    ``<`` and ``<=`` replace each other, and so do ``>`` and ``>=``. Every operator of a chained
    comparison gets its own mutant. Equality, identity and membership operators are left alone.

    Only code is mutated, at any depth, including the expressions inside f-strings. Operators in
    comments, strings and quoted annotations are not.

    Raises:
        SyntaxError: if the source does not parse. Text that starts with a byte order mark does
            not; decode such files as ``utf-8-sig``.
    """
    text = SourceText(source)
    edits = sorted(
        (text.operator_span(left, symbols[0], right), symbols[1])
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Compare)
        for op, (left, right) in zip(
            node.ops, pairwise([node.left, *node.comparators]), strict=True
        )
        if (symbols := _BOUNDARY.get(type(op)))
    )
    return tuple(text.replace(OPERATOR_NAME, span, replacement) for span, replacement in edits)
