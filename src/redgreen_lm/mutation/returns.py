"""Changed return mutants: each value a function gives back is replaced by ``None``."""

import ast

from redgreen_lm.mutation.source import Mutant, SourceText

OPERATOR_NAME = "changed_return"
"""``Mutant.operator`` of every mutant this module makes."""


def changed_return_mutants(source: str) -> tuple[Mutant, ...]:
    """Return one mutant per ``return`` that gives back a computed value, in source order.

    The value, without any parentheses around it, becomes ``None``: ``return (x)`` becomes
    ``return (None)`` and ``return a, b`` becomes ``return None``. A value that touches the
    keyword, such as the list in ``return[1]``, becomes `` None`` so the two words stay apart.

    A bare ``return`` and a literal value (``None``, ``...``, numbers, strings, bytes, ``True``
    and ``False``) are left alone: the constant family already changes the literals. A minus sign
    is not part of a number, so ``return -1`` is changed, and so are an f-string and a tuple of
    literals. Returns are changed at every depth, including in nested functions, methods,
    generators and ``async`` functions. ``yield``, ``yield from`` and a ``lambda`` body are not
    returns and are not changed as such, though one inside a returned value goes with it:
    ``return (yield)`` becomes ``return (None)``.

    Every mutant parses, but it may not compile: replacing a value that holds the only binding
    (``:=``) of a name an inner function declares ``nonlocal`` leaves that declaration with
    nothing to refer to.

    Raises:
        SyntaxError: if the source does not parse. Text that starts with a byte order mark does
            not; decode such files as ``utf-8-sig``.
    """
    text = SourceText(source)
    edits: list[tuple[tuple[int, int], str]] = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Return) or node.value is None:
            continue
        if isinstance(node.value, ast.Constant):
            continue
        start, end = text.node_span(node.value)
        # The value starts right after the "n" of "return" in "return[1]".
        edits.append(((start, end), " None" if source[start - 1].isalnum() else "None"))
    return tuple(
        text.replace(OPERATOR_NAME, span, replacement) for span, replacement in sorted(edits)
    )
