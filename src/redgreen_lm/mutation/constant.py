"""Constant mutants: each number, truth value, string or bytes literal gets another value."""

import ast
from collections.abc import Callable, Iterable

from redgreen_lm.mutation.source import Mutant, SourceText

OPERATOR_NAME = "constant"
"""``Mutant.operator`` of every mutant this module makes."""

# How to write an integer in the base its literal starts with. Any other literal is decimal.
_BASES: dict[str, Callable[[int], str]] = {"0x": hex, "0o": oct, "0b": bin}


def constant_mutants(source: str) -> tuple[Mutant, ...]:
    """Return one mutant per literal whose value can be changed, in source order.

    An integer grows by 1 and keeps its base, so ``9`` becomes ``10`` and ``0xff`` becomes
    ``0x100``. A float grows by 1 as well, unless it is too large for that to make a difference.
    A minus sign is not part of the literal: ``-1`` becomes ``-2``. ``True`` and ``False``
    replace each other. A string or bytes literal becomes empty, and an empty one becomes
    ``"mutant"`` or ``b"mutant"``. Strings joined by standing side by side are one literal.

    ``None``, ``...``, imaginary numbers and literals that are a whole statement, such as
    docstrings, are left alone. So are annotations, type parameters and ``type`` statements,
    which rarely affect what code does. In an f-string only the literals inside its expressions
    change, not its text or formats.

    In a self-documenting f-string such as ``f"{a + 1=}"`` the echoed text changes as well.

    Raises:
        SyntaxError: if the source does not parse. Text that starts with a byte order mark does
            not; decode such files as ``utf-8-sig``.
    """
    text = SourceText(source)
    edits: list[tuple[tuple[int, int], str]] = []
    skipped: set[ast.AST] = set()
    # ast.walk yields parents before children, so a skipped node can pass it on to its own.
    for node in ast.walk(ast.parse(source)):
        if node in skipped:
            skipped.update(ast.iter_child_nodes(node))
            continue
        skipped.update(_skipped_children(node))
        if not isinstance(node, ast.Constant | ast.MatchSingleton):
            continue
        start, end = text.node_span(node)
        replacement = _replacement(node.value, source[start:end])
        if replacement is None:
            continue
        # In "if.5:" the keyword touches the number and would run into the "1" of "1.5".
        space = " " if source[start - 1 : start].isalnum() and replacement[0].isalnum() else ""
        edits.append(((start, end), space + replacement))
    return tuple(
        text.replace(OPERATOR_NAME, span, replacement) for span, replacement in sorted(edits)
    )


def _skipped_children(node: ast.AST) -> Iterable[ast.AST]:
    """Return the children of the node that hold no literal to mutate, at any depth."""
    if isinstance(node, ast.Expr):
        return [node.value] if isinstance(node.value, ast.Constant) else []
    if isinstance(node, ast.JoinedStr):
        return [value for value in node.values if isinstance(value, ast.Constant)]
    if isinstance(node, ast.FormattedValue):
        # Newer Python releases give a format with a "\N{...}" escape as a bare constant.
        return [node.format_spec] if isinstance(node.format_spec, ast.Constant) else []
    if isinstance(node, ast.arg | ast.AnnAssign):
        return [node.annotation] if node.annotation else []
    if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
        return [*node.type_params, *([node.returns] if node.returns else [])]
    if isinstance(node, ast.ClassDef):
        return node.type_params
    if isinstance(node, ast.TypeAlias):
        return ast.iter_child_nodes(node)
    return []


def _replacement(value: object, literal: str) -> str | None:
    """Return the text of a literal with another value, or None to leave this one alone."""
    if isinstance(value, bool):  # before int, which bool is a kind of
        return str(not value)
    if isinstance(value, int):
        return _BASES.get(literal[:2].lower(), str)(value + 1)
    if isinstance(value, float):
        return repr(value + 1.0) if value + 1.0 != value else None
    if isinstance(value, str):
        return '""' if value else '"mutant"'
    if isinstance(value, bytes):
        return 'b""' if value else 'b"mutant"'
    return None
