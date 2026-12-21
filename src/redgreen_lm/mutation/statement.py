"""Removed statement mutants: each simple statement with an effect is taken out of the code."""

import ast

from redgreen_lm.mutation.removal import removal_mutants
from redgreen_lm.mutation.source import Mutant

OPERATOR_NAME = "statement"
"""``Mutant.operator`` of every mutant this module makes."""

_REMOVED = (ast.Assign, ast.AugAssign, ast.Delete, ast.Break, ast.Continue)


def statement_mutants(source: str) -> tuple[Mutant, ...]:
    """Return one mutant per removable statement in the source, in source order.

    Removed are expression statements (calls, ``await``, ``yield`` and so on, but not a lone
    constant such as a docstring or ``...``), assignments of every kind that store a value,
    ``del``, ``break`` and ``continue``, in every body at every depth. Imports, ``pass``,
    ``return``, ``raise``, ``assert``, bare annotations, declarations and compound statements
    stay.

    How each statement leaves the text is described by ``removal_mutants``.

    Every mutant parses, but it may not compile: removing the only binding of a name that an
    inner function declares ``nonlocal`` leaves that declaration with nothing to refer to.

    Raises:
        SyntaxError: if the source does not parse. Text that starts with a byte order mark does
            not; decode such files as ``utf-8-sig``.
    """
    return removal_mutants(source, OPERATOR_NAME, _is_removed)


def _is_removed(statement: ast.stmt) -> bool:
    """Return whether the statement is one this family takes out."""
    if isinstance(statement, ast.Expr):
        return not isinstance(statement.value, ast.Constant)
    if isinstance(statement, ast.AnnAssign):
        return statement.value is not None
    return isinstance(statement, _REMOVED)
