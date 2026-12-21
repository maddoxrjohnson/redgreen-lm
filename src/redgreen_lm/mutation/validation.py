"""Removed validation mutants: each check that rejects bad input or state is taken out."""

import ast

from redgreen_lm.mutation.removal import removal_mutants
from redgreen_lm.mutation.source import Mutant

OPERATOR_NAME = "validation"
"""``Mutant.operator`` of every mutant this module makes."""

_ITERATION_ENDS = ("StopIteration", "StopAsyncIteration")


def validation_mutants(source: str) -> tuple[Mutant, ...]:
    """Return one mutant per check in the source, with that check taken out, in source order.

    Removed are every ``assert`` and every guard clause, in every body at every depth. A guard
    is an ``if`` without ``elif`` or ``else`` whose body ends in a ``raise`` with an exception,
    such as ``raise E``, ``raise E(...)`` or ``raise E from x``; it goes whole, its condition
    and body with it. A guard in an ``except`` handler is removed too: it raises a new error on
    a condition. A bare ``raise``, which passes on the error already raised, a ``raise`` that
    is not the last statement of such an ``if``, an ``if`` with ``elif`` or ``else``, an
    ``elif`` branch and an ``if`` that ends in anything other than ``raise`` stay: they are
    control flow.

    Some guards stay as well. A script entry point, an ``if`` whose condition is
    ``__name__ == "__main__"`` in either order, stays whatever it raises. A guard that raises
    ``StopIteration`` or ``StopAsyncIteration``, by name or as a call of that name, ends an
    iteration rather than rejecting bad input; ``SystemExit`` and qualified names such as
    ``x.StopIteration`` count as checks. An ``assert`` or a guard stays when its condition, or
    the message of the ``assert``, holds an assignment expression (``:=``) at any depth, since
    taking out the binding would usually make the code fail at once.

    How each statement leaves the text is described by ``removal_mutants``.

    Every mutant parses, but it may not compile: a guard's body can hold the only binding of a
    name that an inner function declares ``nonlocal``, which then has nothing to refer to.

    Raises:
        SyntaxError: if the source does not parse. Text that starts with a byte order mark does
            not; decode such files as ``utf-8-sig``.
    """
    return removal_mutants(source, OPERATOR_NAME, _is_check)


def _is_check(statement: ast.stmt) -> bool:
    """Return whether the statement is an ``assert`` or a guard whose condition binds no name."""
    match statement:
        case ast.Assert():
            # An assert holds only its condition and its message.
            checked: ast.AST = statement
        case ast.If(test, [*_, ast.Raise(ast.expr() as exception)], []):
            if _is_entry_point(test) or _ends_iteration(exception):
                return False
            checked = test
        case _:
            return False
    return not any(isinstance(node, ast.NamedExpr) for node in ast.walk(checked))


def _is_entry_point(test: ast.expr) -> bool:
    """Return whether the condition is ``__name__ == "__main__"``, in either order."""
    match test:
        case ast.Compare(ast.Name("__name__"), [ast.Eq()], [ast.Constant("__main__")]):
            return True
        case ast.Compare(ast.Constant("__main__"), [ast.Eq()], [ast.Name("__name__")]):
            return True
    return False


def _ends_iteration(exception: ast.expr) -> bool:
    """Return whether the raised exception is ``StopIteration`` or ``StopAsyncIteration``."""
    match exception:
        case ast.Name(name) | ast.Call(ast.Name(name)):
            return name in _ITERATION_ENDS
    return False
