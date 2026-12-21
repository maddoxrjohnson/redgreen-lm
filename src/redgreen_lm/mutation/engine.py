"""Mutation entry point: every operator family applied to a source, in source order."""

import ast
from collections.abc import Callable, Iterable
from types import MappingProxyType

from redgreen_lm.mutation import (
    arguments,
    arithmetic,
    bound,
    comparison,
    constant,
    logical,
    negation,
    returns,
    statement,
    validation,
)
from redgreen_lm.mutation.source import Mutant, quiet_compiler

_FAMILIES: dict[str, Callable[[str], tuple[Mutant, ...]]] = {
    comparison.OPERATOR_NAME: comparison.comparison_boundary_mutants,
    arithmetic.OPERATOR_NAME: arithmetic.arithmetic_mutants,
    logical.OPERATOR_NAME: logical.logical_mutants,
    constant.OPERATOR_NAME: constant.constant_mutants,
    bound.OPERATOR_NAME: bound.bound_mutants,
    negation.OPERATOR_NAME: negation.negated_condition_mutants,
    statement.OPERATOR_NAME: statement.statement_mutants,
    returns.OPERATOR_NAME: returns.changed_return_mutants,
    validation.OPERATOR_NAME: validation.validation_mutants,
    arguments.OPERATOR_NAME: arguments.swapped_argument_mutants,
}

FAMILIES = MappingProxyType(_FAMILIES)
"""Each operator family's function by ``Mutant.operator`` name, in the order ties are broken."""


def mutate(source: str, operators: Iterable[str] | None = None) -> tuple[Mutant, ...]:
    """Return the mutants of ``source`` from the chosen operator families, in source order.

    Mutants are ordered by where the replaced text starts, then where it ends, then the family's
    place in ``FAMILIES``, then the family's own order. A mutant whose source text equals the
    original or an earlier mutant's is dropped, so each distinct source text comes out once, under
    the operator that came first in that order. Parsing ignores ``SyntaxWarning``, so code with an
    invalid escape prints nothing, even under ``-W error``; the caller's filters are restored.

    Args:
        source: Python source text.
        operators: Names of the families to apply, in any order; ``None`` means every family.
            An empty collection gives no mutants.

    Raises:
        TypeError: if ``source`` is not a string, or ``operators`` is a single string (which would
            be read as its characters), bytes, or holds anything other than strings. These are
            checked first, the source before ``operators``.
        ValueError: if ``operators`` names families that do not exist; the message lists them,
            sorted. This is checked before the source is parsed, so it wins over a
            ``SyntaxError``.
        SyntaxError: if the source does not parse, even when no family is chosen. No family has
            run by then. Text that starts with a byte order mark does not parse; decode such
            files as ``utf-8-sig``.
    """
    if not isinstance(source, str):
        raise TypeError(f"source must be a string, not {type(source).__name__}")
    if isinstance(operators, str | bytes | bytearray):
        raise TypeError("operators must be a collection of names, not a single string or bytes")
    chosen = frozenset(_FAMILIES if operators is None else operators)
    if not all(isinstance(name, str) for name in chosen):
        raise TypeError("operators must hold only names, as strings")
    unknown = sorted(name for name in chosen if name not in _FAMILIES)
    if unknown:
        listed = ", ".join(map(repr, unknown))
        raise ValueError(f"unknown operator names: {listed}; known: {', '.join(_FAMILIES)}")
    found: list[Mutant] = []
    with quiet_compiler():
        ast.parse(source)
        for name, family in _FAMILIES.items():
            if name in chosen:
                found.extend(family(source))
    found.sort(key=lambda m: (m.start.line, m.start.column, m.end.line, m.end.column))
    seen = {source}
    kept: list[Mutant] = []
    for mutant in found:
        if mutant.source not in seen:
            seen.add(mutant.source)
            kept.append(mutant)
    return tuple(kept)
