"""Mutants classified by their compiled bytecode, against the original and each other."""

import ast
import enum
import hashlib
import struct
from collections.abc import Iterable
from types import CodeType

from redgreen_lm.mutation.source import Mutant, quiet_compiler

_FILENAME = "<mutant>"


class Verdict(enum.StrEnum):
    """How a mutant's bytecode compares with the original's and with earlier mutants'."""

    DISTINCT = "distinct"
    """Bytecode unlike the original's and every earlier distinct mutant's."""
    EQUIVALENT = "equivalent"
    """The same bytecode as the original: no test can kill it."""
    DUPLICATE = "duplicate"
    """The same bytecode as an earlier distinct mutant: a kill would count twice."""
    COMPILE_ERROR = "compile_error"
    """The mutant does not parse or does not compile."""


def bytecode_verdicts(source: str, mutants: Iterable[Mutant]) -> tuple[Verdict, ...]:
    """Return one verdict per mutant, in the given order.

    Bytecode is compared with line numbers and column positions ignored, so a change of layout
    alone is ``equivalent``. The comparison is conservative: bytecode that differs only in a way
    the compiler could have optimised away is ``distinct``. Parsing and compiling ignore
    ``SyntaxWarning`` and restore the caller's warning filters. Results depend on the interpreter
    version; do not store them across versions.

    Mutants are compiled only with their positions reset, which skips CPython's check that
    ``from __future__`` imports come first; no operator family moves an import, so a mutant cannot
    break that rule unless the original does, and the original is compiled as written too.

    Args:
        source: The original Python source text.
        mutants: Mutants of ``source``, for example from ``mutate``.

    Raises:
        TypeError: if ``source`` is not a string.
        SyntaxError: if the original does not parse or compile. A mutant's ``SyntaxError`` gives
            ``compile_error`` instead; any other error propagates.
    """
    if not isinstance(source, str):
        raise TypeError(f"source must be a string, not {type(source).__name__}")
    with quiet_compiler():
        compile(source, _FILENAME, "exec", optimize=0, dont_inherit=True)
    original = _digest(source)
    seen: set[bytes] = set()
    verdicts: list[Verdict] = []
    for mutant in mutants:
        try:
            digest = _digest(mutant.source)
        except SyntaxError:
            verdicts.append(Verdict.COMPILE_ERROR)
            continue
        if digest == original:
            verdicts.append(Verdict.EQUIVALENT)
        elif digest in seen:
            verdicts.append(Verdict.DUPLICATE)
        else:
            seen.add(digest)
            verdicts.append(Verdict.DISTINCT)
    return tuple(verdicts)


def _digest(source: str) -> bytes:
    """Return the SHA-256 of the canonical form of ``source``'s bytecode, positions ignored."""
    with quiet_compiler():
        tree = ast.parse(source, _FILENAME)
        for node in ast.walk(tree):
            if "lineno" in node._attributes:
                node.lineno = node.end_lineno = 1  # type: ignore[attr-defined]
                node.col_offset = node.end_col_offset = 0  # type: ignore[attr-defined]
        code = compile(tree, _FILENAME, "exec", optimize=0, dont_inherit=True)
    return hashlib.sha256(_canonical(code)).digest()


def _frame(tag: bytes, *parts: bytes) -> bytes:
    """Return a one-byte tag followed by each part, length-prefixed, so framing is unambiguous."""
    return tag + b"".join(len(part).to_bytes(8, "big") + part for part in parts)


def _children(value: object) -> tuple[object, ...] | None:
    """Return the values nested in a code object or constant, or ``None`` for a leaf."""
    if isinstance(value, CodeType):
        return value.co_consts
    if isinstance(value, tuple | frozenset):
        return tuple(value)
    if isinstance(value, slice):
        # Python 3.14 stores constant slices; their parts get the same care as other constants.
        return (value.start, value.stop, value.step)
    return None


def _canonical(code: CodeType) -> bytes:
    """Return a byte string that identifies ``code`` up to line numbers and positions.

    Constants are typed, so ``1``, ``True`` and ``1.0`` differ, and floats are compared by their
    bits, so ``0.0`` and ``-0.0`` differ and a NaN equals itself. Frozenset members keep their
    iteration order, which a loop over the set can observe: sets with the same members in another
    order are ``distinct``. For strings that order depends on the hash seed, so the verdict holds
    for this process's seed only; a test that depends on that order is flaky on the original
    too. Nesting is walked with an explicit stack, not recursion.
    """
    pending: list[tuple[object, bool]] = [(code, False)]
    done: list[bytes] = []
    while pending:
        value, expanded = pending.pop()
        children = _children(value)
        if children is None:
            done.append(_leaf(value))
        elif not expanded:
            pending.append((value, True))
            pending.extend((child, False) for child in children)
        else:
            # Children were pushed in order, so they finished in reverse.
            cut = len(done) - len(children)
            parts = done[cut:][::-1]
            del done[cut:]
            done.append(_combine(value, parts))
    return done[0]


def _combine(value: object, parts: list[bytes]) -> bytes:
    """Return the canonical form of a container from its children's canonical forms."""
    if isinstance(value, CodeType):
        header = (
            value.co_names,
            value.co_varnames,
            value.co_freevars,
            value.co_cellvars,
            value.co_argcount,
            value.co_posonlyargcount,
            value.co_kwonlyargcount,
            value.co_flags,
            value.co_name,
            value.co_qualname,
            value.co_stacksize,
        )
        header_part = ascii(header).encode()
        return _frame(b"c", value.co_code, value.co_exceptiontable, header_part, *parts)
    if isinstance(value, frozenset):
        return _frame(b"f", *parts)
    if isinstance(value, slice):
        return _frame(b"s", *parts)
    return _frame(b"t", *parts)


def _leaf(value: object) -> bytes:
    """Return the canonical form of a constant that holds no other constants, with its type."""
    if isinstance(value, int):
        # Hexadecimal has no digit limit; the type keeps 1 and True apart.
        text = format(value, "x").encode()
    elif isinstance(value, float):
        # The exact bits: 0.0 and -0.0 differ, and so do NaNs of other sign or payload.
        text = struct.pack("<d", value)
    elif isinstance(value, complex):
        text = struct.pack("<dd", value.real, value.imag)
    else:
        text = ascii(value).encode()
    return _frame(b"v", type(value).__qualname__.encode(), text)
