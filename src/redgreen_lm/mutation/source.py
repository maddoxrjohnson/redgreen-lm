"""Python source text addressed by AST position, and the mutants made from it."""

import ast
import re
import threading
import warnings
from bisect import bisect_right
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass

type Span = tuple[int, int]
"""The start and end offsets of a stretch of source text, the end exclusive."""

type Edit = tuple[Span, str]
"""A stretch of source text and what to put in its place."""

PYTHON_NEWLINE = re.compile(r"\r\n|\r|\n")
"""A line ending, as Python counts source lines."""

# What can sit between two operands besides the operator: whitespace, line continuations,
# parentheses and comments. Possessive quantifiers keep a failed match linear.
_FILLER = r"(?:[\s\\()]++|#[^\r\n]*+)*+"
# The same between the two words of one operator, where no parenthesis can stand.
_WORD_GAP = r"(?:[\s\\]++|#[^\r\n]*+)++"


_FILTERS = threading.RLock()
"""Held while the warning filters are changed: the whole process shares them."""


@contextmanager
def quiet_compiler() -> Iterator[None]:
    """Ignore ``SyntaxWarning`` inside the block, then restore the caller's warning filters.

    The parser and compiler warn about valid code, such as an invalid escape in a string or
    ``x is 1``; each mutant of such code would otherwise print the warning again, or raise it
    under ``-W error``. Threads that use this wait for one another; it is not safe beside
    other code that changes the filters in another thread.
    """
    with _FILTERS, warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        yield


@dataclass(frozen=True, slots=True)
class Position:
    """A place in source text. Lines and columns start at 1, as in Stryker mutation reports.

    Attributes:
        line: Line number, from 1.
        column: Column in Unicode code points (not bytes or UTF-16 units), from 1.
    """

    line: int
    column: int


@dataclass(frozen=True, slots=True)
class Mutant:
    """A copy of some source with one small deliberate defect.

    Attributes:
        operator: Name of the mutation operator that made the change.
        start: Where the replaced text starts in the original source.
        end: Where the replaced text ends in the original source, exclusive.
        original: The replaced text.
        replacement: The text put in its place.
        source: The whole mutated source; it differs from the original only in the replaced text.
    """

    operator: str
    start: Position
    end: Position
    original: str
    replacement: str
    source: str


class SourceText:
    """Source text with its lines split the way the Python parser splits them.

    The parser ends a line only at a line feed, a carriage return or the pair. ``str.splitlines``
    also splits at characters such as form feeds, which would shift every later line.
    """

    def __init__(self, text: str) -> None:
        """Index the lines of ``text``."""
        self.text = text
        self._line_starts = [0, *(match.end() for match in PYTHON_NEWLINE.finditer(text))]

    def node_span(self, node: ast.expr | ast.stmt | ast.pattern) -> Span:
        """Return the start and end offsets of a node, without any parentheses around it.

        Raises:
            ValueError: if the node has no end position, or is on a line this source lacks.
        """
        if node.end_lineno is None or node.end_col_offset is None:
            raise ValueError("the node has no end position")
        return (
            self._offset(node.lineno, node.col_offset),
            self._offset(node.end_lineno, node.end_col_offset),
        )

    def operator_span(self, left: ast.expr, symbol: str, right: ast.expr) -> Span:
        """Return the start and end offsets of the operator ``symbol`` between two operands.

        The two words of ``is not`` and ``not in`` may have whitespace, line continuations and
        comments between them, which the span then includes.

        Raises:
            ValueError: if the text between the operands is not exactly one ``symbol`` with
                optional whitespace, line continuations, parentheses and comments around it.
        """
        _, gap_start = self.node_span(left)
        gap_end = self._offset(right.lineno, right.col_offset)
        words = _WORD_GAP.join(re.escape(word) for word in symbol.split())
        gap = re.compile(rf"{_FILLER}({words}){_FILLER}")
        match = gap.fullmatch(self.text, gap_start, gap_end)
        if match is None:
            raise ValueError(f"no single {symbol!r} in {self.text[gap_start:gap_end]!r}")
        return match.span(1)

    def apart(self, start: int, replacement: str) -> str:
        """Return ``replacement``, with a space first if the text before ``start`` needs one.

        A keyword or number can touch the text to replace, as in ``if-x`` and ``0and x``. The
        space is added when both of the characters that would meet are alphanumeric.
        """
        touches = self.text[start - 1 : start].isalnum() and replacement[:1].isalnum()
        return f" {replacement}" if touches else replacement

    def mutants(self, operator: str, edits: Iterable[Edit]) -> tuple[Mutant, ...]:
        """Return one mutant per edit, in source order, with each replacement put in as given."""
        return tuple(
            self.replace(operator, span, replacement) for span, replacement in sorted(edits)
        )

    def replace(self, operator: str, span: Span, replacement: str) -> Mutant:
        """Return the mutant that puts ``replacement`` in place of the text at ``span``."""
        start, end = span
        return Mutant(
            operator=operator,
            start=self._position(start),
            end=self._position(end),
            original=self.text[start:end],
            replacement=replacement,
            source=self.text[:start] + replacement + self.text[end:],
        )

    def _offset(self, lineno: int, col_offset: int) -> int:
        """Convert an AST position (line from 1, column in UTF-8 bytes from 0) to an offset."""
        if lineno > len(self._line_starts):
            raise ValueError(f"the source has no line {lineno}")
        start = self._line_starts[lineno - 1]
        # A character takes at least one byte, so this slice covers the whole prefix.
        prefix = self.text[start : start + col_offset].encode("utf-8")[:col_offset]
        return start + len(prefix.decode("utf-8"))

    def _position(self, offset: int) -> Position:
        """Convert a text offset to a position."""
        line = bisect_right(self._line_starts, offset)
        return Position(line=line, column=offset - self._line_starts[line - 1] + 1)
