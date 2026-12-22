"""Helpers that build and address source text in the property tests of the mutation families."""

import re
from collections.abc import Iterable

from redgreen_lm.mutation.source import Position


def join(*parts: str) -> str:
    """Join source fragments, with a space only where two words would run together."""
    text = ""
    for part in parts:
        text += " " + part if text[-1:].isalnum() and part[:1].isalnum() else part
    return text


def fill(template: str, values: Iterable[str]) -> str:
    """Put the values in the template's slots; unlike ``str.format``, keep words apart.

    Only ``{}`` is a slot, so the other braces of an f-string stay. Values left over are not used.
    """
    first, *rest = template.split("{}")
    return join(first, *(part for pair in zip(values, rest, strict=False) for part in pair))


def offset(source: str, position: Position) -> int:
    """Convert a position to a text offset, splitting lines as the Python parser does."""
    starts = [0, *(match.end() for match in re.finditer(r"\r\n|\r|\n", source))]
    return starts[position.line - 1] + position.column - 1
