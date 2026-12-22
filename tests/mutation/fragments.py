"""Helpers that build source text for the property tests of the mutation families."""

from collections.abc import Iterable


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
