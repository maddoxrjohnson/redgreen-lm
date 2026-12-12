"""Canonical JSON encoding and SHA-256 content ids for values and files."""

import hashlib
import json
import math
import re
from pathlib import Path

type JsonValue = bool | int | float | str | list[JsonValue] | dict[str, JsonValue] | None

CONTENT_ID_PATTERN = r"^sha256:[0-9a-f]{64}$"
"""The form of every content id: ``sha256:`` and 64 lowercase hex digits."""


_JSON_TYPES = (type(None), bool, int, float, str, list, dict)


def _check_json(value: object, path: str) -> None:
    """Raise ValueError, naming the path, if value is not plain finite JSON."""
    if type(value) not in _JSON_TYPES:  # exact types: subclasses may not encode as they look
        raise ValueError(f"{path}: {type(value).__name__} is not a JSON type")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{path}: float {value!r} is not finite")
    if isinstance(value, str):
        _check_str(value, path)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _check_json(item, f"{path}[{index}]")
    elif isinstance(value, dict):
        for key, item in value.items():
            if type(key) is not str:
                raise ValueError(f"{path}: dict key {key!r} is not a str")
            _check_str(key, f"{path} key {key!r}")
            _check_json(item, f"{path}[{key!r}]")


def _check_str(value: str, path: str) -> None:
    """Raise ValueError if value cannot be encoded as UTF-8 (for example a lone surrogate)."""
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError(f"{path}: string is not valid UTF-8: {exc.reason}") from exc


def canonical_json(value: JsonValue) -> bytes:
    """Encode value as canonical JSON: sorted keys, no spaces, UTF-8, non-ASCII kept as is.

    Nothing is normalised, so values that compare equal in Python can still encode, and
    hash, differently: two Unicode spellings of the same text, ``0.0`` and ``-0.0``, and
    ``1`` and ``1.0``.

    Raises:
        ValueError: if value holds anything but None, bool, int, finite float, str, list and
            dict with str keys, or a string that is not valid UTF-8. The message names the path.
    """
    _check_json(value, "$")
    text = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )
    return text.encode("utf-8")


def content_id(value: JsonValue) -> str:
    """Return the content id of value: ``sha256:`` and the hex digest of its canonical JSON."""
    return "sha256:" + hashlib.sha256(canonical_json(value)).hexdigest()


def is_content_id(value: str) -> bool:
    """Return whether value has the content id form."""
    return re.fullmatch(CONTENT_ID_PATTERN, value) is not None


def file_sha256(path: Path | str) -> str:
    """Return the SHA-256 of a file's bytes in content id form, reading it in chunks."""
    with Path(path).open("rb") as handle:
        return "sha256:" + hashlib.file_digest(handle, "sha256").hexdigest()
