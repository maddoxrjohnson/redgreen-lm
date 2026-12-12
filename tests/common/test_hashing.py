"""Tests for redgreen_lm.common.hashing."""

import hashlib
import json
from pathlib import Path

import pytest
from hypothesis import given
from record_samples import json_values

from redgreen_lm.common.hashing import (
    JsonValue,
    canonical_json,
    content_id,
    file_sha256,
    is_content_id,
)


def reverse_keys(value: JsonValue) -> JsonValue:
    """Rebuild value with every dict's insertion order reversed."""
    if isinstance(value, dict):
        return {key: reverse_keys(value[key]) for key in reversed(list(value))}
    if isinstance(value, list):
        return [reverse_keys(item) for item in value]
    return value


@given(json_values)
def test_key_order_does_not_change_encoding(value: JsonValue) -> None:
    assert canonical_json(reverse_keys(value)) == canonical_json(value)
    assert content_id(reverse_keys(value)) == content_id(value)


@given(json_values)
def test_canonical_json_round_trips(value: JsonValue) -> None:
    encoded = canonical_json(value)
    assert json.loads(encoded) == value
    assert canonical_json(json.loads(encoded)) == encoded


def test_canonical_form() -> None:
    assert canonical_json({"b": [1, 2.5, None], "a": True}) == b'{"a":true,"b":[1,2.5,null]}'


def test_unicode_is_kept_not_escaped() -> None:
    text = "caf" + chr(0xE9) + " " + chr(0x2713)  # e-acute and a check mark
    assert canonical_json({"name": text}) == b'{"name":"caf\xc3\xa9 \xe2\x9c\x93"}'


def test_nothing_is_normalised() -> None:
    assert content_id("e" + chr(0x301)) != content_id(chr(0xE9))  # decomposed vs composed
    assert content_id(-0.0) != content_id(0.0)
    assert content_id(1) != content_id(1.0)


@pytest.mark.parametrize(
    ("value", "message"),
    [
        ({1: "a"}, r"\$: dict key 1 is not a str"),
        ({"a": {None: 1}}, r"\$\['a'\]: dict key None"),
        ((1, 2), "tuple is not a JSON type"),
        ({"a": [1, {2, 3}]}, r"\$\['a'\]\[1\]: set is not a JSON type"),
        (b"raw", "bytes is not a JSON type"),
        (object(), "object is not a JSON type"),
        (float("nan"), "not finite"),
        ([float("inf")], r"\$\[0\]: float inf is not finite"),
        ({"a": -float("inf")}, "not finite"),
        ("\ud800", "not valid UTF-8"),
        ({"\udfff": 1}, "not valid UTF-8"),
    ],
)
def test_rejects_non_json(value: object, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        canonical_json(value)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=message):
        content_id(value)  # type: ignore[arg-type]


def test_rejects_subclasses_of_json_types() -> None:
    class Label(str):
        pass

    with pytest.raises(ValueError, match="Label is not a JSON type"):
        canonical_json([Label("x")])


def test_content_id_form() -> None:
    value: JsonValue = {"a": 1}
    digest = hashlib.sha256(b'{"a":1}').hexdigest()
    assert content_id(value) == f"sha256:{digest}"
    assert is_content_id(content_id(value))


@pytest.mark.parametrize(
    "text",
    [
        "",
        "sha256:",
        "sha256:" + "a" * 63,
        "sha256:" + "a" * 65,
        "sha256:" + "A" * 64,
        "sha1:" + "a" * 64,
        "sha256:" + "a" * 64 + "\n",
        " sha256:" + "a" * 64,
    ],
)
def test_is_content_id_rejects(text: str) -> None:
    assert not is_content_id(text)


def test_file_sha256_hashes_bytes(tmp_path: Path) -> None:
    data = canonical_json({"x": ["y", 1]}) + bytes(range(256)) * 5000
    target = tmp_path / "data.bin"
    target.write_bytes(data)
    assert file_sha256(target) == "sha256:" + hashlib.sha256(data).hexdigest()
    assert file_sha256(str(target)) == file_sha256(target)
    small = tmp_path / "small.json"
    small.write_bytes(canonical_json([1, "a"]))
    assert file_sha256(small) == content_id([1, "a"])
