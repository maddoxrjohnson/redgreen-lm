"""Tests for redgreen_lm.backends.base."""

import json
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from redgreen_lm.backends.base import (
    Backend,
    ChatMessage,
    GenerationRequest,
    GenerationResult,
    StubBackend,
    stub_system,
)
from redgreen_lm.common.hashing import JsonValue, content_id
from redgreen_lm.common.records import GenerationParams, GenerationRecord, SystemSpec, Usage

INPUT_A = content_id("input a")
INPUT_B = content_id("input b")
SYSTEM_MSG = ChatMessage(role="system", content="You diagnose failed CI jobs.")
USER_MSG = ChatMessage(role="user", content="FAILED test_x - AssertionError")
ASSISTANT_MSG = ChatMessage(role="assistant", content="A flaky test.")


SCHEMA: dict[str, JsonValue] = {"type": "object", "required": ["category"]}


def system(max_output_tokens: int = 4, schema_id: str | None = None) -> SystemSpec:
    return stub_system(
        "diagnose-v1",
        content_id("Diagnose this log: {log}"),
        GenerationParams(temperature=0.0, max_output_tokens=max_output_tokens),
        schema_id,
    )


def request(**changes: Any) -> GenerationRequest:
    fields: dict[str, Any] = {
        "input_id": INPUT_A,
        "system": system(),
        "sample_index": 0,
        "messages": (SYSTEM_MSG, USER_MSG),
    }
    return GenerationRequest(**(fields | changes))


def result(**changes: Any) -> GenerationResult:
    fields: dict[str, Any] = {
        "output_text": "flaky test",
        "finish_reason": "stop",
        "usage": Usage(input_tokens=9, output_tokens=2),
        "latency_ms": 12.5,
    }
    return GenerationResult(**(fields | changes))


def test_golden_request_id() -> None:
    # Literal id: changing it means the request schema or its hashing changed.
    assert (
        request().request_id
        == "sha256:d2dd405fda22edfc5b842a32071cf1587d7e302c0d752caaf880d6878c0e6391"
    )


def with_schema(**changes: Any) -> GenerationRequest:
    return request(system=system(schema_id=content_id(SCHEMA)), response_schema=SCHEMA, **changes)


def test_request_id_leaves_none_out() -> None:
    assert request().request_id == request(response_schema=None).request_id
    assert with_schema().request_id != request().request_id
    assert request(sample_index=1).request_id != request().request_id


def test_response_schema_is_part_of_the_system() -> None:
    assert with_schema().system.system_id != request().system.system_id
    with pytest.raises(ValidationError, match="is set but response_schema is not"):
        request(system=system(schema_id=content_id(SCHEMA)))
    with pytest.raises(ValidationError, match="does not hash to"):
        request(response_schema=SCHEMA)
    with pytest.raises(ValidationError, match="does not hash to"):
        request(system=system(schema_id=content_id(SCHEMA)), response_schema={"type": "string"})


@pytest.mark.parametrize(
    ("messages", "message"),
    [
        ((), "at least 1 item"),
        ((USER_MSG, SYSTEM_MSG), "only be the first"),
        ((SYSTEM_MSG, SYSTEM_MSG, USER_MSG), "only be the first"),
        ((SYSTEM_MSG,), "last message must be a user message"),
        ((ASSISTANT_MSG,), "last message must be a user message"),
        ((SYSTEM_MSG, USER_MSG, ASSISTANT_MSG), "last message must be a user message"),
    ],
    ids=["empty", "system-not-first", "two-system", "system-only", "assistant-only", "prefill"],
)
def test_bad_messages_are_rejected(messages: tuple[ChatMessage, ...], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        request(messages=messages)


def test_good_messages_are_accepted() -> None:
    assert request(messages=[USER_MSG]).messages == (USER_MSG,)
    turns = (SYSTEM_MSG, USER_MSG, ASSISTANT_MSG, USER_MSG)
    assert request(messages=turns).messages == turns


@pytest.mark.parametrize(
    "build",
    [
        lambda: ChatMessage(role="user", content="x", name="y"),  # type: ignore[call-arg]
        lambda: request(notes="x"),
        lambda: result(notes="x"),
    ],
)
def test_extra_fields_are_rejected(build: Any) -> None:
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        build()


def test_request_round_trips_through_json() -> None:
    original = with_schema()
    text = original.model_dump_json(exclude_none=True)
    assert GenerationRequest.model_validate_json(text) == original
    assert GenerationRequest.model_validate(json.loads(text)) == original  # lists from JSON
    assert GenerationRequest.model_validate_json(original.model_dump_json()) == original


def test_requests_hash_by_request_id() -> None:
    assert hash(with_schema()) == hash(with_schema()) == hash(with_schema().request_id)
    assert len({with_schema(), with_schema(), request()}) == 2


def test_error_is_set_exactly_on_error() -> None:
    assert result(finish_reason="error", error="timeout").error == "timeout"
    with pytest.raises(ValidationError, match="error must be set"):
        result(finish_reason="error")
    with pytest.raises(ValidationError, match="error must be set"):
        result(error="timeout")


@pytest.mark.parametrize(
    "changes",
    [
        {"output_text": "\ud800"},
        {"finish_reason": "error", "error": "\ud800"},
        {"meta": {"x": "\ud800"}},
        {"meta": {"x": float("nan")}},
    ],
)
def test_result_rejects_text_a_record_cannot_hash(changes: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        result(**changes)


@pytest.mark.parametrize(
    "changes", [{}, {"finish_reason": "error", "error": "timeout", "output_text": ""}]
)
def test_to_record_copies_request_and_result(changes: dict[str, Any]) -> None:
    req, res = request(sample_index=3), result(**changes)
    record = res.to_record(req)
    assert isinstance(record, GenerationRecord)
    assert record.id == record.compute_id()
    assert (record.input_id, record.system, record.sample_index) == (
        req.input_id,
        req.system,
        req.sample_index,
    )
    dumped = record.model_dump(include=set(GenerationResult.model_fields))
    assert GenerationResult.model_validate(dumped) == res


def test_result_meta_reaches_the_record_unhashed() -> None:
    meta: dict[str, JsonValue] = {"provider_request_id": "req-1", "batch_id": "b-7"}
    record = result(meta=meta).to_record(request())
    assert record.meta == meta
    assert record.id == result().to_record(request()).id


def test_stub_is_a_backend() -> None:
    backend: Backend = StubBackend({})
    assert isinstance(backend, Backend)
    assert backend.name == "stub"
    assert system().model_dump(include={"backend", "model", "weights"}) == {
        "backend": "stub",
        "model": "stub",
        "weights": "none",
    }


def test_stub_keeps_order_and_uses_default() -> None:
    backend = StubBackend({INPUT_A: "a", INPUT_B: "b"}, default="other")
    inputs = [INPUT_B, INPUT_A, content_id("c"), INPUT_B]
    results = backend.generate([request(input_id=i, sample_index=n) for n, i in enumerate(inputs)])
    assert [r.output_text for r in results] == ["b", "a", "other", "b"]
    assert backend.generate([]) == []


def test_stub_without_response_returns_an_error_result() -> None:
    (res,) = StubBackend({INPUT_B: "b"}).generate([request()])
    assert (res.finish_reason, res.error, res.output_text) == ("error", "no stub response", "")
    assert res.usage == Usage(input_tokens=9, output_tokens=0)


def test_stub_truncates_to_max_output_tokens() -> None:
    long, exact = StubBackend(
        {INPUT_A: "one  two\nthree four five six", INPUT_B: "a b\tc d"}
    ).generate([request(), request(input_id=INPUT_B)])
    assert (long.output_text, long.finish_reason) == ("one two three four", "length")
    assert long.usage == Usage(input_tokens=9, output_tokens=4)
    assert (exact.output_text, exact.finish_reason) == ("a b\tc d", "stop")
    assert exact.usage.output_tokens == 4


def test_stub_rejects_other_backends_before_any_work() -> None:
    other = request(system=system().model_copy(update={"backend": "local"}))
    with pytest.raises(ValueError, match="'local' is not 'stub'"):
        StubBackend({}, default="x").generate([request(), other])


def test_stub_rejects_duplicate_requests_before_any_work() -> None:
    with pytest.raises(ValueError, match="duplicate request"):
        StubBackend({}, default="x").generate([request(), request(sample_index=1), request()])


def test_stub_copies_its_responses() -> None:
    responses = {INPUT_A: "first"}
    backend = StubBackend(responses)
    responses[INPUT_A] = "second"
    assert backend.generate([request()])[0].output_text == "first"


@given(
    st.lists(st.text() | st.none(), min_size=1, max_size=5),
    st.integers(min_value=1, max_value=8),
)
def test_stub_output_properties(texts: list[str | None], limit: int) -> None:
    inputs = [content_id(f"input {n}") for n in range(len(texts))]
    responses = {i: t for i, t in zip(inputs, texts, strict=True) if t is not None}
    requests = [
        request(input_id=i, sample_index=n, system=system(limit)) for n, i in enumerate(inputs)
    ]
    results = StubBackend(responses).generate(requests)
    assert len(results) == len(requests)
    for text, res in zip(texts, results, strict=True):  # one result per request, in order
        assert res.usage.output_tokens <= limit
        if text is None:
            assert res.finish_reason == "error"
            continue
        assert (res.finish_reason == "length") == (len(text.split()) > limit)
        if res.finish_reason == "stop":
            assert res.output_text == text
        else:
            assert res.output_text == " ".join(text.split()[:limit])
