"""The backend protocol, its request and result schemas, and a deterministic stub backend."""

from collections.abc import Mapping, Sequence
from typing import Annotated, Literal, Protocol, Self, runtime_checkable

from pydantic import BaseModel, BeforeValidator, Field, model_validator

from redgreen_lm.common.hashing import JsonValue, canonical_json, content_id
from redgreen_lm.common.records import (
    STRICT_CONFIG,
    ContentId,
    FinishReason,
    GenerationParams,
    GenerationRecord,
    Name,
    NonNegFloat,
    NonNegInt,
    SystemSpec,
    Usage,
    tuple_from_list,
)


class ChatMessage(BaseModel):
    """One message of a chat prompt."""

    model_config = STRICT_CONFIG

    role: Literal["system", "user", "assistant"]
    content: str


class GenerationRequest(BaseModel):
    """One sample a backend is asked to generate.

    Attributes:
        input_id: ``TaskRecord.input_id`` of the inputs the prompt was built from.
        system: The system to run; its ``backend`` must name the backend that runs it.
        sample_index: Index of this sample among the samples drawn for the inputs.
        messages: The chat prompt: at most one system message, only first, and a user
            message last. Prefilling the assistant's answer is not supported.
        response_schema: JSON schema the output must follow, or None for free text; set
            exactly when ``system.response_schema_sha256`` is, and hashing to it.

    Requests hash by ``request_id``. Dict fields cannot be frozen: never mutate a request.
    """

    model_config = STRICT_CONFIG

    input_id: ContentId
    system: SystemSpec
    sample_index: NonNegInt
    messages: Annotated[
        tuple[ChatMessage, ...], BeforeValidator(tuple_from_list), Field(min_length=1)
    ]
    response_schema: dict[str, JsonValue] | None = None

    @model_validator(mode="after")
    def _check_request(self) -> Self:
        """Check the message order and that the response schema matches the system."""
        if any(message.role == "system" for message in self.messages[1:]):
            raise ValueError("a system message may only be the first message")
        if self.messages[-1].role != "user":
            raise ValueError("the last message must be a user message")
        expected = self.system.response_schema_sha256
        if self.response_schema is None:
            if expected is not None:
                raise ValueError("system.response_schema_sha256 is set but response_schema is not")
        elif content_id(self.response_schema) != expected:
            raise ValueError("response_schema does not hash to system.response_schema_sha256")
        return self

    @property
    def request_id(self) -> str:
        """Content id of this request, under the same hash rule as records."""
        return content_id(self.model_dump(mode="json", exclude_none=True))

    def __hash__(self) -> int:
        """Hash by request id."""
        return hash(self.request_id)


class GenerationResult(BaseModel):
    """What a backend returns for one request; see ``GenerationRecord`` for the fields.

    Attributes:
        latency_ms: Wall-clock milliseconds from submitting the request to receiving its
            result. Batch backends report submit-to-collect time, which reports must not
            compare with the latency of synchronous requests.
        meta: Notes such as the provider's request id, the served model snapshot, a batch id
            or timestamps; copied to the record's ``meta``, so not hashed.
    """

    model_config = STRICT_CONFIG

    output_text: str
    finish_reason: FinishReason
    error: Name | None = None
    usage: Usage
    latency_ms: NonNegFloat
    meta: dict[str, JsonValue] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check_error(self) -> Self:
        """Require an error message exactly when the generation failed, and writable text.

        Text and ``meta`` are checked here, so that a value the record could not hash (such as
        a lone surrogate) fails inside the backend rather than later in ``to_record``.
        """
        if (self.finish_reason == "error") != (self.error is not None):
            raise ValueError('error must be set exactly when finish_reason is "error"')
        canonical_json({"output_text": self.output_text, "error": self.error, "meta": self.meta})
        return self

    def to_record(self, request: GenerationRequest) -> GenerationRecord:
        """Return the generation record of this result for the request that produced it."""
        return GenerationRecord(
            input_id=request.input_id,
            system=request.system,
            sample_index=request.sample_index,
            output_text=self.output_text,
            finish_reason=self.finish_reason,
            error=self.error,
            usage=self.usage,
            latency_ms=self.latency_ms,
            meta=self.meta,
        )


@runtime_checkable
class Backend(Protocol):
    """An inference backend. It works in batches only; a single call is a batch of one."""

    @property
    def name(self) -> str:
        """The name requests carry in ``system.backend`` to be run by this backend."""
        ...

    def generate(self, requests: Sequence[GenerationRequest]) -> list[GenerationResult]:
        """Generate one result per request, in the order of the requests.

        Failures of the model or its API are returned as results with ``finish_reason``
        ``"error"``, never raised, so one failed request does not lose the batch. Each
        result's ``latency_ms`` runs from submitting its request to receiving its result.

        Request ids are unique within a batch, so a batch API that needs a short custom id
        can use the bare hex digest of ``request_id``.

        Raises:
            ValueError: before any request is run, if two requests share a ``request_id``,
                or if any request cannot be run exactly as its system specifies: another
                backend, a model, revision or adapter this backend does not serve, or a
                response schema or seed it cannot enforce. A caller whose backend has no
                seeds sets ``seed=None``.
        """
        ...


class StubBackend:
    """A deterministic test double: canned responses by input id, no network or clock.

    Tokens are whitespace-separated words. An output longer than ``max_output_tokens`` is cut
    to that many words, joined by single spaces, and finishes with ``"length"``. Of the system,
    only the backend's name is checked: any model, revision, adapter and seed is accepted, and the
    canned text is returned whether or not it follows the response schema.
    """

    def __init__(self, responses: Mapping[str, str], default: str | None = None) -> None:
        """Answer each request with ``responses[input_id]``, else ``default``, else an error."""
        self._responses = dict(responses)
        self._default = default

    @property
    def name(self) -> str:
        """Always ``"stub"``."""
        return "stub"

    def generate(self, requests: Sequence[GenerationRequest]) -> list[GenerationResult]:
        """Return the canned response for each request; see ``Backend.generate``."""
        request_ids: set[str] = set()
        for request in requests:
            if request.system.backend != self.name:
                raise ValueError(f"backend {request.system.backend!r} is not {self.name!r}")
            if (request_id := request.request_id) in request_ids:
                raise ValueError(f"duplicate request {request_id}")
            request_ids.add(request_id)
        return [self._generate_one(request) for request in requests]

    def _generate_one(self, request: GenerationRequest) -> GenerationResult:
        input_tokens = sum(len(message.content.split()) for message in request.messages)
        text = self._responses.get(request.input_id, self._default)
        if text is None:
            return GenerationResult(
                output_text="",
                finish_reason="error",
                error="no stub response",
                usage=Usage(input_tokens=input_tokens, output_tokens=0),
                latency_ms=0.0,
            )
        tokens = text.split()
        limit = request.system.params.max_output_tokens
        finish_reason: FinishReason = "stop"
        if len(tokens) > limit:
            tokens, text, finish_reason = tokens[:limit], " ".join(tokens[:limit]), "length"
        return GenerationResult(
            output_text=text,
            finish_reason=finish_reason,
            usage=Usage(input_tokens=input_tokens, output_tokens=len(tokens)),
            latency_ms=0.0,
        )


def stub_system(
    prompt_template: str,
    prompt_sha256: str,
    params: GenerationParams,
    response_schema_sha256: str | None = None,
) -> SystemSpec:
    """Return the system spec of the stub backend with a prompt and sampling settings."""
    return SystemSpec(
        backend="stub",
        model="stub",
        weights="none",
        prompt_template=prompt_template,
        prompt_sha256=prompt_sha256,
        params=params,
        response_schema_sha256=response_schema_sha256,
    )
