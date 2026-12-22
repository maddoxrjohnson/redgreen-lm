"""Record schemas shared by the generate, verify, score and report stages.

Every record carries a content id: the hash of its canonical JSON without ``id`` and ``meta``.
Constructing a record without an id computes it; loading one whose id does not match its
content fails validation. The id catches accidental corruption and records joined to the
wrong inputs; it is not a defence against deliberate tampering, since anyone who edits a
record can recompute an unkeyed hash.
"""

import copy
import re
import unicodedata
from collections.abc import Mapping
from typing import Annotated, Any, Literal, Self, final

from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    StringConstraints,
    TypeAdapter,
    ValidationInfo,
    model_validator,
)

from redgreen_lm.common.hashing import CONTENT_ID_PATTERN, JsonValue, canonical_json, content_id

ContentId = Annotated[str, StringConstraints(pattern=CONTENT_ID_PATTERN)]
"""A ``sha256:`` content id, as returned by ``content_id`` and ``file_sha256``."""

Name = Annotated[str, StringConstraints(min_length=1)]
"""A non-empty string that names something: a dataset, model, verifier or metric."""

NonNegInt = Annotated[int, Field(ge=0)]
NonNegFloat = Annotated[float, Field(ge=0)]
PositiveInt = Annotated[int, Field(gt=0)]

_DRIVE = re.compile(r"^[A-Za-z]:")
_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f\u061c\u200b-\u200f\u2028-\u202e\u2066-\u2069\ufeff]")
MAX_PATH_BYTES = 1024
MAX_SEGMENT_BYTES = 255


def _check_relative_path(path: str) -> str:
    """Reject absolute, Windows-style, non-normalised, overlong and ambiguous paths."""
    if _CONTROL.search(path):
        raise ValueError(f"path {path!r} contains a control character")
    if "\\" in path or _DRIVE.match(path):
        raise ValueError(f"path {path!r} is not a POSIX path")
    segments = path.split("/")
    if any(segment in ("", ".", "..") for segment in segments):
        raise ValueError(f"path {path!r} is not a normalised relative path")
    sizes = [len(segment.encode("utf-8")) for segment in segments]  # str rejects surrogates
    if sum(sizes) + len(sizes) - 1 > MAX_PATH_BYTES or max(sizes) > MAX_SEGMENT_BYTES:
        raise ValueError(
            f"path {path!r} is longer than {MAX_PATH_BYTES} bytes or has a "
            f"segment longer than {MAX_SEGMENT_BYTES} bytes"
        )
    if not unicodedata.is_normalized("NFC", path):
        raise ValueError(f"path {path!r} is not in Unicode normal form NFC")
    return path


RelativePath = Annotated[str, StringConstraints(min_length=1), AfterValidator(_check_relative_path)]
"""A relative POSIX path, compared exactly (case-sensitive, as on Linux).

It has no empty, ``.`` or ``..`` segments (so no leading or trailing ``/``), no backslash or
drive letter, no C0 or C1 control characters, no bidirectional formatting characters, none of
the zero-width characters U+200B to U+200D, no byte-order mark, and no Unicode line or
paragraph separators. It is in
Unicode normal form NFC, at most 1024 UTF-8 bytes long, with segments of at most 255.
"""


def tuple_from_list(value: object) -> object:
    """Accept a list where a tuple is expected; strict mode otherwise allows only tuples."""
    return tuple(value) if isinstance(value, list) else value


def _hide_default(schema: dict[str, Any]) -> None:
    """Leave the placeholder default of ``id`` out of the JSON schema; the id is computed."""
    schema.pop("default", None)


STRICT_CONFIG = ConfigDict(frozen=True, extra="forbid", strict=True, allow_inf_nan=False)
"""Model config of every schema: immutable, no extra fields, no coercion, finite floats only."""

Track = Literal["ci_diagnosis", "test_generation"]
"""The two tracks: diagnosing failed CI jobs and writing tests that kill surviving mutants."""

FinishReason = Literal["stop", "length", "refusal", "error"]
"""Why a generation stopped."""

MutantVerdict = Literal["distinct", "equivalent", "duplicate", "compile_error"]
"""How a mutant's bytecode compares with the original's and earlier mutants'; distinct ones run."""

MutantStatus = Literal["killed", "survived", "timeout", "runtime_error", "error"]
"""How the tests fared against a mutant that ran."""

OUTPUT_TAIL_CHARS = 4000
"""Most characters of test output a ``MutantRunRecord`` keeps."""

REQUIRE_ID = {"require_id": True}
"""Validation context under which a record without an id is rejected; the readers pass it."""


def dump_content_id(dump: Mapping[str, Any]) -> str:
    """Return the content id of a record dump made with ``mode="json", exclude_none=True``.

    This is the hash rule: every field except ``id`` and ``meta``, with fields that are None
    left out at every model level (but None inside JSON data such as ``inputs`` kept).
    """
    return content_id({key: value for key, value in dump.items() if key not in ("id", "meta")})


class Record(BaseModel):
    """Base of every record written between pipeline stages.

    Records are immutable once validated, except that dict fields cannot be frozen: never
    mutate one in place. ``model_copy(update=...)`` re-validates and recomputes the id, and
    ``write_records`` refuses a record whose content no longer matches its id.

    Schemas evolve without invalidating stored ids: a new field must default to None, which
    leaves it out of the hash. Changing a default or the meaning of a field bumps
    ``schema_version``.

    Attributes:
        schema_version: Version of the record layout.
        kind: Which record this is; the discriminator of ``AnyRecord``.
        id: Content id of every field except ``id`` and ``meta``; computed when omitted.
        meta: Free-form notes such as timestamps or host names; not part of the id.
    """

    model_config = STRICT_CONFIG

    schema_version: Literal[1] = 1
    kind: str
    id: ContentId = Field(default="", json_schema_extra=_hide_default)
    meta: dict[str, JsonValue] = Field(default_factory=dict)

    @final
    def compute_id(self) -> str:
        """Return the content id of this record's current content."""
        return dump_content_id(self.model_dump(mode="json", exclude_none=True))

    @model_validator(mode="after")
    @final
    def _check_id(self, info: ValidationInfo) -> Self:
        """Fill in the id when it was not given; reject a given id that does not match."""
        canonical_json(self.meta)  # meta is not hashed but must still be writable as JSON
        expected = self.compute_id()
        if "id" not in self.model_fields_set:
            if info.context and info.context.get("require_id"):
                raise ValueError("record has no id")
            object.__setattr__(self, "id", expected)  # the model is frozen once validated
            self.model_fields_set.add("id")
        elif self.id != expected:
            raise ValueError(f"content id mismatch: got {self.id}, content hashes to {expected}")
        return self

    def __hash__(self) -> int:
        """Hash by content id."""
        return hash(self.id)

    def model_copy(self, *, update: Mapping[str, Any] | None = None, deep: bool = False) -> Self:
        """Copy the record; with ``update``, re-validate the result and compute its new id."""
        if not update:
            return super().model_copy(deep=deep)
        fields = {name: getattr(self, name) for name in type(self).model_fields if name != "id"}
        fields.update(update)
        return self.model_validate(copy.deepcopy(fields) if deep else fields)


class TaskRecord(Record):
    """One task from a dataset: the inputs a system sees and, when known, the gold answer.

    Attributes:
        track: Which track the task belongs to.
        dataset: Name of the dataset the task comes from.
        split: Dataset split; test tasks are read only for the final evaluation.
        lineage: Near-duplicate cluster or source repository; splits never cut a lineage.
        license: SPDX license id of the source material.
        inputs: Everything the system is given for this task.
        gold: The reference answer, or None when there is none.
    """

    kind: Literal["task"] = "task"
    track: Track
    dataset: Name
    split: Literal["train", "validation", "test"]
    lineage: Name
    license: Name
    inputs: dict[str, JsonValue]
    gold: dict[str, JsonValue] | None = None

    @property
    def input_id(self) -> str:
        """Content id of what a system sees (track and inputs); generations refer to it."""
        return content_id({"track": self.track, "inputs": self.inputs})


class GenerationParams(BaseModel):
    """Sampling settings for one generation.

    Attributes:
        temperature: Sampling temperature; 0 means greedy.
        top_p: Nucleus sampling mass, in (0, 1].
        max_output_tokens: Upper bound on generated tokens.
        seed: Sampling seed, when the backend supports one.
    """

    model_config = STRICT_CONFIG

    temperature: NonNegFloat
    top_p: Annotated[float, Field(gt=0, le=1)] = 1.0
    max_output_tokens: Annotated[int, Field(gt=0)]
    seed: int | None = None


class SystemSpec(BaseModel):
    """Everything that determines a system's outputs: backend, model, prompt and sampling.

    Attributes:
        backend: Name of the inference backend.
        engine_version: Version of the inference engine, when known.
        model: Base model name.
        weights: ``"open"`` or ``"closed"`` model weights, or ``"none"`` for a rule baseline;
            training sets drop outputs of closed models.
        revision: Model revision or commit, when pinned.
        adapter: Adapter name or path, or None for the bare base model.
        adapter_sha256: Content id of the adapter weights; set exactly when ``adapter`` is.
        prompt_template: Name of the prompt template.
        prompt_sha256: Content id of the template text.
        params: Sampling settings.
        response_schema_sha256: Content id of the JSON schema enforced on the output, or None
            for free text; the None default keeps every existing id.
    """

    model_config = STRICT_CONFIG

    backend: Name
    engine_version: Name | None = None
    model: Name
    weights: Literal["open", "closed", "none"]
    revision: Name | None = None
    adapter: Name | None = None
    adapter_sha256: ContentId | None = None
    prompt_template: Name
    prompt_sha256: ContentId
    params: GenerationParams
    response_schema_sha256: ContentId | None = None

    @model_validator(mode="after")
    def _check_adapter(self) -> Self:
        """Require the adapter hash exactly when an adapter is named."""
        if (self.adapter is None) != (self.adapter_sha256 is None):
            raise ValueError("adapter_sha256 must be set exactly when adapter is set")
        return self

    @property
    def system_id(self) -> str:
        """Content id of this specification, under the same hash rule as records."""
        return content_id(self.model_dump(mode="json", exclude_none=True))


class Usage(BaseModel):
    """Token counts reported by the backend for one generation."""

    model_config = STRICT_CONFIG

    input_tokens: NonNegInt
    output_tokens: NonNegInt
    reasoning_tokens: NonNegInt = 0
    cached_input_tokens: NonNegInt = 0


class GenerationRecord(Record):
    """One sampled output of a system for a task's inputs.

    Attributes:
        input_id: ``TaskRecord.input_id`` of the inputs the system saw, so that fixing a
            task's gold answer, split, lineage or license does not orphan its generations.
        system: The system that produced it.
        sample_index: Index of this sample among the samples drawn for the inputs.
        output_text: The raw generated text.
        finish_reason: Why generation stopped.
        error: The backend error, set exactly when ``finish_reason`` is ``"error"``.
        usage: Token counts.
        latency_ms: Wall-clock time of the request in milliseconds.
    """

    kind: Literal["generation"] = "generation"
    input_id: ContentId
    system: SystemSpec
    sample_index: NonNegInt
    output_text: str
    finish_reason: FinishReason
    error: Name | None = None
    usage: Usage
    latency_ms: NonNegFloat

    @model_validator(mode="after")
    def _check_error(self) -> Self:
        """Require an error message exactly when the generation failed."""
        if (self.finish_reason == "error") != (self.error is not None):
            raise ValueError('error must be set exactly when finish_reason is "error"')
        return self


class VerificationRecord(Record):
    """The verdict of a sandboxed verifier on one generation.

    Attributes:
        task_id: Id of the task.
        generation_id: Id of the generation that was verified.
        verifier: Name of the verifier.
        verifier_version: Version of the verifier.
        verdict: Whether the output was accepted, rejected or could not be checked.
        reasons: Short machine-readable reasons for the verdict.
        details: Verifier-specific results.
        duration_ms: Time the verification took in milliseconds.
    """

    kind: Literal["verification"] = "verification"
    task_id: ContentId
    generation_id: ContentId
    verifier: Name
    verifier_version: Name
    verdict: Literal["accepted", "rejected", "error"]
    reasons: Annotated[tuple[str, ...], BeforeValidator(tuple_from_list)] = ()
    details: dict[str, JsonValue] = Field(default_factory=dict)
    duration_ms: NonNegFloat


class ScoreRecord(Record):
    """One metric value for a system on a task.

    Attributes:
        task_id: Id of the task.
        system_id: ``SystemSpec.system_id`` of the scored system.
        metric: Name of the metric.
        value: The metric value; always finite.
        verification_ids: Ids of the verification records the score is based on.
        details: Metric-specific breakdown.
    """

    kind: Literal["score"] = "score"
    task_id: ContentId
    system_id: ContentId
    metric: Name
    value: float
    verification_ids: Annotated[tuple[ContentId, ...], BeforeValidator(tuple_from_list)] = ()
    details: dict[str, JsonValue] = Field(default_factory=dict)


class MutantRunRecord(Record):
    """The outcome of running a task's tests against one mutant of its code.

    Lines and columns start at 1, columns count code points and the end is exclusive, as in
    ``redgreen_lm.mutation.source.Position``.

    Attributes:
        task_id: Id of the task whose code was mutated.
        input_id: ``TaskRecord.input_id`` of that task, so that fixing the task's gold answer,
            split, lineage or license does not change ``mutant_id``.
        path: The mutated file within the task's files.
        operator: Name of the mutation operator.
        start_line: Line where the replaced text starts.
        start_column: Column where the replaced text starts.
        end_line: Line where the replaced text ends.
        end_column: Column where the replaced text ends, exclusive.
        original: The replaced text.
        replacement: The text put in its place; it differs from ``original``.
        verdict: The bytecode verdict; only a ``"distinct"`` mutant is run. The values are
            those of ``redgreen_lm.mutation.equivalence.Verdict``.
        status: How the tests fared, set exactly when ``verdict`` is ``"distinct"``.
        duration_ms: Time the run took in milliseconds, set exactly when ``status`` is.
        output_tail: The end of the test output that the sandbox kept, at most
            ``OUTPUT_TAIL_CHARS`` characters; empty when the mutant did not run. The sandbox
            keeps the start of a stream that is longer than its limit.
        job_id: ``SandboxJob.job_id`` of the run, set exactly when ``status`` is (a job was
            submitted even when the sandbox then failed).
    """

    kind: Literal["mutant_run"] = "mutant_run"
    task_id: ContentId
    input_id: ContentId
    path: RelativePath
    operator: Name
    start_line: PositiveInt
    start_column: PositiveInt
    end_line: PositiveInt
    end_column: PositiveInt
    original: str
    replacement: str
    verdict: MutantVerdict
    status: MutantStatus | None = None
    duration_ms: NonNegFloat | None = None
    output_tail: Annotated[str, Field(max_length=OUTPUT_TAIL_CHARS)] = ""
    job_id: ContentId | None = None

    @model_validator(mode="after")
    def _check_run(self) -> Self:
        """Check the span, the replacement and which run fields go with the verdict."""
        if (self.start_line, self.start_column) > (self.end_line, self.end_column):
            raise ValueError("the span ends before it starts")
        if self.original == self.replacement:
            raise ValueError("replacement must differ from original")
        if (self.status is not None) != (self.verdict == "distinct"):
            raise ValueError('status must be set exactly when verdict is "distinct"')
        if (self.duration_ms is not None) != (self.status is not None):
            raise ValueError("duration_ms must be set exactly when status is set")
        if (self.job_id is not None) != (self.status is not None):
            raise ValueError("job_id must be set exactly when status is set")
        if self.output_tail and self.status is None:
            raise ValueError("output_tail must be empty when the mutant did not run")
        return self

    @property
    def mutant_id(self) -> str:
        """Content id of the mutant alone, whichever operators are enabled and however it ran.

        It does not change with the status, duration, output, job id, verdict or task id, so
        editing a task's gold answer, split, lineage or license leaves it unchanged.
        """
        return content_id(
            {
                "input_id": self.input_id,
                "path": self.path,
                "operator": self.operator,
                "start": [self.start_line, self.start_column],
                "end": [self.end_line, self.end_column],
                "original": self.original,
                "replacement": self.replacement,
            }
        )


AnyRecord = Annotated[
    TaskRecord | GenerationRecord | VerificationRecord | ScoreRecord | MutantRunRecord,
    Field(discriminator="kind"),
]
"""Any of the records above, told apart by its ``kind``; a ``Report`` is not one of them."""

ANY_RECORD_ADAPTER: TypeAdapter[AnyRecord] = TypeAdapter(AnyRecord)
"""Validates an ``AnyRecord`` from Python data or JSON."""
