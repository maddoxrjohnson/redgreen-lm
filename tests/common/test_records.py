"""Tests for redgreen_lm.common.records."""

import json
import types
from collections.abc import Callable
from typing import Any, Literal, get_args

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import BaseModel, TypeAdapter, ValidationError
from record_samples import (
    all_records,
    generation,
    json_values,
    mutant_run,
    score,
    system,
    task,
    verification,
)

from redgreen_lm.common.hashing import JsonValue, content_id, is_content_id
from redgreen_lm.common.records import (
    ANY_RECORD_ADAPTER,
    OUTPUT_TAIL_CHARS,
    REQUIRE_ID,
    GenerationParams,
    GenerationRecord,
    MutantRunRecord,
    MutantStatus,
    MutantVerdict,
    Record,
    RelativePath,
    ScoreRecord,
    SystemSpec,
    TaskRecord,
    Usage,
    VerificationRecord,
)
from redgreen_lm.mutation.equivalence import Verdict

OTHER_ID = content_id("something else")
BASE_FIELDS = {"schema_version", "kind", "id", "meta"}
MODELS: list[type[BaseModel]] = [
    TaskRecord,
    GenerationRecord,
    VerificationRecord,
    ScoreRecord,
    MutantRunRecord,
    SystemSpec,
    GenerationParams,
    Usage,
]

# A different valid value for every hashed field of each record. A test checks that this
# covers every field, so a new field cannot be added without a case here.
CHANGES: dict[type[Record], tuple[Callable[..., Record], dict[str, Any]]] = {
    TaskRecord: (
        task,
        {
            "track": "test_generation",
            "dataset": "other",
            "split": "test",
            "lineage": "other/repo",
            "license": "MIT",
            "inputs": {"log": "other"},
            "gold": None,
        },
    ),
    GenerationRecord: (
        generation,
        {
            "input_id": OTHER_ID,
            "system": system(model="other"),
            "sample_index": 1,
            "output_text": "other",
            "finish_reason": "length",
            "error": "timeout",
            "usage": Usage(input_tokens=1, output_tokens=1),
            "latency_ms": 1.0,
        },
    ),
    VerificationRecord: (
        verification,
        {
            "task_id": OTHER_ID,
            "generation_id": OTHER_ID,
            "verifier": "other",
            "verifier_version": "2",
            "verdict": "rejected",
            "reasons": (),
            "details": {},
            "duration_ms": 4.0,
        },
    ),
    ScoreRecord: (
        score,
        {
            "task_id": OTHER_ID,
            "system_id": OTHER_ID,
            "metric": "kill_rate",
            "value": 0.5,
            "verification_ids": (),
            "details": {"n": 1},
        },
    ),
    MutantRunRecord: (
        mutant_run,
        {
            "task_id": OTHER_ID,
            "input_id": OTHER_ID,
            "path": "pkg/other.py",
            "operator": "comparison",
            "start_line": 2,
            "start_column": 1,
            "end_line": 4,
            "end_column": 20,
            "original": "*",
            "replacement": "/",
            "verdict": "duplicate",
            "status": "survived",
            "duration_ms": 1.0,
            "output_tail": "other",
            "job_id": OTHER_ID,
        },
    ),
}
MUTANT_IDENTITY = {
    "input_id", "path", "operator", "start_line", "start_column", "end_line", "end_column",
    "original", "replacement",
}  # fmt: skip
NOT_RUN: dict[str, Any] = {
    "verdict": "equivalent",
    "status": None,
    "duration_ms": None,
    "job_id": None,
    "output_tail": "",
}
BARE_MUTANT: dict[str, Any] = {
    "task_id": task().id,
    "input_id": task().input_id,
    "path": "pkg/calc.py",
    "operator": "arithmetic",
    "start_line": 3,
    "start_column": 12,
    "end_line": 3,
    "end_column": 13,
    "original": "+",
    "replacement": "-",
    "verdict": "equivalent",
}  # a record that is not run, with every run field left at its default
SYSTEM_CHANGES: dict[str, Any] = {
    "backend": "other",
    "engine_version": "0.9",
    "model": "other",
    "weights": "closed",
    "revision": None,
    "adapter": "adapters/ci-v1",
    "adapter_sha256": OTHER_ID,
    "prompt_template": "other",
    "prompt_sha256": OTHER_ID,
    "params": GenerationParams(temperature=0.0, max_output_tokens=512, seed=8),
    "response_schema_sha256": OTHER_ID,
}


def test_id_is_computed_and_stable() -> None:
    first, second = task(), task()
    assert is_content_id(first.id)
    assert first.id == second.id == first.compute_id()
    hashed = first.model_dump(mode="json", exclude={"id", "meta"}, exclude_none=True)
    assert first.id == content_id(hashed)
    assert "id" in first.model_fields_set


def test_golden_ids() -> None:
    # Literal ids: a change to dumping or hashing (for example a pydantic upgrade) fails here.
    expected = {
        "task().id": (
            task().id,
            "sha256:292ebd3f6bdef818a00637e2fe626ed2cb21c5212b5b827bd1e410830bf01ed6",
        ),
        "task().input_id": (
            task().input_id,
            "sha256:c0c8b61ef9698c07ba6e32a60ee59e979d1988f6ebb559f13ce6d825d7298f42",
        ),
        "system().system_id": (
            system().system_id,
            "sha256:80d09f1e340ad591780d8a9c3033e516ed424efc4f38841b636c603e2b2d5652",
        ),
        "generation().id": (
            generation().id,
            "sha256:a6801a8090ce49126c51d4602bcc349fbe627e8f4b86e73efc877cba24a81da1",
        ),
        "verification().id": (
            verification().id,
            "sha256:73ffb88193dc669deba76ca1effb96c00338aeb457df42d976ff04572dacd877",
        ),
        "score().id": (
            score().id,
            "sha256:5feddf58c79ce3577446582a4200c889d070d3fdc07a4bec8719ab3298923d95",
        ),
        "mutant_run().id": (
            mutant_run().id,
            "sha256:0c6cabfefa925f4110d1d85a3c8af4cd8552880b14f56047fa0f28ceab161d43",
        ),
        "MutantRunRecord(<not run>).id": (
            MutantRunRecord(**BARE_MUTANT).id,  # run fields at their defaults
            "sha256:8cc5a3a9ca6b9c08e321d23253f65011bc5c175aa97ce837489b9bf76e02b7b3",
        ),
        "mutant_run().mutant_id": (
            mutant_run().mutant_id,
            "sha256:342ecda9962d86844f80363310c20fc1b8af8a359162b8e49ef710c99536149b",
        ),
    }
    for name, (actual, golden) in expected.items():
        assert actual == golden, name


def test_meta_is_not_hashed() -> None:
    assert task(meta={"created": "2026-01-01T00:00:00Z", "host": "a"}).id == task().id


@given(st.dictionaries(st.text(), json_values))
def test_meta_never_changes_the_id(meta: dict[str, JsonValue]) -> None:
    assert task(meta=meta).id == task().id


def test_changes_cover_every_hashed_field() -> None:
    for record_type, (_, changes) in CHANGES.items():
        assert set(changes) == set(record_type.model_fields) - BASE_FIELDS, record_type
    assert set(SYSTEM_CHANGES) == set(SystemSpec.model_fields)


@pytest.mark.parametrize(
    ("factory", "field", "value"),
    [(factory, f, v) for factory, changes in CHANGES.values() for f, v in changes.items()],
)
def test_changing_a_hashed_field_changes_the_id(
    factory: Callable[..., Record], field: str, value: Any
) -> None:
    changes = {field: value}
    if field == "error":
        changes["finish_reason"] = "error"
    baseline = factory()
    if factory is mutant_run and field == "verdict":
        changes = NOT_RUN | changes  # the run fields must follow the verdict
        baseline = factory(**NOT_RUN)  # so compare with a record that differs only in verdict
    assert factory(**changes).id != baseline.id


@pytest.mark.parametrize(("field", "value"), SYSTEM_CHANGES.items())
def test_changing_a_system_field_changes_the_system_id(field: str, value: Any) -> None:
    changes = {field: value}
    if field in ("adapter", "adapter_sha256"):
        changes = {"adapter": "adapters/ci-v1", "adapter_sha256": OTHER_ID}  # set together
    assert system(**changes).system_id != system().system_id


def test_none_fields_are_left_out_of_the_hash() -> None:
    spec = system(revision=None)
    assert spec.system_id == content_id(spec.model_dump(mode="json", exclude_none=True))
    assert "revision" not in spec.model_dump(mode="json", exclude_none=True)
    assert task(gold=None).id == content_id(
        task(gold=None).model_dump(mode="json", exclude={"id", "meta", "gold"})
    )


def test_none_inside_json_data_is_hashed() -> None:
    assert task(inputs={"a": None}).id != task(inputs={}).id
    assert task(gold={"a": None}).id != task(gold={}).id
    assert verification(details={"a": [None]}).id != verification(details={"a": []}).id


@pytest.mark.parametrize("model", MODELS, ids=lambda m: m.__name__)
def test_optional_fields_default_to_none(model: type[BaseModel]) -> None:
    for name, field in model.model_fields.items():
        if types.NoneType in get_args(field.annotation):
            assert field.default is None, f"{model.__name__}.{name} must default to None"


def test_new_optional_field_keeps_stored_ids() -> None:
    class NewParams(GenerationParams):
        top_k: int | None = None

    class NewSystem(SystemSpec):
        params: NewParams

    class NewGeneration(GenerationRecord):
        system: NewSystem
        reviewer: str | None = None

    class NewTask(TaskRecord):
        source_url: str | None = None

    old_generation = generation()
    loaded = NewGeneration.model_validate_json(old_generation.model_dump_json())
    assert loaded.id == old_generation.id
    assert loaded.system.system_id == old_generation.system.system_id
    assert NewTask.model_validate_json(task().model_dump_json()).id == task().id


def test_wrong_id_is_rejected_on_construct() -> None:
    with pytest.raises(ValidationError, match="content id mismatch"):
        task(id=OTHER_ID)
    for malformed in ("", "sha256:abc", OTHER_ID.upper(), task().id + "\n"):
        with pytest.raises(ValidationError, match="should match pattern"):
            task(id=malformed)
    assert task(id=task().id) == task()


def test_missing_id_is_rejected_when_required() -> None:
    data = task().model_dump(mode="json")
    del data["id"]
    assert TaskRecord.model_validate_json(json.dumps(data)) == task()
    with pytest.raises(ValidationError, match="record has no id"):
        TaskRecord.model_validate_json(json.dumps(data), context=REQUIRE_ID)
    with pytest.raises(ValidationError, match="record has no id"):
        ANY_RECORD_ADAPTER.validate_json(json.dumps(data), context=REQUIRE_ID)


@pytest.mark.parametrize("record", all_records(), ids=lambda r: r.kind)
def test_tampered_record_is_rejected_on_load(record: Record) -> None:
    data = record.model_dump(mode="json")
    data["meta"] = {"note": "meta can change freely"}
    assert type(record).model_validate_json(json.dumps(data)).id == record.id
    data[
        next(k for k in ("dataset", "output_text", "verifier", "metric", "operator") if k in data)
    ] = "x"
    with pytest.raises(ValidationError, match="content id mismatch"):
        type(record).model_validate_json(json.dumps(data))
    with pytest.raises(ValidationError, match="content id mismatch"):
        ANY_RECORD_ADAPTER.validate_json(json.dumps(data))


@pytest.mark.parametrize("record", all_records(), ids=lambda r: r.kind)
def test_round_trips(record: Record) -> None:
    text = record.model_dump_json()
    assert type(record).model_validate_json(text) == record
    loaded = ANY_RECORD_ADAPTER.validate_json(text)
    assert type(loaded) is type(record)
    assert loaded == record
    assert ANY_RECORD_ADAPTER.validate_python(record.model_dump()) == record
    compact = record.model_dump_json(exclude_none=True)
    assert type(record).model_validate_json(compact) == record


@pytest.mark.parametrize("record", all_records(), ids=lambda r: r.kind)
def test_python_validation_of_json_data(record: Record) -> None:
    # JSON arrays arrive as lists; tuple fields accept them from Python input too.
    data = json.loads(record.model_dump_json())
    assert type(record).model_validate(data) == record
    assert ANY_RECORD_ADAPTER.validate_python(data) == record


def test_tuple_fields_accept_lists_but_keep_strict_items() -> None:
    assert verification(reasons=["a"]).reasons == ("a",)
    assert score(verification_ids=[OTHER_ID]).verification_ids == (OTHER_ID,)
    with pytest.raises(ValidationError):
        verification(reasons=[1])
    with pytest.raises(ValidationError):
        score(verification_ids=["not-an-id"])


def test_wrong_kind_is_rejected() -> None:
    with pytest.raises(ValidationError):
        TaskRecord.model_validate_json(generation().model_dump_json())
    data = task().model_dump(mode="json") | {"kind": "unknown"}
    with pytest.raises(ValidationError):
        ANY_RECORD_ADAPTER.validate_json(json.dumps(data))
    with pytest.raises(ValidationError):
        task(schema_version=2)


def test_records_are_frozen_and_hash_by_id() -> None:
    record = task()
    with pytest.raises(ValidationError):
        record.dataset = "other"
    assert hash(record) == hash(record.id)
    assert len({task(), task(), generation()}) == 2


def test_model_copy_with_update_recomputes_the_id() -> None:
    record = task()
    changed = record.model_copy(update={"dataset": "other"})
    assert changed.dataset == "other"
    assert changed.id == changed.compute_id() == task(dataset="other").id
    assert record.model_copy().id == record.id
    deep = record.model_copy(update={"split": "test"}, deep=True)
    assert deep.inputs == record.inputs
    assert deep.inputs is not record.inputs
    with pytest.raises(ValidationError):
        record.model_copy(update={"dataset": ""})
    with pytest.raises(ValidationError, match="content id mismatch"):
        record.model_copy(update={"id": OTHER_ID})


def test_input_id_ignores_task_bookkeeping() -> None:
    base = task()
    assert base.input_id == content_id({"track": base.track, "inputs": base.inputs})
    for changes in ({"gold": None}, {"split": "test"}, {"lineage": "x"}, {"license": "MIT"}):
        changed = task(**changes)
        assert changed.id != base.id
        assert changed.input_id == base.input_id
    assert task(inputs={"log": "other"}).input_id != base.input_id
    assert task(track="test_generation").input_id != base.input_id


def test_extra_fields_are_rejected() -> None:
    with pytest.raises(ValidationError, match="extra"):
        task(notes="x")
    data = score().model_dump(mode="json") | {"notes": "x"}
    with pytest.raises(ValidationError, match="extra"):
        ScoreRecord.model_validate_json(json.dumps(data))
    with pytest.raises(ValidationError, match="extra"):
        Usage(input_tokens=1, output_tokens=1, total=2)  # type: ignore[call-arg]
    with pytest.raises(ValidationError, match="extra"):
        system(notes="x")
    with pytest.raises(ValidationError, match="extra"):
        GenerationParams(temperature=0.0, max_output_tokens=1, top_k=1)  # type: ignore[call-arg]


@pytest.mark.parametrize(
    "build",
    [
        lambda: generation(sample_index="1"),
        lambda: generation(latency_ms="1.5"),
        lambda: task(split=1),
        lambda: Usage(input_tokens="1", output_tokens=1),  # type: ignore[arg-type]
        lambda: GenerationParams(temperature="0.5", max_output_tokens=1),  # type: ignore[arg-type]
        lambda: GenerationParams(temperature=0.5, max_output_tokens=1.0),  # type: ignore[arg-type]
    ],
)
def test_coercion_is_rejected(build: Callable[[], object]) -> None:
    with pytest.raises(ValidationError):
        build()


def test_coercion_is_rejected_on_load() -> None:
    data = generation().model_dump(mode="json")
    data["sample_index"] = "0"
    with pytest.raises(ValidationError):
        GenerationRecord.model_validate_json(json.dumps(data))


@pytest.mark.parametrize(
    "build",
    [
        lambda: generation(latency_ms=float("nan")),
        lambda: score(value=float("inf")),
        lambda: score(value=float("nan")),
        lambda: task(inputs={"x": float("nan")}),
        lambda: task(meta={"x": float("inf")}),
        lambda: GenerationParams(temperature=float("nan"), max_output_tokens=1),
    ],
)
def test_non_finite_floats_are_rejected(build: Callable[[], object]) -> None:
    with pytest.raises(ValidationError):
        build()


@pytest.mark.parametrize(
    "build",
    [
        lambda: task(dataset=""),
        lambda: task(lineage=""),
        lambda: task(license=""),
        lambda: verification(verifier=""),
        lambda: score(metric=""),
        lambda: system(backend=""),
        lambda: system(engine_version=""),
        lambda: system(model=""),
        lambda: system(prompt_template=""),
        lambda: system(revision=""),
        lambda: system(prompt_sha256="not-a-hash"),
    ],
)
def test_empty_names_are_rejected(build: Callable[[], object]) -> None:
    with pytest.raises(ValidationError):
        build()


def test_json_values_must_be_plain_json() -> None:
    with pytest.raises(ValidationError):
        task(inputs={"x": (1, 2)})
    with pytest.raises(ValidationError, match="not valid UTF-8"):
        task(inputs={"x": "\ud800"})
    with pytest.raises(ValidationError, match="not valid UTF-8"):
        task(meta={"x": "\ud800"})


@pytest.mark.parametrize(
    ("finish_reason", "error", "valid"),
    [
        ("stop", None, True),
        ("length", None, True),
        ("refusal", None, True),
        ("error", "backend timed out", True),
        ("error", None, False),
        ("error", "", False),
        ("stop", "backend timed out", False),
    ],
)
def test_error_is_set_exactly_for_error_finish(
    finish_reason: Literal["stop", "length", "refusal", "error"], error: str | None, valid: bool
) -> None:
    if valid:
        assert generation(finish_reason=finish_reason, error=error).error == error
    else:
        with pytest.raises(ValidationError):
            generation(finish_reason=finish_reason, error=error)


@pytest.mark.parametrize(
    ("adapter", "adapter_sha256", "valid"),
    [
        (None, None, True),
        ("adapters/ci-v1", OTHER_ID, True),
        ("adapters/ci-v1", None, False),
        (None, OTHER_ID, False),
        ("", OTHER_ID, False),
    ],
)
def test_adapter_hash_is_set_exactly_with_adapter(
    adapter: str | None, adapter_sha256: str | None, valid: bool
) -> None:
    if valid:
        assert system(adapter=adapter, adapter_sha256=adapter_sha256).adapter == adapter
    else:
        with pytest.raises(ValidationError):
            system(adapter=adapter, adapter_sha256=adapter_sha256)


def test_system_weights_and_defaults() -> None:
    spec = SystemSpec(
        backend="rules",
        model="keyword-baseline",
        weights="none",
        prompt_template="none",
        prompt_sha256=content_id(""),
        params=GenerationParams(temperature=0.0, max_output_tokens=1),
    )
    assert (spec.revision, spec.adapter, spec.adapter_sha256, spec.engine_version) == (None,) * 4
    with pytest.raises(ValidationError):
        system(weights="proprietary")
    fields = system().model_dump()
    del fields["weights"]
    with pytest.raises(ValidationError):
        SystemSpec(**fields)


@pytest.mark.parametrize(
    "changes",
    [
        {"temperature": -0.1},
        {"top_p": 0.0},
        {"top_p": 1.01},
        {"max_output_tokens": 0},
    ],
)
def test_generation_params_bounds(changes: dict[str, Any]) -> None:
    fields: dict[str, Any] = {"temperature": 0.7, "max_output_tokens": 1}
    with pytest.raises(ValidationError):
        GenerationParams(**(fields | changes))


def test_usage_counts_are_non_negative() -> None:
    assert Usage(input_tokens=0, output_tokens=0).reasoning_tokens == 0
    with pytest.raises(ValidationError):
        Usage(input_tokens=-1, output_tokens=0)


def test_system_id_is_stable() -> None:
    spec = system()
    assert spec.system_id == system().system_id
    assert spec.system_id == content_id(spec.model_dump(mode="json", exclude_none=True))


def test_id_schema_has_no_placeholder_default() -> None:
    assert "default" not in TaskRecord.model_json_schema()["properties"]["id"]


def test_mutant_run_samples_cover_every_status_and_verdict() -> None:
    records = [mutant_run(status=status) for status in get_args(MutantStatus)]
    records += [
        mutant_run(**NOT_RUN | {"verdict": verdict}) for verdict in get_args(MutantVerdict)[1:]
    ]
    assert {r.status for r in records} == {*get_args(MutantStatus), None}
    assert {r.verdict for r in records} == set(get_args(MutantVerdict))
    for record in records:
        assert ANY_RECORD_ADAPTER.validate_json(record.model_dump_json()) == record


def test_mutant_statuses_keep_their_stored_names() -> None:
    statuses = {"killed", "survived", "timeout", "runtime_error", "error"}
    assert set(get_args(MutantStatus)) == statuses


def test_mutant_run_verdicts_are_the_mutation_verdicts() -> None:
    assert set(get_args(MutantVerdict)) == {verdict.value for verdict in Verdict}


def test_mutant_run_boundaries_are_valid() -> None:
    assert mutant_run(end_column=12).end_column == 12  # an empty span
    assert mutant_run(start_line=1, start_column=1, end_line=1, end_column=1).start_line == 1
    assert mutant_run(output_tail="x" * OUTPUT_TAIL_CHARS).output_tail
    assert mutant_run(output_tail="").status == "killed"  # a run may print nothing
    assert mutant_run(end_line=4, end_column=1).end_column == 1  # later line, earlier column


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"start_column": 14}, "ends before it starts"),
        ({"start_line": 4}, "ends before it starts"),
        ({"start_line": 0}, "greater than 0"),
        ({"start_column": 0}, "greater than 0"),
        ({"end_line": 0, "end_column": 20}, "greater than 0"),
        ({"end_column": 0}, "greater than 0"),
        ({"replacement": "+"}, "must differ"),
        ({"original": "", "replacement": ""}, "must differ"),
        ({"output_tail": "x" * (OUTPUT_TAIL_CHARS + 1)}, "at most 4000 characters"),
        ({"verdict": "equivalent"}, "status must be set exactly"),
        ({"verdict": "duplicate"}, "status must be set exactly"),
        ({"verdict": "compile_error"}, "status must be set exactly"),
        (NOT_RUN | {"verdict": "distinct"}, "status must be set exactly"),
        ({"status": "survived", "duration_ms": None}, "duration_ms must be set"),
        (NOT_RUN | {"duration_ms": 1.0}, "duration_ms must be set"),
        ({"status": "survived", "job_id": None}, "job_id must be set"),
        (NOT_RUN | {"job_id": OTHER_ID}, "job_id must be set"),
        (NOT_RUN | {"output_tail": "x"}, "output_tail must be empty"),
        (NOT_RUN | {"verdict": "bogus"}, "Input should be 'distinct'"),
        ({"status": "passed"}, "Input should be 'killed'"),
        ({"operator": ""}, "at least 1 character"),
        ({"task_id": "x"}, "should match pattern"),
        ({"input_id": "x"}, "should match pattern"),
        ({"duration_ms": -1.0}, "greater than or equal to 0"),
        ({"path": "/abs.py"}, "normalised"),
        ({"job_id": "not-an-id"}, "job_id"),
    ],
)
def test_mutant_run_rules(changes: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        mutant_run(**changes)


def test_mutant_id_ignores_the_run() -> None:
    base = mutant_run()
    reruns: list[dict[str, Any]] = [
        {"status": "survived"},
        {"duration_ms": 9.0},
        {"output_tail": "other"},
        {"job_id": OTHER_ID},
        {"task_id": OTHER_ID},
        NOT_RUN,
        {"meta": {"host": "a"}},
    ]
    for changes in reruns:
        changed = mutant_run(**changes)
        assert changed.mutant_id == base.mutant_id, changes
        assert changed.id != base.id or "meta" in changes, changes
    assert base.mutant_id != base.id
    assert set(MutantRunRecord.model_fields) - BASE_FIELDS - MUTANT_IDENTITY == {
        "task_id", "verdict", "status", "duration_ms", "output_tail", "job_id",
    }  # fmt: skip


@pytest.mark.parametrize("field", sorted(MUTANT_IDENTITY))
def test_changing_an_identifying_field_changes_the_mutant_id(field: str) -> None:
    value = CHANGES[MutantRunRecord][1][field]
    assert mutant_run(**{field: value}).mutant_id != mutant_run().mutant_id


def test_ids_work_for_new_record_kinds() -> None:
    class NoteRecord(Record):
        kind: Literal["note"] = "note"
        text: str

    note = NoteRecord(text="hello")
    assert note.id == note.compute_id()
    assert NoteRecord.model_validate_json(note.model_dump_json()) == note
    with pytest.raises(ValidationError, match="content id mismatch"):
        NoteRecord(text="hello", id=OTHER_ID)


PATHS: TypeAdapter[str] = TypeAdapter(RelativePath)
LONGEST_PATH = "/".join(["x" * 255] * 3 + ["x" * 254, "x"])  # exactly 1024 bytes


@pytest.mark.parametrize(
    "path",
    [
        *("a", "a/b.txt", "a..b/.hidden", "ab:c", "\u00e9t\u00e9/x", "A/a", "-x", "a b"),
        *("x" * 255, LONGEST_PATH, "\u00e9" * 127),
    ],
)
def test_good_relative_paths(path: str) -> None:
    assert PATHS.validate_python(path) == path


@pytest.mark.parametrize(
    ("path", "message"),
    [
        ("", "at least 1 character"),
        *((p, "not a normalised") for p in ("/a", "a/", "a//b", ".", "./a", "a/./b", "..", "a/..")),
        *((p, "not a POSIX path") for p in ("a\\b", "C:/a", "c:a")),
        *((f"a{c}b", "control character") for c in ("\x00", "\n", "\x1f", "\x7f", "\x80")),
        *((f"a{c}b", "control character") for c in ("\x9f", "\u200e", "\u200f", "\u202a")),
        *((f"a{c}b", "control character") for c in ("\u202e", "\u2066", "\u2069")),
        *((f"a{c}b", "control character") for c in ("\u061c", "\u200b", "\u200d", "\ufeff")),
        *((f"a{c}b", "control character") for c in ("\u2028", "\u2029")),
        ("x" * 256, "longer than"),
        ("\u00e9" * 128, "longer than"),  # 256 UTF-8 bytes in one segment
        (LONGEST_PATH + "x", "longer than"),
        ("a\ud800", "valid string"),
        ("e\u0301", "normal form NFC"),  # decomposed; NFC is "\u00e9"
        ("\u212b", "normal form NFC"),  # the Angstrom sign normalises to another code point
    ],
)
def test_bad_relative_paths(path: str, message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        PATHS.validate_python(path)
