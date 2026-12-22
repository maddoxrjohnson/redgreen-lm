"""Tests for redgreen_lm.report.schema."""

import json
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from redgreen_lm.common.hashing import content_id
from redgreen_lm.common.records import REQUIRE_ID, GenerationParams, SystemSpec
from redgreen_lm.report.schema import Estimate, InputFile, Report, ReportRow

FILE_ID = content_id("file bytes")
UNIT = st.floats(min_value=0, max_value=1)


def system(model: str) -> SystemSpec:
    return SystemSpec(
        backend="local",
        model=model,
        weights="open",
        prompt_template="diagnose-v1",
        prompt_sha256=content_id("Diagnose this log: {log}"),
        params=GenerationParams(temperature=0.0, max_output_tokens=512),
    )


BASE, TUNED = system("base-model"), system("tuned-model")


def wilson(**changes: Any) -> Estimate:
    fields: dict[str, Any] = {
        "value": 0.5,
        "low": 0.4,
        "high": 0.6,
        "method": "wilson",
        "confidence": 0.95,
        "n": 100,
    }
    return Estimate(**(fields | changes))


def bootstrap(**changes: Any) -> Estimate:
    fields: dict[str, Any] = {
        "value": 0.1,
        "low": -0.05,
        "high": 0.2,
        "method": "paired_bootstrap",
        "confidence": 0.95,
        "n": 100,
        "resamples": 1000,
        "seed": 7,
    }
    return Estimate(**(fields | changes))


def row(**changes: Any) -> ReportRow:
    fields: dict[str, Any] = {
        "system_id": TUNED.system_id,
        "metric": "accuracy",
        "estimate": wilson(),
    }
    return ReportRow(**(fields | changes))


def report(**changes: Any) -> Report:
    fields: dict[str, Any] = {
        "track": "ci_diagnosis",
        "split": "validation",
        "inputs": (InputFile(path="runs/scores.jsonl", sha256=FILE_ID),),
        "systems": (BASE, TUNED),
        "rows": (
            row(),
            row(system_id=BASE.system_id),
            row(baseline_system_id=BASE.system_id, estimate=bootstrap()),
            row(subset="python", scenario="no-logs"),
        ),
    }
    return Report(**(fields | changes))


def test_golden_report_id() -> None:
    # Literal id: changing it means the report schema or its hashing changed.
    assert report().id == "sha256:10ae2c3d1e9fda3d124e2437323901c04a211343fe36d8b9be35e8c1223a525b"


def test_valid_estimates() -> None:
    assert Estimate(value=0.3, method="point", n=10).low is None
    assert wilson(value=0.0, low=0.0, high=1.0).high == 1.0
    assert bootstrap(value=0.3).value == 0.3  # a percentile interval may exclude the value
    assert bootstrap(method="bootstrap").method == "bootstrap"
    assert bootstrap(method="clustered_bootstrap", clusters=12).clusters == 12


@pytest.mark.parametrize(
    ("build", "message"),
    [
        (lambda: Estimate(value=0.3, method="point", n=10, low=0.1), "takes no low"),
        (lambda: Estimate(value=0.3, method="point", n=10, seed=1), "takes no seed"),
        (lambda: Estimate(value=0.3, method="point", n=10, clusters=2), "takes no clusters"),
        (lambda: wilson(low=None), "requires low"),
        (lambda: wilson(high=None), "requires high"),
        (lambda: wilson(confidence=None), "requires confidence"),
        (lambda: wilson(low=0.7), "is above high"),
        (lambda: wilson(resamples=100, seed=1), "exactly for bootstrap"),
        (lambda: wilson(seed=1), "exactly for bootstrap"),
        (lambda: bootstrap(resamples=None), "exactly for bootstrap"),
        (lambda: bootstrap(seed=None), "exactly for bootstrap"),
        (lambda: bootstrap(clusters=3), "clusters must be set"),
        (lambda: bootstrap(method="clustered_bootstrap"), "clusters must be set"),
        (lambda: wilson(value=1.5), "in \\[0, 1\\]"),
        (lambda: wilson(low=-0.1), "in \\[0, 1\\]"),
        (lambda: wilson(high=1.1), "in \\[0, 1\\]"),
        (lambda: wilson(confidence=1.0), "less than 1"),
        (lambda: wilson(confidence=0.0), "greater than 0"),
        (lambda: bootstrap(resamples=0), "greater than 0"),
        (lambda: bootstrap(method="clustered_bootstrap", clusters=0), "greater than 0"),
        (lambda: wilson(n=-1), "greater than or equal to 0"),
    ],
)
def test_invalid_estimates(build: Any, message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        build()


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("field", ["value", "low", "high", "confidence"])
def test_non_finite_floats_are_rejected(field: str, bad: float) -> None:
    with pytest.raises(ValidationError):
        bootstrap(**{field: bad})


@given(st.lists(UNIT, min_size=3, max_size=3), st.integers(min_value=0))
def test_any_unit_wilson_estimate_is_valid(bounds: list[float], n: int) -> None:
    value, low, high = bounds[0], min(bounds[1:]), max(bounds[1:])
    estimate = wilson(value=value, low=low, high=high, n=n)
    assert Estimate.model_validate_json(estimate.model_dump_json()) == estimate


@given(
    st.floats(allow_nan=False, allow_infinity=False),
    st.lists(st.floats(allow_nan=False, allow_infinity=False), min_size=2, max_size=2),
    st.integers(min_value=1),
    st.integers(),
)
def test_any_ordered_bootstrap_estimate_is_valid(
    value: float, bounds: list[float], resamples: int, seed: int
) -> None:
    low, high = sorted(bounds)
    estimate = bootstrap(value=value, low=low, high=high, resamples=resamples, seed=seed)
    assert Estimate.model_validate_json(estimate.model_dump_json(exclude_none=True)) == estimate


@pytest.mark.parametrize("path", ["scores.jsonl", "runs/a/scores.jsonl", "a..b/.hidden", "ab:c"])
def test_good_input_paths(path: str) -> None:
    assert InputFile(path=path, sha256=FILE_ID).path == path


@pytest.mark.parametrize(
    "path",
    [
        *("", "/abs/file", "C:/file", "c:file", "a\\b", "./a", "a/./b", "../a", "a/../b"),
        *("a//b", "a/", "a\x00b", "a\nb", "a\tb", "a\x1fb", "a\x7fb"),
    ],
)
def test_bad_input_paths(path: str) -> None:
    with pytest.raises(ValidationError):
        InputFile(path=path, sha256=FILE_ID)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"rows": (row(system_id=FILE_ID),)}, "unknown system"),
        ({"rows": (row(baseline_system_id=FILE_ID, estimate=bootstrap()),)}, "unknown system"),
        ({"rows": (row(), row(estimate=bootstrap(method="bootstrap")))}, "duplicate row"),
        ({"systems": (BASE, TUNED, BASE)}, "systems must be unique"),
        (
            {"inputs": (InputFile(path="a", sha256=FILE_ID), InputFile(path="a", sha256=FILE_ID))},
            "input paths must be unique",
        ),
        ({"split": "train"}, "validation"),
    ],
)
def test_invalid_reports(changes: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        report(**changes)


@pytest.mark.parametrize(
    "build",
    [
        lambda: InputFile(path="a", sha256=FILE_ID, size=1),  # type: ignore[call-arg]
        lambda: row(notes="x"),
        lambda: wilson(notes="x"),
        lambda: report(notes="x"),
    ],
)
def test_extra_fields_are_rejected(build: Any) -> None:
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        build()


def test_baseline_must_differ_from_system() -> None:
    with pytest.raises(ValidationError, match="must differ"):
        row(baseline_system_id=TUNED.system_id)


def test_baseline_follows_the_method() -> None:
    point = Estimate(value=0.3, method="point", n=10)
    with pytest.raises(ValidationError, match="requires baseline_system_id"):
        row(estimate=bootstrap())
    assert row(estimate=wilson()).baseline_system_id is None
    with pytest.raises(ValidationError, match="takes no baseline_system_id"):
        row(baseline_system_id=BASE.system_id, estimate=wilson())
    # A point difference, such as a fixed cost per task, may name a baseline.
    assert row(estimate=point).baseline_system_id is None
    assert row(baseline_system_id=BASE.system_id, estimate=point).estimate == point
    for method in ("bootstrap", "clustered_bootstrap"):
        estimate = bootstrap(method=method, clusters=4 if method == "clustered_bootstrap" else None)
        assert row(estimate=estimate).baseline_system_id is None
        assert row(baseline_system_id=BASE.system_id, estimate=estimate).estimate == estimate


def test_row_keys_tell_rows_apart() -> None:
    rows = (row(), row(scenario="a"), row(subset="b"), row(metric="c"))
    assert len(report(rows=rows).rows) == 4


def test_id_follows_rows_not_meta() -> None:
    assert report(meta={"host": "runner"}).id == report().id
    assert report(rows=(row(),)).id != report().id
    assert report(rows=(row(estimate=wilson(value=0.51)),)).id != report(rows=(row(),)).id
    assert report(price_file_id=FILE_ID).id != report().id


def test_report_round_trips_through_json() -> None:
    original = report(price_file_id=FILE_ID, meta={"note": "x"})
    text = original.model_dump_json(exclude_none=True)
    assert Report.model_validate_json(text, context=REQUIRE_ID) == original
    assert Report.model_validate(json.loads(text), context=REQUIRE_ID) == original
    assert Report.model_validate_json(original.model_dump_json(), context=REQUIRE_ID) == original
    with pytest.raises(ValidationError, match="content id mismatch"):
        Report.model_validate_json(text.replace('"accuracy"', '"recall"', 1))
