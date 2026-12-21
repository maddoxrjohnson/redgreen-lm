"""Sample records and JSON values shared by the common tests."""

from typing import Any

from hypothesis import strategies as st

from redgreen_lm.common.hashing import JsonValue, content_id
from redgreen_lm.common.records import (
    GenerationParams,
    GenerationRecord,
    MutantRunRecord,
    ScoreRecord,
    SystemSpec,
    TaskRecord,
    Usage,
    VerificationRecord,
)

json_scalars = (
    st.none()
    | st.booleans()
    | st.integers()
    | st.floats(allow_nan=False, allow_infinity=False)
    | st.text()
)
json_values: st.SearchStrategy[JsonValue] = st.recursive(
    json_scalars,
    lambda children: st.lists(children) | st.dictionaries(st.text(), children),
    max_leaves=30,
)


def task(**changes: Any) -> TaskRecord:
    fields: dict[str, Any] = {
        "track": "ci_diagnosis",
        "dataset": "ci-logs",
        "split": "train",
        "lineage": "example/repo",
        "license": "Apache-2.0",
        "inputs": {"log": "FAILED test_x - AssertionError", "lines": [1, 2.5, None, True]},
        "gold": {"category": "test_failure"},
    }
    return TaskRecord(**(fields | changes))


def system(**changes: Any) -> SystemSpec:
    fields: dict[str, Any] = {
        "backend": "local",
        "model": "base-model",
        "weights": "open",
        "revision": "abc123",
        "adapter": None,
        "prompt_template": "diagnose-v1",
        "prompt_sha256": content_id("Diagnose this log: {log}"),
        "params": GenerationParams(temperature=0.0, max_output_tokens=512, seed=7),
    }
    return SystemSpec(**(fields | changes))


def generation(**changes: Any) -> GenerationRecord:
    fields: dict[str, Any] = {
        "input_id": task().input_id,
        "system": system(),
        "sample_index": 0,
        "output_text": "The test asserts the wrong value. ✓",
        "finish_reason": "stop",
        "usage": Usage(input_tokens=100, output_tokens=20, reasoning_tokens=5),
        "latency_ms": 812.5,
    }
    return GenerationRecord(**(fields | changes))


def verification(**changes: Any) -> VerificationRecord:
    fields: dict[str, Any] = {
        "task_id": task().id,
        "generation_id": generation().id,
        "verifier": "category-match",
        "verifier_version": "1",
        "verdict": "accepted",
        "reasons": ("category matches",),
        "details": {"expected": "test_failure"},
        "duration_ms": 3.0,
    }
    return VerificationRecord(**(fields | changes))


def score(**changes: Any) -> ScoreRecord:
    fields: dict[str, Any] = {
        "task_id": task().id,
        "system_id": system().system_id,
        "metric": "accuracy",
        "value": 1.0,
        "verification_ids": (verification().id,),
    }
    return ScoreRecord(**(fields | changes))


def mutant_run(**changes: Any) -> MutantRunRecord:
    fields: dict[str, Any] = {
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
        "verdict": "distinct",
        "status": "killed",
        "duration_ms": 41.5,
        "output_tail": "1 failed, 2 passed in 0.04s",
        "job_id": content_id("job"),
    }
    return MutantRunRecord(**(fields | changes))


def all_records() -> list[
    TaskRecord | GenerationRecord | VerificationRecord | ScoreRecord | MutantRunRecord
]:
    return [task(), generation(), verification(), score(), mutant_run()]
