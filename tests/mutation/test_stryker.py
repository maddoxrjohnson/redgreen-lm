"""Mutation reports in Stryker's report schema."""

import json
from typing import Any, get_args

import pytest

import redgreen_lm
from redgreen_lm.common.hashing import content_id
from redgreen_lm.common.records import MutantRunRecord, MutantStatus, MutantVerdict
from redgreen_lm.mutation.engine import FAMILIES, mutate
from redgreen_lm.mutation.equivalence import bytecode_verdicts
from redgreen_lm.mutation.stryker import stryker_report

TASK, INPUT, JOB = (content_id({name: 1}) for name in ("task", "input", "job"))
CODE = "N = 1 + 2\nM = N\n"


def record(outcome: str = "killed", **changes: Any) -> MutantRunRecord:
    """A record of ``1`` changed to ``5`` in CODE, with a status or a verdict as its outcome."""
    fields: dict[str, Any] = {
        "task_id": TASK, "input_id": INPUT, "path": "n.py", "operator": "constant",
        "start_line": 1, "start_column": 5, "end_line": 1, "end_column": 6,
        "original": "1", "replacement": "5",
    }  # fmt: skip
    if outcome in get_args(MutantStatus):
        fields |= {"verdict": "distinct", "status": outcome, "duration_ms": 12.5, "job_id": JOB}
    else:
        fields["verdict"] = outcome
    return MutantRunRecord(**(fields | changes))


def test_report_is_exact() -> None:
    whole: dict[str, Any] = {"operator": "statement", "original": "M = N\n", "replacement": ""}
    whole |= {"start_line": 2, "start_column": 1, "end_line": 3, "end_column": 1}
    ran = record(output_tail="1 failed\n")
    left = record("equivalent", **whole)
    other = record("survived", path="a/b.py", original="", start_line=2, end_line=2, end_column=5)
    report = stryker_report(
        {"a/b.py": "\nN = ", "n.py": CODE, "c.py": ""}, iter([ran, other, left])
    )
    assert report == {
        "schemaVersion": "2",
        "thresholds": {"high": 80, "low": 60},
        "framework": {"name": "redgreen-lm", "version": redgreen_lm.__version__},
        "files": {
            "a/b.py": {
                "language": "python",
                "source": "\nN = ",
                "mutants": [
                    {
                        "id": other.mutant_id,
                        "mutatorName": "constant",
                        "replacement": "5",
                        "location": {
                            "start": {"line": 2, "column": 5},
                            "end": {"line": 2, "column": 5},
                        },
                        "status": "Survived",
                        "duration": 12.5,
                    },
                ],
            },
            "n.py": {
                "language": "python",
                "source": CODE,
                "mutants": [
                    {
                        "id": ran.mutant_id,
                        "mutatorName": "constant",
                        "replacement": "5",
                        "location": {
                            "start": {"line": 1, "column": 5},
                            "end": {"line": 1, "column": 6},
                        },
                        "status": "Killed",
                        "statusReason": "1 failed\n",
                        "duration": 12.5,
                    },
                    {
                        "id": left.mutant_id,
                        "mutatorName": "statement",
                        "replacement": "",
                        "location": {
                            "start": {"line": 2, "column": 1},
                            "end": {"line": 3, "column": 1},
                        },
                        "status": "Ignored",
                        "statusReason": "The mutant compiles to the same bytecode as the original.",
                    },
                ],
            },
            "c.py": {"language": "python", "source": "", "mutants": []},
        },
    }
    assert json.loads(json.dumps(report, allow_nan=False)) == report


OUTCOMES = {
    "killed": ("Killed", "tail"),
    "survived": ("Survived", "tail"),
    "timeout": ("Timeout", "tail"),
    "runtime_error": ("RuntimeError", "tail"),
    "error": ("Ignored", "The sandbox failed, so the mutant was not judged."),
    "equivalent": ("Ignored", "The mutant compiles to the same bytecode as the original."),
    "duplicate": ("Ignored", "The mutant compiles to the same bytecode as an earlier mutant."),
    "compile_error": ("CompileError", None),
}


def test_every_outcome_is_covered() -> None:
    outcomes = {*get_args(MutantStatus), *get_args(MutantVerdict)} - {"distinct"}
    assert OUTCOMES.keys() == outcomes


@pytest.mark.parametrize("outcome", OUTCOMES)
def test_status_reason_and_duration(outcome: str) -> None:
    ran = outcome in get_args(MutantStatus)
    given = record(outcome, **({"output_tail": "tail"} if ran else {}))
    report: Any = stryker_report({"n.py": CODE}, [given])
    [mutant] = report["files"]["n.py"]["mutants"]
    assert (mutant["status"], mutant.get("statusReason")) == OUTCOMES[outcome]
    assert mutant.get("duration") == (12.5 if ran else None)


def test_an_empty_output_gives_no_reason_and_no_time_is_still_a_duration() -> None:
    report: Any = stryker_report({"n.py": CODE}, [record("survived", duration_ms=0.0)])
    [mutant] = report["files"]["n.py"]["mutants"]
    assert "statusReason" not in mutant
    assert mutant["duration"] == 0.0


@pytest.mark.parametrize(
    ("code", "start", "end", "expected"),
    [
        ("s = '\u00e9'; N = 1\n", (1, 14), (1, 15), (1, 14, 1, 15)),
        # Outside the basic plane a character is one code point but two UTF-16 units.
        ("s = '\U0001f600'; N = 1\n", (1, 14), (1, 15), (1, 15, 1, 16)),
        # JavaScript ends a line at these two characters, Python does not.
        ("s = '\u2028'; N = 1\n", (1, 14), (1, 15), (2, 8, 2, 9)),
        ("s = '\u2029\U0001f600'\nN = 1\n", (2, 5), (2, 6), (3, 5, 3, 6)),
        ("a = 0\r\nb = 0\rN = 1", (3, 5), (3, 6), (3, 5, 3, 6)),
        ("a = 0\fb\vc\x85\nN = 1", (2, 5), (2, 6), (2, 5, 2, 6)),
    ],
)
def test_positions_are_those_of_the_viewer(
    code: str, start: tuple[int, int], end: tuple[int, int], expected: tuple[int, ...]
) -> None:
    places: dict[str, Any] = {"start_line": start[0], "start_column": start[1]}
    places |= {"end_line": end[0], "end_column": end[1]}
    report: Any = stryker_report({"n.py": code}, [record(**places)])
    place = report["files"]["n.py"]["mutants"][0]["location"]
    found = [place[end][part] for end in ("start", "end") for part in ("line", "column")]
    assert tuple(found) == expected


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ([{}, {"input_id": TASK, "replacement": "6"}], "more than one task input"),
        ([{}, {"output_tail": "again"}], "two records are of mutant sha256:"),
        ([{"path": "m.py"}], "no file 'm.py'"),
        ([{"original": "2"}], "does not fit the text of 'n.py'"),
        ([{"start_line": 9, "end_line": 9, "original": ""}], "does not fit the text"),
        ([{"end_line": 9, "original": CODE[4:]}], "does not fit the text"),
        ([{"start_column": 99, "end_column": 99, "original": ""}], "does not fit the text"),
        # A column past the end of its line, though not of the file.
        ([{"start_column": 11, "end_column": 12, "original": "M"}], "does not fit the text"),
        ([{"start_column": 11, "end_column": 11, "original": ""}], "does not fit the text"),
        ([{"start_column": 12, "end_line": 2, "end_column": 1, "original": ""}], "not fit"),
    ],
)
def test_refuses_records_that_do_not_belong(changes: list[dict[str, Any]], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        stryker_report({"n.py": CODE}, [record(**change) for change in changes])


def test_every_operator_family_fits_the_source() -> None:
    code = (
        "def f(a, b, xs=[1, 2]):\r\n    s = '\U0001f600\u2028'\r\n    if not a < b and a:\r\n"
        "        raise ValueError(s)\r\n    print(a, b)\r\n    return xs[1:b + 1]\r\n"
    )
    mutants = mutate(code)
    assert {mutant.operator for mutant in mutants} == FAMILIES.keys()
    records = [
        record(
            "survived" if verdict == "distinct" else verdict.value,
            operator=mutant.operator, original=mutant.original, replacement=mutant.replacement,
            start_line=mutant.start.line, start_column=mutant.start.column,
            end_line=mutant.end.line, end_column=mutant.end.column,
        )
        for mutant, verdict in zip(mutants, bytecode_verdicts(code, mutants), strict=True)
    ]  # fmt: skip
    report: Any = stryker_report({"n.py": code}, records)
    # Apply each change the way the viewer does, on UTF-16 units and its own lines.
    units = code.encode("utf-16-le")
    lines = [0]
    for index in range(0, len(units), 2):
        unit, after = units[index : index + 2], units[index + 2 : index + 4]
        ends = unit.decode("utf-16-le", "replace") in "\r\n\u2028\u2029"
        if ends and not (unit == b"\r\0" and after == b"\n\0"):
            lines.append(index + 2)
    for mutant, shown in zip(mutants, report["files"]["n.py"]["mutants"], strict=True):
        start, end = (
            lines[place["line"] - 1] + 2 * (place["column"] - 1)
            for place in (shown["location"]["start"], shown["location"]["end"])
        )
        changed = units[:start] + shown["replacement"].encode("utf-16-le") + units[end:]
        assert changed.decode("utf-16-le") == mutant.source
