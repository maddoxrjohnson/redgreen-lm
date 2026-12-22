"""Mutation reports in Stryker's report schema, which its HTML report viewer can show.

The schema is ``mutation-testing-report-schema``, version 2, of Stryker's
``mutation-testing-elements``. Its score counts killed and timed-out mutants as detected and
survivors as undetected, and leaves out the other statuses used here.
"""

import re
from bisect import bisect_right
from collections.abc import Iterable, Mapping

from redgreen_lm import __version__
from redgreen_lm.common.hashing import JsonValue
from redgreen_lm.common.records import MutantRunRecord
from redgreen_lm.mutation.source import PYTHON_NEWLINE

# The viewer is JavaScript, where two more characters end a line.
_VIEWER_NEWLINE = re.compile(r"\r\n|[\r\n\u2028\u2029]")

# By status when the mutant ran, else by verdict.
_STATUSES = {
    "killed": "Killed",
    "survived": "Survived",
    "timeout": "Timeout",
    "runtime_error": "RuntimeError",
    "error": "Ignored",
    "equivalent": "Ignored",
    "duplicate": "Ignored",
    "compile_error": "CompileError",
}
_REASONS = {
    "error": "The sandbox failed, so the mutant was not judged.",
    "equivalent": "The mutant compiles to the same bytecode as the original.",
    "duplicate": "The mutant compiles to the same bytecode as an earlier mutant.",
}


def stryker_report(
    files: Mapping[str, str], records: Iterable[MutantRunRecord]
) -> dict[str, JsonValue]:
    """Return the mutation report of one task as JSON data, with mutants in record order.

    A mutant that was never judged is ``Ignored``, with the reason: one that is equivalent or a
    duplicate, or whose sandbox failed. For one that ran, the reason is the record's
    ``output_tail``, if it is not empty.

    Args:
        files: Path to original text of every file to show, mutated or not.
        records: The task's mutant runs, each from one of ``files``.

    Raises:
        ValueError: if the records are of more than one task input, two are of the same mutant,
            or one does not fit ``files``: an unknown path, or other text at its position.
    """
    sources = {path: _Source(text) for path, text in files.items()}
    mutants: dict[str, list[JsonValue]] = {path: [] for path in files}
    input_ids: set[str] = set()
    mutant_ids: set[str] = set()
    for record in records:
        input_ids.add(record.input_id)
        if len(input_ids) > 1:
            raise ValueError("the records are of more than one task input")
        if record.mutant_id in mutant_ids:
            raise ValueError(f"two records are of mutant {record.mutant_id}")
        mutant_ids.add(record.mutant_id)
        if record.path not in sources:
            raise ValueError(f"no file {record.path!r} for mutant {record.mutant_id}")
        mutants[record.path].append(_mutant(sources[record.path], record))
    return {
        "schemaVersion": "2",
        "thresholds": {"high": 80, "low": 60},
        "framework": {"name": "redgreen-lm", "version": __version__},
        "files": {
            path: {"language": "python", "source": text, "mutants": mutants[path]}
            for path, text in files.items()
        },
    }


class _Source:
    """A file's text, with its lines as Python and as the report viewer count them."""

    def __init__(self, text: str) -> None:
        self.text = text
        self._python_lines = [0, *(match.end() for match in PYTHON_NEWLINE.finditer(text))]
        self._python_lines.append(len(text) + 1)  # the last line includes the end of the text
        self._viewer_lines = [0, *(match.end() for match in _VIEWER_NEWLINE.finditer(text))]

    def offset(self, line: int, column: int) -> int:
        """Convert a record's position to an offset, past the end if no line has that place."""
        if line < len(self._python_lines):
            offset = self._python_lines[line - 1] + column - 1
            if offset < self._python_lines[line]:
                return offset
        return len(self.text) + 1

    def viewer_position(self, offset: int) -> dict[str, JsonValue]:
        """Convert an offset to the viewer's position, whose columns count UTF-16 units."""
        line = bisect_right(self._viewer_lines, offset)
        before = self.text[self._viewer_lines[line - 1] : offset]
        return {"line": line, "column": len(before.encode("utf-16-le")) // 2 + 1}


def _mutant(source: _Source, record: MutantRunRecord) -> dict[str, JsonValue]:
    """Return a record's entry in the report, checking that it is a mutant of ``source``."""
    start = source.offset(record.start_line, record.start_column)
    end = source.offset(record.end_line, record.end_column)
    if not start <= end <= len(source.text) or source.text[start:end] != record.original:
        raise ValueError(f"mutant {record.mutant_id} does not fit the text of {record.path!r}")
    outcome = record.status or record.verdict
    entry: dict[str, JsonValue] = {
        "id": record.mutant_id,
        "mutatorName": record.operator,
        "replacement": record.replacement,
        "location": {"start": source.viewer_position(start), "end": source.viewer_position(end)},
        "status": _STATUSES[outcome],
    }
    if reason := _REASONS.get(outcome, record.output_tail):
        entry["statusReason"] = reason
    if record.duration_ms is not None:
        entry["duration"] = record.duration_ms
    return entry
