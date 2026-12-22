"""Tests for redgreen_lm.common.jsonl."""

import errno
import json
import os
import tempfile
from collections.abc import Iterator
from functools import partial
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st
from record_samples import all_records, generation, json_values, task

from redgreen_lm.common.hashing import JsonValue, canonical_json
from redgreen_lm.common.jsonl import (
    RecordFileError,
    read_any_records,
    read_records,
    write_records,
)
from redgreen_lm.common.records import Record, TaskRecord


def test_round_trip(tmp_path: Path) -> None:
    target = tmp_path / "records.jsonl"
    records = all_records()
    assert write_records(target, records) == len(records)
    assert list(read_any_records(target)) == records
    lines = target.read_bytes().split(b"\n")
    assert lines[-1] == b""
    assert lines[:-1] == [good_line(r) for r in records]
    assert b"null" not in lines[1]  # None fields are left out, as in the hash


@given(st.dictionaries(st.text(), json_values))
def test_any_inputs_round_trip_byte_identically(inputs: dict[str, JsonValue]) -> None:
    with tempfile.TemporaryDirectory() as folder:
        first, second = Path(folder) / "a.jsonl", Path(folder) / "b.jsonl"
        write_records(first, [task(inputs=inputs)])
        loaded = list(read_records(first, TaskRecord))
        assert loaded == [task(inputs=inputs)]
        write_records(second, loaded)
        assert first.read_bytes() == second.read_bytes()


def test_read_records_of_one_type(tmp_path: Path) -> None:
    target = tmp_path / "tasks.jsonl"
    tasks = [task(), task(split="test"), task(meta={"note": "x"}, dataset="other")]
    write_records(target, tasks)
    loaded = list(read_records(str(target), TaskRecord))
    assert loaded == tasks
    assert all(type(r) is TaskRecord for r in loaded)


def test_rewrite_is_byte_identical(tmp_path: Path) -> None:
    first, second = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    write_records(first, all_records())
    write_records(second, list(read_any_records(first)))
    assert first.read_bytes() == second.read_bytes()


def test_empty_file(tmp_path: Path) -> None:
    target = tmp_path / "empty.jsonl"
    assert write_records(target, []) == 0
    assert target.read_bytes() == b""
    assert list(read_any_records(target)) == []


def test_overwrite(tmp_path: Path) -> None:
    target = tmp_path / "records.jsonl"
    write_records(target, [task()])
    with pytest.raises(FileExistsError):
        write_records(target, [generation()])
    assert list(read_any_records(target)) == [task()]
    assert write_records(target, [generation()], overwrite=True) == 1
    assert list(read_any_records(target)) == [generation()]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["records.jsonl"]


def test_an_existing_file_is_refused_before_any_record_is_read(tmp_path: Path) -> None:
    target = tmp_path / "records.jsonl"
    write_records(target, [task()])
    # Making the records can be slow or cost money, so no work may be done for nothing.
    unread = (pytest.fail("a record was read") for _ in range(1))
    with pytest.raises(FileExistsError, match="overwrite=True"):
        write_records(target, unread)


def test_duplicate_id_is_rejected(tmp_path: Path) -> None:
    target = tmp_path / "records.jsonl"
    with pytest.raises(ValueError, match="duplicate record id"):
        write_records(target, [task(), generation(), task(meta={"copy": True})])
    assert list(tmp_path.iterdir()) == []


def test_temp_file_is_removed_on_failure(tmp_path: Path) -> None:
    target = tmp_path / "records.jsonl"
    write_records(target, [task()])

    def failing() -> Iterator[Record]:
        yield generation()
        raise RuntimeError("backend went away")

    with pytest.raises(RuntimeError, match="backend went away"):
        write_records(target, failing(), overwrite=True)
    assert list(tmp_path.iterdir()) == [target]
    assert list(read_any_records(target)) == [task()]


def test_input_generator_is_closed_on_failure(tmp_path: Path) -> None:
    closed = []

    def records() -> Iterator[Record]:
        try:
            yield task()
            yield task()
            yield generation()
        finally:
            closed.append(True)

    source = records()  # kept, so that it is not closed by being garbage collected
    with pytest.raises(ValueError, match="duplicate record id"):
        write_records(tmp_path / "records.jsonl", source)
    assert closed == [True]


def test_mutated_record_is_refused(tmp_path: Path) -> None:
    target = tmp_path / "records.jsonl"
    stale = task()
    stale.inputs["log"] = "changed in place"  # dict fields cannot be frozen
    with pytest.raises(ValueError, match="changed after it was validated"):
        write_records(target, [generation(), stale])
    assert list(tmp_path.iterdir()) == []
    fixed = stale.model_copy(update={"inputs": dict(stale.inputs)})
    assert write_records(target, [fixed]) == 1
    assert next(read_records(target, TaskRecord)).inputs["log"] == "changed in place"


def test_target_created_during_write_is_not_overwritten(tmp_path: Path) -> None:
    target = tmp_path / "records.jsonl"

    def racing() -> Iterator[Record]:
        yield task()
        write_records(target, [generation()])  # another writer finishes first
        yield task(split="test")

    with pytest.raises(FileExistsError):
        write_records(target, racing())
    assert list(tmp_path.iterdir()) == [target]
    assert list(read_any_records(target)) == [generation()]


def no_hard_links(src: object, dst: object, code: int = errno.EPERM) -> None:
    raise OSError(code, os.strerror(code))


@pytest.mark.parametrize("code", [errno.EPERM, errno.ENOTSUP, errno.EOPNOTSUPP, errno.ENOSYS])
def test_filesystem_without_hard_links(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, code: int
) -> None:
    monkeypatch.setattr(os, "link", partial(no_hard_links, code=code))
    target = tmp_path / "records.jsonl"
    assert write_records(target, all_records()) == len(all_records())
    assert list(tmp_path.iterdir()) == [target]
    assert list(read_any_records(target)) == all_records()


def test_without_hard_links_target_created_meanwhile_is_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "records.jsonl"

    def racing_link(src: object, dst: object) -> None:
        target.write_bytes(b"theirs\n")  # another writer finishes first
        no_hard_links(src, dst)

    monkeypatch.setattr(os, "link", racing_link)
    with pytest.raises(FileExistsError):
        write_records(target, [task()])
    assert list(tmp_path.iterdir()) == [target]
    assert target.read_bytes() == b"theirs\n"


def test_without_hard_links_failed_replace_removes_placeholder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def failing_replace(src: object, dst: object) -> None:
        raise OSError(errno.EIO, "I/O error")

    monkeypatch.setattr(os, "link", no_hard_links)
    monkeypatch.setattr(os, "replace", failing_replace)
    with pytest.raises(OSError, match="I/O error"):
        write_records(tmp_path / "records.jsonl", [task()])
    assert list(tmp_path.iterdir()) == []


def test_other_link_errors_propagate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def denied(src: object, dst: object) -> None:
        raise OSError(errno.EACCES, "Permission denied")

    monkeypatch.setattr(os, "link", denied)
    with pytest.raises(PermissionError):
        write_records(tmp_path / "records.jsonl", [task()])
    assert list(tmp_path.iterdir()) == []


def test_a_written_file_and_its_folder_are_flushed_to_disk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    flushed = []
    fsync = os.fsync

    def recording(fd: int) -> None:
        flushed.append((os.fstat(fd).st_ino, os.fstat(fd).st_size))
        fsync(fd)

    monkeypatch.setattr(os, "fsync", recording)
    target = tmp_path / "records.jsonl"
    write_records(target, [task()])
    written, folder = flushed
    assert written == (target.stat().st_ino, target.stat().st_size)
    assert folder[0] == tmp_path.stat().st_ino


@pytest.mark.parametrize("ending", [b"", b"\n"])
def test_reading_closes_the_file_at_the_end_and_on_an_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ending: bytes
) -> None:
    target = tmp_path / "records.jsonl"
    target.write_bytes(good_line(task()) + b"\n" + ending)  # the second line is blank
    handle = target.open("rb")
    monkeypatch.setattr(Path, "open", lambda self, mode: handle)
    records = read_records(target, TaskRecord)
    assert next(records) == task()
    assert not handle.closed
    with pytest.raises(RecordFileError if ending else StopIteration):
        next(records)
    assert handle.closed


def write_lines(path: Path, lines: list[bytes], final_newline: bool = True) -> None:
    path.write_bytes(b"\n".join(lines) + (b"\n" if final_newline else b""))


def good_line(record: Record) -> bytes:
    return canonical_json(record.model_dump(mode="json", exclude_none=True))


def tampered_line() -> bytes:
    data = json.loads(good_line(task()))
    data["inputs"]["log"] = "edited by hand"
    return json.dumps(data).encode()


def without_id(line: bytes) -> bytes:
    data = json.loads(line)
    del data["id"]
    return json.dumps(data).encode()


@pytest.mark.parametrize(
    ("bad", "message"),
    [
        (b"", "blank line"),
        (b"   ", "blank line"),
        (b'{"kind": "task"', "json_invalid|EOF"),
        (b"[1, 2]", "kind|discriminator|dict"),
        (b"\xff\xfe", "utf-8|UTF-8|invalid"),
        (tampered_line(), "content id mismatch"),
        (without_id(tampered_line()), "record has no id"),
        (good_line(task()).replace(b'"split":"train"', b'"split":"dev"'), "split"),
    ],
)
def test_bad_line_reports_its_number(tmp_path: Path, bad: bytes, message: str) -> None:
    target = tmp_path / "records.jsonl"
    write_lines(target, [good_line(task()), good_line(generation()), bad, good_line(task())])
    with pytest.raises(RecordFileError, match=message) as info:
        list(read_any_records(target))
    assert info.value.line == 3
    assert info.value.path == target
    assert str(info.value).startswith(f"{target}:3: ")


def test_wrong_record_type_reports_its_number(tmp_path: Path) -> None:
    target = tmp_path / "records.jsonl"
    write_records(target, [task(), generation()])
    reader = read_records(target, TaskRecord)
    assert next(reader) == task()
    with pytest.raises(RecordFileError) as info:
        next(reader)
    assert info.value.line == 2


def test_repeated_id_reports_its_number(tmp_path: Path) -> None:
    target = tmp_path / "records.jsonl"
    copy = task(meta={"copy": True})
    write_lines(target, [good_line(task()), good_line(generation()), good_line(copy)])
    with pytest.raises(RecordFileError, match="duplicate record id") as info:
        list(read_any_records(target))
    assert info.value.line == 3


def test_missing_file_fails_at_call(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        read_records(tmp_path / "missing.jsonl", TaskRecord)
    with pytest.raises(FileNotFoundError):
        read_any_records(tmp_path / "missing.jsonl")


def test_missing_final_newline_is_accepted(tmp_path: Path) -> None:
    target = tmp_path / "records.jsonl"
    write_lines(target, [good_line(task()), good_line(generation())], final_newline=False)
    assert list(read_any_records(target)) == [task(), generation()]


def test_trailing_blank_line_is_rejected(tmp_path: Path) -> None:
    target = tmp_path / "records.jsonl"
    target.write_bytes(good_line(task()) + b"\n\n")
    with pytest.raises(RecordFileError) as info:
        list(read_any_records(target))
    assert info.value.line == 2


def test_error_is_a_value_error() -> None:
    assert issubclass(RecordFileError, ValueError)
