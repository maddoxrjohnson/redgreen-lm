"""Read and write records as JSONL: one canonical JSON record per line."""

import errno
import os
import uuid
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import BinaryIO

from redgreen_lm.common.hashing import canonical_json
from redgreen_lm.common.records import (
    ANY_RECORD_ADAPTER,
    REQUIRE_ID,
    AnyRecord,
    Record,
    dump_content_id,
)


class RecordFileError(ValueError):
    """A line of a record file could not be read as a valid record.

    Attributes:
        path: The file that was read.
        line: The 1-based number of the bad line.
    """

    def __init__(self, path: Path, line: int, message: str) -> None:
        """Store the location and build the message ``path:line: message``."""
        super().__init__(f"{path}:{line}: {message}")
        self.path = path
        self.line = line


def write_records(path: Path | str, records: Iterable[Record], *, overwrite: bool = False) -> int:
    """Write records to path atomically, one canonical JSON line each, and return the count.

    Each line is the record's JSON with None fields left out, so the same records always give
    a byte-identical file. The records go to a temporary file in the same directory that is
    then moved into place, so a failed write leaves no partial file. Overwriting replaces the
    file (or a symlink at path) with a new file with default permissions.

    Raises:
        FileExistsError: if path exists (or appears during the write) and overwrite is False.
        ValueError: if two records share an id, or a record no longer matches its id because
            it was mutated after validation.
        OSError: if the file cannot be written.
    """
    target = Path(path)
    if target.exists() and not overwrite:
        raise FileExistsError(f"{target} exists; pass overwrite=True to replace it")
    temp = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
    seen: set[str] = set()
    try:
        with temp.open("xb") as handle:
            for record in records:
                dump = record.model_dump(mode="json", exclude_none=True)
                if dump_content_id(dump) != record.id:
                    raise ValueError(f"record {record.id} was changed after it was validated")
                if record.id in seen:
                    raise ValueError(f"duplicate record id {record.id} in {target}")
                seen.add(record.id)
                handle.write(canonical_json(dump) + b"\n")
            handle.flush()
            os.fsync(handle.fileno())
        if overwrite:
            os.replace(temp, target)
        else:
            _publish_new(temp, target)
    except BaseException:
        temp.unlink(missing_ok=True)
        close = getattr(records, "close", None)
        if callable(close):
            close()
        raise
    _fsync_dir(target.parent)
    return len(seen)


# Errors from os.link that mean the filesystem has no hard links (some FUSE and network mounts).
_NO_HARD_LINKS = frozenset({errno.EPERM, errno.ENOTSUP, errno.EOPNOTSUPP, errno.ENOSYS})


def _publish_new(temp: Path, target: Path) -> None:
    """Move temp to target, failing with FileExistsError if target already exists.

    A hard link claims the name atomically. Where the filesystem has no hard links, an empty
    file created exclusively at target claims the name instead and is then replaced, so a
    reader may briefly see an empty file there.
    """
    try:
        os.link(temp, target)
    except OSError as error:
        if error.errno not in _NO_HARD_LINKS:
            raise
        with target.open("xb"):
            pass
        try:
            os.replace(temp, target)
        except BaseException:
            target.unlink(missing_ok=True)  # the empty placeholder created above
            raise
    else:
        temp.unlink()


def _fsync_dir(directory: Path) -> None:
    """Flush a change to a directory's entries to disk."""
    fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def read_records[R: Record](path: Path | str, record_type: type[R]) -> Iterator[R]:
    """Yield the records in a JSONL file, each validated as record_type (which checks its id).

    The file is opened when this is called, so a missing file fails at once. It is closed when
    iteration ends or fails, or when the iterator is closed or dropped.

    Raises:
        RecordFileError: on a blank line, bad JSON, a failed validation, a missing or wrong
            id, a repeated id or a record of another kind; it carries the path and line number.
        OSError: if the file cannot be opened or read.
    """
    target = Path(path)
    return _read(
        target,
        target.open("rb"),
        lambda line: record_type.model_validate_json(line, context=REQUIRE_ID),
    )


def read_any_records(path: Path | str) -> Iterator[AnyRecord]:
    """Yield the records in a JSONL file, each validated as whichever record its kind names.

    Read a file of reports with ``read_records``; a ``Report`` is not an ``AnyRecord``.

    Raises:
        RecordFileError: as for ``read_records``.
        OSError: if the file cannot be opened or read.
    """
    target = Path(path)
    return _read(
        target,
        target.open("rb"),
        lambda line: ANY_RECORD_ADAPTER.validate_json(line, context=REQUIRE_ID),
    )


def _read[R: Record](path: Path, handle: BinaryIO, parse: Callable[[bytes], R]) -> Iterator[R]:
    """Yield parse(line) for each line of an open file, wrapping errors in RecordFileError."""
    with handle:
        seen: set[str] = set()
        for number, line in enumerate(handle, start=1):
            body = line.removesuffix(b"\n")
            if not body.strip():
                raise RecordFileError(path, number, "blank line")
            try:
                record = parse(body)
            except ValueError as exc:  # pydantic's ValidationError is a ValueError
                raise RecordFileError(path, number, str(exc)) from exc
            if record.id in seen:
                raise RecordFileError(path, number, f"duplicate record id {record.id}")
            seen.add(record.id)
            yield record
