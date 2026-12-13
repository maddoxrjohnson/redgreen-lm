"""The runner that executes one sandbox job inside its container.

It is copied into the sandbox image and run there as ``python3 -I -S runner.py``, so it uses
the Python standard library only: the image does not contain this package or its
dependencies, and nothing the job can write may be imported. It trusts nothing it reads, not
even a job the host has validated, so it checks every path again and resolves each one beneath
the workspace without following a symlink at any component.
"""

import contextlib
import os
import re
import stat
import unicodedata
from collections.abc import Mapping, Sequence

FILE_MODE = 0o644
DIR_MODE = 0o755
MAX_PATH_BYTES = 1024
MAX_SEGMENT_BYTES = 255

_DRIVE = re.compile(r"^[A-Za-z]:")
_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f\u061c\u200b-\u200f\u2028-\u202e\u2066-\u2069\ufeff]")
_DIR_FLAGS = os.O_PATH | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
# O_EXCL already refuses any existing name, symlinks included; O_NOFOLLOW is defence in depth.
_CREATE_FLAGS = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC
_READ_FLAGS = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_NOCTTY | os.O_CLOEXEC


def split_relative(path: str) -> list[str]:
    """Check a workspace path and return its components.

    The rules are those of ``RelativePath`` on the host: no empty, ``.`` or ``..``
    component (so no leading or trailing ``/``), no backslash or drive letter, no control,
    bidirectional, zero-width or separator character, NFC only, at most ``MAX_PATH_BYTES``
    UTF-8 bytes with components of at most ``MAX_SEGMENT_BYTES``.

    Raises:
        ValueError: if the path breaks any rule.
    """
    if not path:
        raise ValueError("path is empty")
    if _CONTROL.search(path):
        raise ValueError(f"path {path!r} contains a control character")
    if "\\" in path or _DRIVE.match(path):
        raise ValueError(f"path {path!r} is not a POSIX path")
    parts = path.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise ValueError(f"path {path!r} is not a normalised relative path")
    try:
        sizes = [len(part.encode("utf-8")) for part in parts]
    except UnicodeEncodeError:
        raise ValueError(f"path {path!r} is not valid UTF-8") from None
    if sum(sizes) + len(sizes) - 1 > MAX_PATH_BYTES or max(sizes) > MAX_SEGMENT_BYTES:
        raise ValueError(f"path {path!r} is too long")
    if not unicodedata.is_normalized("NFC", path):
        raise ValueError(f"path {path!r} is not in Unicode normal form NFC")
    return parts


def _open_dirs(workspace_fd: int, names: Sequence[str], create: bool) -> int:
    """Open the directory ``names`` beneath ``workspace_fd``, never following a symlink.

    With ``create``, missing directories are made first; one that exists must be a real
    directory, which opening it with ``O_DIRECTORY | O_NOFOLLOW`` checks. ``O_PATH`` needs
    only search permission, so an execute-only directory can still be walked. The caller
    owns the returned fd.
    """
    fd = os.dup(workspace_fd)
    try:
        for name in names:
            if create:
                with contextlib.suppress(FileExistsError):
                    os.mkdir(name, DIR_MODE, dir_fd=fd)
            parent, fd = fd, os.open(name, _DIR_FLAGS, dir_fd=fd)
            os.close(parent)
    except BaseException:
        os.close(fd)
        raise
    return fd


def _write_all(fd: int, data: bytes) -> None:
    """Write all of ``data`` to ``fd``, looping over short writes."""
    view = memoryview(data)
    while view:
        view = view[os.write(fd, view) :]


def write_files(workspace_fd: int, files: Mapping[str, str], cwd: str | None) -> None:
    """Create each file, and the ``cwd`` directory, beneath the workspace.

    Missing parent directories are made. Every path is checked, and every text encoded,
    before anything is written.
    A file is created exclusively and never through a symlink, so an existing entry or a
    symlink at any component makes the call fail.

    Args:
        workspace_fd: An open fd of the workspace directory.
        files: UTF-8 text of each file by relative path.
        cwd: A directory to create, relative to the workspace, or None.

    Raises:
        ValueError: if a path breaks the ``split_relative`` rules, or a text does not encode
            as UTF-8.
        OSError: if an entry is in the way, or the filesystem refuses.
    """
    layout = [(split_relative(path), text.encode("utf-8")) for path, text in files.items()]
    cwd_parts = None if cwd is None else split_relative(cwd)
    for parts, data in layout:
        dir_fd = _open_dirs(workspace_fd, parts[:-1], create=True)
        try:
            fd = os.open(parts[-1], _CREATE_FLAGS, FILE_MODE, dir_fd=dir_fd)
        finally:
            os.close(dir_fd)
        try:
            _write_all(fd, data)
        finally:
            os.close(fd)
    if cwd_parts is not None:
        os.close(_open_dirs(workspace_fd, cwd_parts, create=True))


def _read_output(workspace_fd: int, parts: Sequence[str], max_bytes: int) -> bytearray | None:
    """Return up to ``max_bytes + 1`` bytes of a regular file, or None for anything else."""
    dir_fd = _open_dirs(workspace_fd, parts[:-1], create=False)
    try:
        fd = os.open(parts[-1], _READ_FLAGS, dir_fd=dir_fd)
    finally:
        os.close(dir_fd)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            return None
        data = bytearray()
        while len(data) <= max_bytes and (chunk := os.read(fd, max_bytes + 1 - len(data))):
            data += chunk
        return data
    finally:
        os.close(fd)


def collect_outputs(
    workspace_fd: int, outputs: Sequence[str], max_bytes: int
) -> tuple[dict[str, str], list[str], list[str]]:
    """Collect output files from the workspace, as ``SandboxResult`` describes.

    Only a regular file is collected. Anything else, including a symlink at any component,
    a bad path or any error, makes the output missing; this never raises. A repeated path
    is reported once.

    Args:
        workspace_fd: An open fd of the workspace directory.
        outputs: Relative paths to collect.
        max_bytes: Bytes read of each file; a longer file is cut there and truncated.

    Returns:
        The collected text by path, the truncated paths and the missing paths, each in the
        order of ``outputs``.
    """
    collected: dict[str, str] = {}
    truncated: list[str] = []
    missing: list[str] = []
    for path in outputs:
        if path in collected or path in missing:
            continue
        try:
            data = _read_output(workspace_fd, split_relative(path), max_bytes)
        except (OSError, ValueError):
            data = None
        if data is None:
            missing.append(path)
            continue
        if len(data) > max_bytes:
            truncated.append(path)
            del data[max_bytes:]
        collected[path] = data.decode("utf-8", errors="replace")
    return collected, truncated, missing
