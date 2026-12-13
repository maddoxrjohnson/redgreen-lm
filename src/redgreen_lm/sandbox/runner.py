"""The runner that executes one sandbox job inside its container.

It is copied into the sandbox image and will be the container's entrypoint, run as
``python3 -I -S runner.py``, so it uses the Python standard library only: the image does not
contain this package or its dependencies, and nothing the job can write may be imported.

It trusts nothing it reads, not even a job the host has validated: it type-checks the job
again, checks every path again and resolves each one beneath the workspace without following a
symlink at any component. It starts the job's process with a fixed minimal environment, stdin
from ``/dev/null``, no inherited file descriptors besides stdout and stderr, and per-process
resource limits, and it caps what it keeps of the job's output. The wait loop and the
entrypoint that runs one job and replies follow separately.
"""

import contextlib
import dataclasses
import errno
import json
import os
import re
import resource
import stat
import subprocess
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

FILE_MODE = 0o644
DIR_MODE = 0o755
MAX_PATH_BYTES = 1024
MAX_SEGMENT_BYTES = 255
PATH = "/usr/local/bin:/usr/bin:/bin"
"""The ``PATH`` of every job."""
READ_SIZE = 65_536
DRAIN_BYTES = 1_048_576
"""The most bytes ``drain`` reads in one call, so a writer cannot hold the runner there."""

ENV_ALLOWLIST = frozenset(
    ("LANG", "LC_ALL", "TZ", "PYTHONHASHSEED", "PYTHONDONTWRITEBYTECODE", "PYTHONUNBUFFERED")
)
"""A copy of the host's allowlist: the runner cannot import it."""

LIMIT_CEILINGS: dict[str, int | float] = {
    "timeout_s": 600.0,
    "cpu_s": 1200,
    "memory_mb": 4096,
    "processes": 256,
    "file_mb": 512,
    "disk_mb": 2048,
    "output_bytes": 8_388_608,
    "output_file_bytes": 8_388_608,
}
"""A copy of the host's ceiling of each limit."""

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


@dataclasses.dataclass(frozen=True)
class Limits:
    """The resource limits of a job; the fields of ``SandboxLimits``."""

    timeout_s: float
    cpu_s: int
    memory_mb: int
    processes: int
    file_mb: int
    disk_mb: int
    output_bytes: int
    output_file_bytes: int


@dataclasses.dataclass(frozen=True)
class Job:
    """A job as the runner reads it; the fields of ``SandboxJob`` that it uses."""

    argv: tuple[str, ...]
    cwd: str | None
    files: Mapping[str, str]
    env: Mapping[str, str]
    outputs: tuple[str, ...]
    limits: Limits


LIMIT_FIELDS = tuple(field.name for field in dataclasses.fields(Limits))
_JOB_KEYS = frozenset({"image", "argv", "cwd", "files", "env", "outputs", "limits"})


def _str_dict(value: object, name: str) -> dict[str, str]:
    """Return ``value`` if it is a dict of str to str."""
    if not isinstance(value, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in value.items()
    ):
        raise ValueError(f"{name} must be an object of strings")
    return value


def _utf8(text: str, what: str) -> str:
    """Return ``text`` if it encodes as UTF-8 (a lone surrogate does not)."""
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        raise ValueError(f"{what} is not valid UTF-8") from None
    return text


def _parse_limits(value: object) -> Limits:
    """Check that ``value`` has every limit, each of its exact type and within its ceiling.

    The range is checked before any conversion, so NaN, infinities and huge integers are
    refused without overflowing.
    """
    if not isinstance(value, dict) or set(value) != set(LIMIT_FIELDS):
        raise ValueError(f"limits must have exactly the fields {', '.join(LIMIT_FIELDS)}")
    for name, limit in value.items():
        types = (int, float) if name == "timeout_s" else (int,)
        if type(limit) not in types or not 0 < limit <= LIMIT_CEILINGS[name]:
            raise ValueError(f"limit {name} must be a number of its type in its range")
    return Limits(**{**value, "timeout_s": float(value["timeout_s"])})


def parse_job(data: bytes) -> Job:
    """Decode a job from one JSON object and check every field.

    Each field must have its exact type and each limit be within its ceiling; every string
    must encode as UTF-8, and ``cwd`` and the paths of ``files`` must pass ``split_relative``.
    The paths of ``outputs`` are checked when they are collected; ``image`` is ignored.

    Raises:
        ValueError: if the data is not such an object or any field is wrong; never any other
            exception for malformed input.
    """
    try:
        return _parse_job(data)
    except (RecursionError, OverflowError) as exc:
        raise ValueError(f"the job cannot be decoded: {type(exc).__name__}") from None


def _parse_job(data: bytes) -> Job:
    """Do the work of ``parse_job``."""
    raw = json.loads(data)
    if not isinstance(raw, dict):
        raise ValueError("a job must be an object")
    if unknown := sorted(set(raw) - _JOB_KEYS):
        raise ValueError(f"unknown job fields: {', '.join(unknown)}")
    argv = raw.get("argv")
    if (
        not isinstance(argv, list)
        or not argv
        or not all(isinstance(arg, str) and "\0" not in arg for arg in argv)
        or not argv[0]
    ):
        raise ValueError("argv must be a non-empty list of strings without NUL")
    for arg in argv:
        _utf8(arg, "argv")
    cwd = raw.get("cwd")
    if cwd is not None and not isinstance(cwd, str):
        raise ValueError("cwd must be a string or null")
    if cwd is not None:
        split_relative(cwd)
    files = _str_dict(raw.get("files", {}), "files")
    for path, text in files.items():
        split_relative(path)
        _utf8(text, f"file {path!r}")
    env = _str_dict(raw.get("env", {}), "env")
    if unknown := sorted(set(env) - ENV_ALLOWLIST):
        raise ValueError(f"environment variables not allowed: {', '.join(unknown)}")
    if any("\0" in value for value in env.values()):
        raise ValueError("env values must not contain NUL")
    for value in env.values():
        _utf8(value, "env")
    outputs = raw.get("outputs", [])
    if not isinstance(outputs, list) or not all(isinstance(path, str) for path in outputs):
        raise ValueError("outputs must be a list of strings")
    return Job(
        argv=tuple(argv),
        cwd=cwd,
        files=files,
        env=env,
        outputs=tuple(outputs),
        limits=_parse_limits(raw.get("limits")),
    )


def child_env(job: Job, home: Path) -> dict[str, str]:
    """Return the job's whole environment: a fixed base and the job's own variables."""
    return {"PATH": PATH, "HOME": str(home), **job.env}


def child_rlimits(limits: Limits) -> list[tuple[int, tuple[int, int]]]:
    """Return the per-process resource limits of the job's processes."""
    file_bytes = limits.file_mb * 1_048_576
    return [
        (resource.RLIMIT_CPU, (limits.cpu_s, limits.cpu_s)),
        (resource.RLIMIT_FSIZE, (file_bytes, file_bytes)),
        (resource.RLIMIT_CORE, (0, 0)),
    ]


def _preexec(rlimits: Sequence[tuple[int, tuple[int, int]]]) -> Callable[[], None]:
    """Return the function the job's process runs before exec: limits and OOM priority."""

    def preexec() -> None:
        for which, value in rlimits:
            resource.setrlimit(which, value)
        # Only a bias: the job may lower its own value again, down to 0. Not writable on
        # every host.
        with contextlib.suppress(OSError), open("/proc/self/oom_score_adj", "w") as adj:
            adj.write("1000")

    return preexec


@dataclasses.dataclass(frozen=True)
class Process:
    """The job's started main process.

    It carries no exit status: as PID 1 the runner reaps every child with ``waitpid(-1)``,
    after which ``Popen.wait`` and ``Popen.poll`` would wrongly report 0. The status comes only
    from the reaper, which passes it to ``reaped``.

    The pipe fds are non-blocking, ready for ``drain``. ``Process`` owns them: close them only
    with ``close``, never with ``os.close``. The caller must always pass the reaped status to
    ``reaped``, even on an error path; otherwise ``Popen``'s finaliser may later wait for a pid
    that now belongs to another process.

    Attributes:
        pid: Its process id; also its session and process group id.
        stdout: The read end of its stdout pipe (non-blocking).
        stderr: The read end of its stderr pipe (non-blocking).
    """

    pid: int
    stdout: int
    stderr: int
    _popen: subprocess.Popen[bytes] = dataclasses.field(repr=False)

    def reaped(self, status: int) -> tuple[int | None, int | None]:
        """Record the wait status the reaper got for ``pid``; return ``exit_status`` of it.

        Setting the return code stops ``Popen`` from waiting for a pid that is gone and may
        be reused.
        """
        self._popen.returncode = os.waitstatus_to_exitcode(status)
        return exit_status(status)

    def close(self) -> None:
        """Close both pipes."""
        for pipe in (self._popen.stdout, self._popen.stderr):
            if pipe is not None:
                pipe.close()


@dataclasses.dataclass(frozen=True)
class ExecFailed:
    """``argv[0]`` could not be executed; ``exit_code`` is 127 or 126, as a shell gives."""

    exit_code: int


def spawn(job: Job, workspace: Path) -> Process | ExecFailed:
    """Start the job's main process in the workspace.

    Only the failure to execute ``argv[0]`` is a result of the job (``ExecFailed``). Anything
    else, such as a missing or unsearchable ``cwd``, a failed fork or pipe, or a failure in
    the child before exec, is a failure of the sandbox and is raised.

    Raises:
        OSError: if the process could not be started for any reason but ``argv[0]``.
        subprocess.SubprocessError: if setting the limits in the child failed.
    """
    cwd = workspace if job.cwd is None else workspace.joinpath(*split_relative(job.cwd))
    try:
        popen = subprocess.Popen(
            job.argv,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            close_fds=True,
            start_new_session=True,
            cwd=cwd,
            env=child_env(job, workspace),
            preexec_fn=_preexec(child_rlimits(job.limits)),
        )
    except OSError as exc:
        # Popen names the executable (the argv[0] string) in an exec failure, the cwd object
        # as passed (a Path, never a str) in a chdir failure and nothing in other failures of
        # the child. Telling them apart by type keeps an argv[0] that spells the cwd an exec
        # failure.
        if isinstance(exc.filename, str) and exc.filename == job.argv[0]:
            return ExecFailed(exec_exit_code(exc))
        raise
    if popen.stdout is None or popen.stderr is None:  # pragma: no cover - PIPE was asked for
        raise RuntimeError("the job's pipes are missing")
    process = Process(popen.pid, popen.stdout.fileno(), popen.stderr.fileno(), popen)
    os.set_blocking(process.stdout, False)
    os.set_blocking(process.stderr, False)
    return process


def exec_exit_code(exc: OSError) -> int:
    """Return the shell's exit code for an exec failure: 127 not found, 126 otherwise."""
    return 127 if exc.errno in (errno.ENOENT, errno.ENOTDIR) else 126


def exit_status(status: int) -> tuple[int | None, int | None]:
    """Decode a wait status into the exit code or the number of the killing signal."""
    if os.WIFEXITED(status):
        return os.WEXITSTATUS(status), None
    if os.WIFSIGNALED(status):
        return None, os.WTERMSIG(status)
    raise ValueError(f"wait status {status} is neither an exit nor a signal")


class Capture:
    """The first ``limit`` bytes of an output stream; the rest is counted as truncated."""

    def __init__(self, limit: int) -> None:
        """Start an empty capture that keeps at most ``limit`` bytes."""
        self.limit = limit
        self.data = bytearray()
        self.truncated = False

    def add(self, chunk: bytes) -> None:
        """Keep what fits of ``chunk`` and discard the rest."""
        room = self.limit - len(self.data)
        if len(chunk) > room:
            self.truncated = True
            chunk = chunk[: max(room, 0)]
        self.data += chunk

    def text(self) -> str:
        """Return the kept bytes decoded as UTF-8 with replacement."""
        return self.data.decode("utf-8", errors="replace")


def drain(fd: int, capture: Capture) -> bool:
    """Read a non-blocking fd into ``capture``; return True at EOF.

    It stops when the fd would block or after ``DRAIN_BYTES``, so a writer that keeps the
    pipe full cannot hold it.

    Raises:
        ValueError: if the fd is blocking.
    """
    if os.get_blocking(fd):
        raise ValueError(f"fd {fd} is blocking")
    budget = DRAIN_BYTES
    while budget > 0:
        try:
            chunk = os.read(fd, min(READ_SIZE, budget))
        except BlockingIOError:
            return False
        if not chunk:
            return True
        capture.add(chunk)
        budget -= len(chunk)
    return False


def read_oom_kills(path: Path) -> int | None:
    """Return the ``oom_kill`` counter of a cgroup ``memory.events`` file, or None."""
    try:
        lines = path.read_text().splitlines()
    except OSError:
        return None
    for line in lines:
        key, _, value = line.partition(" ")
        if key == "oom_kill":
            return int(value) if value.isascii() and value.isdigit() else None
    return None
