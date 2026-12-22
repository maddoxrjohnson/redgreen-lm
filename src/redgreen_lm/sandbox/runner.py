"""The runner that executes one sandbox job inside its container.

It is copied into the sandbox image and is the container's entrypoint, run as
``python3 -I -S runner.py`` and as PID 1, so it uses the Python standard library only: the image
does not contain this package or its dependencies, and nothing the job can write may be
imported. It reads one job as a JSON line from stdin, runs it, writes one JSON reply line to
stdout and exits; the host then destroys the container.

It trusts nothing it reads, not even a job the host has validated: it type-checks the job
again, checks every path again and resolves each one beneath the workspace without following a
symlink at any component. It starts the job's process with a fixed minimal environment, stdin
from ``/dev/null``, no inherited file descriptors besides stdout and stderr, and per-process
resource limits, and it caps what it keeps of the job's output; the container's cgroup limits
its memory and process count. The job is over once its main process has exited and no other
process is left; at the deadline the runner kills every process in the container.

The runner runs as root with only the SETUID, SETGID, CHOWN and SYS_RESOURCE capabilities and no
way to gain more;
the job runs as uid and gid ``JOB_UID`` with no capabilities and no supplementary groups, so it
cannot signal, trace, limit or reprioritise the runner. Without CAP_DAC_OVERRIDE root cannot
access job files or folders whose permissions exclude it, and without CAP_KILL it cannot
signal the job, so the runner sets
its effective ids to the job's for each workspace access and for the kill, and only while no
job process exists or to kill them all. Even while its effective uid is the job's, a job
process cannot signal the runner or change its limits, since those need a matching real or
saved uid, which stays 0; under runc the Linux kernel also refuses a change of the runner's
priority or scheduling, since the runner keeps capabilities the job lacks. At worst such a
change would make the runner slow, which the host sees as a sandbox error. Each change
of its ids resets the runner's dumpable flag, so the runner clears it again.

When the container is out of memory the kernel kills the job first, but if the job's memory is
not free fast enough it looks for another process, and only the runner is left. So the runner
exempts itself while it starts and waits for the job, which is what it needs SYS_RESOURCE for. The
same capability makes the job's own OOM priority final, so the job cannot become exempt as well.
The cost is that a job can be built to leave the memory full of files and the pipes full of output
just as its last process ends. The runner may then wait for memory that nothing can free, until
the host's watchdog ends the container, which the host sees as a sandbox error.
"""

import argparse
import contextlib
import ctypes
import dataclasses
import errno
import json
import os
import re
import resource
import selectors
import signal
import stat
import subprocess
import sys
import time
import unicodedata
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import BinaryIO

JOB_UID = JOB_GID = 10001
"""The uid and gid of the job's processes."""
FILE_MODE = 0o644
DIR_MODE = 0o755
MAX_PATH_BYTES = 1024
MAX_SEGMENT_BYTES = 255
MAX_JOB_BYTES = 67_108_864
"""The longest job line the runner reads."""
ROOT = Path("/sandbox")
MEMORY_EVENTS = Path("/sys/fs/cgroup/memory.events")
PROC = Path("/proc")
PATH = "/usr/local/bin:/usr/bin:/bin"
"""The ``PATH`` of every job."""
POLL_S = 0.05
KILL_WAIT_S = 5.0
"""How long the runner waits for killed processes to be gone, or for pipes to close."""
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


@contextlib.contextmanager
def as_job_user() -> Iterator[None]:
    """Set the runner's effective gid and uid to the job's, then back to root.

    Restoring the uid comes first, so the runner has its capabilities back before anything
    else, and setting the gid back works whatever the real gid is. Each switch makes the runner
    undumpable again. A failure to restore is raised, so the runner never goes on as if it were
    root.
    """
    os.setresgid(-1, JOB_GID, -1)
    try:
        os.setresuid(-1, JOB_UID, -1)
        try:
            _set_undumpable()
            yield
        finally:
            os.setresuid(-1, 0, -1)
    finally:
        os.setresgid(-1, 0, -1)
        _set_undumpable()


def become_job_user() -> None:
    """Drop every supplementary group and set all of this process's ids to the job's.

    Raises:
        OSError: if a call fails.
        RuntimeError: if any id, or the group list, is not the job's afterwards.
    """
    os.setgroups([])
    os.setresgid(JOB_GID, JOB_GID, JOB_GID)
    os.setresuid(JOB_UID, JOB_UID, JOB_UID)
    if os.getresuid() != (JOB_UID,) * 3 or os.getresgid() != (JOB_GID,) * 3 or os.getgroups():
        raise RuntimeError("the job's process did not get the job's ids")


def _set_oom_score(value: int) -> None:
    """Set this process's OOM priority, from -1000 (never killed) to 1000 (killed first)."""
    with open("/proc/self/oom_score_adj", "w") as adj:
        adj.write(str(value))


@contextlib.contextmanager
def exempt_from_oom_kills() -> Iterator[None]:
    """Keep the kernel from killing the runner when the container is out of memory.

    Only around the start of the job and the wait for it. Otherwise a runner that overran the
    container's memory by itself would hang until the host's watchdog, since nothing could be
    killed. Does nothing without CAP_SYS_RESOURCE, as outside a container.
    """
    try:
        _set_oom_score(-1000)
    except OSError:
        yield
        return
    try:
        yield
    finally:
        _set_oom_score(0)


def _preexec(rlimits: Sequence[tuple[int, tuple[int, int]]], cwd: Path) -> Callable[[], None]:
    """Return the function the job's process runs before exec: limits, OOM priority, ids, cwd."""

    def preexec() -> None:
        for which, value in rlimits:
            resource.setrlimit(which, value)
        # A failure must stop the job, which would inherit the runner's exemption. Written with
        # CAP_SYS_RESOURCE the value is also the lowest the job may set. Before the ids change:
        # the process then becomes undumpable and its ``/proc/self`` files belong to root.
        _set_oom_score(1000)
        become_job_user()
        # Here, not by Popen, which changes directory before this function runs, as root,
        # which cannot search the job's workspace.
        os.chdir(cwd)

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
    else, such as a failed fork or pipe, or a failure in the child before exec (limits, ids,
    or a missing or unsearchable ``cwd``), is a failure of the sandbox and is raised.

    Raises:
        OSError: if the process could not be started for any reason but ``argv[0]``.
        subprocess.SubprocessError: if anything the child does before exec failed.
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
            cwd=None,
            env=child_env(job, workspace),
            preexec_fn=_preexec(child_rlimits(job.limits), cwd),
        )
    except OSError as exc:
        # Popen names the executable (the argv[0] string) in an exec failure and nothing in
        # other failures of the child; it changes no directory here, and the preexec function's
        # failures are SubprocessErrors. The type check keeps any other OSError raised.
        # EAGAIN is the process limit, which the kernel checks at exec for a process that
        # changed its uid: the sandbox's limit, never the job's.
        if exc.errno == errno.EAGAIN:
            raise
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


def reap() -> list[tuple[int, int]]:
    """Reap every exited child, orphans included, and return their pids and statuses."""
    reaped = []
    with contextlib.suppress(ChildProcessError):
        while (child := os.waitpid(-1, os.WNOHANG))[0]:
            reaped.append(child)
    return reaped


def remaining_pids() -> list[int]:
    """Return every process but the runner, zombies included, even one that left the session.

    As PID 1 of its own PID namespace the runner sees exactly the container's processes.
    """
    me = os.getpid()
    return [pid for pid in (int(n) for n in os.listdir(PROC) if n.isdigit()) if pid != me]


def kill_everything() -> None:
    """Kill every process in the container except the runner.

    Raises:
        RuntimeError: unless the runner is PID 1; anywhere else ``kill(-1)`` would kill
            every process of the user.
    """
    if os.getpid() != 1:
        raise RuntimeError("kill_everything is only safe as PID 1 of a container")
    with as_job_user():  # the runner has no CAP_KILL
        os.kill(-1, signal.SIGKILL)


Status = tuple[int | None, int | None]


def _reap_main(process: Process, status: Status | None) -> Status | None:
    """Reap children; return the main process's exit status once it has been reaped."""
    for pid, wait_status in reap():
        if pid == process.pid and status is None:
            status = process.reaped(wait_status)
    return status


def _drain_ready(selector: selectors.BaseSelector, timeout: float) -> None:
    """Drain each registered pipe that is readable within ``timeout``; drop it at EOF."""
    for key, _ in selector.select(timeout):
        if drain(key.fd, key.data):
            selector.unregister(key.fd)


def _settle(process: Process, status: Status | None) -> Status | None:
    """After the kill, wait a bounded time until no process is left; None if some remain."""
    until = time.monotonic() + KILL_WAIT_S
    while (status := _reap_main(process, status)) is None or remaining_pids():
        if time.monotonic() >= until:
            return None
        time.sleep(POLL_S)
    return status


def _wait(
    process: Process,
    captures: Sequence[Capture],
    deadline: float,
    oom_base: int | None,
    memory_events: Path,
) -> tuple[Status | None, str | None]:
    """Run the wait loop; return the main status (None if processes survived) and the cause."""
    status: Status | None = None
    cause: str | None = None
    with selectors.DefaultSelector() as selector:
        for fd, capture in zip((process.stdout, process.stderr), captures, strict=True):
            selector.register(fd, selectors.EVENT_READ, capture)
        while True:
            _drain_ready(selector, POLL_S)
            status = _reap_main(process, status)
            oom = read_oom_kills(memory_events)
            if cause is None and oom is not None and oom_base is not None and oom > oom_base:
                cause = "oom_killed"
            done = status is not None and not remaining_pids()
            if time.monotonic() >= deadline:
                # An end first seen after the deadline counts as late, even if it came before:
                # a runner held up (by load, or by a job that lowered its priority) cannot tell.
                cause = cause or "timed_out"
                if not done:
                    kill_everything()
                    status = _settle(process, status)
                break
            if done:
                break
        # No job process is left, so each pipe is at EOF once drained, unless something else
        # still holds a write end: the bound keeps that from holding the runner.
        until = time.monotonic() + KILL_WAIT_S
        while status is not None and selector.get_map() and time.monotonic() < until:
            _drain_ready(selector, POLL_S)
    return status, cause


def run_job(
    job: Job, workspace: Path, workspace_fd: int, *, memory_events: Path = MEMORY_EVENTS
) -> dict[str, object]:
    """Run the job in the workspace directory and return the reply.

    The reply has the fields of ``SandboxResult`` except ``job_id``, which the host adds. The
    job is over once its main process has exited and no other process is left; at the
    deadline every process is killed. Outputs are collected only when no job process is left,
    through ``workspace_fd``, the open workspace: the job may have moved or removed the path,
    and as the job's user, like every workspace access.
    """
    start = time.monotonic()
    out, err = Capture(job.limits.output_bytes), Capture(job.limits.output_bytes)
    reply: dict[str, object] = {"timed_out": False, "oom_killed": False}
    # Before the spawn, so an OOM kill right at the start is not taken into the baseline.
    oom_base = read_oom_kills(memory_events)
    with exempt_from_oom_kills():
        try:
            process = spawn(job, workspace)
        except (OSError, subprocess.SubprocessError):
            return error_reply("spawn_error", start)
        if isinstance(process, ExecFailed):
            reply.update(exit_code=process.exit_code, signal=None)
        else:
            deadline = start + job.limits.timeout_s
            try:
                status, cause = _wait(process, (out, err), deadline, oom_base, memory_events)
            finally:
                process.close()
            if status is None:
                return error_reply("kill_failed", start)
            reply["exit_code"], reply["signal"] = status
            if cause is not None:
                reply[cause] = True
            elif oom_base is None and status[1] == signal.SIGKILL:
                # Without the counter (cgroup v1 has no memory.events), a kill for memory looks
                # like one at the CPU limit or by the job itself, so it must not pass for those.
                return error_reply("unknown_kill", start)
    reply.update(
        stdout=out.text(),
        stderr=err.text(),
        stdout_truncated=out.truncated,
        stderr_truncated=err.truncated,
        duration_ms=_ms_since(start),
    )
    with as_job_user():
        outputs, truncated, missing = collect_outputs(
            workspace_fd, job.outputs, job.limits.output_file_bytes
        )
    reply.update(outputs=outputs, outputs_truncated=truncated, missing_outputs=missing)
    return reply


def _ms_since(start: float) -> float:
    """Return the milliseconds since ``start`` on the monotonic clock."""
    return round((time.monotonic() - start) * 1000, 3)


def error_reply(name: str, start: float) -> dict[str, object]:
    """Return the reply for a failure of the runner itself."""
    return {"error": name, "duration_ms": _ms_since(start)}


def serve(root: Path, stdin: BinaryIO, *, memory_events: Path = MEMORY_EVENTS) -> dict[str, object]:
    """Read one job from ``stdin``, run it beneath ``root`` and return the reply; never raises."""
    start = time.monotonic()
    try:
        data = stdin.readline(MAX_JOB_BYTES + 1)
        start = time.monotonic()  # after the read: a warm container may wait long for its job
        if len(data) > MAX_JOB_BYTES:
            raise ValueError("the job is too long")
        job = parse_job(data)
    except ValueError:  # json.JSONDecodeError and UnicodeDecodeError are ValueErrors
        return error_reply("bad_job", start)
    workspace = root / "work"
    try:
        for name in ("work", "tmp", "var-tmp"):
            os.mkdir(root / name, DIR_MODE)
            os.chown(root / name, JOB_UID, JOB_GID)
        with as_job_user():
            fd = os.open(workspace, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
    except OSError:
        return error_reply("workspace_error", start)
    try:
        try:
            with as_job_user():
                write_files(fd, job.files, job.cwd)
        except (OSError, ValueError):
            return error_reply("workspace_error", start)
        return run_job(job, workspace, fd, memory_events=memory_events)
    except Exception:  # noqa: BLE001 - the host must always get a reply
        # Best effort: no job process may outlive the reply.
        with contextlib.suppress(Exception):
            kill_everything()
        return error_reply("runner_error", start)
    finally:
        os.close(fd)


def _set_undumpable() -> None:
    """Make the runner undumpable, so the job cannot ptrace it or read its memory."""
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(4, 0, 0, 0, 0) != 0:  # PR_SET_DUMPABLE
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code))


def main(argv: Sequence[str] | None = None) -> int:
    """Run one job as PID 1 of a container and print the reply as one JSON line.

    A bad command line exits 2 without a reply: the host, not the job, sets it, and the host
    takes a missing or malformed reply line as a sandbox error.
    """
    # The kernel drops a signal sent to PID 1 from inside its namespace only if PID 1 has no
    # handler for it, and Python installs one for SIGINT: a job's ``kill -INT 1`` would raise
    # KeyboardInterrupt here. SIG_DFL, not SIG_IGN, which the job would inherit across exec.
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    parser = argparse.ArgumentParser(description="Run one sandbox job read from stdin.")
    parser.add_argument("--root", type=Path, default=ROOT, help="the writable sandbox folder")
    args = parser.parse_args(argv)
    if os.getpid() != 1:
        print("runner: refusing to run unless PID 1 of a container", file=sys.stderr)
        return 2
    start = time.monotonic()
    try:
        if os.getresuid() != (0, 0, 0):
            raise OSError(errno.EPERM, "the runner must run as root")
        _set_undumpable()
        os.umask(0o022)
    except OSError:
        reply = error_reply("setup_error", start)
    else:
        reply = serve(args.root, sys.stdin.buffer)
    print(json.dumps(reply, ensure_ascii=True), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
