"""The sandbox API: what a job may ask for, what comes back, and the sandbox protocol.

The sandbox runs model-generated code, so these schemas are a security boundary: a job that
validates cannot ask for more than the policy allows. Each job runs as a non-root user without
capabilities, with no network, a read-only root and no secrets, in a workspace that starts out
empty but for its own files, under a hard timeout and resource limits.
"""

import copy
import re
from collections.abc import Mapping, Sequence
from typing import Annotated, Any, Protocol, Self, runtime_checkable

from pydantic import (
    BaseModel,
    BeforeValidator,
    Field,
    PrivateAttr,
    StringConstraints,
    model_validator,
)

from redgreen_lm.common.hashing import content_id
from redgreen_lm.common.records import (
    STRICT_CONFIG,
    ContentId,
    Name,
    NonNegFloat,
    RelativePath,
    tuple_from_list,
)

TIMEOUT_S_CEILING = 600.0
CPU_S_CEILING = 1200
MEMORY_MB_CEILING = 4096
PROCESSES_CEILING = 256
FILE_MB_CEILING = 512
DISK_MB_CEILING = 2048
OUTPUT_BYTES_CEILING = 8_388_608
OUTPUT_FILE_BYTES_CEILING = 8_388_608

MAX_ARGV = 256
MAX_ARGV_BYTES = 65_536
MAX_FILES = 4096
MAX_FILES_BYTES = 33_554_432
MAX_OUTPUTS = 64
MAX_HASH_SEED = 4_294_967_295

IMAGE_PATTERN = r"^[a-z0-9][a-z0-9._-]{0,63}$"
"""A short image name the pool maps to a pinned digest; no registry, tag or digest syntax."""

_LOCALE = r"[A-Za-z0-9][A-Za-z0-9_.@-]{0,63}"
ENV_VALUE_PATTERNS = {
    "LANG": _LOCALE,
    "LC_ALL": _LOCALE,
    "TZ": r"[A-Za-z0-9_+-]{1,32}(/[A-Za-z0-9_+-]{1,32}){0,2}",
    "PYTHONHASHSEED": r"random|0|[1-9][0-9]{0,9}",
    "PYTHONDONTWRITEBYTECODE": r"0|1",
    "PYTHONUNBUFFERED": r"0|1",
}
"""The value each allowed environment variable must fully match. ``TZ`` segments contain no
dots, so a zone cannot climb out of the zoneinfo folder; ``PYTHONHASHSEED`` is also at most
``MAX_HASH_SEED``."""

ENV_ALLOWLIST = frozenset(ENV_VALUE_PATTERNS)
"""The only environment variables a job may set."""


class _Validated(BaseModel):
    """A strict model whose ``model_copy(update=...)`` re-validates instead of skipping checks."""

    model_config = STRICT_CONFIG

    def model_copy(self, *, update: Mapping[str, Any] | None = None, deep: bool = False) -> Self:
        """Copy the model; with ``update``, re-validate the result (recomputing any id)."""
        if not update:
            return super().model_copy(deep=deep)
        fields = {name: getattr(self, name) for name in type(self).model_fields}
        fields.update(update)
        return self.model_validate(copy.deepcopy(fields) if deep else fields)


class SandboxLimits(_Validated):
    """Resource limits of one job, each capped by a hard ceiling.

    The ceilings are policy: raising one is a sensitive change. A sandbox that cannot enforce
    a limit exactly raises ValueError before running anything.

    Attributes:
        timeout_s: Wall-clock seconds; when they pass, every process of the job is killed.
        cpu_s: CPU seconds per process (``RLIMIT_CPU``).
        memory_mb: Total memory in MiB of all the job's processes together (as cgroup
            ``memory.max``); an overrun is an OOM kill, not a failed allocation. The job's
            processes and the files it writes in the workspace and temporary folders share one
            memory cgroup, which a sandbox may size with a documented share for its own runner
            on top, including an allowance based on the encoded job size.
        processes: Total processes of the job at once (as cgroup ``pids.max``).
        file_mb: Size in MiB of the largest single file the job may write (``RLIMIT_FSIZE``).
        disk_mb: Total MiB of every writable location of the job together: the workspace,
            ``/tmp`` and similar.
        output_bytes: Raw bytes kept of stdout, and separately of stderr, before decoding.
            The rest is read and discarded, so the job never blocks on a full pipe.
        output_file_bytes: Raw bytes read of each collected output file.
    """

    model_config = STRICT_CONFIG

    timeout_s: Annotated[float, Field(gt=0, le=TIMEOUT_S_CEILING)] = 30.0
    cpu_s: Annotated[int, Field(gt=0, le=CPU_S_CEILING)] = 60
    memory_mb: Annotated[int, Field(gt=0, le=MEMORY_MB_CEILING)] = 1024
    processes: Annotated[int, Field(gt=0, le=PROCESSES_CEILING)] = 64
    file_mb: Annotated[int, Field(gt=0, le=FILE_MB_CEILING)] = 64
    disk_mb: Annotated[int, Field(gt=0, le=DISK_MB_CEILING)] = 256
    output_bytes: Annotated[int, Field(gt=0, le=OUTPUT_BYTES_CEILING)] = 1_048_576
    output_file_bytes: Annotated[int, Field(gt=0, le=OUTPUT_FILE_BYTES_CEILING)] = 1_048_576


class SandboxJob(_Validated):
    """One command to run in a fresh sandbox workspace.

    There is deliberately no field for network, mounts, devices, capabilities, privileges,
    the user, ports or a shell: a job cannot ask for any of them. The workspace is a
    case-sensitive Linux filesystem; the worker creates ``cwd`` and the parent directories
    of ``files`` when missing. If ``argv[0]`` cannot be executed, the result has exit code
    127 (not found) or 126 (not executable); that is not a sandbox error.

    Attributes:
        image: Short name of the image; the pool maps it to a pinned digest, so a job cannot
            pull an arbitrary image.
        argv: The command and its arguments, executed directly and never through a shell;
            there is deliberately no shell-string field. At most ``MAX_ARGV`` arguments and
            ``MAX_ARGV_BYTES`` UTF-8 bytes, counting a terminating NUL for each.
        cwd: Working directory relative to the workspace, or None for the workspace root;
            never a path in ``files`` or beneath one.
        files: UTF-8 text files written into the workspace before the run, by path. No path
            may be the parent directory of another.
        env: Extra environment variables, from ``ENV_ALLOWLIST`` only, each matching its
            ``ENV_VALUE_PATTERNS`` entry. Nothing from the host environment is passed in;
            the worker sets only a fixed minimal base (``PATH``, and ``HOME`` inside the
            workspace) plus these.
        outputs: Workspace files to collect after the run; unique.
        limits: Resource limits.

    Jobs hash by ``job_id``, computed once at validation, so it reflects the validated
    content; ``model_copy(update=...)`` re-validates and computes a new id. Dict fields cannot
    be frozen: never mutate a job. Sandboxes re-validate every job at the boundary, which
    catches a mutated one.
    """

    model_config = STRICT_CONFIG

    image: Annotated[str, StringConstraints(pattern=IMAGE_PATTERN)]
    argv: Annotated[
        tuple[str, ...], BeforeValidator(tuple_from_list), Field(min_length=1, max_length=MAX_ARGV)
    ]
    cwd: RelativePath | None = None
    files: Annotated[dict[RelativePath, str], Field(max_length=MAX_FILES)] = Field(
        default_factory=dict
    )
    env: dict[str, str] = Field(default_factory=dict)
    outputs: Annotated[
        tuple[RelativePath, ...], BeforeValidator(tuple_from_list), Field(max_length=MAX_OUTPUTS)
    ] = ()
    limits: SandboxLimits = Field(default_factory=SandboxLimits)

    _job_id: str = PrivateAttr(default="")

    @model_validator(mode="after")
    def _check_job(self) -> Self:
        """Check argv, the file layout and sizes, cwd, the environment and the outputs."""
        job_id = content_id(self.model_dump(mode="json", exclude_none=True))  # UTF-8 check
        if not self.argv[0]:
            raise ValueError("argv[0] must not be empty")
        if any("\0" in arg for arg in self.argv):
            raise ValueError("argv must not contain NUL")
        if sum(len(arg.encode("utf-8")) + 1 for arg in self.argv) > MAX_ARGV_BYTES:
            raise ValueError(f"argv is longer than {MAX_ARGV_BYTES} bytes")
        for path in self.files:
            parts = path.split("/")
            for parent in ("/".join(parts[:end]) for end in range(1, len(parts))):
                if parent in self.files:
                    raise ValueError(f"file {parent!r} is also a directory of {path!r}")
        size = sum(len(text.encode("utf-8")) for text in self.files.values())
        if size > MAX_FILES_BYTES:
            raise ValueError(f"files are larger than {MAX_FILES_BYTES} bytes")
        if size > self.limits.disk_mb * 1_048_576:
            raise ValueError(f"files are larger than the disk quota of {self.limits.disk_mb} MiB")
        cwd = self.cwd
        if cwd is not None and any(cwd == f or cwd.startswith(f + "/") for f in self.files):
            raise ValueError(f"cwd {cwd!r} is a file or beneath one")
        if unknown := sorted(set(self.env) - ENV_ALLOWLIST):
            raise ValueError(f"environment variables not allowed: {', '.join(unknown)}")
        for name, value in self.env.items():
            if not re.fullmatch(ENV_VALUE_PATTERNS[name], value) or (
                name == "PYTHONHASHSEED" and value != "random" and int(value) > MAX_HASH_SEED
            ):
                raise ValueError(f"env {name} has a value {value!r} that is not allowed")
        if len(set(self.outputs)) != len(self.outputs):
            raise ValueError("outputs must be unique")
        self._job_id = job_id
        return self

    @property
    def job_id(self) -> str:
        """Content id of this job as validated, under the same hash rule as records.

        Defaults are hashed too (only None fields are left out), so changing a default
        changes the id of every job that relied on it; jobs are not stored long-term.
        """
        return self._job_id

    def __hash__(self) -> int:
        """Hash by job id."""
        return hash(self._job_id)


class SandboxResult(_Validated):
    """What the sandbox returns for one job.

    An output is collected only if it is a regular file, opened beneath the workspace without
    following a symlink at any component (for example ``openat2`` with ``RESOLVE_BENEATH``
    and ``RESOLVE_NO_SYMLINKS``, or ``O_NOFOLLOW`` at each component), read up to
    ``limits.output_file_bytes`` and decoded as UTF-8 with replacement. Anything else (a
    symlink, FIFO, device or directory, or a path that is absent or unreadable) is missing.

    Attributes:
        job_id: ``SandboxJob.job_id`` of the job.
        exit_code: Exit status of the ``argv[0]`` process, when it exited.
        signal: Number of the signal that killed the ``argv[0]`` process, when one did.
        timed_out: The wall deadline passed before every process of the job had exited, and
            the whole job was then killed.
        oom_killed: The job's memory total was exceeded and processes were killed. When both
            this and ``timed_out`` happen, only the first cause is reported. Always False where
            the sandbox cannot read the kernel's count of such kills, as under cgroup v1. There,
            the kill of a process other than ``argv[0]`` is not reported, and shows at most in
            how the job itself ends.
        error: Set when the sandbox itself failed (could not start, lost its worker), or when it
            cannot tell why ``argv[0]`` was killed and the job did not time out; the job's own
            failures are otherwise never errors. A hostile job may still force an error (for
            example by starving the worker), so an error never counts as a job outcome, such as
            a passing test or a killed mutant.
        stdout: Standard output, decoded as UTF-8 with replacement by the worker.
        stderr: Standard error, decoded the same way.
        stdout_truncated: stdout was cut at ``limits.output_bytes``.
        stderr_truncated: stderr was cut at ``limits.output_bytes``.
        duration_ms: Wall-clock milliseconds the job took.
        outputs: Collected output files by path.
        outputs_truncated: Collected outputs cut at ``limits.output_file_bytes``.
        missing_outputs: Requested outputs not collected; disjoint from ``outputs``.
    """

    model_config = STRICT_CONFIG

    job_id: ContentId
    exit_code: Annotated[int, Field(ge=0, le=255)] | None = None
    signal: Annotated[int, Field(ge=1, le=64)] | None = None
    timed_out: bool = False
    oom_killed: bool = False
    error: Name | None = None
    stdout: str = ""
    stderr: str = ""
    stdout_truncated: bool = False
    stderr_truncated: bool = False
    duration_ms: NonNegFloat
    outputs: Annotated[dict[RelativePath, str], Field(max_length=MAX_OUTPUTS)] = Field(
        default_factory=dict
    )
    outputs_truncated: Annotated[
        tuple[RelativePath, ...], BeforeValidator(tuple_from_list), Field(max_length=MAX_OUTPUTS)
    ] = ()
    missing_outputs: Annotated[
        tuple[RelativePath, ...], BeforeValidator(tuple_from_list), Field(max_length=MAX_OUTPUTS)
    ] = ()

    @model_validator(mode="after")
    def _check_result(self) -> Self:
        """Check that the way the job ended is consistent, and that every string encodes."""
        content_id(self.model_dump(mode="json", exclude_none=True))
        if self.error is not None:
            if self.exit_code is not None or self.signal is not None:
                raise ValueError("a sandbox error has no exit_code or signal")
            if self.timed_out or self.oom_killed:
                raise ValueError("a sandbox error is neither timed_out nor oom_killed")
        elif (self.exit_code is None) == (self.signal is None):
            raise ValueError("exactly one of exit_code and signal must be set")
        if self.timed_out and self.oom_killed:
            raise ValueError("a job cannot be both timed_out and oom_killed")
        for name in ("outputs_truncated", "missing_outputs"):
            paths = getattr(self, name)
            if len(set(paths)) != len(paths):
                raise ValueError(f"{name} must be unique")
        if not set(self.outputs_truncated) <= set(self.outputs):
            raise ValueError("outputs_truncated must name collected outputs")
        if both := sorted(set(self.outputs) & set(self.missing_outputs)):
            raise ValueError(f"outputs both collected and missing: {', '.join(both)}")
        return self

    @property
    def ok(self) -> bool:
        """Whether the job ran and exited 0 without timing out or running out of memory."""
        return (
            self.error is None
            and self.exit_code == 0
            and not self.timed_out
            and not self.oom_killed
        )

    def answers(self, job: SandboxJob) -> bool:
        """Return whether this is a result for the job and accounts for each of its outputs."""
        reported = set(self.outputs) | set(self.missing_outputs)
        return self.job_id == job.job_id and reported == set(job.outputs)


@runtime_checkable
class Sandbox(Protocol):
    """Runs jobs in isolation. It works in batches only; a single job is a batch of one.

    Every implementation must:

    - re-validate each job at the boundary from its JSON
      (``SandboxJob.model_validate_json(job.model_dump_json())``) and use only that copy,
      since dict fields cannot be frozen;
    - run each job with no network;
    - run each job on a read-only root, with only the workspace and temporary locations
      writable;
    - run each job with no capabilities and no way to gain privileges (``no_new_privs``, and
      no new user namespaces);
    - run each job as a non-root user;
    - run each job with stdin from ``/dev/null`` and no inherited file descriptors besides
      stdout and stderr;
    - after each job, kill every process it started, including ones that left its process
      group or session, and confirm none remain before the next job;
    - wipe every writable location (the workspace, ``/tmp``, ``/var/tmp``, ``/dev/shm``)
      between jobs, so repeat runs are independent;
    - let nothing from the host environment, and no secret, reach a job;
    - collect outputs only as ``SandboxResult`` describes.

    Running each job in a fresh container that is destroyed afterwards meets the rules on
    killing every process and wiping every writable location.
    """

    def run(self, jobs: Sequence[SandboxJob]) -> list[SandboxResult]:
        """Run each job and return exactly one result per job, in the order of the jobs.

        Each result answers its job. Identical jobs may appear more than once (repeat runs to
        detect flaky behaviour), so callers match results to jobs by position, not by job id.
        Failures of the sandbox itself are returned as results with ``error`` set, never
        raised, so one failed job does not lose the batch.

        Raises:
            ValueError: before any job runs, if a job fails re-validation or cannot be run
                exactly as specified: an unknown image, or a limit the sandbox cannot
                enforce exactly.
        """
        ...
