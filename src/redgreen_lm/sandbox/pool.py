"""A sandbox that runs each job in a fresh Docker container, a few jobs at a time.

Each container starts from a pinned image id (never a tag) and is removed after its job, best
effort: a failed removal leaves a labelled container behind. It has no network, a read-only
root, no way to gain privileges, a private root-owned ``/sandbox`` tmpfs with job-owned
working folders, and memory, process and CPU limits. Its runner is root with only
the SETUID, SETGID, CHOWN and SYS_RESOURCE capabilities, which it needs to run the job as a
non-root user with none and to outlive a job that runs out of memory. No host environment, mount
or secret reaches a job; Docker still provides read-only
``/etc/resolv.conf``, ``/etc/hosts`` and ``/etc/hostname``. The host writes the job and reads
the one reply line under a watchdog, so a container that never reads or never answers cannot
hang the host.

The host never makes up a job outcome: every outcome comes from the runner's reply, and any
doubt becomes a result with ``error`` set, which never counts as one. A container that gave
no reply is the error ``worker_oom`` if its runner ended by SIGKILL (exit code 137) or Docker
reports it as OOM-killed: the job runs with ``oom_score_adj`` 1000 and the runner is exempt
while it waits for the job, so a plain job overrun is reported by the runner. A missing reply
means the runner itself ran out, for example because the files a job leaves, its captured output
and its output files do not fit together. The exit code decides first because Docker can miss
the kernel's out-of-memory event and never set the flag. Nothing in the container can send
SIGKILL to the runner, which is its PID 1, so 137 means the kernel or someone on the host
killed it; only the latter is mislabelled.

To hide start-up time the pool can keep warm spares: containers started for one exact
command line whose runner waits for its job on stdin. A spare still runs exactly one job and
is then destroyed. An unused spare is retired by closing its stdin, so its runner replies
``bad_job`` and exits, before its container is removed: killing a young client could let the
removal overtake the container's creation and leave it behind. For the same reason a spare
that outlives its host process exits by itself and is removed by the stale sweep of a later
pool. That sweep removes only labelled containers that have exited or are dead, since
another pool, maybe in another process, owns the others; it may remove such a pool's
just-exited container before that pool inspects it, which can only turn a ``worker_oom``
found by inspection into ``worker_lost``.
"""

import contextlib
import dataclasses
import json
import math
import os
import re
import secrets
import selectors
import subprocess
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from redgreen_lm.sandbox import images
from redgreen_lm.sandbox.api import SandboxJob, SandboxLimits, SandboxResult
from redgreen_lm.sandbox.runner import MAX_JOB_BYTES

RUNNER_MB = 64
"""Base MiB for the runner, before the allowance for decoding its job."""
GRACE_S = 30.0
"""Host watchdog slack beyond ``timeout_s``: start, the runner's kill wait, collection."""
DOCKER_TIMEOUT_S = 60.0
"""Timeout of the short docker calls (inspect, remove)."""
LABEL = "redgreen-lm.sandbox=1"
"""The label of every sandbox container."""
NAME = re.compile(r"rg-sbx-[0-9a-f]{16}")
"""The pattern of a generated container name."""
_ID = re.compile(r"sha256:[0-9a-f]{64}")
_CONTAINER_ID = re.compile(r"[0-9a-f]{12,64}")
RUNTIMES = frozenset({"runc", "runsc"})
"""The only container runtimes allowed: the default, and gVisor when Docker lists it."""
_KEY_NAME = "rg-sbx-" + "0" * 16
_REPLY_KEYS = frozenset(SandboxResult.model_fields) - {"job_id"}
_RESOLVE_LOCK = threading.Lock()
"""Held around image resolution, since concurrent cold builds can leave an untagged image;
it serialises the builds of this process only."""
_CHUNK = 65_536


def container_argv(
    docker: Sequence[str],
    name: str,
    image_id: str,
    limits: SandboxLimits,
    *,
    cpus: float,
    runtime: str = "runc",
    job_data: bytes = b"",
) -> list[str]:
    """Return the ``docker run`` command line of one job's container.

    One memory cgroup of ``memory_mb`` plus ``RUNNER_MB``, job decoding and stdout and stderr
    buffers holds the job, the runner and the ``/sandbox`` tmpfs, so files the job writes count
    against it, and the job may use whatever part of the runner's share the runner does not.

    The seccomp profile is named because a daemon's default can be ``unconfined``. Under
    ``runc``, Docker's built-in one refuses new user namespaces, in which a job would hold every
    capability and could mount file systems outside the quota. The name needs a Docker client of
    25.0 or later; an older one takes it for a file name and fails to start the container. On a
    kernel without seccomp, Docker runs the container unfiltered.

    Raises ValueError unless ``image_id`` is ``sha256:`` and 64 hex digits, ``name`` is
    generated and ``runtime`` is in ``RUNTIMES``.
    """
    if not _ID.fullmatch(image_id):
        raise ValueError(f"not an image id: {image_id[:100]!r}")
    if not NAME.fullmatch(name):
        raise ValueError(f"not a sandbox container name: {name[:100]!r}")
    if runtime not in RUNTIMES:
        raise ValueError(f"not an allowed runtime: {runtime[:100]!r}")
    if len(job_data) > MAX_JOB_BYTES:
        raise ValueError("the job is too long")
    # Keep room for the wire bytes, decoded JSON document and parsed strings.
    # A non-BMP character can widen the whole document and parsed string to four
    # bytes per character, including their ASCII characters.
    # The base covers sub-MiB rounding; the wire includes its terminating newline.
    decoding_mb = len(job_data) * (3 if job_data.isascii() else 9) // 1_048_576
    memory = limits.memory_mb + RUNNER_MB + math.ceil(2 * limits.output_bytes / 1_048_576)
    tmpfs = f"/sandbox:size={limits.disk_mb}m,nosuid,nodev,noexec,uid=0,gid=0,mode=0755"
    return [
        *docker, "run", "-i", "--name", name, "--label", LABEL, "--pull", "never",
        "--init=false", "--cgroupns", "private", "--runtime", runtime, "--network", "none",
        "--read-only", "--cap-drop", "ALL", "--cap-add", "SETUID", "--cap-add", "SETGID",
        "--cap-add", "CHOWN", "--cap-add", "SYS_RESOURCE",
        "--security-opt", "no-new-privileges", "--security-opt", "seccomp=builtin",
        "--user", "0:0", "--ipc", "none",
        "--tmpfs", tmpfs, "--memory", f"{memory + decoding_mb}m",
        "--memory-swap", f"{memory + decoding_mb}m",
        "--pids-limit", str(limits.processes + 1), "--cpus", f"{cpus:.2f}",
        "--ulimit", "core=0", "--ulimit", "msgqueue=0", "--ulimit", "nofile=1024",
        "--log-driver", "none", "--hostname", "sandbox", image_id,
    ]  # fmt: skip


def reply_cap(job: SandboxJob) -> int:
    """Return the most bytes a valid reply to ``job`` can take, with ASCII-escaped JSON."""
    per_output = job.limits.output_file_bytes + 1024
    return 65_536 + 6 * (2 * job.limits.output_bytes + len(job.outputs) * per_output)


def _result(job: SandboxJob, start: float, **fields: Any) -> SandboxResult:
    """Return a result for ``job`` with every output missing, timed from ``start``."""
    duration_ms = round((time.monotonic() - start) * 1000, 3)
    return SandboxResult(
        job_id=job.job_id, duration_ms=duration_ms, missing_outputs=job.outputs, **fields
    )


def _exchange(client: subprocess.Popen[bytes], data: bytes, deadline: float, cap: int) -> bytearray:
    """Write ``data`` to the client and read its stdout to EOF, or past ``cap`` bytes.

    Raises:
        TimeoutError: if ``deadline`` passes first.
    """
    assert client.stdin is not None
    assert client.stdout is not None
    stdin, out, pending = client.stdin, bytearray(), memoryview(data)
    with selectors.DefaultSelector() as selector:
        for pipe, event in ((stdin, selectors.EVENT_WRITE), (client.stdout, selectors.EVENT_READ)):
            os.set_blocking(pipe.fileno(), False)
            selector.register(pipe.fileno(), event)
        while selector.get_map() and len(out) <= cap:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError
            for key, _ in selector.select(remaining):
                if key.events == selectors.EVENT_WRITE:
                    try:
                        pending = pending[os.write(key.fd, pending[:_CHUNK]) :]
                    except BlockingIOError:
                        continue
                    except BrokenPipeError:  # the container is gone; its reply may be too
                        pending = pending[:0]
                    if not pending:
                        selector.unregister(key.fd)
                        stdin.close()
                elif chunk := os.read(key.fd, min(_CHUNK, cap + 1 - len(out))):
                    out += chunk
                else:
                    selector.unregister(key.fd)
    return out


def _parse(job: SandboxJob, data: bytearray) -> SandboxResult | None:
    """Return the result in a reply line, or None if it is not exactly one valid reply.

    Empties ``data`` once decoded and parses the text once, so a large reply peaks at about
    three times its size (measured: the text, the parsed dict and the result).
    """
    if len(data) > reply_cap(job) or data.count(b"\n") != 1 or not data.endswith(b"\n"):
        return None
    try:
        text = data.decode("utf-8")
        data.clear()
        reply = json.loads(text)
        del text
        if not isinstance(reply, dict) or not reply.keys() <= _REPLY_KEYS:
            return None
        if reply.get("error") is not None and not reply.keys() & {"outputs", "missing_outputs"}:
            reply["missing_outputs"] = list(job.outputs)  # runner error replies omit outputs
        reply["job_id"] = job.job_id
        result = SandboxResult.model_validate(reply)  # strict: only JSON's own types pass
    except (ValueError, RecursionError):  # JSON, UTF-8 and validation errors are ValueErrors
        return None
    return result if result.answers(job) else None


@dataclasses.dataclass(frozen=True)
class _Container:
    """A started ``docker run -i`` client and the name of its container."""

    name: str
    client: subprocess.Popen[bytes]


class DockerSandbox:
    """Runs up to ``workers`` jobs at once, each in a fresh container removed afterwards.

    Each image of a batch is resolved once per ``run``. Errors: ``image_error``,
    ``docker_error`` (Docker cannot start), ``sandbox_timeout`` (no reply by ``timeout_s`` plus
    ``GRACE_S``, counted from when the job's container is acquired, before the job is
    written), ``bad_reply``, ``worker_oom``, ``worker_lost`` (no reply otherwise) and
    ``sandbox_error``.

    Warm spares are opt-in (``spares`` defaults to 0). At most ``spares`` idle spares are kept,
    over all command lines; a few more may exist briefly while being started or torn down.
    Each job that acquires a container, warm or cold, starts a replacement spare for its own
    command line in the background, and when that makes one too many the oldest idle spare
    is retired, so the newest command lines win. Spares stay between ``run`` calls until
    ``close``: with ``spares`` above 0, call ``close`` or use the sandbox as a context manager,
    or the spares keep running until this process exits. If ``run`` is interrupted, jobs not
    yet started never start, and jobs already running finish under their watchdog, their
    containers removed as usual. The ``runtime`` is ``runc``, or ``runsc`` (gVisor) when Docker
    lists it; any other runtime is refused, since it may weaken isolation or add devices.
    ``runsc`` applies the seccomp profile only when it runs with ``--oci-seccomp``, which releases
    before 20261130.0 leave off by default. Without it a job can make a user namespace, which
    breaks a rule of ``Sandbox``, though gVisor's own kernel still contains the job.
    """

    def __init__(
        self,
        *,
        cpus: float = 1.0,
        workers: int = 1,
        spares: int = 0,
        runtime: str = "runc",
        docker: Sequence[str] = ("docker",),
        resolve: Callable[[str], str] = images.build_image,
    ) -> None:
        """Check the settings; ValueError if one is out of range or the runtime is unknown."""
        fits = math.isfinite(cpus) and 0.01 <= cpus <= (os.cpu_count() or 1)
        if not (fits and round(cpus, 2) == cpus):
            raise ValueError(f"cpus must be a multiple of 0.01 within the host's CPUs: {cpus}")
        if not (1 <= workers <= (os.cpu_count() or 1) and 0 <= spares <= workers):
            raise ValueError(f"need 1 <= workers <= CPUs and 0 <= spares <= workers: {workers}")
        self._cpus, self._docker, self._resolve = cpus, tuple(docker), resolve
        self._workers, self._max_spares, self._runtime = workers, spares, runtime
        if runtime not in RUNTIMES or (runtime != "runc" and not self._listed(runtime)):
            raise ValueError(f"runtime {runtime[:100]!r} is not available")
        self._lock = threading.Lock()
        self._spares: list[tuple[tuple[str, ...], _Container]] = []
        self._refills: set[threading.Thread] = set()
        self._sweep_lock = threading.Lock()
        self._closed = self._swept = False

    def __enter__(self) -> "DockerSandbox":
        """Return the sandbox."""
        return self

    def __exit__(self, *exc: object) -> None:
        """Close the sandbox."""
        self.close()

    def close(self) -> None:
        """Remove every spare; later ``run`` calls raise RuntimeError. Calling again is a no-op."""
        with self._lock:
            self._closed = True
            spares, self._spares = self._spares, []
            refills = list(self._refills)
        for thread in refills:  # a refill that ends after the close retires its own spare
            with contextlib.suppress(RuntimeError):  # a thread that never started
                thread.join(4 * DOCKER_TIMEOUT_S)
        retiring = []
        for _, spare in spares:  # in parallel: each retirement may wait for its runner
            thread = threading.Thread(target=self._discard, args=(spare, True), daemon=True)
            try:
                thread.start()
                retiring.append(thread)
            except RuntimeError:
                self._discard(spare, True)
        for thread in retiring:
            thread.join()

    def run(self, jobs: Sequence[SandboxJob]) -> list[SandboxResult]:
        """Run each job in a fresh container; see ``Sandbox.run``.

        A job that fails re-validation, changed after validation, names an unknown image or
        is longer than the runner accepts raises ValueError before anything runs; a closed
        sandbox raises RuntimeError.
        """
        if self._closed:
            raise RuntimeError("the sandbox is closed")
        checked = []
        for job in jobs:
            copy = SandboxJob.model_validate_json(job.model_dump_json())
            if copy.job_id != job.job_id:
                raise ValueError("a job was changed after validation")
            if copy.image not in images.FOLDERS:
                raise ValueError(f"unknown sandbox image {copy.image!r}")
            if len(copy.model_dump_json().encode()) + 1 > MAX_JOB_BYTES:
                raise ValueError(f"a job is longer than {MAX_JOB_BYTES} bytes as JSON")
            checked.append(copy)
        ids = {name: self._image_id(name) for name in dict.fromkeys(j.image for j in checked)}
        self._sweep()
        with ThreadPoolExecutor(self._workers, thread_name_prefix="sandbox") as executor:
            try:
                futures = [
                    executor.submit(self._run_one, job, image_id)
                    if (image_id := ids[job.image])
                    else executor.submit(_result, job, time.monotonic(), error="image_error")
                    for job in checked
                ]
                return [future.result() for future in futures]
            except BaseException:
                executor.shutdown(wait=False, cancel_futures=True)
                raise

    def _listed(self, runtime: str) -> bool:
        """Return whether Docker lists ``runtime``; False if it cannot say."""
        try:
            found = self._docker_call("info", "--format", "{{json .Runtimes}}")
            runtimes = json.loads(found.stdout) if found.returncode == 0 else None
        except (OSError, subprocess.SubprocessError, ValueError):
            return False
        return isinstance(runtimes, dict) and runtime in runtimes

    def _sweep(self) -> None:
        """Once per sandbox, remove labelled containers that have exited or are dead.

        A concurrent ``run`` waits for the sweep, so it is over before any container starts.
        """
        with self._sweep_lock:
            if self._swept:
                return
            self._swept = True
            status = ("--filter", "status=exited", "--filter", "status=dead")
            with contextlib.suppress(OSError, subprocess.SubprocessError):
                found = self._docker_call("ps", "-aq", "--filter", f"label={LABEL}", *status)
                out = found.stdout.decode("ascii", "replace") if found.returncode == 0 else ""
                if ids := [i for i in out.split() if _CONTAINER_ID.fullmatch(i)]:
                    self._docker_call("rm", "-f", *ids)

    def _image_id(self, name: str) -> str | None:
        """Return the image id of ``name``, or None if it cannot be resolved."""
        try:
            with _RESOLVE_LOCK:
                image_id = self._resolve(name)
        except (images.ImageError, OSError):
            return None
        return image_id if _ID.fullmatch(image_id) else None

    def _docker_call(self, *args: str) -> subprocess.CompletedProcess[bytes]:
        """Run a short docker command without a shell or stdin, capturing its output."""
        argv, devnull = [*self._docker, *args], subprocess.DEVNULL
        return subprocess.run(argv, stdin=devnull, capture_output=True, timeout=DOCKER_TIMEOUT_S)

    def _start(self, key: tuple[str, ...]) -> _Container:
        """Start a container for the command line ``key``, under a new name."""
        name = f"rg-sbx-{secrets.token_hex(8)}"
        argv = [name if arg == _KEY_NAME else arg for arg in key]
        pipe, devnull = subprocess.PIPE, subprocess.DEVNULL
        return _Container(name, subprocess.Popen(argv, stdin=pipe, stdout=pipe, stderr=devnull))

    def _take(self, key: tuple[str, ...]) -> _Container | None:
        """Remove and return a spare for ``key``, or None, and start a replacement spare.

        A dead spare is retired and None returned.
        """
        with self._lock:
            found = next((i for i, (k, _) in enumerate(self._spares) if k == key), None)
            spare = None if found is None else self._spares.pop(found)[1]
            thread = None
            if not self._closed and self._max_spares > 0:  # registered before close can look
                thread = threading.Thread(target=self._refill, args=(key,), daemon=True)
                self._refills.add(thread)
        if thread is not None:
            try:
                thread.start()
            except RuntimeError:  # no replacement this time; the job is not affected
                with self._lock:
                    self._refills.discard(thread)
        if spare is not None and spare.client.poll() is not None:
            self._discard(spare, True)
            return None
        return spare

    def _refill(self, key: tuple[str, ...]) -> None:
        """Start a spare for ``key``; drop the oldest spare if that makes one too many."""
        try:
            started = self._start(key)
            spare: _Container | None = started  # removed below unless kept as a spare
            with self._lock:
                if not self._closed:
                    self._spares.append((key, started))
                    spare = self._spares.pop(0)[1] if len(self._spares) > self._max_spares else None
            if spare is not None:
                self._discard(spare, True)
        except OSError:
            pass  # no client was started; the job that asked for it is not affected
        finally:
            with self._lock:
                self._refills.discard(threading.current_thread())

    def _discard(self, container: _Container, unused: bool = False) -> None:
        """Kill and reap a client, close its pipes and remove its container, best effort.

        An ``unused`` spare's stdin is closed first and its runner given time to exit, so its
        container exists by the time it is removed.
        """
        client = container.client
        if unused and client.stdin is not None:
            with contextlib.suppress(OSError):
                client.stdin.close()
            with contextlib.suppress(subprocess.TimeoutExpired):
                client.wait(DOCKER_TIMEOUT_S)
        client.kill()
        with contextlib.suppress(subprocess.TimeoutExpired):
            client.wait(DOCKER_TIMEOUT_S)
        for stream in filter(None, (client.stdin, client.stdout, client.stderr)):
            stream.close()
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            self._docker_call("rm", "-f", container.name)

    def _run_one(self, job: SandboxJob, image_id: str) -> SandboxResult:
        """Run one job in a warm or new container, then remove the container."""
        start = time.monotonic()
        limits, spec = job.limits, (self._docker, _KEY_NAME, image_id, job.limits)
        container = None
        try:
            wire = job.model_dump_json().encode() + b"\n"
            key = tuple(
                container_argv(*spec, cpus=self._cpus, runtime=self._runtime, job_data=wire)
            )
            try:
                container = self._take(key) or self._start(key)
            except OSError:
                return _result(job, start, error="docker_error")
            client = container.client
            deadline = time.monotonic() + limits.timeout_s + GRACE_S
            data = _exchange(client, wire, deadline, reply_cap(job))
            if data:
                return _parse(job, data) or _result(job, start, error="bad_reply")
            status = client.wait(max(0.0, deadline - time.monotonic()))
            if status == 125:  # docker run failed
                return _result(job, start, error="docker_error")
            if status == 137:  # the runner ended by SIGKILL; see the module docstring
                return _result(job, start, error="worker_oom")
            with contextlib.suppress(OSError, subprocess.SubprocessError):
                found = self._docker_call(
                    "inspect", "--format", "{{.State.OOMKilled}}", container.name
                )
                if found.returncode == 0 and found.stdout == b"true\n":
                    return _result(job, start, error="worker_oom")
            return _result(job, start, error="worker_lost")
        except (TimeoutError, subprocess.TimeoutExpired):
            return _result(job, start, error="sandbox_timeout")
        except Exception:  # noqa: BLE001 - one job must never lose the batch
            return _result(job, start, error="sandbox_error")
        finally:
            if container is not None:
                self._discard(container)
