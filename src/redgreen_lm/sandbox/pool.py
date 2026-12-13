"""A sandbox that runs each job in a fresh Docker container, one job at a time.

Each container starts from a pinned image id (never a tag) and is removed after its job, best
effort: a failed removal leaves a labelled container behind. It has no network, a read-only
root, no capabilities or way to gain privileges, a non-root user, a private ``/sandbox``
tmpfs, and memory, process and CPU limits. No host environment, mount or secret reaches a
job; Docker still provides read-only ``/etc/resolv.conf``, ``/etc/hosts`` and
``/etc/hostname``. The host writes the job and reads the one reply line under a watchdog, so
a container that never reads or never answers cannot hang the host.

The host never makes up a job outcome: every outcome comes from the runner's reply, and any
doubt becomes a result with ``error`` set, which never counts as one. A container that gave
no reply and that Docker reports as OOM-killed is the error ``worker_oom``: the job runs with
``oom_score_adj`` 1000, so a plain job overrun is reported by the runner, and a missing reply
means the runner failed too, whether the job arranged it or the runner overran its share.
"""

import contextlib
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
from typing import Any

from redgreen_lm.sandbox import images
from redgreen_lm.sandbox.api import SandboxJob, SandboxLimits, SandboxResult
from redgreen_lm.sandbox.runner import MAX_JOB_BYTES

RUNNER_MB = 64
"""MiB for the runner's own memory on top of the job's; provisional until measured."""
GRACE_S = 30.0
"""Host watchdog slack beyond ``timeout_s``: start, the runner's kill wait, collection."""
DOCKER_TIMEOUT_S = 60.0
"""Timeout of the short docker calls (inspect, remove)."""
LABEL = "redgreen-lm.sandbox=1"
"""The label of every sandbox container."""
NAME = re.compile(r"rg-sbx-[0-9a-f]{16}")
"""The pattern of a generated container name."""
_ID = re.compile(r"sha256:[0-9a-f]{64}")
_REPLY_KEYS = frozenset(SandboxResult.model_fields) - {"job_id"}
_RESOLVE_LOCK = threading.Lock()
"""Held around image resolution, since concurrent cold builds can leave an untagged image;
it serialises the builds of this process only."""
_CHUNK = 65_536


def container_argv(
    docker: Sequence[str], name: str, image_id: str, limits: SandboxLimits, *, cpus: float
) -> list[str]:
    """Return the ``docker run`` command line of one job's container.

    One memory cgroup of ``memory_mb`` plus ``RUNNER_MB`` plus the runner's stdout and stderr
    buffers holds the job, the runner and the ``/sandbox`` tmpfs, so files the job writes count
    against it, and the job may use whatever part of the runner's share the runner does not.
    Raises ValueError unless ``image_id`` is ``sha256:`` and 64 hex digits and ``name`` is
    generated.
    """
    if not _ID.fullmatch(image_id):
        raise ValueError(f"not an image id: {image_id[:100]!r}")
    if not NAME.fullmatch(name):
        raise ValueError(f"not a sandbox container name: {name[:100]!r}")
    memory = limits.memory_mb + RUNNER_MB + math.ceil(2 * limits.output_bytes / 1_048_576)
    tmpfs = f"/sandbox:size={limits.disk_mb}m,nosuid,nodev,noexec,uid=10001,gid=10001,mode=0700"
    return [
        *docker, "run", "-i", "--name", name, "--label", LABEL, "--pull", "never",
        "--init=false", "--cgroupns", "private", "--runtime", "runc", "--network", "none",
        "--read-only", "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges", "--user", "10001:10001", "--ipc", "none",
        "--tmpfs", tmpfs, "--memory", f"{memory}m", "--memory-swap", f"{memory}m",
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


def _exchange(client: subprocess.Popen[bytes], data: bytes, deadline: float, cap: int) -> bytes:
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
    return bytes(out)


def _parse(job: SandboxJob, data: bytes) -> SandboxResult | None:
    """Return the result in a reply line, or None if it is not exactly one valid reply."""
    if len(data) > reply_cap(job) or data.count(b"\n") != 1 or not data.endswith(b"\n"):
        return None
    try:
        reply = json.loads(data.decode("utf-8"))
        if not isinstance(reply, dict) or not reply.keys() <= _REPLY_KEYS:
            return None
        if reply.get("error") is not None and not reply.keys() & {"outputs", "missing_outputs"}:
            reply["missing_outputs"] = list(job.outputs)  # runner error replies omit outputs
        result = SandboxResult.model_validate_json(json.dumps({**reply, "job_id": job.job_id}))
    except (ValueError, RecursionError):  # JSON, UTF-8 and validation errors are ValueErrors
        return None
    return result if result.answers(job) else None


class DockerSandbox:
    """Runs jobs one at a time, each in a fresh container that is removed afterwards.

    Each image of a batch is resolved once per ``run``. Errors: ``image_error``,
    ``docker_error`` (Docker cannot start), ``sandbox_timeout`` (no reply by ``timeout_s`` plus
    ``GRACE_S``), ``bad_reply``, ``worker_oom``, ``worker_lost`` (no reply otherwise) and
    ``sandbox_error``.
    """

    def __init__(
        self,
        *,
        cpus: float = 1.0,
        docker: Sequence[str] = ("docker",),
        resolve: Callable[[str], str] = images.build_image,
    ) -> None:
        """Set each container's CPUs (a multiple of 0.01), the docker command and resolver."""
        fits = math.isfinite(cpus) and 0.01 <= cpus <= (os.cpu_count() or 1)
        if not (fits and round(cpus, 2) == cpus):
            raise ValueError(f"cpus must be a multiple of 0.01 within the host's CPUs: {cpus}")
        self._cpus, self._docker, self._resolve = cpus, tuple(docker), resolve

    def run(self, jobs: Sequence[SandboxJob]) -> list[SandboxResult]:
        """Run each job in a fresh container; see ``Sandbox.run``.

        A job that fails re-validation, changed after validation, names an unknown image or
        is longer than the runner accepts raises ValueError before anything runs.
        """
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
        return [
            self._run_one(job, image_id)
            if (image_id := ids[job.image])
            else _result(job, time.monotonic(), error="image_error")
            for job in checked
        ]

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

    def _run_one(self, job: SandboxJob, image_id: str) -> SandboxResult:
        """Run one job in a new container, then remove the container."""
        start = time.monotonic()
        deadline = start + job.limits.timeout_s + GRACE_S
        name = f"rg-sbx-{secrets.token_hex(8)}"
        argv = container_argv(self._docker, name, image_id, job.limits, cpus=self._cpus)
        client = None
        try:
            pipe = subprocess.PIPE
            try:
                client = subprocess.Popen(argv, stdin=pipe, stdout=pipe, stderr=subprocess.DEVNULL)
            except OSError:
                return _result(job, start, error="docker_error")
            data = _exchange(
                client, job.model_dump_json().encode() + b"\n", deadline, reply_cap(job)
            )
            if data:
                return _parse(job, data) or _result(job, start, error="bad_reply")
            if client.wait(max(0.0, deadline - time.monotonic())) == 125:  # docker run failed
                return _result(job, start, error="docker_error")
            with contextlib.suppress(OSError, subprocess.SubprocessError):
                found = self._docker_call("inspect", "--format", "{{.State.OOMKilled}}", name)
                if found.returncode == 0 and found.stdout == b"true\n":
                    return _result(job, start, error="worker_oom")
            return _result(job, start, error="worker_lost")
        except (TimeoutError, subprocess.TimeoutExpired):
            return _result(job, start, error="sandbox_timeout")
        except Exception:  # noqa: BLE001 - one job must never lose the batch
            return _result(job, start, error="sandbox_error")
        finally:
            if client is not None:
                client.kill()
                with contextlib.suppress(subprocess.TimeoutExpired):
                    client.wait(DOCKER_TIMEOUT_S)
                for stream in filter(None, (client.stdin, client.stdout)):
                    stream.close()
            with contextlib.suppress(OSError, subprocess.SubprocessError):
                self._docker_call("rm", "-f", name)
