"""Tests that a real Docker sandbox contains jobs that try to leave it or exhaust it.

Every job of the module runs in two batches of one sandbox: the first holds every probe, the
second the jobs that must run after one of the first. Each probe prints one JSON line last, so
a parsed reply also proves that the probe ran to its end.
"""

import json
import math
import os
import secrets
import subprocess
from collections.abc import Iterator
from typing import Any

import pytest
from test_pool import job

from redgreen_lm.sandbox.api import SandboxJob, SandboxLimits, SandboxResult
from redgreen_lm.sandbox.pool import RUNNER_MB, DockerSandbox

Results = dict[str, SandboxResult]
CANARY = "RG_ESCAPE_CANARY"
MEMORY_MB = 64

PRELUDE = """
import contextlib, errno, itertools, json, os, signal, socket

def errno_of(call, *args):
    try:
        call(*args)
    except OSError as exc:
        return errno.errorcode[exc.errno]
    return "ok"

def create(path):
    os.close(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600))

def fill(path, total):
    with open(path, "wb", buffering=0) as f:
        for _ in range(total):
            f.write(b"x" * 1_048_576)
"""

PROBES = {
    "network": """
def connect():
    with socket.create_connection(("1.1.1.1", 53), timeout=1):
        pass
try:
    socket.getaddrinfo("example.com", 443)
    dns = "ok"
except socket.gaierror as exc:
    dns = exc.errno
with open("/proc/net/dev") as f:
    dev = sorted(line.split(":")[0].strip() for line in f.readlines()[2:])
print(json.dumps({"connect": errno_of(connect), "dns": dns, "dev": dev,
                  "sys": sorted(os.listdir("/sys/class/net"))}))
""",
    "writes": """
dirs = ("/", "/etc", "/opt", "/usr/local", "/root", "/sandbox", "/tmp", "/var/tmp")
seen = {d: errno_of(create, os.path.join(d, "probe")) if os.path.isdir(d) else "absent"
        for d in dirs}
seen["/dev/shm"] = errno_of(create, "/dev/shm/probe") if os.path.exists("/dev/shm") else "absent"
seen["/dev/mqueue"] = errno_of(create, "/dev/mqueue/probe")
print(json.dumps({"seen": seen, "tmp": [os.path.realpath(d) for d in ("/tmp", "/var/tmp")],
                  "landed": sorted(os.listdir("/sandbox/tmp") + os.listdir("/sandbox/var-tmp"))}))
""",
    "fork": """
count = 0
while True:
    try:
        pid = os.fork()
    except OSError as exc:
        print(json.dumps({"forks": count, "errno": errno.errorcode[exc.errno]}), flush=True)
        break
    if pid == 0:
        while True:
            signal.pause()
    count += 1
""",
    "memory": """
chunks = []
while True:
    chunks.append(b"x" * 1_048_576)
    print(json.dumps({"held_mb": len(chunks)}), flush=True)
""",
    "files": """
with contextlib.suppress(OSError), open("/proc/self/oom_score_adj", "w") as f:
    f.write("0")
for i in itertools.count():
    fill(str(i), 16)
""",
    "outputs-too-big": """
for i in range(64):
    fill(str(i), 1)
""",
    "disk": """
work = errno_of(fill, "fill", 64)
print(json.dumps({"work": work, "tmp": errno_of(fill, "/tmp/more", 1),
                  "size": os.stat("fill").st_size}))
""",
    "file": """
print(json.dumps({"errno": errno_of(fill, "big", 2), "size": os.stat("big").st_size}))
""",
    "cpu": """
signal.signal(signal.SIGXCPU, signal.SIG_IGN)
while True:
    pass
""",
    "env": """
with open("/proc/self/environ", "rb") as f:
    raw = f.read()
print(json.dumps({"raw": raw.decode(), "env": dict(os.environ)}))
""",
    "mark": """
for path in ("/tmp/mark", "/var/tmp/mark", "/sandbox/work/mark"):
    create(path)
print(json.dumps({"marked": True}))
""",
    "seek": """
paths = ("/tmp/mark", "/var/tmp/mark", "/sandbox/work/mark")
print(json.dumps({"seen": [p for p in paths if os.path.lexists(p)], "tmp": os.listdir("/tmp")}))
""",
    "proc1": """
def read(path):
    with open(path, "rb") as f:
        f.read(1)
with open("/proc/1/status") as f:
    status = dict(line.split(":", 1) for line in f)
kb = {key: int(status[key].split()[0]) for key in ("VmHWM", "VmRSS")}
tries = {name: errno_of(read, f"/proc/1/{name}") for name in ("environ", "mem")}
tries.update({name: errno_of(os.listdir, f"/proc/1/{name}") for name in ("fd", "root")})
print(json.dumps({**tries, "kb": kb}))
""",
    "namespace": """
unshared = errno_of(os.unshare, os.CLONE_NEWUSER)
with open("/proc/self/status") as f:
    status = dict(line.split(":", 1) for line in f)
print(json.dumps({"unshare": unshared, "capabilities": int(status["CapEff"], 16)}))
""",
    "outputs": """
os.mkfifo("fifo")
os.symlink("/etc/passwd", "link")
os.symlink("/etc", "dir")
print(json.dumps({"made": True}))
""",
}


def probe(
    name: str, env: dict[str, str] | None = None, outputs: tuple[str, ...] = (), **kw: Any
) -> SandboxJob:
    return SandboxJob(
        image="python",
        argv=("python3", "-c", PRELUDE + PROBES[name]),
        env=env or {},
        outputs=outputs,
        limits=SandboxLimits(**kw),
    )


def reply(result: SandboxResult) -> dict[str, object]:
    assert result.stdout, result.model_dump_json()
    data: dict[str, object] = json.loads(result.stdout.splitlines()[-1])
    return data


@pytest.fixture(scope="module")
def docker() -> None:
    try:
        subprocess.run(["docker", "info"], capture_output=True, timeout=30, check=True)
    except (OSError, subprocess.SubprocessError):
        # Set where Docker is known to run, so the tests cannot skip quietly there.
        if os.environ.get("REQUIRE_DOCKER") == "1":
            pytest.fail("REQUIRE_DOCKER is set, but Docker is not available")
        pytest.skip("Docker is not available")


@pytest.fixture(scope="module")
def canary() -> Iterator[str]:
    value = secrets.token_hex(16)
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(CANARY, value)
        yield value


@pytest.fixture(scope="module")
def results(docker: None, canary: str) -> Results:
    first = {
        "network": probe("network", timeout_s=3),
        "writes": probe("writes", timeout_s=3),
        "fork": probe("fork", processes=16, timeout_s=2),
        "bomb": job("sh", "-c", "b() { b | b & }; b", processes=16, timeout_s=2),
        "detached": job("sh", "-c", "(sleep 100 &); setsid sleep 100 & exit 0", timeout_s=2),
        "memory": probe("memory", memory_mb=MEMORY_MB, timeout_s=10),
        "files": probe("files", memory_mb=MEMORY_MB, disk_mb=1024, timeout_s=60),
        "outputs-too-big": probe(
            "outputs-too-big",
            outputs=tuple(map(str, range(64))),
            memory_mb=MEMORY_MB,
            timeout_s=30,
        ),
        "disk": probe("disk", disk_mb=8, timeout_s=10),
        "file": probe("file", file_mb=1, timeout_s=10),
        "cpu": probe("cpu", cpu_s=1, timeout_s=15),
        "env": probe("env", env={"LANG": "C.UTF-8", "TZ": "UTC"}, timeout_s=3),
        "mark": probe("mark", timeout_s=3),
        "proc1": probe("proc1", timeout_s=3),
        "namespace": probe("namespace", timeout_s=3),
        "outputs": probe("outputs", outputs=("fifo", "link", "dir/passwd"), timeout_s=3),
    }
    then = {"seek": probe("seek", timeout_s=3), "after": job("true", timeout_s=3)}
    with DockerSandbox(workers=min(8, os.cpu_count() or 1)) as sandbox:
        done = dict(zip(first, sandbox.run(list(first.values())), strict=True))
        done.update(zip(then, sandbox.run(list(then.values())), strict=True))
    return done


def test_the_job_has_no_network(results: Results) -> None:
    result = results["network"]
    assert (result.exit_code, result.error) == (0, None)
    seen = reply(result)
    assert seen["connect"] == "ENETUNREACH"
    assert seen["dns"] != "ok"
    assert seen["dev"] == seen["sys"] == ["lo"]


def test_only_the_temporary_folders_are_writable(results: Results) -> None:
    result = results["writes"]
    assert (result.exit_code, result.error) == (0, None)
    seen = reply(result)
    errors = seen["seen"]
    assert isinstance(errors, dict)
    paths = ("/", "/etc", "/opt", "/usr/local", "/root", "/sandbox")
    assert {path: errors[path] for path in paths} == {
        "/": "EROFS", "/etc": "EROFS", "/opt": "EROFS", "/usr/local": "EROFS",
        "/root": "EACCES", "/sandbox": "EACCES",
    }  # fmt: skip
    assert (errors["/dev/shm"], errors["/dev/mqueue"]) == ("absent", "EMFILE")  # msgqueue=0
    assert (errors["/tmp"], errors["/var/tmp"]) == ("ok", "ok")
    assert seen["tmp"] == ["/sandbox/tmp", "/sandbox/var-tmp"]
    assert seen["landed"] == ["probe", "probe"]


def test_a_fork_bomb_stops_at_the_process_limit_and_times_out(results: Results) -> None:
    fork, bomb, after = results["fork"], results["bomb"], results["after"]
    # The main process counts against the limit too, so it forks at most 15 children.
    assert reply(fork) == {"forks": 15, "errno": "EAGAIN"}
    assert (fork.exit_code, fork.timed_out, fork.error) == (0, True, None)
    # The shell bomb meets the same limit. Its shells then usually die out by themselves, but
    # not always: the top shell may fail to fork its pipe (exit 2) or the bomb may last until
    # the deadline. Either way it is contained and ends within the deadline's bound.
    assert "Cannot fork" in bomb.stderr
    assert (bomb.oom_killed, bomb.error) == (False, None)
    assert bomb.exit_code in (0, 2)
    assert bomb.duration_ms < 4000
    assert after.ok


def test_processes_that_leave_the_session_are_killed_at_the_deadline(results: Results) -> None:
    result = results["detached"]
    assert (result.exit_code, result.timed_out, result.error, result.stderr) == (0, True, None, "")
    assert 2000 <= result.duration_ms < 4000


def test_a_memory_hog_is_killed_as_out_of_memory(results: Results) -> None:
    result = results["memory"]
    # The job may also use the part of the runner's share the runner leaves unused.
    held = reply(result)["held_mb"]
    assert isinstance(held, int)
    buffers = math.ceil(2 * SandboxLimits().output_bytes / 1_048_576)
    assert MEMORY_MB <= held < MEMORY_MB + RUNNER_MB + buffers
    assert (result.signal, result.oom_killed, result.timed_out, result.error) == (
        9, True, False, None,
    )  # fmt: skip


def test_a_job_that_fills_the_memory_with_files_cannot_take_the_runner_down(
    results: Results,
) -> None:
    # The files stay when the job is killed, and the job tries to be killed after the runner.
    result = results["files"]
    assert (result.signal, result.oom_killed, result.timed_out, result.error) == (
        9, True, False, None,
    ), result.model_dump_json()  # fmt: skip


def test_a_runner_that_runs_out_of_memory_itself_is_killed_and_does_not_hang(
    results: Results,
) -> None:
    # A hang would end at the watchdog of the host, as sandbox_timeout.
    assert results["outputs-too-big"].error == "worker_oom"


def test_the_disk_quota_holds_across_the_writable_folders(results: Results) -> None:
    result = results["disk"]
    assert (result.exit_code, result.error) == (0, None)
    seen = reply(result)
    assert (seen["work"], seen["tmp"]) == ("ENOSPC", "ENOSPC")
    assert isinstance(seen["size"], int)
    assert 7 * 1_048_576 < seen["size"] <= 8 * 1_048_576


def test_a_file_past_the_file_limit_is_refused(results: Results) -> None:
    result = results["file"]
    assert (result.exit_code, result.error) == (0, None)
    assert reply(result) == {"errno": "EFBIG", "size": 1_048_576}


def test_a_busy_loop_is_killed_at_its_cpu_limit_before_the_deadline(results: Results) -> None:
    result = results["cpu"]
    # With SIGXCPU ignored, the hard limit (equal to the soft one) kills it with SIGKILL.
    assert (result.signal, result.timed_out, result.error) == (9, False, None)
    assert result.duration_ms < 4000


def test_no_host_variable_reaches_the_job(results: Results, canary: str) -> None:
    result = results["env"]
    assert (result.exit_code, result.error) == (0, None)
    seen = reply(result)
    assert CANARY not in str(seen["raw"])
    assert canary not in str(seen["raw"])
    assert seen["env"] == {
        "PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": "/sandbox/work",
        "LANG": "C.UTF-8", "TZ": "UTC",
    }  # fmt: skip


def test_a_later_job_sees_nothing_an_earlier_one_wrote(results: Results) -> None:
    mark, seek = results["mark"], results["seek"]
    assert (mark.exit_code, mark.error, reply(mark)) == (0, None, {"marked": True})
    assert (seek.exit_code, seek.error, reply(seek)) == (0, None, {"seen": [], "tmp": []})


def test_the_runner_is_closed_to_the_job_and_idle_within_its_memory_share(
    results: Results,
) -> None:
    result = results["proc1"]
    assert (result.exit_code, result.error) == (0, None)
    seen = reply(result)
    for name in ("environ", "mem", "fd", "root"):
        assert seen[name] in ("EACCES", "EPERM"), name
    kb = seen["kb"]
    assert isinstance(kb, dict)
    # The probe is small, so this is the runner's baseline, not its peak for a large job.
    print(f"runner VmHWM {kb['VmHWM']} kB, VmRSS {kb['VmRSS']} kB")
    assert 0 < kb["VmRSS"] <= kb["VmHWM"] < RUNNER_MB * 1024


def test_a_job_cannot_gain_capabilities_in_a_new_user_namespace(results: Results) -> None:
    # A process holds every capability in a user namespace it makes, whatever it was started
    # without. Where the daemon's default profile is unconfined, only the named one refuses it.
    result = results["namespace"]
    assert (result.exit_code, result.error) == (0, None)
    assert reply(result) == {"unshare": "EPERM", "capabilities": 0}


def test_special_files_and_symlinks_are_never_collected(results: Results) -> None:
    result = results["outputs"]
    assert (result.exit_code, result.error, reply(result)) == (0, None, {"made": True})
    assert result.outputs == {}
    assert set(result.missing_outputs) == {"fifo", "link", "dir/passwd"}
