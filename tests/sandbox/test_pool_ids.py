"""Tests that the job and the runner of a real Docker sandbox run with separate ids."""

import json
import subprocess

import pytest
from test_pool import job

from redgreen_lm.sandbox.api import SandboxJob
from redgreen_lm.sandbox.pool import DockerSandbox

PROBE = """
import errno, json, os, resource

def status(pid):
    with open(f"/proc/{pid}/status") as f:
        return {key: value.strip() for key, value in (line.split(":", 1) for line in f)}

def errno_of(call):
    try:
        call()
    except OSError as exc:
        return errno.errorcode[exc.errno]
    return "ok"

me, one = status("self"), status(1)
tries = {
    "setpriority": lambda: os.setpriority(os.PRIO_PROCESS, 1, 19),
    "sched_setscheduler": lambda: os.sched_setscheduler(1, os.SCHED_IDLE, os.sched_param(0)),
    "prlimit": lambda: resource.prlimit(1, resource.RLIMIT_NOFILE, (64, 64)),
    "kill": lambda: os.kill(1, 0),
}
os.mkdir("d", 0o700)
fd = os.open("d/out", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
os.write(fd, b"written")
os.close(fd)
def oom_score(pid):
    with open(f"/proc/{pid}/oom_score_adj") as f:
        return f.read().strip()

def lower(value):
    with open("/proc/self/oom_score_adj", "w") as f:
        f.write(str(value))

oom = {"job": oom_score("self"), "runner": oom_score(1),
       "lower": [errno_of(lambda: lower(value)) for value in (-1000, 0, 999)],
       "after": oom_score("self")}
print(json.dumps({
    "me": {key: me[key] for key in ("Uid", "Gid", "Groups", "CapPrm", "CapEff", "CapAmb",
                                    "NoNewPrivs")},
    "one": [one["Uid"], one["CapEff"]],
    "errors": {name: errno_of(call) for name, call in tries.items()},
    "oom": oom,
    "input": list(os.stat("in.txt")[4:6]),
    "cwd": os.getcwd(),
    "folders": [[s.st_uid, s.st_gid, oct(s.st_mode & 0o777)] for s in map(os.stat,
                ("/sandbox", "/sandbox/work", "/sandbox/tmp", "/sandbox/var-tmp"))],
}))
"""


def test_real_docker_runs_the_job_as_its_own_user_without_capabilities() -> None:
    try:
        subprocess.run(["docker", "info"], capture_output=True, timeout=30, check=True)
    except (OSError, subprocess.SubprocessError):
        pytest.skip("Docker is not available")
    probe = SandboxJob(
        image="python",
        argv=("python3", "-c", PROBE),
        cwd="sub",
        files={"sub/in.txt": "x"},
        outputs=("sub/d/out",),
    )
    sleeper = job("sleep", "100", timeout_s=1)
    with DockerSandbox(workers=2) as sandbox:
        result, slept = sandbox.run([probe, sleeper])
    assert (result.exit_code, result.error, result.outputs) == (0, None, {"sub/d/out": "written"})
    seen = json.loads(result.stdout)
    assert seen["me"] == {
        "Uid": "10001\t10001\t10001\t10001",
        "Gid": "10001\t10001\t10001\t10001",
        "Groups": "",
        "CapPrm": "0" * 16,
        "CapEff": "0" * 16,
        "CapAmb": "0" * 16,
        "NoNewPrivs": "1",
    }
    assert seen["one"] == ["0\t0\t0\t0", "00000000010000c1"]
    assert seen["errors"] == dict.fromkeys(
        ("setpriority", "sched_setscheduler", "prlimit", "kill"), "EPERM"
    )
    # The kernel kills the job before the runner, and the job cannot change that.
    assert seen["oom"] == {
        "job": "1000", "runner": "-1000", "lower": ["EACCES"] * 3, "after": "1000",
    }  # fmt: skip
    assert seen["input"] == [10001, 10001]
    assert seen["cwd"] == "/sandbox/work/sub"
    assert seen["folders"] == [[0, 0, "0o755"], *[[10001, 10001, "0o755"]] * 3]
    # Killed at its deadline without CAP_KILL, long before the host's watchdog.
    assert (slept.timed_out, slept.signal, slept.error) == (True, 9, None)
    assert slept.duration_ms < 5000
