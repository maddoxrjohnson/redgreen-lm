"""Temporary measurement: how Docker reports a runner that the kernel killed for memory."""

import collections
import json
import platform
import re
import subprocess
import threading
import time
from typing import Any

import pytest
from test_escape import MEMORY_MB, docker, probe  # noqa: F401 - docker is a fixture

from redgreen_lm.sandbox import pool

RUNS, WORKERS, LATE_S = 400, 4, 3.0


class Recorder(pool.DockerSandbox):
    """Keeps what Docker says about each container that ended without a reply."""

    def __init__(self, **kw: Any) -> None:
        super().__init__(**kw)
        self.states: dict[str, dict[str, Any]] = {}

    def _docker_call(self, *args: str) -> subprocess.CompletedProcess[bytes]:
        found = super()._docker_call(*args)
        if args[0] == "inspect":
            seen: dict[str, Any] = {
                "rc": found.returncode,
                "first": found.stdout.decode().strip(),
                "stderr": found.stderr.decode()[:200],
            }
            begin = time.monotonic()
            while True:
                again = super()._docker_call("inspect", "--format", "{{json .}}", args[-1])
                if again.returncode == 0:
                    data = json.loads(again.stdout)
                    seen.update(id=data["Id"], state=data["State"])
                waited = time.monotonic() - begin
                if seen.get("state", {}).get("OOMKilled") or waited > LATE_S:
                    break
                time.sleep(0.02)
            seen["waited_ms"] = round(waited * 1000)
            self.states[args[-1]] = seen
        return found

    def _discard(self, container: Any, unused: bool = False) -> None:
        if container.name in self.states:
            self.states[container.name]["client"] = container.client.returncode
        super()._discard(container, unused)


def shell(*argv: str) -> str:
    done = subprocess.run(argv, capture_output=True, text=True, timeout=120, check=False)
    return done.stdout if done.returncode == 0 else f"failed: {done.stderr[:300]}"


def test_measure(docker: None) -> None:  # noqa: F811
    since = f"@{int(time.time()) - 1}"
    events = subprocess.Popen(
        ["docker", "events", "--filter", "event=oom", "--format", "{{.ID}}"],
        stdout=subprocess.PIPE, text=True,
    )  # fmt: skip
    oom_events: list[str] = []
    assert events.stdout is not None
    lines = events.stdout
    reader = threading.Thread(target=lambda: oom_events.extend(s.strip() for s in lines))
    reader.start()
    job = probe(
        "outputs-too-big", outputs=tuple(map(str, range(64))), memory_mb=MEMORY_MB, timeout_s=30
    )
    sandbox = Recorder(workers=WORKERS)
    with sandbox:
        results = sandbox.run([job] * RUNS)
    events.terminate()
    reader.join()
    kernel = shell("sudo", "-n", "journalctl", "-k", "--since", since, "-o", "short-monotonic")
    daemon = shell(
        "sudo", "-n", "journalctl", "-u", "containerd", "-u", "docker",
        "--since", since, "-o", "short-monotonic",
    )  # fmt: skip
    kills = collections.Counter(re.findall(r"oom-kill:.*docker[-/]([0-9a-f]{64})", kernel))
    table = collections.Counter(
        (
            f"rc={s['rc']} first={s['first']} late={s.get('state', {}).get('OOMKilled')}"
            f" exit={s.get('state', {}).get('ExitCode')} client={s.get('client')}"
            f" event={s.get('id') in oom_events} kernel_kills={kills[s.get('id', '')]}"
        )
        for s in sandbox.states.values()
    )
    report = [
        f"kernel {platform.release()}",
        shell("docker", "version", "--format", "{{json .Server.Components}}"),
        shell("docker", "info", "--format", "{{.CgroupDriver}} v{{.CgroupVersion}}"),
        f"errors {collections.Counter(str(r.error) for r in results)}",
        *(f"{count:4} {line}" for line, count in table.most_common()),
    ]
    wrong = [s for s in sandbox.states.values() if s["first"] != "true"]
    for s in wrong[:5]:
        report.append(json.dumps(s))
        short = s.get("id", "none")[:64]
        report += [line for line in (kernel + daemon).splitlines() if short in line][:20]
    pytest.fail("\n".join(report), pytrace=False)
