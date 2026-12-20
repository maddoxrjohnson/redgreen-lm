"""Temporary diagnostics for a killed job that returns no output."""

import collections
import os
import re
import subprocess
from typing import Any

import pytest
from test_escape import MEMORY_MB, probe

from redgreen_lm.sandbox import pool
from redgreen_lm.sandbox.api import SandboxResult
from redgreen_lm.sandbox.pool import DockerSandbox

KILLED = re.compile(r"Killed process (\d+) \((\S+)\).*UID:(\d+).*oom_score_adj:(-?\d+)")


def kernel_log() -> list[str]:
    argv = ["sudo", "-n", "journalctl", "-k", "--no-pager", "-o", "short-monotonic"]
    return subprocess.run(argv, capture_output=True, text=True).stdout.splitlines()


def run(offset: int) -> list[SandboxResult]:
    count = int(os.environ.get("STRESS", "500"))
    jobs = [
        probe("memory", memory_mb=MEMORY_MB, timeout_s=10, cpu_s=offset + i) for i in range(count)
    ]
    with DockerSandbox(workers=min(8, os.cpu_count() or 1)) as sandbox:
        return sandbox.run(jobs)


def report(name: str, results: list[SandboxResult], log: list[str]) -> None:
    outcomes = collections.Counter(
        (r.error, r.signal, r.oom_killed, r.timed_out, bool(r.stdout)) for r in results
    )
    print("ARM", name, outcomes.most_common())
    kills = [(i, m) for i, line in enumerate(log) if (m := KILLED.search(line))]
    print("KILLS", name, collections.Counter(m.group(2, 3, 4) for _, m in kills).most_common())
    root = [i for i, m in kills if m.group(3) == "0"]
    for i in root[:2]:
        print("ROOT KILL", name)
        for line in log[max(0, i - 70) : i + 3]:
            print("  ", line)


def test_stress(monkeypatch: pytest.MonkeyPatch) -> None:
    before = len(kernel_log())
    results = run(10)
    log = kernel_log()
    report("plain", results, log[before:])

    original = pool.container_argv

    def protected(*args: Any, **kwargs: Any) -> list[str]:
        argv = original(*args, **kwargs)
        at = argv.index("--name")
        return [*argv[:at], "--oom-score-adj", "-1000", *argv[at:]]

    monkeypatch.setattr(pool, "container_argv", protected)
    results = run(600)
    report("protected", results, kernel_log()[len(log) :])
    raise AssertionError("diagnostics above")
