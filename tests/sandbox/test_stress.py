"""Temporary diagnostics for a killed job that returns no output."""

import os
import platform
import subprocess

from test_escape import MEMORY_MB, probe

from redgreen_lm.sandbox.pool import DockerSandbox


def test_stress() -> None:
    info = "{{.ServerVersion}} {{.KernelVersion}} {{.CgroupDriver}} {{.Driver}}"
    found = subprocess.run(
        ["docker", "info", "--format", info], capture_output=True, text=True, check=True
    )
    with open("/sys/kernel/mm/transparent_hugepage/enabled") as file:
        print(platform.release(), os.cpu_count(), found.stdout.strip(), file.read().strip())
    count = int(os.environ.get("STRESS", "600"))
    jobs = [
        probe("memory", memory_mb=MEMORY_MB, timeout_s=10, cpu_s=10 + i % 1000)
        for i in range(count)
    ]
    with DockerSandbox(workers=min(8, os.cpu_count() or 1)) as sandbox:
        results = sandbox.run(jobs)
    empty = [(i, r) for i, r in enumerate(results) if not r.stdout]
    print("jobs", len(results), "empty", len(empty))
    held = [len(r.stdout.splitlines()) for r in results if r.stdout]
    print(
        "held", min(held), max(held), "ms", sorted(r.duration_ms for r in results)[:: count // 10]
    )
    for i, r in empty[:5]:
        print("EMPTY", i, r.model_dump_json())
    print("NORMAL", results[0].stderr)
    raise AssertionError("diagnostics above")
