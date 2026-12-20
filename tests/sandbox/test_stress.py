"""Temporary check that a job killed for its memory always gets a reply on the CI kernel."""

import collections
import os

from test_escape import MEMORY_MB, probe

from redgreen_lm.sandbox.pool import DockerSandbox


def test_stress() -> None:
    count = int(os.environ.get("STRESS", "1000"))
    jobs = [probe("memory", memory_mb=MEMORY_MB, timeout_s=10, cpu_s=10 + i) for i in range(count)]
    with DockerSandbox(workers=min(8, os.cpu_count() or 1)) as sandbox:
        results = sandbox.run(jobs)
    outcomes = collections.Counter((r.error, r.oom_killed, bool(r.stdout)) for r in results)
    assert outcomes == {(None, True, True): count}
