"""Real-container regressions for decoding near-limit jobs."""

import hashlib
import os
import subprocess

import pytest

from redgreen_lm.sandbox.api import MAX_FILES_BYTES, SandboxJob, SandboxLimits
from redgreen_lm.sandbox.pool import DockerSandbox


@pytest.mark.parametrize(("prefix", "fill"), [("", "x"), ("é", "x"), ("😀", "x"), ("😀", "\\")])
def test_near_limit_files_fit_the_runners_memory_share(prefix: str, fill: str) -> None:
    try:
        subprocess.run(["docker", "info"], capture_output=True, timeout=30, check=True)
    except (OSError, subprocess.SubprocessError):
        if os.environ.get("REQUIRE_DOCKER") == "1":
            pytest.fail("REQUIRE_DOCKER is set, but Docker is not available")
        pytest.skip("Docker is not available")
    # Leave room for JSON metadata even when every file character needs escaping.
    size = MAX_FILES_BYTES - 65_536
    content = prefix + fill * (size - len(prefix.encode()))
    expected = hashlib.sha256(content.encode()).hexdigest()
    probe = """
import hashlib
digest = hashlib.sha256()
with open("large.txt", "rb") as f:
    while chunk := f.read(65536):
        digest.update(chunk)
print(digest.hexdigest())
"""
    job = SandboxJob(
        image="python",
        argv=("python3", "-c", probe),
        files={"large.txt": content},
        limits=SandboxLimits(memory_mb=16, disk_mb=64, timeout_s=15),
    )
    with DockerSandbox() as sandbox:
        [result] = sandbox.run([job])
    assert (result.error, result.exit_code, result.oom_killed) == (None, 0, False)
    assert result.stdout == expected + "\n"
