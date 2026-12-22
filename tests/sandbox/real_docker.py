"""A fixture for the tests that need a real Docker daemon."""

import os
import subprocess

import pytest


@pytest.fixture(scope="session")
def docker() -> None:
    """Skips the test where Docker does not run, or fails it if REQUIRE_DOCKER is 1."""
    try:
        subprocess.run(["docker", "info"], capture_output=True, timeout=30, check=True)
    except (OSError, subprocess.SubprocessError):
        # Set where Docker is known to run, so the tests cannot skip quietly there.
        if os.environ.get("REQUIRE_DOCKER") == "1":
            pytest.fail("REQUIRE_DOCKER is set, but Docker is not available")
        pytest.skip("Docker is not available")
