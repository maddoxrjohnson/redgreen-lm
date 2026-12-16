"""A stand-in for the runner's id switches, for the tests that run it in-process.

Each module that starts jobs through the runner imports ``job_user``, which is autouse.
"""

import contextlib
import os
from collections.abc import Iterator

import pytest

from redgreen_lm.sandbox import runner

AS_JOB_USER = runner.as_job_user  # the real ones, which ``job_user`` replaces
BECOME_JOB_USER = runner.become_job_user


class JobUser:
    """A stand-in for the runner's id switch: records its use instead of changing ids."""

    def __init__(self) -> None:
        self.inside = False
        self.entered = 0

    @contextlib.contextmanager
    def __call__(self) -> Iterator[None]:
        assert not self.inside
        self.inside, self.entered = True, self.entered + 1
        try:
            yield
        finally:
            self.inside = False


@pytest.fixture(autouse=True)
def job_user(monkeypatch: pytest.MonkeyPatch) -> JobUser:
    """Tests run as an ordinary user, which cannot change its ids: record the switch instead."""
    recorder = JobUser()
    monkeypatch.setattr(runner, "as_job_user", recorder)
    monkeypatch.setattr(runner, "become_job_user", lambda: None)
    monkeypatch.setattr(os, "chown", lambda *args: None)
    return recorder
