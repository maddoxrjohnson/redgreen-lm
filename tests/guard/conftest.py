"""Fixtures for the repository guard tests: throwaway git repositories in tmp_path."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
GUARD = REPO_ROOT / "tools" / "guard" / "repo_guard.py"
HOOKS = REPO_ROOT / "tools" / "hooks"
TEST_EMAIL = "tester" + "@" + "example.com"
IDENTITY_EMAIL = "12345+guard-tester" + "@" + "users.noreply." + "github.com"


def clean_env(tmp_path: Path) -> dict[str, str]:
    """Return an environment isolated from the caller's git, guard and gitleaks settings."""
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("GIT_", "REPO_GUARD_", "GITLEAKS_"))
    }
    global_config = tmp_path / "global.gitconfig"
    global_config.touch()
    env["GIT_CONFIG_GLOBAL"] = str(global_config)
    env["GIT_CONFIG_NOSYSTEM"] = "1"
    return env


class Repo:
    """A temporary git repository with helpers to run git and the guard."""

    def __init__(self, path: Path, env: dict[str, str]) -> None:
        self.path = path
        self.env = env

    def run(
        self, args: list[str], stdin: str | None = None, env: dict[str, str] | None = None
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            args,
            cwd=self.path,
            env=env or self.env,
            input=stdin,
            capture_output=True,
            text=True,
            check=False,
        )

    def git(
        self, *args: str, check: bool = True, env: dict[str, str] | None = None
    ) -> subprocess.CompletedProcess[str]:
        proc = self.run(["git", *args], env=env)
        if check and proc.returncode != 0:
            raise AssertionError(f"git {args} failed:\n{proc.stdout}{proc.stderr}")
        return proc

    def guard(
        self, *args: str, stdin: str | None = None, env: dict[str, str] | None = None
    ) -> subprocess.CompletedProcess[str]:
        return self.run([sys.executable, "-I", str(GUARD), *args], stdin=stdin, env=env)

    def write(self, rel: str, content: str | bytes) -> Path:
        target = self.path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            target.write_bytes(content)
        else:
            target.write_text(content, encoding="utf-8")
        return target

    def add_commit(
        self, files: Mapping[str, str | bytes], message: str = "feat: add files"
    ) -> subprocess.CompletedProcess[str]:
        """Write files, force-add them and commit through the real hooks."""
        for rel, content in files.items():
            self.write(rel, content)
            self.git("add", "-f", "--", rel)
        return self.git("commit", "-q", "-m", message, check=False)

    def git_dir(self) -> Path:
        return (self.path / self.git("rev-parse", "--git-common-dir").stdout.strip()).resolve()

    def head_exists(self) -> bool:
        return self.git("rev-parse", "--verify", "-q", "HEAD", check=False).returncode == 0


def output(proc: subprocess.CompletedProcess[str]) -> str:
    """Return the combined output of a process."""
    return proc.stdout + proc.stderr


@pytest.fixture(scope="session", autouse=True)
def require_gitleaks() -> None:
    """The guard depends on gitleaks; its absence is a failure, not a skip."""
    if shutil.which("gitleaks") is None:
        pytest.fail("gitleaks must be on PATH to run the guard tests")


def make_repo(tmp_path: Path, name: str = "work", install: bool = True) -> Repo:
    """Create a repository with a test identity and this project's .gitignore."""
    env = clean_env(tmp_path)
    path = tmp_path / name
    path.mkdir()
    repo = Repo(path, env)
    repo.git("init", "-q", "-b", "main")
    repo.git("config", "user.name", "Guard Tester")
    repo.git("config", "user.email", IDENTITY_EMAIL)
    repo.git("config", "commit.gpgsign", "false")
    shutil.copy(REPO_ROOT / ".gitignore", path / ".gitignore")
    if install:
        proc = repo.guard("install")
        assert proc.returncode == 0, output(proc)
    return repo


@pytest.fixture
def repo(tmp_path: Path) -> Repo:
    """A repository with the guard hooks installed."""
    return make_repo(tmp_path)
