"""Tests for redgreen_lm.sandbox.images and the image folders it builds from."""

import json
import os
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any
from unittest import mock

import pytest
from test_runner_process import make_job

from redgreen_lm.sandbox import images
from redgreen_lm.sandbox.api import SandboxResult

PYTHON = images.FOLDERS["python"]
ID = "sha256:" + "ab" * 32
Result = subprocess.CompletedProcess[str]


class FakeDocker:
    """Answers inspect with ``inspect`` and build by writing ``iid``, recording each call."""

    def __init__(self, inspect: Result | Exception, build: Result | Exception | None = None):
        self.inspect, self.build, self.iid = inspect, build, ID
        self.calls: list[tuple[list[str], float]] = []
        self.context: dict[str, bytes] = {}

    def __call__(self, argv: list[str], timeout: float) -> Result:
        self.calls.append((argv, timeout))
        answer = self.inspect if argv[1] == "image" else self.build
        if argv[1] == "build":
            folder = Path(argv[-1])
            self.context = {p.name: p.read_bytes() for p in folder.iterdir()}
            if isinstance(answer, subprocess.CompletedProcess) and answer.returncode == 0:
                Path(argv[3]).write_text(self.iid)
        if isinstance(answer, Exception):
            raise answer
        assert answer is not None
        return answer


def done(code: int = 0, stdout: str = "") -> Result:
    return subprocess.CompletedProcess([], code, stdout, "some error")


@pytest.fixture
def folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    (build := tmp_path / "python").mkdir()
    (build / "Dockerfile").write_text("FROM scratch\n")
    (build / "requirements.lock").write_text("pytest==9.2.0\n")
    (runner := tmp_path / "runner.py").write_text("print()\n")
    monkeypatch.setattr(images, "FOLDERS", {"python": build})
    monkeypatch.setattr(images, "RUNNER", runner)
    return build


@pytest.fixture
def temps(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    (temp := tmp_path / "temp").mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(temp))
    return temp


def tag_of(folder: Path) -> str:
    return f"redgreen-sandbox-python:{images.content_hash(images.context_files(folder))}"


@pytest.mark.usefixtures("folder")
@pytest.mark.parametrize("name", ["base", "..", "python/../x", "", "PYTHON", "python "])
def test_unknown_names_are_refused(name: str) -> None:
    docker = FakeDocker(done())
    with pytest.raises(ValueError, match="unknown sandbox image"):
        images.build_image(name, run=docker)
    assert docker.calls == []


def test_cache_hit_returns_the_id_without_building(folder: Path) -> None:
    docker = FakeDocker(done(0, ID + "\n"))
    assert images.build_image("python", run=docker) == ID
    inspect = ["docker", "image", "inspect", "--format", "{{.Id}}", tag_of(folder)]
    assert docker.calls == [(inspect, images.INSPECT_TIMEOUT_S)]
    assert re.fullmatch(r"redgreen-sandbox-python:[0-9a-f]{64}", tag_of(folder))


def test_build_sends_exactly_the_context(folder: Path, temps: Path) -> None:
    docker = FakeDocker(done(1), done())
    assert images.build_image("python", run=docker) == ID
    (argv, timeout) = docker.calls[1]
    temp = argv[3].removesuffix("/iid")
    tag = tag_of(folder)
    assert argv == ["docker", "build", "--iidfile", f"{temp}/iid", "--tag", tag, f"{temp}/context"]
    assert timeout == images.BUILD_TIMEOUT_S
    assert Path(temp).parent == temps
    assert docker.context == {p.name: p.read_bytes() for p in [*folder.iterdir(), images.RUNNER]}
    assert list(temps.iterdir()) == []


@pytest.mark.parametrize("name", ["Dockerfile", "requirements.lock", "runner.py"])
def test_each_file_changes_the_tag(folder: Path, name: str) -> None:
    before = tag_of(folder)
    path = images.RUNNER if name == "runner.py" else folder / name
    path.write_bytes(path.read_bytes() + b"#")
    assert tag_of(folder) != before


HASH_PAIRS = [
    ({"a": b"xy", "b": b"z"}, {"a": b"x", "b": b"yz"}),
    ({"a": b"bc"}, {"ab": b"c"}),
    ({"a": b"x"}, {"b": b"x"}),
    ({"a": b"x", "b": b"y"}, {"a": b"x" + (1).to_bytes(8, "big") + b"by"}),
    ({"ab": b"", "b": b"z"}, {"a": b"", "bb": b"z"}),
]


@pytest.mark.parametrize(("one", "other"), HASH_PAIRS)
def test_the_hash_covers_names_and_boundaries(one: dict[str, bytes], other: Any) -> None:
    assert images.content_hash(one) != images.content_hash(other)
    assert images.content_hash(one) == images.content_hash(dict(reversed(one.items())))


@pytest.mark.parametrize(
    ("make", "match"),
    [
        (os.mkfifo, "not a regular file"),
        (Path.mkdir, "not a regular file"),
        (lambda path: path.symlink_to("Dockerfile"), "cannot read the build context"),
        (lambda path: path.with_name("runner.py").write_text(""), "named 'runner.py'"),
        (lambda path: path.with_name("b\udcff").write_text(""), "named 'b"),
        (lambda path: path.write_bytes(b"x" * (images.MAX_FILE_BYTES + 1)), "larger than"),
    ],
)
def test_odd_entries_are_refused(folder: Path, make: Any, match: str) -> None:
    make(folder / "extra")
    docker = FakeDocker(done())
    with pytest.raises(images.ImageError, match=match):
        images.build_image("python", run=docker)
    assert docker.calls == []


def test_symlinked_runner_or_folder_is_refused(folder: Path) -> None:
    (link := folder.with_name("link")).symlink_to(folder)
    with pytest.raises(images.ImageError, match="cannot read"):
        images.context_files(link)
    images.RUNNER.unlink()
    images.RUNNER.symlink_to(folder / "Dockerfile")
    with pytest.raises(images.ImageError, match="cannot read"):
        images.context_files(folder)


def test_a_file_of_the_largest_size_is_kept(folder: Path) -> None:
    (folder / "big").write_bytes(b"x" * images.MAX_FILE_BYTES)
    assert len(images.context_files(folder)["big"]) == images.MAX_FILE_BYTES


BAD_IDS = ["", "sha256:" + "AB" * 32, ID + "x", ID + "\n", "sha256:" + "ab" * 31, "ab" * 32]


@pytest.mark.usefixtures("folder")
@pytest.mark.parametrize("bad", BAD_IDS)
def test_malformed_ids_are_errors(bad: str, temps: Path) -> None:
    with pytest.raises(images.ImageError, match="no valid image id"):
        images.build_image("python", run=FakeDocker(done(0, bad + "\n")))
    docker = FakeDocker(done(1), done())
    docker.iid = bad
    with pytest.raises(images.ImageError, match="no valid image id"):
        images.build_image("python", run=docker)
    assert list(temps.iterdir()) == []


FAILURES = [FileNotFoundError(), PermissionError(), subprocess.TimeoutExpired("docker", 1), done(1)]


@pytest.mark.usefixtures("folder")
@pytest.mark.parametrize("failure", FAILURES)
def test_docker_failures_are_errors(failure: Result | Exception, temps: Path) -> None:
    if isinstance(failure, Exception):
        with pytest.raises(images.ImageError, match="docker image failed"):
            images.build_image("python", run=FakeDocker(failure))
    with pytest.raises(images.ImageError, match="docker build failed"):
        images.build_image("python", run=FakeDocker(done(1), failure))
    assert list(temps.iterdir()) == []


@pytest.mark.usefixtures("folder")
def test_a_missing_iidfile_is_an_error(temps: Path) -> None:
    with pytest.raises(images.ImageError, match="cannot build"):
        images.build_image("python", run=lambda argv, timeout: done(argv[1] == "image"))
    assert list(temps.iterdir()) == []


def test_default_runner_runs_without_a_shell_or_stdin() -> None:
    assert images._run(["echo", "a b", "$HOME"], 10).stdout == "a b $HOME\n"
    with mock.patch.object(subprocess, "run", wraps=subprocess.run) as run:
        assert images._run(["cat"], 5).stdout == ""
    assert run.call_args.kwargs["stdin"] == subprocess.DEVNULL
    with pytest.raises(subprocess.TimeoutExpired):
        images._run(["sleep", "5"], 0.1)


def test_dockerfile_and_lock_are_pinned() -> None:
    lines = (PYTHON / "Dockerfile").read_text().splitlines()
    froms = [line for line in lines if line.startswith("FROM ")]
    assert len(froms) == 1
    assert re.fullmatch(r"FROM python:3\.12-slim@sha256:[0-9a-f]{64}", froms[0])
    assert [line for line in lines if line.startswith("USER")] == ["USER 10001:10001"]
    pip = next(line for line in lines if "--require-hashes" in line)
    assert {"--require-hashes", "--no-deps", "--only-binary=:all:"} <= set(pip.split())
    entry = '["/usr/local/bin/python3", "-I", "-S", "/opt/redgreen/runner.py"]'
    assert lines[-1] == f"ENTRYPOINT {entry}"
    assert not [line for line in lines if line.startswith("CMD")]
    lock = (PYTHON / "requirements.lock").read_text()
    requirements = [r for r in re.split(r"\n(?=\S)", lock.strip()) if not r.startswith("#")]
    assert requirements
    for requirement in requirements:
        assert re.match(r"[a-z0-9-]+==[0-9.]+ \\\n", requirement), requirement
        assert re.search(r"--hash=sha256:[0-9a-f]{64}", requirement), requirement
    assert re.search(r"^pytest==9\.2\.0 ", lock, re.MULTILINE)


DOCKER_RUN = [
    "docker", "run", "-i", "--rm", "--network", "none", "--read-only", "--ipc", "none",
    "--cap-drop", "ALL", "--cap-add", "SETUID", "--cap-add", "SETGID", "--cap-add", "CHOWN",
    "--cap-add", "SYS_RESOURCE",
    "--security-opt", "no-new-privileges", "--user", "0:0",
    "--pull", "never",
    "--tmpfs", "/sandbox:size=64m,nosuid,nodev,noexec,uid=0,gid=0,mode=0755",
]  # fmt: skip


CHECK: Any = {"capture_output": True, "text": True, "timeout": 120, "check": True}


def run_in(image: str, argv: list[str], **fields: Any) -> dict[str, Any]:
    job = make_job(argv, **fields)
    data = job.model_dump_json().encode() + b"\n"
    out = subprocess.run([*DOCKER_RUN, image], input=data, capture_output=True, timeout=120)
    assert out.returncode == 0, out.stderr
    reply: dict[str, Any] = json.loads(out.stdout)
    assert SandboxResult.model_validate({**reply, "job_id": job.job_id}).answers(job)
    return reply


def test_the_image_runs_pytest_as_the_sandbox_user() -> None:
    try:
        subprocess.run(["docker", "info"], capture_output=True, timeout=30, check=True)
    except (OSError, subprocess.SubprocessError):
        pytest.skip("Docker is not available")
    image = images.build_image("python")
    test = {"test_ok.py": "def test_ok():\n    assert True\n"}
    reply = run_in(image, ["python3", "-m", "pytest", "-q", "-p", "no:cacheprovider"], files=test)
    assert (reply["exit_code"], "1 passed" in reply["stdout"]) == (0, True), reply
    code = (
        "import os, sys; print(os.getuid(), os.readlink('/tmp'), os.readlink('/var/tmp'), "
        "tuple(sys.version_info[:2]), *[(s.st_uid, oct(s.st_mode & 0o7777)) for s in "
        "map(os.stat, ['/opt/redgreen', '/opt/redgreen/runner.py'])])"
    )
    reply = run_in(image, ["python3", "-c", code])
    out = "10001 /sandbox/tmp /sandbox/var-tmp (3, 12) (0, '0o755') (0, '0o644')\n"
    assert reply["stdout"] == out, reply
    fmt = "{{json .Config.User}} {{json .Config.Entrypoint}} {{json .Config.Cmd}}"
    config = subprocess.run(["docker", "image", "inspect", "--format", fmt, image], **CHECK)
    entry = '["/usr/local/bin/python3","-I","-S","/opt/redgreen/runner.py"]'
    assert config.stdout == f'"10001:10001" {entry} null\n'
    find = ["--user", "0:0", "--entrypoint", "find", image, "/", "-xdev", "-type", "f"]
    run = ["docker", "run", "--rm", "--network", "none", "--read-only", "--pull", "never"]
    assert subprocess.run([*run, *find, "-perm", "/6000"], **CHECK).stdout == ""
