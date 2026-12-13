"""Tests for the workspace file handling of redgreen_lm.sandbox.runner."""

import faulthandler
import os
import socket
import tempfile
from collections.abc import Iterator
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import TypeAdapter, ValidationError

from redgreen_lm.common import records
from redgreen_lm.sandbox import runner
from redgreen_lm.sandbox.runner import collect_outputs, split_relative, write_files

# The same cases as the RelativePath tests: the runner must agree with the host exactly.
LONGEST_PATH = "/".join(["x" * 255] * 3 + ["x" * 254, "x"])  # exactly 1024 bytes
GOOD_PATHS = [
    *("a", "a/b.txt", "a..b/.hidden", "ab:c", "\u00e9t\u00e9/x", "A/a", "-x", "a b"),
    *("x" * 255, LONGEST_PATH, "\u00e9" * 127),
]
CONTROLS = (
    "\x00\n\x1f\x7f\x80\x9f\u200e\u200f\u202a\u202e\u2066\u2069\u061c\u200b\u200d\ufeff\u2028\u2029"
)
BAD_PATHS = [
    *("", "/a", "a/", "a//b", ".", "./a", "a/./b", "..", "a/..", "../a", "a\\b", "C:/a", "c:a"),
    *(f"a{c}b" for c in CONTROLS),
    *("x" * 256, "\u00e9" * 128, LONGEST_PATH + "x", "a\ud800", "e\u0301", "\u212b"),
]


def open_fds() -> int:
    return len(os.listdir("/proc/self/fd"))


@pytest.fixture(autouse=True)
def umask() -> Iterator[None]:
    old = os.umask(0o022)
    yield
    os.umask(old)


@pytest.fixture
def ws(tmp_path: Path) -> Iterator[int]:
    before = open_fds()
    fd = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    yield fd
    os.close(fd)
    assert open_fds() == before


@pytest.fixture
def outside(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("outside")
    (path / "secret").write_text("secret")
    (path / "sub").mkdir()
    (path / "sub/secret").write_text("secret")
    return path


@pytest.fixture
def links(tmp_path: Path, outside: Path) -> list[str]:
    """Symlinks to directories inside and outside the workspace, first and in the middle."""
    (tmp_path / "real/sub").mkdir(parents=True)
    (tmp_path / "real/sub/secret").write_text("inside")
    (tmp_path / "d").mkdir()
    for name in ("link", "d/link"):
        (tmp_path / name).symlink_to(outside)
    for name in ("ilink", "d/ilink"):
        (tmp_path / name).symlink_to(tmp_path / "real")
    return ["link/sub", "d/link/sub", "ilink/sub", "d/ilink/sub"]


def tree(path: Path) -> list[str]:
    return sorted(str(p.relative_to(path)) for p in path.rglob("*"))


def collect(ws: int, *outputs: str, max_bytes: int = 16) -> tuple[dict[str, str], list[str]]:
    collected, truncated, missing = collect_outputs(ws, outputs, max_bytes)
    assert not set(truncated) - set(collected)
    return collected, missing


@pytest.mark.parametrize("path", GOOD_PATHS)
def test_split_relative_accepts_good_paths(path: str) -> None:
    assert split_relative(path) == path.split("/")


@pytest.mark.parametrize("path", BAD_PATHS)
def test_split_relative_refuses_bad_paths(path: str) -> None:
    with pytest.raises(ValueError, match="path"):
        split_relative(path)


@pytest.mark.parametrize("path", BAD_PATHS)
def test_write_refuses_bad_paths_before_writing(tmp_path: Path, ws: int, path: str) -> None:
    with pytest.raises(ValueError, match="path"):
        write_files(ws, {"ok.txt": "x", path: "y"}, None)
    with pytest.raises(ValueError, match="path"):
        write_files(ws, {"ok.txt": "x"}, path)
    assert list(tmp_path.iterdir()) == []


def test_split_relative_mirrors_the_host_rules() -> None:
    assert runner.MAX_PATH_BYTES == records.MAX_PATH_BYTES
    assert runner.MAX_SEGMENT_BYTES == records.MAX_SEGMENT_BYTES
    assert runner._CONTROL.pattern == records._CONTROL.pattern
    assert runner._DRIVE.pattern == records._DRIVE.pattern


path_chars = st.sampled_from(["a", "\u00e9", "e", "\u0301", "/", ".", "\\", ":", "C", "\x00"])
long_segments = st.sampled_from(
    ["a", "x" * 254, "x" * 255, "x" * 256, "\u00e9" * 127, "\u00e9" * 128]
)


@settings(max_examples=300, deadline=None)
@given(
    st.one_of(
        st.text(st.one_of(path_chars, st.sampled_from(["\u200b", "\ud800", "\u212b"])), max_size=8),
        st.lists(long_segments, min_size=1, max_size=6).map("/".join),
    )
)
def test_split_relative_agrees_with_relative_path(path: str) -> None:
    try:
        TypeAdapter(records.RelativePath).validate_python(path)
    except ValidationError:
        with pytest.raises(ValueError, match="path"):
            split_relative(path)
    else:
        assert split_relative(path) == path.split("/")


def test_write_nested_files_and_cwd(tmp_path: Path, ws: int) -> None:
    files = {
        "a/b/one.py": "1",
        "a/b/two.py": "2",
        "a/three.py": "3",
        "top.txt": "\u00fcn\u00ef \u2713\n",
    }
    write_files(ws, files, "a/b/run")
    for path, text in files.items():
        assert (tmp_path / path).read_text(encoding="utf-8") == text
        assert (tmp_path / path).stat().st_mode & 0o777 == 0o644
    assert (tmp_path / "a/b/run").is_dir()
    assert (tmp_path / "a").stat().st_mode & 0o777 == 0o755


def test_write_cwd_may_be_an_existing_parent(tmp_path: Path, ws: int) -> None:
    write_files(ws, {"pkg/mod.py": ""}, "pkg")
    assert (tmp_path / "pkg/mod.py").read_text() == ""


def test_write_large_file_completely(tmp_path: Path, ws: int) -> None:
    text = "0123456789" * 200_000
    write_files(ws, {"big.txt": text}, None)
    assert (tmp_path / "big.txt").read_text() == text


def test_write_refuses_encoding_errors_before_writing(tmp_path: Path, ws: int) -> None:
    with pytest.raises(UnicodeEncodeError):
        write_files(ws, {"a.txt": "ok", "b.txt": "\ud800"}, None)
    assert list(tmp_path.iterdir()) == []


def test_write_refuses_symlinked_directories(
    tmp_path: Path, ws: int, outside: Path, links: list[str]
) -> None:
    before = tree(tmp_path), tree(outside)
    for parent in [*links, "link", "d/ilink"]:
        with pytest.raises(NotADirectoryError):
            write_files(ws, {f"{parent}/x.py": "pwned"}, None)
        with pytest.raises(NotADirectoryError):
            write_files(ws, {}, f"{parent}/new")
    assert (tree(tmp_path), tree(outside)) == before


def test_write_into_execute_only_directory(tmp_path: Path, ws: int) -> None:
    (tmp_path / "xo").mkdir(mode=0o311)
    try:
        write_files(ws, {"xo/new.py": "n"}, "xo")
        assert collect(ws, "xo/new.py") == ({"xo/new.py": "n"}, [])
    finally:
        (tmp_path / "xo").chmod(0o755)


def test_write_refuses_symlink_at_final_name(tmp_path: Path, ws: int, outside: Path) -> None:
    (tmp_path / "x.py").symlink_to(outside / "secret")
    (tmp_path / "dangling").symlink_to(outside / "new")
    with pytest.raises(FileExistsError):
        write_files(ws, {"x.py": "pwned"}, None)
    with pytest.raises(FileExistsError):
        write_files(ws, {"dangling": "pwned"}, None)
    assert (outside / "secret").read_text() == "secret"
    assert not (outside / "new").exists()


def test_write_refuses_existing_file(tmp_path: Path, ws: int) -> None:
    (tmp_path / "x.py").write_text("old")
    with pytest.raises(FileExistsError):
        write_files(ws, {"x.py": "new"}, None)
    assert (tmp_path / "x.py").read_text() == "old"


def test_write_refuses_file_where_directory_is_needed(tmp_path: Path, ws: int) -> None:
    (tmp_path / "a").write_text("file")
    with pytest.raises(NotADirectoryError):
        write_files(ws, {"a/x.py": ""}, None)
    with pytest.raises(NotADirectoryError):
        write_files(ws, {}, "a")


def test_collect_regular_files(tmp_path: Path, ws: int) -> None:
    (tmp_path / "d").mkdir()
    (tmp_path / "d/out.txt").write_text("hello")
    (tmp_path / "empty").write_text("")
    (tmp_path / "exact").write_text("x" * 16)
    (tmp_path / "long").write_text("y" * 17)
    (tmp_path / "bad").write_bytes(b"ok\xff")
    collected, truncated, missing = collect_outputs(
        ws, ["d/out.txt", "empty", "exact", "long", "bad"], 16
    )
    assert collected == {
        "d/out.txt": "hello",
        "empty": "",
        "exact": "x" * 16,
        "long": "y" * 16,
        "bad": "ok\ufffd",
    }
    assert truncated == ["long"]
    assert missing == []


def test_collect_refuses_symlinks(tmp_path: Path, ws: int, outside: Path, links: list[str]) -> None:
    (tmp_path / "inside").write_text("in")
    (tmp_path / "to_inside").symlink_to(tmp_path / "inside")
    (tmp_path / "to_outside").symlink_to(outside / "secret")
    paths = ["to_inside", "to_outside", "link/secret", *(f"{p}/secret" for p in links)]
    collected, missing = collect(ws, *paths, "inside", "real/sub/secret")
    assert collected == {"inside": "in", "real/sub/secret": "inside"}
    assert missing == paths


def test_fifos_never_block(tmp_path: Path, ws: int) -> None:
    os.mkfifo(tmp_path / "fifo")
    faulthandler.dump_traceback_later(5, exit=True)
    try:
        assert collect(ws, "fifo", "fifo/x") == ({}, ["fifo", "fifo/x"])
        with pytest.raises(NotADirectoryError):
            write_files(ws, {"fifo/x": ""}, None)
        with pytest.raises(FileExistsError):
            write_files(ws, {"fifo": ""}, None)
    finally:
        faulthandler.cancel_dump_traceback_later()


def test_collect_refuses_special_entries(tmp_path: Path, ws: int) -> None:
    (tmp_path / "dir").mkdir()
    (tmp_path / "file").write_text("f")
    with socket.socket(socket.AF_UNIX) as sock:
        sock.bind(str(tmp_path / "sock"))
        paths = ("sock", "dir", "absent", "dir/absent", "file/below", "../x", "a//b", "")
        assert collect(ws, *paths) == ({}, list(paths))


def test_collect_hard_links(tmp_path: Path, ws: int) -> None:
    (tmp_path / "a").write_text("linked")
    os.link(tmp_path / "a", tmp_path / "b")
    assert collect(ws, "a", "b") == ({"a": "linked", "b": "linked"}, [])


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads any file")
def test_collect_refuses_unreadable(tmp_path: Path, ws: int) -> None:
    (tmp_path / "locked").write_text("x")
    (tmp_path / "locked").chmod(0)
    try:
        assert collect(ws, "locked") == ({}, ["locked"])
    finally:
        (tmp_path / "locked").chmod(0o600)


def test_collect_from_execute_only_directory(tmp_path: Path, ws: int) -> None:
    (tmp_path / "xo/sub").mkdir(parents=True)
    (tmp_path / "xo/sub/out").write_text("out")
    (tmp_path / "xo").chmod(0o311)
    try:
        assert collect(ws, "xo/sub/out") == ({"xo/sub/out": "out"}, [])
    finally:
        (tmp_path / "xo").chmod(0o755)


def test_collect_keeps_the_order_of_outputs(tmp_path: Path, ws: int) -> None:
    for name in ("c", "a", "b"):
        (tmp_path / name).write_text(name * 20)
    collected, truncated, missing = collect_outputs(ws, ["c", "y", "a", "c", "x", "b", "y"], 16)
    assert list(collected) == ["c", "a", "b"]
    assert truncated == ["c", "a", "b"]
    assert missing == ["y", "x"]


segment = st.text(alphabet="abcxyz_.-", min_size=1, max_size=4).filter(
    lambda s: s not in (".", "..")
)


@settings(max_examples=50, deadline=None)
@given(
    st.dictionaries(
        st.lists(segment, min_size=1, max_size=3).map(lambda parts: "/".join(parts)),
        st.text(max_size=40),
        max_size=6,
    )
)
def test_written_files_round_trip(files: dict[str, str]) -> None:
    layout = {
        path: text
        for path, text in files.items()
        if not any(other.startswith(path + "/") for other in files)
    }
    with tempfile.TemporaryDirectory() as root:
        fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
        try:
            write_files(fd, layout, None)
            collected, truncated, missing = collect_outputs(fd, list(layout), 1000)
        finally:
            os.close(fd)
    assert collected == layout
    assert truncated == missing == []
