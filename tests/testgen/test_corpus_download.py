"""Downloads of pinned dataset files; no test uses the network."""

import http.client
import io
import os
import urllib.request
from pathlib import Path

import pytest

from redgreen_lm.common.hashing import file_sha256
from redgreen_lm.testgen.corpus import download
from redgreen_lm.testgen.corpus.download import PinnedFile

DATA = b'{"task_id": 1}\n'
SHA256 = "sha256:" + 64 * "0"
URL = "https://example.com/data.jsonl"


@pytest.fixture
def pinned(tmp_path: Path) -> PinnedFile:
    """The pinned form of DATA."""
    (tmp_path / "original").write_bytes(DATA)
    return PinnedFile(URL, file_sha256(tmp_path / "original"))


@pytest.fixture
def requests(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, float]]:
    """Serves DATA for every address and records the address and timeout of each request."""
    seen: list[tuple[str, float]] = []

    def urlopen(url: str, timeout: float) -> io.BytesIO:
        seen.append((url, timeout))
        return io.BytesIO(DATA)

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    return seen


def test_missing_file_is_downloaded_once(
    tmp_path: Path, pinned: PinnedFile, requests: list[tuple[str, float]]
) -> None:
    directory = tmp_path / "data"
    directory.mkdir()
    target = directory / "data.jsonl"
    assert pinned.fetch(str(target)) == target
    assert target.read_bytes() == DATA
    assert pinned.fetch(target) == target
    assert requests == [(URL, download.TIMEOUT_S)]
    assert os.listdir(directory) == ["data.jsonl"]


def test_missing_directories_are_created(
    tmp_path: Path, pinned: PinnedFile, requests: list[tuple[str, float]]
) -> None:
    assert pinned.fetch(tmp_path / "a" / "b" / "data.jsonl").read_bytes() == DATA
    assert len(requests) == 1


def test_symlink_to_a_missing_file_is_kept(
    tmp_path: Path, pinned: PinnedFile, requests: list[tuple[str, float]]
) -> None:
    link = tmp_path / "data.jsonl"
    link.symlink_to(tmp_path / "missing")
    with pytest.raises(FileNotFoundError):
        pinned.fetch(link)
    assert link.is_symlink()
    assert requests == []


@pytest.mark.parametrize(
    ("error", "opening"),
    [(http.client.IncompleteRead(b"{", 14), False), (http.client.BadStatusLine("?"), True)],
)
def test_broken_response_is_an_os_error(
    tmp_path: Path,
    pinned: PinnedFile,
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
    opening: bool,
) -> None:
    class Response(io.BytesIO):
        def read(self, size: int | None = -1) -> bytes:
            raise error

    def urlopen(url: str, timeout: float) -> Response:
        if opening:
            raise error
        return Response()

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    with pytest.raises(OSError, match=f"downloading {URL} failed: {type(error).__name__}"):
        pinned.fetch(tmp_path / "data.jsonl")
    assert os.listdir(tmp_path) == ["original"]


def test_other_file_at_path_is_refused_and_kept(
    tmp_path: Path, pinned: PinnedFile, requests: list[tuple[str, float]]
) -> None:
    target = tmp_path / "data.jsonl"
    target.write_bytes(b"mine")
    with pytest.raises(ValueError, match=f"is not {URL}: got sha256:"):
        pinned.fetch(target)
    assert target.read_bytes() == b"mine"
    assert requests == []


def test_changed_download_is_refused(tmp_path: Path, requests: list[tuple[str, float]]) -> None:
    with pytest.raises(ValueError, match="gave 15 bytes that are not the pinned file"):
        PinnedFile(URL, SHA256).fetch(tmp_path / "data.jsonl")
    assert os.listdir(tmp_path) == []
    assert len(requests) == 1


def test_largest_size_is_allowed_and_one_more_byte_refused(
    tmp_path: Path,
    pinned: PinnedFile,
    requests: list[tuple[str, float]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(download, "MAX_BYTES", len(DATA) - 1)
    with pytest.raises(ValueError, match="is larger than 14 bytes"):
        pinned.fetch(tmp_path / "data.jsonl")
    monkeypatch.setattr(download, "MAX_BYTES", len(DATA))
    assert pinned.fetch(tmp_path / "data.jsonl").read_bytes() == DATA
    assert len(requests) == 2


def test_no_more_than_the_largest_size_is_read(
    tmp_path: Path, pinned: PinnedFile, monkeypatch: pytest.MonkeyPatch
) -> None:
    sizes: list[int | None] = []

    class Response(io.BytesIO):
        def read(self, size: int | None = -1) -> bytes:
            sizes.append(size)
            return super().read(size)

    monkeypatch.setattr(urllib.request, "urlopen", lambda url, timeout: Response(DATA))
    pinned.fetch(tmp_path / "data.jsonl")
    assert sizes == [download.MAX_BYTES + 1]


def test_failed_write_leaves_nothing_behind(
    tmp_path: Path,
    pinned: PinnedFile,
    requests: list[tuple[str, float]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def write_bytes(path: Path, data: bytes) -> int:
        with path.open("wb") as handle:
            handle.write(data[:3])
        raise OSError("disk full")

    monkeypatch.setattr(Path, "write_bytes", write_bytes)
    with pytest.raises(OSError, match="disk full"):
        pinned.fetch(tmp_path / "data.jsonl")
    assert os.listdir(tmp_path) == ["original"]
    assert len(requests) == 1


def test_failed_move_leaves_nothing_behind(
    tmp_path: Path,
    pinned: PinnedFile,
    requests: list[tuple[str, float]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def replace(source: Path, target: Path) -> None:
        assert source.parent == target.parent  # a move between filesystems would fail
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", replace)
    with pytest.raises(OSError, match="disk full"):
        pinned.fetch(tmp_path / "data.jsonl")
    assert os.listdir(tmp_path) == ["original"]
    assert len(requests) == 1


@pytest.mark.parametrize(
    ("url", "sha256", "message"),
    [
        ("http://example.com/data.jsonl", SHA256, "not an https address"),
        ("file:///data.jsonl", SHA256, "not an https address"),
        ("httpsx://example.com/data.jsonl", SHA256, "not an https address"),
        (URL, SHA256.removeprefix("sha256:"), "not a content id"),
    ],
)
def test_bad_pin_is_refused(url: str, sha256: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        PinnedFile(url, sha256)
