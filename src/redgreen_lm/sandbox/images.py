"""Build the sandbox images from their folders in this package.

Each image is built from a fresh build context that holds exactly the files of its folder
and a copy of the runner, so nothing else of the source tree reaches the Docker daemon. It is
tagged by a hash of that context; an image with the tag already present is not built again.
"""

import hashlib
import os
import re
import stat
import subprocess
import tempfile
from collections.abc import Callable, Mapping
from pathlib import Path
from types import MappingProxyType

FOLDERS: Mapping[str, Path] = MappingProxyType({"python": Path(__file__).parent / "images/python"})
"""The build folder of each short image name."""
RUNNER = Path(__file__).with_name("runner.py")
INSPECT_TIMEOUT_S = 60.0
BUILD_TIMEOUT_S = 1800.0
MAX_FILE_BYTES = 1_048_576
"""The largest file a build context may hold."""
_ID = re.compile(r"sha256:[0-9a-f]{64}")
_READ_FLAGS = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_NOCTTY | os.O_CLOEXEC
_DIR_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC

Run = Callable[[list[str], float], subprocess.CompletedProcess[str]]
"""Runs an argv with a timeout in seconds and returns its exit code and output."""


class ImageError(Exception):
    """An image could not be built or its id could not be read."""


def _run(argv: list[str], timeout: float) -> subprocess.CompletedProcess[str]:
    """Run ``argv`` without a shell or stdin, capturing its output as text."""
    return subprocess.run(
        argv, stdin=subprocess.DEVNULL, capture_output=True, timeout=timeout, errors="replace"
    )


def _read_file(dir_fd: int | None, path: str | Path) -> bytes:
    """Return the bytes of a regular file that is not a symlink, at most ``MAX_FILE_BYTES``."""
    fd = os.open(path, _READ_FLAGS, dir_fd=dir_fd)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ImageError(f"{path} is not a regular file")
        data = os.read(fd, MAX_FILE_BYTES + 1)
        while len(data) <= MAX_FILE_BYTES and (chunk := os.read(fd, MAX_FILE_BYTES + 1)):
            data += chunk
    finally:
        os.close(fd)
    if len(data) > MAX_FILE_BYTES:
        raise ImageError(f"{path} is larger than {MAX_FILE_BYTES} bytes")
    return data


def context_files(folder: Path) -> dict[str, bytes]:
    """Return the files of the build context: each regular file of ``folder`` and the runner.

    Raises:
        ImageError: if ``folder`` holds anything but regular files (a symlink, a folder, a
            FIFO or a device), a file named ``runner.py`` or a name that is not printable
            ASCII, or a file cannot be read.
    """
    try:
        dir_fd = os.open(folder, _DIR_FLAGS)
        try:
            files = {}
            for entry in sorted(os.listdir(dir_fd)):
                if entry == RUNNER.name or not (entry.isascii() and entry.isprintable()):
                    raise ImageError(f"{folder} must not hold a file named {entry!r}")
                files[entry] = _read_file(dir_fd, entry)
        finally:
            os.close(dir_fd)
        files[RUNNER.name] = _read_file(None, RUNNER)
    except OSError as exc:
        raise ImageError(f"cannot read the build context: {exc}") from exc
    return files


def content_hash(files: Mapping[str, bytes]) -> str:
    """Return a hash of every path and its bytes, each length-prefixed, in path order."""
    digest = hashlib.sha256(b"redgreen-sandbox-context-v1\0")
    for path in sorted(files):
        for part in (path.encode("utf-8"), files[path]):
            digest.update(len(part).to_bytes(8, "big") + part)
    return digest.hexdigest()


def _checked_id(text: str, what: str) -> str:
    """Return ``text`` if it is exactly an image id."""
    if not _ID.fullmatch(text):
        raise ImageError(f"{what} gave no valid image id: {text[:100]!r}")
    return text


def _call(run: Run, argv: list[str], timeout: float) -> subprocess.CompletedProcess[str]:
    """Run a docker command, turning a failure to run it into ``ImageError``."""
    try:
        return run(argv, timeout)
    except (OSError, subprocess.SubprocessError) as exc:
        raise ImageError(f"{argv[0]} {argv[1]} failed: {exc}") from exc


def build_image(name: str, *, run: Run = _run) -> str:
    """Build the image ``name`` unless its tag is present, and return its local image id.

    The tag is ``redgreen-sandbox-<name>:<content hash>``. A failing ``docker image inspect``
    is taken as a missing tag; if Docker itself is failing, the build then fails too.

    Raises:
        ValueError: if ``name`` is not a known image.
        ImageError: if the context cannot be read, Docker cannot be run or fails, or it gives
            no valid image id.
    """
    if name not in FOLDERS:
        raise ValueError(f"unknown sandbox image {name!r}")
    files = context_files(FOLDERS[name])
    tag = f"redgreen-sandbox-{name}:{content_hash(files)}"
    inspect = ["docker", "image", "inspect", "--format", "{{.Id}}", tag]
    found = _call(run, inspect, INSPECT_TIMEOUT_S)
    if found.returncode == 0:
        return _checked_id(found.stdout.removesuffix("\n"), "docker image inspect")
    try:
        with tempfile.TemporaryDirectory(prefix="redgreen-image-") as temp:
            context, iidfile = Path(temp, "context"), Path(temp, "iid")
            context.mkdir()
            for path, data in files.items():
                with open(context / path, "xb") as file:
                    file.write(data)
            argv = ["docker", "build", "--iidfile", str(iidfile), "--tag", tag, str(context)]
            built = _call(run, argv, BUILD_TIMEOUT_S)
            if built.returncode != 0:
                raise ImageError(f"docker build failed: {built.stderr[-2000:]}")
            image_id = _read_file(None, iidfile)
    except OSError as exc:
        raise ImageError(f"cannot build {tag}: {exc}") from exc
    return _checked_id(image_id.decode("ascii", errors="replace"), "docker build")
