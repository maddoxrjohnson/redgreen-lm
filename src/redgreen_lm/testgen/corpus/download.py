"""Download dataset files that are pinned by URL and SHA-256."""

import hashlib
import http.client
import os
import urllib.request
import uuid
from dataclasses import dataclass
from pathlib import Path

from redgreen_lm.common.hashing import file_sha256, is_content_id

MAX_BYTES = 256 * 1024 * 1024
"""Largest file that is downloaded."""

TIMEOUT_S = 60
"""Seconds to wait for the server to connect or to send more data."""


@dataclass(frozen=True)
class PinnedFile:
    """A file on the web whose exact content is known.

    Attributes:
        url: An ``https`` address that names a fixed revision.
        sha256: Content id of the file's bytes, as ``file_sha256`` returns it.

    Raises:
        ValueError: if the address is not ``https`` or ``sha256`` is not a content id.
    """

    url: str
    sha256: str

    def __post_init__(self) -> None:
        """Check the address and the hash."""
        if not self.url.startswith("https://"):
            raise ValueError(f"{self.url!r} is not an https address")
        if not is_content_id(self.sha256):
            raise ValueError(f"{self.sha256!r} is not a content id")

    def fetch(self, path: Path | str) -> Path:
        """Return path once it holds the file, downloading the file if path does not exist.

        Whatever is at path to begin with is checked, never replaced. Missing parent directories
        are created. A download is written only once its hash is right: first to a temporary file
        in the same directory, which is then moved into place.

        Raises:
            ValueError: if the file at path or the download is not the pinned file; a download
                that was cut short can end this way too.
            OSError: if the download fails or path cannot be read or written.
        """
        target = Path(path)
        if os.path.lexists(target):  # also true for a symlink to a missing file
            if (found := file_sha256(target)) != self.sha256:
                raise ValueError(f"{target} is not {self.url}: got {found}, not {self.sha256}")
            return target
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            with urllib.request.urlopen(self.url, timeout=TIMEOUT_S) as response:
                data = response.read(MAX_BYTES + 1)
        except http.client.HTTPException as error:  # not an OSError, unlike urllib's own errors
            raise OSError(f"downloading {self.url} failed: {error!r}") from error
        if len(data) > MAX_BYTES:
            raise ValueError(f"{self.url} is larger than {MAX_BYTES} bytes")
        if (found := "sha256:" + hashlib.sha256(data).hexdigest()) != self.sha256:
            raise ValueError(
                f"{self.url} gave {len(data)} bytes that are not the pinned file: "
                f"got {found}, not {self.sha256}"
            )
        temp = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
        try:
            temp.write_bytes(data)
            os.replace(temp, target)
        finally:
            temp.unlink(missing_ok=True)
        return target
