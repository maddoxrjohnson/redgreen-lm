"""Basic checks on the installed redgreen_lm package."""

import re
from importlib.metadata import version
from pathlib import Path

import redgreen_lm


def test_version_matches_metadata() -> None:
    assert re.fullmatch(r"\d+\.\d+\.\d+\S*", redgreen_lm.__version__)
    assert redgreen_lm.__version__ == version("redgreen-lm")


def test_package_is_typed() -> None:
    assert (Path(redgreen_lm.__file__).parent / "py.typed").is_file()
