"""Pytest plugin that writes down the arguments of each call the tests make to a function.

This file is copied into a sandbox job, where this package does not exist. So it uses the standard
library only, and does nothing until pytest starts it with ``-p fuzz_record``.
"""

import ast
import functools
import importlib
import inspect
import json
import sys
from collections.abc import Callable
from pathlib import Path
from types import CodeType
from typing import Any

SETTINGS = "fuzz.json"
"""File with the name of the function, as ``entry_point``."""

OUTPUT = "calls.json"
"""File for the list of the calls, written when pytest ends."""

MAX_CALLS = 100
MAX_CHARS = 5_000


class Recorder:
    """Keeps the different calls of a function as text, each ``([arguments], {keywords})``."""

    def __init__(self, output: Path) -> None:
        """Take the absolute path of the output, as a test may change the working folder."""
        self.output = output
        self.calls: dict[str, None] = {}

    def wrap(self, function: Callable[..., Any]) -> Callable[..., Any]:
        """Return the function with each call written down, but for those it makes to itself.

        A call that it makes to itself in another thread is written down too.
        """
        code = getattr(inspect.unwrap(function), "__code__", None)

        @functools.wraps(function)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            if len(self.calls) < MAX_CALLS and not _runs(code):
                # Before the call, as the function may change its arguments.
                text = literal(([*args], kwargs))
                if text is not None:
                    self.calls.setdefault(text)
            return function(*args, **kwargs)

        return wrapper

    def pytest_unconfigure(self) -> None:
        """Write the calls; a test may have removed the folder."""
        self.output.parent.mkdir(parents=True, exist_ok=True)
        self.output.write_text(json.dumps([*self.calls][:MAX_CALLS]), encoding="utf-8")


def pytest_configure(config: Any) -> None:
    """Wrap the function in ``solution`` before a test file can import it."""
    root = Path.cwd()
    name = json.loads((root / SETTINGS).read_text(encoding="utf-8"))["entry_point"]
    solution = importlib.import_module("solution")
    recorder = Recorder(root / OUTPUT)
    # The wrapper doubles the frames of a recursive function.
    sys.setrecursionlimit(2 * sys.getrecursionlimit())
    setattr(solution, name, recorder.wrap(getattr(solution, name)))
    config.pluginmanager.register(recorder)


def literal(value: object) -> str | None:
    """Return the value as Python source, or None if that is too long or gives another value."""
    try:
        text = repr(value)
        return text if len(text) <= MAX_CHARS and same(ast.literal_eval(text), value) else None
    except BaseException:  # noqa: BLE001 - a repr may raise anything
        return None


def same(one: object, other: object) -> bool:
    """Return whether two literals are equal and have the same types at every level."""
    if type(one) is not type(other):
        return False
    if isinstance(one, dict) and isinstance(other, dict):
        return same([*one.items()], [*other.items()])
    if isinstance(one, set) and isinstance(other, set):
        return same(sorted(one, key=repr), sorted(other, key=repr))
    if isinstance(one, list | tuple) and isinstance(other, list | tuple):
        return len(one) == len(other) and all(map(same, one, other))
    return repr(one) == repr(other)


def _runs(code: CodeType | None) -> bool:
    """Return whether this thread is inside a call of the code, a generator's body included."""
    frame = sys._getframe(1)
    while frame.f_back is not None:
        frame = frame.f_back
        if frame.f_code is code:
            return True
    return False
