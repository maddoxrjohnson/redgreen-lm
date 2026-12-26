"""Script that calls a function on given inputs and writes down what each call does.

This file is copied into a sandbox job, where this package does not exist. So it uses the standard
library only. Each call runs in a forked process of its own: global state, a crash,
``os._exit``, a hang in C code or a bare ``except`` cannot reach the next input. This process reads
all it needs before the first call and writes once after the last, so a function that deletes files
cannot take them away. After each call it ends all processes that the call has left.
"""

import ast
import collections
import contextlib
import ctypes
import dis
import functools
import hashlib
import importlib
import io
import itertools
import json
import os
import re
import resource
import select
import shutil
import signal
import sys
import threading
import time
import types
from collections.abc import Callable, ItemsView, Iterator, KeysView, Sequence, ValuesView
from pathlib import Path
from typing import Any

SETTINGS = "fuzz.json"
"""File with the ``entry_point``, the ``inputs``, the ``seconds`` per input and ``max_slow``."""

OUTPUT = "outcomes.json"
"""File for the list of the outcomes, in the order of the inputs."""

FOLDER = "work"
"""Working folder of the calls, emptied before each one."""

MEMORY_BYTES = 768 * 1_048_576
"""Memory of each call. A larger job limit makes it a ``MemoryError``, not a kill.

Address space that is only reserved does not count, as each thread reserves far more than it uses.
"""

STACK_BYTES = 8 * 1_048_576
"""Stack of each thread, all of which counts as memory. The default differs between machines."""

TOOL_ID = 3
"""Id for noting the lines of a call. It is none of those that Python names, such as coverage's."""

WRITING = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
"""Flags of an ``open`` that can change a file."""

EFFECTS = re.compile(
    r"os\.(ch(dir|mod|own)|link|mkdir|remove|removexattr|rename|rmdir|setxattr|symlink|truncate|utime"
    r"|putenv|unsetenv|kill|killpg|exec|fork|forkpty|posix_spawn|system)"
    r"|pty\.spawn|subprocess\.Popen|sqlite3\.connect|socket\..*"
)
"""Audit events of what an outcome does not show, besides ``open``. ``shutil`` causes these too."""

MAX_ITEMS = 1_000
"""Most items that are read of an iterator."""

MAX_TEXT = 1_000
"""Longest text that is kept whole, so that the outcomes of a job fit into one output file."""

MAX_LINE = 1_048_576
"""Most bytes that are read of one outcome, far more than one can have."""

ENDING_S = 5.0
"""Most seconds for ending what a call has left, as it may start processes faster than they end."""

ADDRESS = re.compile(r"(at|@) 0x")
"""What an address in a ``repr`` looks like."""

PR_SET_CHILD_SUBREAPER = 36
"""Option of ``prctl`` that makes this process the parent of its orphaned descendants."""


def main() -> None:
    """Do what the settings in the working folder say."""
    root = Path.cwd()
    settings = json.loads((root / SETTINGS).read_text(encoding="utf-8"))
    function = getattr(importlib.import_module("solution"), settings["entry_point"])
    found = run(
        function, settings["inputs"], settings["seconds"], settings["max_slow"], root / FOLDER
    )
    (root / OUTPUT).write_text(json.dumps(found, ensure_ascii=False), encoding="utf-8")


def run(
    function: Callable[..., Any],
    inputs: Sequence[str],
    seconds: float,
    max_slow: int,
    folder: Path,
) -> list[dict[str, Any]]:
    """Return the outcome of each input, up to the one that is the last slow one allowed.

    Only for a process that does nothing else: it kills every child of this process, whoever started
    it, and stays the parent of all orphans from then on.
    """
    ctypes.CDLL(None).prctl(PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0)
    _end_children()  # such as those of the module, which the first call only would see
    found: list[dict[str, Any]] = []
    slow = 0
    for text in inputs:
        _make_empty(folder)
        found.append(_forked(function, text, seconds, folder))
        slow += found[-1]["kind"] == "timeout"
        if slow >= max_slow:
            break
    _remove(folder)  # it may have filled the disk
    return found


class _Printed(io.BytesIO):
    """Keeps what was printed also when the function closes or rewraps its output."""

    def close(self) -> None:
        """Do nothing."""


class _Errors(_Printed):
    """Stands in for standard error. Its descriptor is still the real one."""

    def fileno(self) -> int:
        """Return the descriptor of standard error."""
        return 2


def outcome(function: Callable[..., Any], text: str) -> dict[str, Any]:
    """Call the function in this process and return what happened.

    Its lines are those of the function's module that ran, also while an iterator was read. What ran
    when the module was imported is not among them. ``hidden`` says that the call did something that
    the rest does not show, such as writing a file. To note all this can take a level of recursion,
    so a function that catches ``RecursionError`` may get one level less deep.
    """
    args, kwargs = ast.literal_eval(text)
    before = describe([args, kwargs])
    printed = _Printed()
    stdout = io.TextIOWrapper(printed, "utf-8", "backslashreplace", newline="", write_through=True)
    errors = _Errors()
    stderr = io.TextIOWrapper(errors, "utf-8", "backslashreplace", newline="", write_through=True)
    value, error, source = None, None, None
    items: list[str] | None = None
    read: list[Any] = []
    lines = _note_lines(_file_of(function))
    effects: set[str] = set()
    _add_hook()
    _noting.append(effects)
    try:
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            value = function(*args, **kwargs)
            if isinstance(value, Iterator) and not isinstance(value, io.IOBase):
                items = []
                for item in itertools.islice(value, MAX_ITEMS):
                    read.append(item)
                    try:  # at once, as the next step may change the item
                        items.append(describe(item))
                    except BaseException:  # noqa: BLE001 - a repr may raise anything
                        return _row("unclear")
    except BaseException as raised:  # noqa: BLE001 - whatever is raised is the outcome
        error = raised
    finally:
        _noting.clear()
        _stop_noting()
    kind = "returned" if error is None else "raised"
    try:
        said = "" if items is None else f"{_type_name(type(value))}[{', '.join(items)}]"
        if items and (later := [*map(describe, read)]) != items:
            said += f" then [{', '.join(later)}]"
        if error is not None:
            said = _describe_error(error, function) + (said and f" after {said}")
        elif items is None:
            said = describe(value)
            source = _source(value, said)
        after = describe([args, kwargs])
        shown = printed.getvalue().decode("utf-8", "backslashreplace")
        if ADDRESS.search(shown):
            raise ValueError("an address was printed")
    except BaseException:  # noqa: BLE001 - a repr may raise anything
        return _row("unclear")
    changed = None if after == before else _cut(after)
    # A repr in angle brackets is Python's way to show an object of which it does not show all.
    partly = len(read) == MAX_ITEMS or ":<" in said + after
    hidden = bool(effects or errors.getvalue() or partly)
    return _row(kind, _cut(said), source, changed, _cut(shown), sorted(lines), hidden)


_noting: list[set[str]] = []
"""The set for the effects of the call that runs now, or nothing."""


@functools.cache  # as a hook cannot be removed
def _add_hook() -> None:
    """Have ``_audit`` called for each audit event of this process."""
    sys.addaudithook(_audit)


def _audit(event: str, args: tuple[Any, ...]) -> None:
    """Note an event of the call that runs now. An error here would stop what the call does."""
    for effects in _noting:
        flags = [arg for arg in args[2:3] if type(arg) is int] if event == "open" else []
        if EFFECTS.fullmatch(event) or any(one & WRITING for one in flags):
            effects.add(event)


def _note_lines(path: str | None) -> set[int]:
    """Return a set that gets each line of the file that runs from now on, in any thread."""
    seen: set[int] = set()

    def note(code: types.CodeType, line: int) -> object:
        if code.co_filename == path:
            seen.add(line)
        return sys.monitoring.DISABLE  # for this line only, as once is enough

    sys.monitoring.use_tool_id(TOOL_ID, "lines")
    sys.monitoring.restart_events()  # for the lines that an earlier call has run
    sys.monitoring.register_callback(TOOL_ID, sys.monitoring.events.LINE, note)
    sys.monitoring.set_events(TOOL_ID, sys.monitoring.events.LINE)
    return seen


def _stop_noting() -> None:
    """Undo ``_note_lines``. To free the id does not stop the events."""
    sys.monitoring.set_events(TOOL_ID, sys.monitoring.events.NO_EVENTS)
    sys.monitoring.register_callback(TOOL_ID, sys.monitoring.events.LINE, None)
    sys.monitoring.free_tool_id(TOOL_ID)


def describe(value: object) -> str:
    """Return text that is the same only for equal values with the same types at every level.

    Sets are sorted, and the order of a dict is kept.

    Raises:
        ValueError: if the text would have an address in it, which is another one in each run, or
            would not show all of the value. A ``repr`` may raise anything else.
    """
    kind = _type_name(type(value))
    if isinstance(value, collections.defaultdict):
        factory = value.default_factory
        kind += f"({getattr(factory, '__qualname__', type(factory).__qualname__)})"
    if isinstance(value, dict):
        return f"{kind}{{{', '.join(f'{describe(k)}: {describe(v)}' for k, v in value.items())}}}"
    if isinstance(value, set | frozenset):
        return f"{kind}{{{', '.join(sorted(map(describe, value)))}}}"
    if isinstance(value, list | tuple | KeysView | ValuesView | ItemsView):
        return f"{kind}[{', '.join(map(describe, value))}]"
    if isinstance(value, collections.deque):
        return f"{kind}({value.maxlen})[{', '.join(map(describe, value))}]"
    if isinstance(value, io.StringIO | io.BytesIO):
        return f"{kind}({value.tell()}):{value.getvalue()!r}"
    if isinstance(value, re.Pattern):  # its repr cuts a long pattern
        return f"{kind}({value.flags}):{value.pattern!r}"
    if isinstance(value, io.IOBase | re.Match):
        raise ValueError("the repr does not show all of the value")
    if type(value) is int:  # hex has no limit on the number of digits
        return f"{kind}:{value if value.bit_length() < 10_000 else hex(value)}"
    text = repr(value)
    if type(value) not in (str, bytes) and ADDRESS.search(text):
        raise ValueError("the repr has an address")
    return f"{kind}:{text}"


def _describe_error(error: BaseException, function: Callable[..., Any]) -> str:
    """Return the type of the exception, and its arguments if the function's module raised it.

    The arguments are left out if a library or the interpreter raised it, as ``<`` and ``<=`` have
    another message for the same bad values, and if they show an address. ``sys.exit`` counts as
    raised by the module. Other attributes of the exception are not seen.
    """
    name, trace = _type_name(type(error)), error.__traceback__
    while trace is not None and trace.tb_next is not None:
        trace = trace.tb_next
    if type(error) is not SystemExit:
        if trace is None or trace.tb_frame.f_code.co_filename != _file_of(function):
            return name
        if dis.opname[trace.tb_frame.f_code.co_code[trace.tb_lasti]] != "RAISE_VARARGS":
            return name
    said = ", ".join(map(describe, error.args))
    return name if ADDRESS.search(said) else f"{name}({said})"


def _file_of(function: Callable[..., Any]) -> str | None:
    """Return the file of ``solution``, or else that of the function's module if it has one.

    A function that a library has wrapped may be of a module of that library.
    """
    module = sys.modules.get("solution") or sys.modules.get(getattr(function, "__module__", ""))
    return getattr(module, "__file__", None)


def _type_name(kind: type) -> str:
    """Return the name of a type, with its module unless it is a built-in one."""
    name = kind.__qualname__
    return name if kind.__module__ == "builtins" else f"{kind.__module__}.{name}"


def _source(value: object, said: str) -> str | None:
    """Return the value as Python source, or None if it is long or not a literal."""
    try:
        text = repr(value)
        whole = len(text) <= MAX_TEXT and describe(ast.literal_eval(text)) == said
    except Exception:  # noqa: BLE001 - a repr may raise anything
        return None
    return text if whole else None


def _cut(text: str) -> str:
    """Return the text, or its start and a hash of all of it, as text that has a UTF-8 form."""
    data = text.encode("utf-8", "backslashreplace")
    text = data.decode("utf-8")
    if len(text) <= MAX_TEXT:
        return text
    return f"{text[:MAX_TEXT]}... {len(text)} characters, sha256 {hashlib.sha256(data).hexdigest()}"


def _row(
    kind: str,
    text: str = "",
    source: str | None = None,
    changed: str | None = None,
    printed: str = "",
    lines: Sequence[int] = (),
    hidden: bool = False,
) -> dict[str, Any]:
    """Return an outcome: what happened, the texts that describe it, and what else was noted."""
    return {
        "kind": kind, "text": text, "source": source, "changed": changed, "printed": printed,
        "lines": [*lines], "hidden": hidden,
    }  # fmt: skip


def _forked(
    function: Callable[..., Any], text: str, seconds: float, folder: Path
) -> dict[str, Any]:
    """Return the outcome of one input, and leave no process behind."""
    reader, writer = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.close(reader)
        _child(writer, function, text, folder)
    os.close(writer)
    try:
        line = _read_line(reader, time.monotonic() + seconds)
    finally:
        os.close(reader)
        _end_children()
    if line is None:
        return _row("timeout")
    try:
        found: dict[str, Any] = json.loads(line)
    except ValueError:
        return _row("crashed")
    return found


def _end_children() -> None:
    """Kill and reap the children of this process until there are none.

    The children of a killed one become children of this process, so they are next.
    """
    deadline = time.monotonic() + ENDING_S
    while time.monotonic() < deadline:
        for name in filter(str.isdigit, os.listdir("/proc")):
            with contextlib.suppress(OSError):  # it has ended
                stat = Path("/proc", name, "stat").read_bytes()
                if int(stat.rpartition(b")")[2].split()[1]) == os.getpid():
                    for kill in (os.killpg, os.kill):  # it may lead a group, or not
                        with contextlib.suppress(OSError):
                            kill(int(name), signal.SIGKILL)
        try:
            while os.waitpid(-1, os.WNOHANG)[0]:
                pass
        except ChildProcessError:
            return
        time.sleep(0.001)


def _child(writer: int, function: Callable[..., Any], text: str, folder: Path) -> None:
    """Write the outcome as one line and end this process, whatever happens.

    A process that the function forks may come back here too. It ends and writes nothing.
    """
    try:
        pid = os.getpid()
        os.setsid()
        null = os.open(os.devnull, os.O_RDWR)
        for stream in range(3):
            os.dup2(null, stream)
        resource.setrlimit(resource.RLIMIT_DATA, (MEMORY_BYTES, MEMORY_BYTES))
        threading.stack_size(STACK_BYTES)
        os.chdir(folder)
        line = json.dumps(outcome(function, text)).encode() + b"\n"
        while line and os.getpid() == pid:
            line = line[os.write(writer, line) :]
    finally:
        os._exit(0)


def _read_line(reader: int, deadline: float) -> bytes | None:
    """Return the line, None if it is not there in time, or nothing if the writer has ended.

    It does not wait for the end of the pipe, which a process that the function started may hold.
    """
    data = b""
    while not data.endswith(b"\n"):
        if not select.select([reader], [], [], max(deadline - time.monotonic(), 0))[0]:
            return None
        chunk = os.read(reader, 65_536)
        data += chunk
        if not chunk or len(data) > MAX_LINE:
            return b""
    return data


def _make_empty(folder: Path) -> None:
    """Make the folder empty, as far as that works; the call crashes if there is none."""
    _remove(folder)
    with contextlib.suppress(OSError):
        folder.mkdir(parents=True, exist_ok=True)


def _remove(folder: Path) -> None:
    """Move the folder away, which needs no rights on it, and remove what can be removed."""
    aside = folder.with_name(f"{folder.name}-{time.monotonic_ns()}")
    with contextlib.suppress(OSError):
        folder.rename(aside)
        if aside.is_symlink() or not aside.is_dir():
            aside.unlink()
            return
        aside.chmod(0o700)
        for parent, names, _ in aside.walk():  # links are not among the names
            for name in names:
                (parent / name).chmod(0o700)
    with contextlib.suppress(OSError, RecursionError):  # such as a very deep folder
        shutil.rmtree(aside, ignore_errors=True)


if __name__ == "__main__":
    main()
