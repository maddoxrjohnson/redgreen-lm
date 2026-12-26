"""The two scripts that run inside the sandbox job, here on code of the tests only."""

import collections
import functools
import hashlib
import importlib
import io
import json
import re
import shutil
import subprocess
import sys
import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from redgreen_lm.testgen import fuzz_record, fuzz_replay
from redgreen_lm.testgen.fuzz_record import MAX_CALLS, Recorder, literal
from redgreen_lm.testgen.fuzz_replay import MAX_TEXT, TOOL_ID, describe, outcome

QUICK_S = 30.0
"""Seconds for a call that ends by itself, far more than it needs on a busy machine."""


class Number(int):
    pass


class Text(str):
    __slots__ = ()


class Broken:
    def __repr__(self) -> str:
        raise KeyboardInterrupt


@pytest.mark.parametrize(
    "value", [1, True, -0.0, "é\n", b"a", None, [1, (2.0,), {"a": {1, 2}}], set(), {(1, 2): [3]}]
)
def test_a_literal_is_written_as_it_is(value: object) -> None:
    assert literal(value) == repr(value)


@pytest.mark.parametrize(
    "value", [Number(1), [Text("a")], {Number(1)}, {"a": Number(1)}, float("inf"), [float("nan")],
              frozenset({1}), collections.OrderedDict(a=1), object(), Broken(), "a" * 5_000,
              pytest.param(10**5_000, id="huge")]
)  # fmt: skip
def test_what_is_no_literal_is_refused(value: object) -> None:
    assert literal(value) is None


def test_calls_are_written_before_the_function_changes_them(tmp_path: Path) -> None:
    recorder = Recorder(tmp_path / "gone" / "calls.json")

    def clear(items: list[int], again: bool = True) -> None:
        items.clear()
        if again:
            wrapped([9], again=False)  # as a function calls itself by its global name

    def count(n: int) -> Iterator[int]:
        yield n
        if n:
            yield from counted(n - 1)

    wrapped, counted = recorder.wrap(clear), recorder.wrap(count)
    wrapped([1, 2])
    thread = threading.Thread(target=wrapped, args=([3],))
    thread.start()
    thread.join()
    assert [*counted(3)] == [3, 2, 1, 0]
    for n in [*range(200), 0]:
        wrapped([n])
    recorder.pytest_unconfigure()
    calls = json.loads(recorder.output.read_text())
    assert calls[:4] == ["([[1, 2]], {})", "([[3]], {})", "([3], {})", "([[0]], {})"]
    assert len(calls) == MAX_CALLS


def test_only_outer_calls_are_recorded(tmp_path: Path) -> None:
    recorder = Recorder(tmp_path / "calls.json")

    @functools.cache
    def cached(n: int) -> int:
        return wrapped(n - 1) if n else 0

    def direct(n: int) -> int:
        return between(n) if n > 10 else 0

    def between(n: int) -> int:
        return int(other(n - 1))

    wrapped, other = recorder.wrap(cached), recorder.wrap(direct)
    assert wrapped(2) + other(12) == 0
    assert [*recorder.calls] == ["([2], {})", "([12], {})"]


def script(
    tmp_path: Path, module: Any, *argv: str, **settings: Any
) -> subprocess.CompletedProcess[bytes]:
    """Run one of the scripts in a folder, as a job does."""
    shutil.copy(module.__file__, tmp_path)
    (tmp_path / "fuzz.json").write_text(json.dumps({"entry_point": "f", **settings}))
    return subprocess.run(
        [sys.executable, *argv], cwd=tmp_path, check=True, capture_output=True, input=b"typed",
        start_new_session=True,  # as one case kills its process group
    )  # fmt: skip


def test_the_plugin_records_what_the_tests_import(tmp_path: Path) -> None:
    (tmp_path / "solution.py").write_text("def f(n):\n    return f(n - 1) if n else 0\n")
    (tmp_path / "test_solution.py").write_text(
        "import os\nfrom solution import f\ndef test_f():\n    os.chdir('/')\n    f(800)\n"
    )
    script(tmp_path, fuzz_record, "-m", "pytest", "-p", "fuzz_record")
    assert json.loads((tmp_path / "calls.json").read_text()) == ["([800], {})"]


def test_the_script_replays_the_inputs(tmp_path: Path) -> None:
    code = "import os\nprint('loud')\ndef f(n):\n    print(os.listdir())\n    return n + 1\n"
    (tmp_path / "solution.py").write_text(code)
    script(tmp_path, fuzz_replay, "fuzz_replay.py", inputs=["([1], {})", "(['a'], {})"],
           seconds=QUICK_S, max_slow=1)  # fmt: skip
    empty = {"changed": None, "printed": "[]\n", "lines": [4, 5], "hidden": False}
    assert json.loads((tmp_path / "outcomes.json").read_text()) == [
        {"kind": "returned", "text": "int:2", "source": "2", **empty},
        {"kind": "raised", "text": "TypeError", "source": None, **empty},
    ]


def test_descriptions_show_types_at_every_level() -> None:
    moved = io.StringIO("a")
    moved.read()
    values = [
        1, True, 1.0, "1", [1], (1,), {1}, frozenset({1}), Number(1), [True], {1: 1}, {1: True},
        {1: 1, 2: 2}, {2: 2, 1: 1}, collections.Counter([1]), 0.0, -0.0, [[1], 2], [[1, 2]],
        10**9_999, 10**9_999 + 1, int, collections.deque([1]), collections.deque([1], 2),
        (Number(1),), {1: 1}.keys(), {1: 1}.values(), {1: 1}.items(), collections.defaultdict(int),
        collections.defaultdict(list), collections.defaultdict(), io.StringIO("a"),
        io.StringIO("b"), io.BytesIO(b"a"), re.compile("a" * 300), re.compile("a" * 301),
        re.compile("a" * 300, re.IGNORECASE), moved,
    ]  # fmt: skip
    assert len({describe(value) for value in values}) == len(values)
    letters = ", ".join(f"str:'{letter}'" for letter in "abcdefgh")
    for value, text in [
        (set("hgfedcba"), f"set{{{letters}}}"),
        (frozenset("hgfedcba"), f"frozenset{{{letters}}}"),
        (collections.deque([set("hgfedcba")]), f"collections.deque(None)[set{{{letters}}}]"),
        ({1: set("hgfedcba")}.values(), f"dict_values[set{{{letters}}}]"),
        (collections.Counter("a"), "collections.Counter{str:'a': int:1}"),
    ]:
        assert describe(value) == text
    assert describe([float("nan"), "at 0x1"]) == "list[float:nan, str:'at 0x1']"
    with pytest.raises(ValueError, match="address"):
        describe([object()])


def call(function: Callable[..., Any], text: str = "([], {})") -> dict[str, Any]:
    return outcome(function, text)


def test_an_outcome_has_all_that_can_be_seen() -> None:
    def change(items: list[int]) -> set[str]:
        print("é", end="")
        items.append(1)
        return {"b", "a"}

    found = call(change, "([[0]], {})")
    assert found.pop("source") in ("{'a', 'b'}", "{'b', 'a'}")
    assert [n - change.__code__.co_firstlineno for n in found.pop("lines")] == [1, 2, 3]
    assert found == {
        "kind": "returned", "text": "set{str:'a', str:'b'}", "printed": "é",
        "changed": "list[list[list[int:0, int:1]], dict{}]", "hidden": False,
    }  # fmt: skip
    assert call(lambda: Number(1))["source"] is None
    assert call(lambda: range(3).__iter__())["text"] == "range_iterator[int:0, int:1, int:2]"

    def fail(items: list[int]) -> None:
        items += range(1_000)
        sys.stdout.buffer.write(b"\xff")
        raise KeyError

    found = call(fail, "([[0]], {})")
    assert (found["kind"], found["text"], found["printed"]) == ("raised", "KeyError()", "\\xff")
    assert "characters, sha256" in found["changed"]


TRACED = """\
import json, sys, threading

def helper(n):
    if n > 1:
        return "big"
    return "small"

def f(n):
    if n < 0:
        raise ValueError(n)
    return helper(n)

def items(n):
    yield 1
    yield helper(n)

def library(n):
    return json.loads("[" * n)

def leave(n):
    sys.exit(n)

def threaded(n):
    thread = threading.Thread(target=helper, args=(n,))
    thread.start()
    thread.join()

def unclear(n):
    yield object()
"""
TRACES = [
    ("f", 2, [4, 5, 9, 11]), ("f", 0, [4, 6, 9, 11]), ("f", -1, [9, 10]), ("f", "a", [9]),
    ("items", 0, [4, 6, 14, 15]), ("library", 1, [18]), ("leave", 0, [21]), ("unclear", 0, []),
    ("threaded", 0, [4, 6, 24, 25, 26]),
]  # fmt: skip


def test_the_lines_of_the_module_that_a_call_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "traced.py").write_text(TRACED)
    monkeypatch.syspath_prepend(tmp_path)
    module = importlib.import_module("traced")
    on = sys.monitoring
    assert TOOL_ID not in (on.DEBUGGER_ID, on.COVERAGE_ID, on.PROFILER_ID, on.OPTIMIZER_ID)
    for name, n, lines in TRACES * 2:  # a line that ran before is seen again
        assert (name, n, call(getattr(module, name), f"([{n!r}], {{}})")["lines"]) == (
            name,
            n,
            lines,
        )
        assert on.get_tool(TOOL_ID) is None
        on.use_tool_id(TOOL_ID, "test")
        left = on.get_events(TOOL_ID), on.register_callback(TOOL_ID, on.events.LINE, None)
        on.free_tool_id(TOOL_ID)
        assert left == (0, None)


HIDDEN = [
    *(f"open('here', '{mode}').close()" for mode in ("w", "a", "r+")), "open('b', 'x').close()",
    "os.close(os.open('b', os.O_CREAT))", "os.mkdir('b')", "os.rmdir('made')", "os.remove('here')",
    "os.rename('here', 'b')", "os.link('here', 'b')", "os.symlink('here', 'b')",
    "os.truncate('here', 0)", "os.chmod('here', 0o600)", "os.chown('here', -1, -1)",
    "os.utime('here')", "os.chdir('made')", "shutil.copy('here', 'b')", "shutil.rmtree('made')",
    "os.putenv('FUZZ', '1')", "os.unsetenv('FUZZ')", "subprocess.run('true', stderr=sys.stderr)",
    "os.system('true')", "os.waitpid(os.fork() or os._exit(0), 0)", "os.execv('/none', ['a'])",
    "os.waitpid(os.posix_spawn('/bin/true', ['true'], {}), 0)", "os.kill(os.getpid(), 0)",
    "socket.socket().close()", "socket.gethostname()", "sqlite3.connect(':memory:').close()",
    "print('a', file=sys.stderr)", "sys.stderr.buffer.write(b'a')",
    "sys.stderr.write('a') and sys.stderr.close()", "iter(range(1_000))", "logging.getLogger('a')",
    "iter([logging.getLogger('a')])", "n.append(logging.getLogger('a'))",
    "raise_it(ValueError(logging.getLogger('a')))", "os.close(os.open('here', os.O_WRONLY))",
    "os.killpg(os.getpgrp(), 0)", "os.setxattr('here', 'user.a', b'1')",
    "os.removexattr('here', 'user.a')",
]  # fmt: skip
SHOWN = [
    "open('here').close()", "os.close(os.open('here', os.O_RDONLY))", "os.listdir()", "print('a')",
    "importlib.reload(importlib.import_module('colorsys')).__name__",
    "iter(range(999))", "int('a')", "'<a>'", "sys.audit('open', 'a')", "n.append(1)",
]  # fmt: skip


@pytest.mark.parametrize(
    ("text", "hidden"), [*((one, True) for one in HIDDEN), *((one, False) for one in SHOWN)]
)
def test_it_is_noted_what_an_outcome_does_not_show(
    text: str, hidden: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "dont_write_bytecode", True)  # as in a job
    (tmp_path / "made").mkdir()
    (tmp_path / "here").write_text("a")
    names = {**globals()}
    exec("import logging, os, socket, sqlite3", names)
    found = call(lambda n: eval(text, names, {"n": n}), "([[]], {})")
    assert (found["kind"] != "unclear", found["hidden"]) == (True, hidden)
    assert fuzz_replay._noting == []
    assert call(lambda: 1)["hidden"] is False


def test_the_lines_are_those_of_the_solution(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "solution", sys.modules[__name__])
    wrapped = functools.partial(raise_it, KeyError())  # its module is functools
    assert call(wrapped)["lines"] == [raise_it.__code__.co_firstlineno + 1]


def rewrap() -> None:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
    print("a")


@pytest.mark.parametrize(
    ("function", "printed"),
    [
        (rewrap, "a\n"),
        (lambda: print("a") or sys.stdout.close(), "a\n"),
        (lambda: print("\ud800"), "\\ud800\n"),
    ],
)
def test_output_is_kept_however_it_is_used(function: Callable[..., Any], printed: str) -> None:
    assert call(function)["printed"] == printed


def test_iterators_are_read_up_to_a_limit() -> None:
    def forever() -> Iterator[int]:
        while True:
            yield 1

    def failing() -> Iterator[int]:
        print("read")
        yield 1
        raise KeyError

    def filling(early: bool) -> Iterator[list[int]]:
        items: list[int] = []
        for n in range(2):
            if early:
                items.append(n)
            yield items
            if not early:
                items.append(n)

    assert call(forever)["text"] == call(lambda: iter(forever()))["text"]
    assert call(forever)["kind"] == "returned"
    found = call(failing)
    assert (found["kind"], found["printed"]) == ("raised", "read\n")
    assert found["text"] == "KeyError() after generator[int:1]"
    end = " then [list[int:0, int:1], list[int:0, int:1]]"  # what list(filling()) has
    early, late = (call(filling, f"([{early}], {{}})")["text"] for early in (True, False))
    assert early == "generator[list[int:0], list[int:0, int:1]]" + end
    assert late == "generator[list[], list[int:0]]" + end
    assert call(lambda: io.StringIO("a"))["text"] == "_io.StringIO(0):'a'"


def test_long_text_ends_with_a_hash_of_all_of_it() -> None:
    one, other = (call(lambda end=end: "a" * 5_000 + end) for end in "xy")
    assert one["text"] != other["text"]
    assert one["text"][:MAX_TEXT] == other["text"][:MAX_TEXT]
    whole = "str:'" + "a" * 5_000 + "x'"
    digest = hashlib.sha256(whole.encode()).hexdigest()
    assert one["text"] == f"{whole[:MAX_TEXT]}... {len(whole)} characters, sha256 {digest}"
    assert one["source"] is None


def looped() -> list[Any]:
    items: list[Any] = []
    items.append(items)
    return items


def raise_it(error: BaseException) -> None:
    raise error


@pytest.mark.parametrize(
    "function",
    [
        object, Broken, looped, lambda: print(object()), lambda: hashlib.sha256(b"a"),
        lambda: iter([1, object()]), lambda: re.match("a", "a"), lambda: print("<a @ 0x1>"),
        lambda: io.BufferedReader(io.BytesIO()), lambda: raise_it(ValueError(object())),
    ],
)  # fmt: skip
def test_values_without_a_fixed_text_are_unclear(function: Callable[..., Any]) -> None:
    assert call(function)["kind"] == "unclear"


@pytest.mark.parametrize(
    ("function", "text"),
    [
        (lambda: raise_it(ValueError("a")), "ValueError(str:'a')"),
        (lambda: raise_it(ValueError("b")), "ValueError(str:'b')"),
        (lambda: None < 1, "TypeError"),  # type: ignore[operator]
        (lambda: None <= 1, "TypeError"),  # type: ignore[operator]
        (lambda: json.loads(""), "json.decoder.JSONDecodeError"),
        (lambda: sys.exit(2), "SystemExit(int:2)"),
        (lambda: raise_it(ValueError(f"no {object()}")), "ValueError"),
    ],
)
def test_arguments_of_an_exception_show_if_the_code_raised_it(
    function: Callable[..., Any], text: str
) -> None:
    assert (call(function)["kind"], call(function)["text"]) == ("raised", text)


CASES = [
    ("os._exit(0)", "crashed", ""),
    ("ctypes.string_at(0)", "crashed", ""),
    ("os.killpg(0, signal.SIGKILL)", "crashed", ""),
    ("os.closerange(0, 256)", "crashed", ""),
    ("shutil.rmtree(os.getcwd())", "returned", "NoneType:None"),
    ("print('a' * 10**7)", "returned", "NoneType:None"),
    ("return os.write(1, b'a' * 10**6), os.write(2, b'a'), sys.stdin.read()", "returned",
     "tuple[int:1000000, int:1, str:'']"),
    ("bytearray(2 * 10**9)", "raised", "MemoryError"),
    ("raise SystemExit", "raised", "SystemExit()"),
    ("raise KeyboardInterrupt", "raised", "KeyboardInterrupt()"),
    ("raise BaseException(1)", "raised", "BaseException(int:1)"),
    ("def g(): g()\n    g()", "raised", "RecursionError"),
    # Memory that threads only reserve does not count, but their stacks do.
    ("return threading.stack_size()", "returned", f"int:{fuzz_replay.STACK_BYTES}"),
    ("ts = [threading.Thread(target=time.sleep, args=(0.5,)) for _ in range(50)]\n"
     "    return [t.start() for t in ts][:0]", "returned", "list[]"),
    # Processes that come back into the script, hold its pipe, or have a group or session of their
    # own. A killed one leaves its child behind.
    ("if os.fork() == 0: sys.exit(0)\n    time.sleep(0.5)", "returned", "NoneType:None"),
    ("if os.fork() == 0: time.sleep(600)", "returned", "NoneType:None"),
    ("start('sleep 600', process_group=0)", "returned", "NoneType:None"),
    ("start('sleep 600', start_new_session=True)", "returned", "NoneType:None"),
    ("start('setsid sleep 600 & echo $! >> ../pids; wait', start_new_session=True)\n"
     "    time.sleep(0.5)", "returned", "NoneType:None"),
    # Folders without rights, and other things in the place of the folder.
    ("os.mkdir('a'); open('a/b', 'w'); os.chmod('a', 0o500)", "returned", "NoneType:None"),
    ("open('a', 'w'); os.chmod('.', 0)", "returned", "NoneType:None"),
    ("os.umask(0o777); os.mkdir('a')", "returned", "NoneType:None"),
    ("os.rmdir('../work'); open('../work', 'w')", "returned", "NoneType:None"),
    ("os.rmdir('../work'); os.symlink('..', '../work')", "returned", "NoneType:None"),
]  # fmt: skip
HEAD = """\
import ctypes, os, shutil, signal, subprocess, sys, threading, time

def start(command, **options):
    child = subprocess.Popen(command, shell=True, **options)
    with open("../pids", "a") as file:
        file.write(f"{child.pid}\\n")

def look():
    pids = open("../pids").read().split() if os.path.exists("../pids") else []
    return os.listdir(), [pid for pid in pids if os.path.exists(f"/proc/{pid}")]

def f(n):
    return look() if n is None else globals()[f"f{n}"]()
"""


def replayed(tmp_path: Path, code: str, inputs: list[str], **settings: Any) -> list[dict[str, Any]]:
    """Return the outcomes. The script ends all children of its process, so never run it here."""
    (tmp_path / "solution.py").write_text(code)
    settings = {"seconds": QUICK_S, "max_slow": 1, **settings}
    done = script(tmp_path, fuzz_replay, "fuzz_replay.py", inputs=inputs, **settings)
    assert (done.stdout, done.stderr) == (b"", b"")
    assert not [*tmp_path.glob("work*")]
    found: list[dict[str, Any]] = json.loads((tmp_path / "outcomes.json").read_text())
    return found


def test_nothing_that_a_call_does_reaches_the_next_one(tmp_path: Path) -> None:
    code = HEAD + "".join(f"\ndef f{n}():\n    {case[0]}\n" for n, case in enumerate(CASES))
    inputs = [text for n in range(len(CASES)) for text in (f"([{n}], {{}})", "([None], {})")]
    found = [(one["kind"], one["text"]) for one in replayed(tmp_path, code, inputs)]
    assert [(case[0], *one) for case, one in zip(CASES, found[::2], strict=True)] == CASES
    assert found[1::2] == [("returned", "tuple[list[], list[]]")] * len(CASES)


def test_a_folder_that_cannot_be_removed_is_out_of_the_way(tmp_path: Path) -> None:
    code = (  # too deep for the number of files that may be open at once
        "import os, resource\nresource.setrlimit(resource.RLIMIT_NOFILE, (64, 64))\n"
        "def f():\n    found = os.listdir()\n    for _ in range(100):\n"
        "        os.mkdir('a')\n        os.chdir('a')\n    return found\n"
    )
    (tmp_path / "solution.py").write_text(code)
    script(tmp_path, fuzz_replay, "fuzz_replay.py", inputs=["([], {})"] * 2, seconds=QUICK_S,
           max_slow=1)  # fmt: skip
    found = json.loads((tmp_path / "outcomes.json").read_text())
    assert [one["text"] for one in found] == ["list[]", "list[]"]


def test_a_folder_too_deep_for_rmtree_does_not_stop_the_script(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def too_deep(*_: object, **__: object) -> None:
        raise RecursionError

    folder = tmp_path / "work"
    folder.mkdir()
    monkeypatch.setattr(shutil, "rmtree", too_deep)
    fuzz_replay._remove(folder)
    assert not folder.exists()


def test_calls_share_no_state_and_no_files(tmp_path: Path) -> None:
    code = (
        "import os, signal, subprocess\nsignal.signal(signal.SIGCHLD, signal.SIG_IGN)\n"
        "seen = []\nchild = subprocess.Popen(['sleep', '600'])\n"
        "def f(n):\n    seen.append(n)\n    os.mkdir('new')\n"
        "    return seen, os.listdir(), os.path.exists(f'/proc/{child.pid}')\n"
    )
    found = replayed(tmp_path, code, ["([1], {})", "([2], {})"])
    assert [one["source"] for one in found] == ["([1], ['new'], False)", "([2], ['new'], False)"]


def test_a_slow_call_is_killed_with_its_children(tmp_path: Path) -> None:
    code = HEAD + "\ndef f1():\n    start('sleep 600')\n    while True: pass\n"
    inputs = ["([None], {})", "([1], {})", "([None], {})", "([1], {})", "([None], {})"]
    found = replayed(tmp_path, code, inputs, seconds=3.0, max_slow=2)
    assert [one["kind"] for one in found] == ["returned", "timeout", "returned", "timeout"]
    assert found[2]["text"] == "tuple[list[], list[]]"
    assert [bool(one["lines"]) for one in found] == [True, False, True, False]
    pids = (tmp_path / "pids").read_text().split()
    assert len(pids) == 2
    assert not [pid for pid in pids if Path("/proc", pid).exists()]
