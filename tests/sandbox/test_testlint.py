import ast

import pytest

from redgreen_lm.sandbox import testlint
from redgreen_lm.sandbox.testlint import LintIssue, lint_test


@pytest.mark.parametrize(
    "source",
    [
        "import asyncio",
        "import logging",
        "import zipfile",
        "import fileinput",
        "from target import __builtins__ as b",
        "from target import eval as evaluate",
        "import socket",
        "import socket as s",
        "import socket.socket as s",
        "from socket import socket as s",
        "from . import socket",
        "from .socket import socket",
        "import math, subprocess",
        "from ctypes import CDLL",
        "import os.path as p",
        "import pathlib",
        "from pathlib import Path as P",
        "from io import open as read",
        "from builtins import open as read",
        "import requests",
        "import urllib.request",
        "import multiprocessing",
        "from concurrent.futures import ThreadPoolExecutor",
        "import importlib",
        "import pickle",
        "from target import *",
        "from target import open as read",
        "from target import sleep as wait",
        "from target import system as run",
    ],
)
def test_refuses_imports_and_aliases(source: str) -> None:
    issues = lint_test(source)
    assert len(issues) == 1
    assert issues[0].line == 1
    assert issues[0].reason.startswith(("import", "wildcard"))


@pytest.mark.parametrize(
    "operation",
    [
        "asyncio.create_subprocess_exec('x')",
        "asyncio.open_connection('x')",
        "logging.basicConfig(filename='x')",
        "zipfile.ZipFile('x', 'w')",
        "fileinput.input('x')",
        "socket.socket()",
        "subprocess.run(argv)",
        "ctypes.CDLL('x')",
        "os.remove('x')",
        "os.replace('x', 'y')",
        "import posixpath as p; p.os.remove('x')",
        "import posixpath as p; p.os.replace('x', 'y')",
        "sleep(1)",
        "__builtins__['open']('x')",
        "open('x')",
        "exec('pass')",
        "eval('1')",
        "compile('x', 'x', 'exec')",
        "__import__('socket')",
        "getattr(obj, 'system')",
        "globals()",
        "locals()",
        "vars(obj)",
        "setattr(obj, 'x', 1)",
        "delattr(obj, 'x')",
        "breakpoint()",
        "obj.system('x')",
        "obj.exec('x')",
        "obj.fork()",
        "obj.sleep(1)",
        "obj.open()",
        "obj.read_text()",
        "obj.write_bytes(b'x')",
        "obj.unlink()",
        "obj.mkdir()",
        "obj.connect('x')",
        "obj.recv(1)",
        "obj.__class__",
        "f = obj.sleep",
        "f = open",
        "[obj.fork() for x in []]",
    ],
)
def test_refuses_operations_in_nested_scopes(operation: str) -> None:
    issues = lint_test("def test_example():\n    " + operation + "\n")
    assert issues
    assert all(issue.line == 2 for issue in issues)
    assert any("forbidden" in issue.reason for issue in issues)


@pytest.mark.parametrize(
    "source",
    [
        "from io import StringIO, BytesIO\nassert StringIO('x').getvalue() == 'x'",
        "assert 'x'.replace('x', 'y') == 'y'",
        "items = [1]\nitems.remove(1)\nassert items == []",
        "",
        "# socket open exec sleep\n",
        "value = 'os.system(1)'",
        "import pytest\nfrom target import split\n"
        "def test_split():\n    assert split('x') == ['x']",
        "import math as m\nassert m.sqrt(4) == 2",
        "from time import perf_counter as clock\nvalue = clock()",
        "from . import target\nassert target.run(1) == 2",
        "raise RuntimeError('must never execute')",
        "import a_module_that_does_not_exist",
        "# coding: utf-8\nx = 'é'",
        "def test_x():\n    with pytest.raises(ValueError):\n        target.bad()",
    ],
)
def test_accepts_in_memory_tests_without_executing(source: str) -> None:
    assert lint_test(source) == ()


@pytest.mark.parametrize("source", ["def :", "x = '\0'", "# coding: unknown\nx=1"])
def test_invalid_source_has_a_diagnostic(source: str) -> None:
    (issue,) = lint_test(source)
    assert issue.line >= 1
    assert issue.column >= 1
    assert issue.reason == "invalid Python source"


def test_encoding_and_size_limits() -> None:
    assert lint_test("\ud800")[0].reason == "source is not valid UTF-8"
    assert lint_test("# coding: latin-1\nx = 'é'")[0].reason == "source must declare UTF-8 encoding"
    assert (
        lint_test(" " * (testlint.MAX_SOURCE_BYTES + 1))[0].reason
        == "source exceeds the size limit"
    )
    assert (
        lint_test("#" + "é" * (testlint.MAX_SOURCE_BYTES // 2))[0].reason
        == "source exceeds the size limit"
    )
    assert lint_test("#" * testlint.MAX_SOURCE_BYTES) == ()


@pytest.mark.parametrize("error", [MemoryError, RecursionError])
def test_parser_resource_failure_is_a_rejection(
    monkeypatch: pytest.MonkeyPatch, error: type[Exception]
) -> None:
    def fail(*args: object, **kwargs: object) -> ast.Module:
        raise error

    monkeypatch.setattr(ast, "parse", fail)
    assert lint_test("x = 1")[0].reason == "source exceeds parser limits"


def test_ast_node_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(testlint, "MAX_AST_NODES", 5)
    assert lint_test("x = [1, 2, 3]")[0].reason == "source exceeds the AST node limit"
    assert lint_test("pass") == ()


def test_diagnostics_are_ordered_and_do_not_echo_source() -> None:
    assert lint_test("\n    open('private contents')\n".replace("    ", "")) == (
        LintIssue(2, 1, "dynamic execution or builtin system access is forbidden"),
    )
    source = "x.sleep(); open('x')\nimport socket"
    issues = lint_test(source)
    assert issues == tuple(sorted(issues))
    assert len(issues) == 3
    assert lint_test(source) == issues


@pytest.mark.parametrize("source", ["é = 1; open('x')", "\ufeffx = 'é\u2028x'; open('x')"])
def test_unicode_columns(source: str) -> None:
    (issue,) = lint_test(source)
    assert issue.column == source.removeprefix("\ufeff").index("open") + 1


def test_deep_expression_is_rejected() -> None:
    assert lint_test("x = 0" + "+1" * 16_000)[0].reason in {
        "source exceeds parser limits",
        "source exceeds the AST node limit",
    }
