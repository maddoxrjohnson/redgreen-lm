"""Conservative static checks for generated Python tests before sandbox verification.

This catches direct unsafe operations and common aliases. It cannot prove safety or resolve
arbitrary indirect calls. Accepted source still needs execution in the hardened sandbox.
"""

import ast
import io
import tokenize
from dataclasses import dataclass

MAX_SOURCE_BYTES = 1_048_576
MAX_AST_NODES = 20_000
_FORBIDDEN_MODULES = frozenset(
    [
        "asyncio",
        "logging",
        "zipfile",
        "tarfile",
        "fileinput",
        "socket",
        "_socket",
        "_ctypes",
        "_posixsubprocess",
        "_thread",
        "subprocess",
        "ctypes",
        "os",
        "posix",
        "nt",
        "pathlib",
        "shutil",
        "tempfile",
        "glob",
        "io",
        "_io",
        "builtins",
        "importlib",
        "runpy",
        "sys",
        "multiprocessing",
        "threading",
        "concurrent",
        "signal",
        "resource",
        "urllib",
        "http",
        "requests",
        "httpx",
        "aiohttp",
        "ftplib",
        "smtplib",
        "ssl",
        "mmap",
        "pickle",
        "marshal",
        "shelve",
    ]
)
_FORBIDDEN_NAMES = frozenset(
    [
        "__builtins__",
        "sleep",
        "open",
        "exec",
        "eval",
        "compile",
        "__import__",
        "getattr",
        "setattr",
        "delattr",
        "globals",
        "locals",
        "vars",
        "breakpoint",
    ]
)
_FORBIDDEN_REFERENCES = _FORBIDDEN_NAMES | _FORBIDDEN_MODULES
_FORBIDDEN_ATTRIBUTES = frozenset(
    [
        "system",
        "fork",
        "forkpty",
        "spawn",
        "popen",
        "sleep",
        "open",
        "read_text",
        "read_bytes",
        "write_text",
        "write_bytes",
        "touch",
        "mkdir",
        "rmdir",
        "unlink",
        "rename",
        "chmod",
        "chown",
        "symlink_to",
        "hardlink_to",
        "iterdir",
        "glob",
        "rglob",
        "walk",
        "scandir",
        "listdir",
        "removedirs",
        "makedirs",
        "readlink",
        "resolve",
        "absolute",
        "expanduser",
        "stat",
        "lstat",
        "exists",
        "is_file",
        "is_dir",
        "connect",
        "connect_ex",
        "create_connection",
        "bind",
        "listen",
        "accept",
        "send",
        "sendall",
        "recv",
    ]
)


@dataclass(frozen=True, order=True)
class LintIssue:
    """One diagnostic with a one-based line and Unicode character column."""

    line: int
    column: int
    reason: str


def lint_test(source: str) -> tuple[LintIssue, ...]:
    """Return ordered diagnostics, or an empty tuple when the static check accepts source.

    Refuses unsafe imports, dynamic execution, reflection and forbidden attribute names
    on every receiver. Parses bounded UTF-8 source without execution. Diagnostics omit
    source excerpts and use Unicode character columns. Target and pytest imports work.
    """
    if len(source) > MAX_SOURCE_BYTES:
        return (LintIssue(1, 1, "source exceeds the size limit"),)
    try:
        data = source.encode("utf-8")
    except UnicodeEncodeError:
        return (LintIssue(1, 1, "source is not valid UTF-8"),)
    if len(data) > MAX_SOURCE_BYTES:
        return (LintIssue(1, 1, "source exceeds the size limit"),)
    try:
        encoding, _ = tokenize.detect_encoding(io.BytesIO(data).readline)
        if encoding not in {"utf-8", "utf-8-sig"}:
            return (LintIssue(1, 1, "source must declare UTF-8 encoding"),)
        tree = ast.parse(data)
    except (SyntaxError, ValueError) as exc:
        line = exc.lineno or 1 if isinstance(exc, SyntaxError) else 1
        column = exc.offset or 1 if isinstance(exc, SyntaxError) else 1
        return (LintIssue(line, column, "invalid Python source"),)
    except (RecursionError, MemoryError):
        return (LintIssue(1, 1, "source exceeds parser limits"),)
    lines = (
        data.removeprefix(b"\xef\xbb\xbf")
        .replace(b"\r\n", b"\n")
        .replace(b"\r", b"\n")
        .split(b"\n")
    )
    issues: set[LintIssue] = set()
    for count, node in enumerate(ast.walk(tree), 1):
        if count > MAX_AST_NODES:
            return (LintIssue(1, 1, "source exceeds the AST node limit"),)
        reason = _reason(node)
        if reason is not None:
            line = getattr(node, "lineno", 1)
            prefix = lines[line - 1][: getattr(node, "col_offset", 0)]
            issues.add(LintIssue(line, len(prefix.decode("utf-8")) + 1, reason))
    return tuple(sorted(issues))


def _reason(node: ast.AST) -> str | None:
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        if (
            isinstance(node, ast.ImportFrom)
            and node.module == "io"
            and not node.level
            and all(alias.name in {"StringIO", "BytesIO"} for alias in node.names)
        ):
            return None
        names = [alias.name for alias in node.names]
        if isinstance(node, ast.ImportFrom):
            names.append(node.module or "")
        if "*" in names:
            return "wildcard imports are forbidden"
        for name in names:
            if name.split(".")[0] in _FORBIDDEN_MODULES:
                return "import provides forbidden system access"
            if isinstance(node, ast.ImportFrom) and name in _FORBIDDEN_NAMES:
                return "import provides forbidden dynamic access"
            if isinstance(node, ast.ImportFrom) and name in _FORBIDDEN_ATTRIBUTES:
                return "import provides a forbidden operation"
    if isinstance(node, ast.Name) and node.id in _FORBIDDEN_REFERENCES:
        return "dynamic execution or builtin system access is forbidden"
    if isinstance(node, ast.Attribute) and (
        node.attr.startswith("__")
        or node.attr in _FORBIDDEN_ATTRIBUTES
        or node.attr in _FORBIDDEN_REFERENCES
    ):
        return "attribute provides a forbidden operation"
    return None
