"""Import boundaries between the shared packages and the track packages."""

import ast
from pathlib import Path

import pytest

PACKAGE_ROOT = Path(__file__).resolve().parents[2] / "src" / "redgreen_lm"
SHARED = ("common", "backends", "sandbox", "report")
TRACK_PACKAGES = ("mutation", "testgen", "diagnosis")


def imported_modules(source: str, package: str) -> set[str]:
    """Return the absolute module names some source in package imports."""
    parts = package.split(".")
    found: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = ".".join(parts[: len(parts) - node.level + 1]) if node.level else ""
            module = ".".join(filter(None, [base, node.module or ""]))
            found.add(module)
            # "from pkg import sub" may import a submodule, so count pkg.sub too.
            found.update(f"{module}.{alias.name}" for alias in node.names)
        elif isinstance(node, ast.Call) and (name := dynamic_import(node)):
            found.add(name)
    return found


def dynamic_import(call: ast.Call) -> str | None:
    """Return the literal module name of an import_module or __import__ call, if any."""
    func = call.func
    called = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
    if called not in ("import_module", "__import__") or not call.args:
        return None
    first = call.args[0]
    return first.value if isinstance(first, ast.Constant) and isinstance(first.value, str) else None


def package_of(path: Path) -> str:
    """Return the dotted package a source file under src/ belongs to."""
    return ".".join(path.relative_to(PACKAGE_ROOT.parent).parent.parts)


def redgreen_imports(package: str) -> dict[str, set[str]]:
    """Map each file of a package to the redgreen_lm modules it imports."""
    return {
        str(path.relative_to(PACKAGE_ROOT)): {
            name
            for name in imported_modules(path.read_text(encoding="utf-8"), package_of(path))
            if name.split(".")[0] == "redgreen_lm"
        }
        for path in sorted((PACKAGE_ROOT / package).rglob("*.py"))
    }


def within(name: str, package: str) -> bool:
    return name == f"redgreen_lm.{package}" or name.startswith(f"redgreen_lm.{package}.")


def test_common_imports_only_itself() -> None:
    files = redgreen_imports("common")
    assert files, "src/redgreen_lm/common has no Python files"
    for path, names in files.items():
        # "from redgreen_lm import common" names redgreen_lm itself as well as the submodule.
        outside = {n for n in names if not within(n, "common") and n != "redgreen_lm"}
        assert not outside, f"{path} imports {sorted(outside)}"


@pytest.mark.parametrize("package", SHARED)
def test_shared_packages_never_import_track_packages(package: str) -> None:
    if not (PACKAGE_ROOT / package).is_dir():
        pytest.skip(f"redgreen_lm.{package} does not exist yet")
    for path, names in redgreen_imports(package).items():
        track_imports = {n for n in names for track in TRACK_PACKAGES if within(n, track)}
        assert not track_imports, f"{path} imports {sorted(track_imports)}"


@pytest.mark.parametrize("package", [p for p in SHARED if p != "common"])
def test_shared_packages_import_only_common(package: str) -> None:
    if not (PACKAGE_ROOT / package).is_dir():
        pytest.skip(f"redgreen_lm.{package} does not exist yet")
    for path, names in redgreen_imports(package).items():
        allowed = ("common", package)
        outside = {
            n for n in names if n != "redgreen_lm" and not any(within(n, a) for a in allowed)
        }
        assert not outside, f"{path} imports {sorted(outside)}"


def test_imported_modules_resolves_imports() -> None:
    source = (
        "import json, redgreen_lm.common.hashing\n"
        "from pathlib import Path\n"
        "from . import records\n"
        "from .hashing import content_id\n"
        "from ..mutation import engine\n"
        "importlib.import_module('redgreen_lm.testgen.runner')\n"
        "__import__('redgreen_lm.diagnosis')\n"
        "import_module(name)\n"
    )
    assert imported_modules(source, "redgreen_lm.common") == {
        "json",
        "redgreen_lm.common.hashing",
        "pathlib",
        "pathlib.Path",
        "redgreen_lm.common",
        "redgreen_lm.common.records",
        "redgreen_lm.common.hashing.content_id",
        "redgreen_lm.mutation",
        "redgreen_lm.mutation.engine",
        "redgreen_lm.testgen.runner",
        "redgreen_lm.diagnosis",
    }
    assert package_of(PACKAGE_ROOT / "common" / "jsonl.py") == "redgreen_lm.common"
