"""Bytecode verdicts: layout ignored, typed constants, duplicates, compile errors, warnings."""

import ast
import inspect
import os
import subprocess
import sys
import textwrap
import warnings
from types import ModuleType

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from redgreen_lm.mutation.engine import mutate
from redgreen_lm.mutation.equivalence import Verdict, _canonical, bytecode_verdicts
from redgreen_lm.mutation.source import Mutant, Position

D, E, U, C = Verdict.DISTINCT, Verdict.EQUIVALENT, Verdict.DUPLICATE, Verdict.COMPILE_ERROR

# Valid code that makes the parser or compiler warn on every supported version.
WARNY = 'x = "\\d"\nif x is 1:\n    assert (x, "m")\ny = 0in x\n'


def m(source: str) -> Mutant:
    """Return a mutant whose whole program is ``source``; only the source matters here."""
    return Mutant("stub", Position(1, 1), Position(1, 2), "a", "b", source)


def verdicts(original: str, *sources: str) -> tuple[Verdict, ...]:
    return bytecode_verdicts(original, [m(source) for source in sources])


def test_verdict_values_are_the_stryker_style_names() -> None:
    assert [str(v) for v in Verdict] == ["distinct", "equivalent", "duplicate", "compile_error"]


@pytest.mark.parametrize(
    ("original", "mutant"),
    [
        ("x = 1\ny = 2\n", "\n\n\nx = 1\n\n# note\ny = 2  # trailing\n"),
        (
            "class C:\n    def m(self):\n        self.a = 1\n",
            "\n\nclass C:\n\n    def m(self):\n        self.a = 1\n",
        ),
        ("while x:\n    pass\n", "while x: pass\n"),
        ("f(a,\n  b)\nz = (1 +\n     2)\n", "f(a, b)\nz = (1 + 2)\n"),
        ("x = 1\n'note'\ny = 2\n", "x = 1\npass\ny = 2\n"),
        ("if False:\n    x = 1\ny = 2\n", "if False:\n    x = 2\ny = 2\n"),
        ("x = 1e400 - 1e400\n", "x = 1e400 - 1e400\n\n"),
    ],
)
def test_layout_and_dead_code_are_equivalent(original: str, mutant: str) -> None:
    assert verdicts(original, mutant) == (E,)


def test_set_member_order_counts_only_where_iteration_shows_it() -> None:
    # 1 and 9 share a slot of a small set, so iteration follows insertion order.
    assert list(frozenset((1, 9))) != list(frozenset((9, 1)))
    assert verdicts("x in {1, 2}\n", "x in {2, 1}\n") == (E,)
    assert verdicts("for x in {1, 9}:\n    print(x)\n", "for x in {9, 1}:\n    print(x)\n") == (D,)
    original = "for x in {0, 8, 0}:\n    print(x)\n"
    mutants = mutate(original, ["constant"])
    assert {"{1, 8, 0}", "{0, 8, 1}"} <= {m.source[9:18] for m in mutants}
    assert U not in bytecode_verdicts(original, mutants)


@pytest.mark.parametrize(
    ("original", "mutant"),
    [
        ("x = 1\n", "x = True\n"),
        ("x = 1\n", "x = 1.0\n"),
        ("x = 0.0\n", "x = -0.0\n"),
        ("x = 0j\n", "x = -0j\n"),
        ('x = "a"\n', 'x = b"a"\n'),
        ("x = (1, (2, 0.0))\n", "x = (1, (2, -0.0))\n"),
        ("x = (1, (2, 1))\n", "x = (1, (2, True))\n"),
        ("x = (1, (2,))\n", "x = (1, 2)\n"),
        ("x = (1, 2)\n", "x = (2, 1)\n"),
        ("x in {1, 2}\n", "x in {1, 2.0}\n"),
        ("y = x in (1, 2)\n", "y = x in {1, 2}\n"),
        ("x = 1e400 - 1e400\n", "x = -(1e400 - 1e400)\n"),
        ("x = 0x" + "f" * 4000 + "\n", "x = 0x" + "f" * 3999 + "e\n"),
        ("x = a\n", "x = b\n"),
        (
            "try:\n    a()\n    b()\nexcept Exception:\n    pass\n",
            "a()\ntry:\n    b()\nexcept Exception:\n    pass\n",
        ),
        ("assert x > 0\n", "assert x >= 0\n"),
        ('def f():\n    "a"\n', 'def f():\n    "b"\n'),
        (
            "def f():\n    x = 1\n    def g():\n        return x\n    return g\n",
            "def f():\n    z = 1\n    def g():\n        return z\n    return g\n",
        ),
        ("def f(a, b):\n    return a - b\n", "def f(b, a):\n    return b - a\n"),
        ("def f(a, b):\n    return a\n", "def f(a, /, b):\n    return a\n"),
        ("def f(a, b):\n    return a\n", "def f(a, *, b):\n    return a\n"),
        ("def f(*a):\n    pass\n", "def f(**a):\n    pass\n"),
        ("def f():\n    pass\n", "def g():\n    pass\n"),
        (
            "class C:\n    def f(self):\n        pass\n",
            "class C:\n    def g(self):\n        pass\n",
        ),
    ],
)
def test_semantic_differences_are_distinct(original: str, mutant: str) -> None:
    assert verdicts(original, mutant) == (D,)


NAN = float("nan")
HUGE = int("f" * 4000, 16)


@pytest.mark.parametrize(
    ("first", "second"),
    [
        (complex(0, NAN), complex(0, -NAN)),
        (slice(1, 2), slice(1, 3)),
        (slice(1, 2), (1, 2, None)),
        (slice(0.0), slice(-0.0)),
        (slice(HUGE), slice(HUGE - 1)),
    ],
)
def test_constants_no_source_can_make_yet_are_told_apart(first: object, second: object) -> None:
    # Complex NaNs of either sign, and slices (stored as constants from Python 3.14), set directly.
    code = compile("x = 1\n", "<test>", "exec")
    first_code = code.replace(co_consts=(first, None))
    second_code = code.replace(co_consts=(second, None))
    assert _canonical(first_code) != _canonical(second_code)
    assert _canonical(first_code) == _canonical(code.replace(co_consts=(first, None)))


def test_a_repeat_of_an_earlier_distinct_mutant_is_a_duplicate() -> None:
    first, again = "x = 2\n", "x = 2  # same bytecode\n"
    assert verdicts("x = 1\n", first, "x = 3\n", again, first) == (D, D, U, U)


def test_an_equivalent_mutant_never_starts_a_duplicate_group() -> None:
    assert verdicts("x = 1\n", "x = 1 # a\n", "x = 1 # b\n", "x = 2\n") == (E, E, D)


def test_no_mutants_give_no_verdicts() -> None:
    assert bytecode_verdicts("x = 1\n", []) == ()
    assert bytecode_verdicts("x = 1\n", iter(())) == ()


@pytest.mark.parametrize(
    "mutant",
    ["return 1\n", "def f():\n    nonlocal x\n", "break\n", "x = 1\nnonlocal x\n"],
)
def test_a_mutant_that_parses_but_does_not_compile_is_a_compile_error(mutant: str) -> None:
    ast.parse(mutant)
    assert verdicts("x = 1\n", "x = 2\n", mutant, "x = 2\n") == (D, C, U)


def test_a_mutant_that_does_not_parse_is_a_compile_error() -> None:
    assert verdicts("x = 1\n", "x = (\n", "x = 2\n") == (C, D)


@pytest.mark.parametrize(
    "original",
    [
        "x = (\n",
        "return 1\n",
        "from __future__ import annotations\nx = 1\nfrom __future__ import division\n",
    ],
)
def test_an_original_that_does_not_compile_raises(original: str) -> None:
    with pytest.raises(SyntaxError):
        verdicts(original, "x = 1\n")


def test_a_source_that_is_not_a_string_is_rejected() -> None:
    with pytest.raises(TypeError, match="source must be a string, not bytes"):
        bytecode_verdicts(b"x = 1\n", [])  # type: ignore[arg-type]


def test_other_errors_from_a_mutant_propagate() -> None:
    with pytest.raises(TypeError):
        bytecode_verdicts("x = 1\n", [m(None)])  # type: ignore[arg-type]


def test_deep_but_valid_programs_are_compared() -> None:
    chain = "x = " + " + ".join(["a"] * 1000) + "\n"
    nested = "x = " + "(1, " * 150 + "0.0" + ")" * 150 + "\n"
    assert verdicts(chain, chain + "\n", chain.replace("+", "-", 1)) == (E, D)
    assert verdicts(nested, "\n" + nested, nested.replace("0.0", "-0.0")) == (E, D)


def test_warnings_are_silenced_without_touching_the_callers_filters() -> None:
    mutants = mutate(WARNY)
    assert len(mutants) > 3
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("error")
        before = list(warnings.filters)
        assert mutate(WARNY) == mutants
        assert len(bytecode_verdicts(WARNY, mutants)) == len(mutants)
        assert warnings.filters == before
    assert caught == []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        compile(WARNY, "<caller>", "exec")
    assert {w.category for w in caught} == {SyntaxWarning}


SCRIPT_HEAD = """\
import contextlib, io
from redgreen_lm.mutation.equivalence import bytecode_verdicts
from redgreen_lm.mutation.source import Mutant, Position
def verdict(a, b):
    return bytecode_verdicts(a, [Mutant("s", Position(1, 1), Position(1, 2), "a", "b", b)])[0]
"""

# For each pair: the verdict, and whether both programs print the same under this seed.
SEED_SCRIPT = """\
def run(source):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        exec(source, {})
    return out.getvalue()
loop = "for x in {%s}:\\n    print(x)\\n"
test = "print('b' in {%s}, 'z' in {%s})\\n"
for a, b in [
    (loop % "'a', 'b', 'c', 'dd', 'ee'", loop % "'ee', 'dd', 'c', 'b', 'a'"),
    (loop % "'a', 'b', 'c'", loop % "'c', 'a', 'b'"),
    (test % ("'a', 'b', 'c'", "1, 9"), test % ("'c', 'b', 'a'", "9, 1")),
    (loop % "1, 9", loop % "9, 1"),
    ("print(1)\\n", "\\n\\nprint(1)\\n"),
]:
    print(verdict(a, b), run(a) == run(b))
"""


def run_script(script: str, *flags: str, seed: str = "0") -> list[str]:
    env = {**os.environ, "PYTHONHASHSEED": seed}
    command = [sys.executable, *flags, "-c", SCRIPT_HEAD + script]
    result = subprocess.run(command, env=env, capture_output=True, text=True, check=True)
    return result.stdout.splitlines()


def test_an_equivalent_verdict_means_the_same_output_under_every_hash_seed() -> None:
    lines = [line for seed in "01234" for line in run_script(SEED_SCRIPT, seed=seed)]
    assert len(lines) == 25
    assert "equivalent False" not in lines
    assert "equivalent True" in lines
    assert "distinct False" in lines  # some seed really reordered a set


def test_asserts_count_even_when_python_runs_with_optimisation() -> None:
    script = "print(verdict('assert x > 0\\n', 'assert x >= 0\\n'))\n"
    assert run_script(script, "-O") == ["distinct"]


@settings(max_examples=30, deadline=None)
@given(
    module=st.sampled_from([textwrap, inspect, warnings]),
    prefix=st.lists(st.sampled_from(["\n", "# note\n", "   \n"]), min_size=1, max_size=5),
)
def test_prepending_blank_and_comment_lines_is_equivalent(
    module: ModuleType, prefix: list[str]
) -> None:
    source = inspect.getsource(module)
    assert verdicts(source, "".join(prefix) + source, source + "\nx = 1\n") == (E, D)
