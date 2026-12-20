"""Constant mutants: which literals change, what they become, and that nothing else does."""

import ast
import sys

import pytest
from hypothesis import given
from hypothesis import strategies as st

from redgreen_lm.mutation.constant import constant_mutants
from redgreen_lm.mutation.source import Position

# New syntax in Python 3.13.
TYPE_PARAMETER_DEFAULTS = (
    ["def f[T = 'a'](): ...", "class A[T = 1]: ...", "type A[T = 1] = B"]
    if sys.version_info >= (3, 13)
    else []
)


def mutated_sources(source: str) -> list[str]:
    return [mutant.source for mutant in constant_mutants(source)]


class Change(ast.NodeTransformer):
    """Changes the literal with the given number, and counts the literals it passes."""

    def __init__(self, target: int) -> None:
        self.target = target
        self.count = 0

    def visit_JoinedStr(self, node: ast.JoinedStr) -> ast.JoinedStr:
        for value in node.values:
            if isinstance(value, ast.FormattedValue):
                value.value = self.visit(value.value)
                if isinstance(value.format_spec, ast.JoinedStr):
                    self.visit(value.format_spec)
        return node

    def visit_Constant(self, node: ast.Constant) -> ast.Constant:
        match node.value:
            case True | False:
                changed: str | bytes | float = node.value is False
            case int() | float():
                changed = node.value + 1
            case str():
                changed = "" if node.value else "mutant"
            case bytes():
                changed = b"" if node.value else b"mutant"
            case _:
                return node
        self.count += 1
        return ast.Constant(changed) if self.count - 1 == self.target else node


def trees_with_one_change(source: str) -> list[str]:
    """Return a dump of the parsed source for each literal, with only that literal changed."""
    counter = Change(-1)
    counter.visit(ast.parse(source))
    return [ast.dump(Change(index).visit(ast.parse(source))) for index in range(counter.count)]


@pytest.mark.parametrize(
    ("original", "replacement"),
    [
        ("0", "1"),
        ("9", "10"),
        ("1_000", "1001"),
        ("0xfF", "0x100"),
        ("0O7", "0o10"),
        ("0b1", "0b10"),
        ("0.0", "1.0"),
        (".5", "1.5"),
        ("1e3", "1001.0"),
        ("True", "False"),
        ("False", "True"),
        ("'a'", '""'),
        ('""', '"mutant"'),
        ("u'a'", '""'),
        ("'''a\nb'''", '""'),
        ("rb'a'", 'b""'),
        ("b''", 'b"mutant"'),
        ("'a' # b\n 'c'", '""'),
    ],
)
def test_each_literal_gets_another_value(original: str, replacement: str) -> None:
    (mutant,) = constant_mutants(f"ok = (é, {original})\n")
    assert mutant.operator == "constant"
    assert (mutant.original, mutant.replacement) == (original, replacement)
    assert mutant.start == Position(line=1, column=10)
    lines = original.split("\n")
    column = len(lines[-1]) + (10 if len(lines) == 1 else 1)
    assert mutant.end == Position(line=len(lines), column=column)
    assert mutant.source == f"ok = (é, {replacement})\n"


@pytest.mark.parametrize(
    "source",
    [
        "",
        "x = None",
        "x = ...",
        "x = 2j",
        "x = 1e16, 1e400",
        "'docstring'",
        "def f():\n    '''Return 1.'''",
        "class A:\n    'docstring'",
        "def f():\n    0",
        "x = f'é 1'",
        "x = f'{a:>10}'",
        # Python 3.12.3 parses this format differently from later releases.
        'x = f"{a:\\N{EM DASH}^40}"',
        "x = 'a' f'{b}' 'c'",
        "x: 'a'",
        "x: A['b', 1] = c",
        "def f(a: 'b', /, *c: 'd', e: 'f', **g: 'h') -> 'i': ...",
        "async def f() -> A['b']: ...",
        "def f[T: 'a'](): ...",
        "async def f[T: 'a'](): ...",
        "class A[T: 'a']: ...",
        "type A[T: 'a'] = B['c', 1]",
        "# 1",
        "x1 = x_2",
        "match a:\n    case None: ...",
        *TYPE_PARAMETER_DEFAULTS,
    ],
)
def test_source_without_a_literal_to_change_has_no_mutants(source: str) -> None:
    assert constant_mutants(source) == ()


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("x: 'a' = 1", ["x: 'a' = 2"]),
        ("def f(a: 'b' = 1): ...", ["def f(a: 'b' = 2): ..."]),
        ("@a(1)\ndef f() -> 'b': ...", ["@a(2)\ndef f() -> 'b': ..."]),
        ("class A[T: 'a'](B, c=1): ...", ["class A[T: 'a'](B, c=2): ..."]),
        ("f(1)", ["f(2)"]),
        ("1 + a", ["2 + a"]),
        ("-1", ["-2"]),
        ("1, a", ["2, a"]),
        ("f'{1}'", ["f'{2}'"]),
        ("a[1]: 'b'", ["a[2]: 'b'"]),
        ("def f(*, a=1): ...", ["def f(*, a=2): ..."]),
        ("class A(B[1]): ...", ["class A(B[2]): ..."]),
        ("@a(1)\nclass A: ...", ["@a(2)\nclass A: ..."]),
        ("x = -1", ["x = -2"]),
        ("a[1:-1]", ["a[2:-1]", "a[1:-2]"]),
    ],
)
def test_literals_next_to_what_is_left_alone_are_changed(source: str, expected: list[str]) -> None:
    assert mutated_sources(source) == expected


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("a if.5else b", "a if 1.5else b"),
        ("a if-.5else b", "a if-1.5else b"),
        ("a if'b'else c", 'a if""else c'),
        ("1if a else b", "2if a else b"),
        ("0xfor b", "0x10or b"),
        ("1 .real", "2 .real"),
        ("1..real", "2.0.real"),
    ],
)
@pytest.mark.filterwarnings("ignore:invalid (decimal|hexadecimal) literal:SyntaxWarning")
def test_touching_tokens_stay_apart(source: str, expected: str) -> None:
    assert mutated_sources(f"x = {source}") == [f"x = {expected}"]
    assert ast.dump(ast.parse(f"x = {expected}")) == trees_with_one_change(f"x = {source}")[0]


def test_literals_in_f_string_expressions_are_changed() -> None:
    source = 'x = f\'é {a["k"]} 1 {2:>{3}} {f"{4}"} {5=}\''
    assert mutated_sources(source) == [
        source.replace('"k"', '""'),
        source.replace("{2", "{3"),
        source.replace("{3}", "{4}"),
        source.replace("{4}", "{5}"),
        source.replace("{5=}", "{6=}"),
    ]


def test_literals_in_patterns_are_changed() -> None:
    source = "match a:\n    case -1 | (True): ...\n    case {'k': None, 'm': b'n'}: ...\n"
    assert mutated_sources(source) == [
        source.replace("-1", "-2"),
        source.replace("True", "False"),
        source.replace("'k'", '""'),
        source.replace("'m'", '""'),
        source.replace("b'n'", 'b""'),
    ]


def test_an_integer_too_long_to_write_in_decimal_is_changed() -> None:
    digits = "f" * 5000
    assert mutated_sources(f"x = 0x{digits}") == ["x = 0x1" + "0" * 5000]


def test_nested_scopes_are_mutated_in_source_order() -> None:
    source = """\
class Grid:
    '''Cells in rows of 10.'''

    size = 10

    def step(self, n: int = 1) -> int:
        '''Move by 1.'''
        return f(lambda: 'a', [True])

limit = 2.5
"""
    mutants = constant_mutants(source)
    assert [(mutant.start.line, mutant.original) for mutant in mutants] == [
        (4, "10"),
        (6, "1"),
        (8, "'a'"),
        (8, "True"),
        (10, "2.5"),
    ]


def test_source_that_does_not_parse_is_an_error() -> None:
    with pytest.raises(SyntaxError):
        constant_mutants("x = 1 +")


GAP = st.sampled_from(["", " ", "\n", " # 1 é\n", " # 'x'\r", "\x0c", "\\\n"])
LITERAL = st.sampled_from(
    ["0", "19", "0xF", ".5", "1.", "1e-9", "True", "False", "''", "'é'", "b'x'", "'a' 'b'", "None"]
)
TEMPLATES = [
    "({}+{})",
    "(-{})",
    "[{},{}]",
    "{{}:{}}",
    "(a if{}else{})",
    "(lambda b={}:{})",
    "a[{}:{}]",
    "f(b={})",
    "f'é {({})} 1'",
    "f'{({}):\\N{EM DASH}>9}'",
]


def join(*parts: str) -> str:
    """Join source fragments, with a space only where two words would run together."""
    text = ""
    for part in parts:
        text += " " + part if text[-1:].isalnum() and part[:1].isalnum() else part
    return text


def fill(template: str, values: list[str]) -> str:
    """Put the values in the template's slots; unlike ``str.format``, keep words apart."""
    first, *rest = template.split("{}")
    parts = [first, *(part for pair in zip(values, rest, strict=False) for part in pair)]
    return join(*parts)


def compound(inner: st.SearchStrategy[str]) -> st.SearchStrategy[str]:
    """Build the expressions that hold literals, with gaps around each of them."""
    padded = st.builds(join, GAP, inner, GAP)
    return st.builds(fill, st.sampled_from(TEMPLATES), st.lists(padded, min_size=2, max_size=2))


@pytest.mark.filterwarnings("ignore:invalid decimal literal:SyntaxWarning")
@given(st.recursive(LITERAL, compound, max_leaves=10))
def test_every_mutant_changes_exactly_one_literal(expression: str) -> None:
    source = f"x = ({expression})"
    mutants = constant_mutants(source)
    dumps = [ast.dump(ast.parse(mutant.source)) for mutant in mutants]
    assert sorted(dumps) == sorted(trees_with_one_change(source))
    positions = [(mutant.start.line, mutant.start.column) for mutant in mutants]
    assert positions == sorted(set(positions))
