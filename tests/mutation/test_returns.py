"""Changed return mutants: which returns change, how the value is replaced, and what stays."""

import ast
import re

import pytest
from hypothesis import given
from hypothesis import strategies as st

from redgreen_lm.mutation.returns import changed_return_mutants
from redgreen_lm.mutation.source import Position


def targets(tree: ast.AST) -> list[ast.Return]:
    """Return each return with a computed value, in source order."""
    found = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Return)
        and node.value is not None
        and not isinstance(node.value, ast.Constant)
    ]
    return sorted(found, key=lambda node: (node.lineno, node.col_offset))


def trees_with_one_change(source: str) -> list[str]:
    """Return a dump of the parsed source for each target, with only its value set to None."""
    dumps = []
    for index in range(len(targets(ast.parse(source)))):
        tree = ast.parse(source)
        targets(tree)[index].value = ast.Constant(None)
        dumps.append(ast.dump(tree))
    return dumps


def checked_sources(source: str) -> list[str]:
    """Return the mutated sources, after checking that each changes exactly one value."""
    sources = [mutant.source for mutant in changed_return_mutants(source)]
    assert [ast.dump(ast.parse(text)) for text in sources] == trees_with_one_change(source)
    return sources


@pytest.mark.parametrize(
    ("value", "replacement"),
    [
        ("x", "None"),
        ("f(é, 1)", "None"),
        ("(x)", "(None)"),
        ("((x))", "((None))"),
        ("(\n        x  # c\n    )", "(\n        None  # c\n    )"),
        ("(a, b)", "None"),
        ("(\n        a,\n        b,\n    )", "None"),
        ("a, b", "None"),
        ("*a, b", "None"),
        ("a +\\\n        b", "None"),
        ("\\\n        x", "\\\n        None"),
        ("-1", "None"),
        ("f'é{x}'", "None"),
        ("1, 'a'", "None"),
        ("not x", "None"),
        ("lambda: 1", "None"),
        ("a if b else c", "None"),
    ],
)
def test_each_value_becomes_none(value: str, replacement: str) -> None:
    source = f"def f(é):\n    return {value}\n"
    assert checked_sources(source) == [f"def f(é):\n    return {replacement}\n"]


@pytest.mark.parametrize(
    ("value", "replacement"),
    [
        ("[1]", " None"),
        ("-x", " None"),
        ("{a}", " None"),
        ("~x", " None"),
        ("*a, b", " None"),
        ("(a, b)", " None"),
        ("(x)", "(None)"),
        ("((x))", "((None))"),
        ("(\n        x\n    )", "(\n        None\n    )"),
    ],
)
def test_a_value_that_touches_the_keyword_keeps_it_apart(value: str, replacement: str) -> None:
    source = f"def f():\n    return{value}\n"
    assert checked_sources(source) == [f"def f():\n    return{replacement}\n"]


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("def f():\n    return x; y = 1\n", "def f():\n    return None; y = 1\n"),
        ("def f():\n    return x;\n", "def f():\n    return None;\n"),
        ("def f():\n    return x  # y é\n", "def f():\n    return None  # y é\n"),
        ("def f():\r\n    return x\r\n    # y\r\n", "def f():\r\n    return None\r\n    # y\r\n"),
        ("def f():\r    return x\r", "def f():\r    return None\r"),
        ("def f():\\\r\n    return\\\r\n x", "def f():\\\r\n    return\\\r\n None"),
        ("def f():\r    return \\\r x\r", "def f():\r    return \\\r None\r"),
        ("def f(): return x", "def f(): return None"),
        ("if é: return x", "if é: return None"),
        ("return x", "return None"),
        ("def f():\n    return\fx\n", "def f():\n    return\fNone\n"),
        ("def f():\n    return ( x)\n", "def f():\n    return ( None)\n"),
        (
            "def f():\n    return (\n        x\n    )\n",
            "def f():\n    return (\n        None\n    )\n",
        ),
    ],
)
def test_text_around_the_value_is_kept(source: str, expected: str) -> None:
    assert checked_sources(source) == [expected]


@pytest.mark.parametrize(
    "source",
    [
        "",
        "def f():\n    return\n",
        "def f():\n    return; x = 1\n",
        "return None",
        "return ...",
        "return 0",
        "return 1.5",
        "return 2j",
        "return 'a'",
        "return 'a' 'b'",
        "return b'x'",
        "return True",
        "return False",
        "return (1)",
        "return(None)",
        "return''",
        "def f():\n    yield x\n    yield from y\n    (yield z)\n",
        "def f():\n    x = lambda: y\n    return\n",
        "x = f(1)\ny = x",
        "# return x",
        "x = 'return y'",
    ],
)
def test_source_without_a_value_to_change_has_no_mutants(source: str) -> None:
    assert changed_return_mutants(source) == ()


def test_returns_at_every_depth_are_mutated_in_source_order() -> None:
    source = """\
def f():
    def g():
        return a
    return g

class C:
    def m(self):
        return self.x

    async def n(self):
        return await self.y

    def gen(self):
        yield 1
        return z

if flag:
    return w

class D:
    return v; return u
"""
    mutants = changed_return_mutants(source)
    assert [mutant.start.line for mutant in mutants] == [3, 4, 8, 11, 15, 18, 21, 21]
    assert [mutant.original for mutant in mutants[-2:]] == ["v", "u"]
    assert len(checked_sources(source)) == 8


def test_a_mutant_says_where_the_value_is() -> None:
    (mutant,) = changed_return_mutants("def f(é):\n    é = 1; return é + 1\n")
    assert mutant.operator == "changed_return"
    assert mutant.start == Position(line=2, column=19)
    assert mutant.end == Position(line=2, column=24)
    assert (mutant.original, mutant.replacement) == ("é + 1", "None")
    assert mutant.source == "def f(é):\n    é = 1; return None\n"


def test_a_value_over_several_lines_is_replaced_whole() -> None:
    source = "def f():\r    return [\r        1,\r        2,\r    ]  # é\r"
    (mutant,) = changed_return_mutants(source)
    assert mutant.start == Position(line=2, column=12)
    assert mutant.end == Position(line=5, column=6)
    assert mutant.original == "[\r        1,\r        2,\r    ]"
    assert mutant.source == "def f():\r    return None  # é\r"


def test_source_that_does_not_parse_is_an_error() -> None:
    with pytest.raises(SyntaxError):
        changed_return_mutants("return x +")


NEWLINE = st.sampled_from(["\n", "\r\n", "\r"])
# Text written with "\n" only; each statement turns it into the line ending of its own line.
SEPARATOR = st.sampled_from([" ", "\t", "\f", "   ", " \\\n  ", "\\\n", " \\\n\t "])
VALUE = st.sampled_from(
    [
        "x",
        "f(é, 1)",
        "(x)",
        "((x))",
        "(\n x  # c é\n)",
        "(a, b)",
        "a, b",
        "*a, b",
        "a +\\\n b",
        "a + (\n b\n)",
        "-1",
        "f'é{x}'",
        "1, 2",
        "not x",
        "lambda: x",
        "None",
        "...",
        "0x1f",
        "True",
        "'a' 'b'",
        "b'x'",
    ]
)
TOUCHING = st.sampled_from(
    ["[1]", "[\n1]", "-x", "{a}", "~x", "*a, b", "(a, b)", "(x)", "(\n x\n)", "(1)", "'é'"]
)
RETURN = st.one_of(st.tuples(SEPARATOR, VALUE), st.tuples(st.just(""), TOUCHING), st.just(("", "")))
PREFIX = st.sampled_from(["", "", "é = 1; ", "if é: ", "x = 'é'; "])
ENDING = st.sampled_from(["", "", ";", "; y = 1", "  # c é", " ; return -y", "; return(y)"])
RETURN_LINE = st.builds(
    lambda prefix, pair, ending: f"{prefix}return{pair[0]}{pair[1]}{ending}",
    PREFIX,
    RETURN,
    ENDING,
)
LINE = st.one_of(RETURN_LINE, st.sampled_from(["yield x", "x = lambda: y", "pass", "(yield x)"]))
HEADER = st.sampled_from(
    ["def f():", "async def g(é):", "class C:", "if x:", "while y:", "with m:", "for i in z:"]
)


@st.composite
def block(draw: st.DrawFn, depth: int) -> list[tuple[int, str]]:
    """Return logical lines as their indentation level and text, with nested blocks."""
    lines: list[tuple[int, str]] = []
    for _ in range(draw(st.integers(1, 3))):
        if depth and draw(st.booleans()):
            lines.append((0, draw(HEADER)))
            lines += [(level + 1, text) for level, text in draw(block(depth - 1))]
        else:
            lines.append((0, draw(LINE)))
    return lines


@st.composite
def sources(draw: st.DrawFn) -> str:
    """Return a module of nested blocks with mixed line endings."""
    unit = draw(st.sampled_from(["    ", "\t"]))
    text = ""
    for level, line in draw(block(3)):
        newline = draw(NEWLINE)
        text += unit * level + line.replace("\n", newline) + newline
    return text


def offset(source: str, position: Position) -> int:
    """Convert a position to a text offset, splitting lines as the Python parser does."""
    starts = [0, *(match.end() for match in re.finditer(r"\r\n|\r|\n", source))]
    return starts[position.line - 1] + position.column - 1


@given(sources())
def test_every_mutant_changes_exactly_one_value(source: str) -> None:
    mutants = changed_return_mutants(source)
    assert [ast.dump(ast.parse(mutant.source)) for mutant in mutants] == trees_with_one_change(
        source
    )
    for mutant in mutants:
        start, end = offset(source, mutant.start), offset(source, mutant.end)
        assert mutant.original == source[start:end]
        assert mutant.source == source[:start] + mutant.replacement + source[end:]
    positions = [(mutant.start.line, mutant.start.column) for mutant in mutants]
    assert positions == sorted(set(positions))
