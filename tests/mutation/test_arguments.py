"""Swapped argument mutants: which pairs are swapped, how they move, and what stays."""

import ast
import copy
import re

import pytest
from hypothesis import given
from hypothesis import strategies as st

from redgreen_lm.mutation.arguments import swapped_argument_mutants
from redgreen_lm.mutation.source import Position


def shape(node: ast.expr) -> str:
    """Return a dump of a node that leaves out the ``u`` prefix of strings."""
    node = copy.deepcopy(node)
    for part in ast.walk(node):
        if isinstance(part, ast.Constant):
            part.kind = None
    return ast.dump(node)


def targets(tree: ast.AST) -> list[tuple[ast.Call, int]]:
    """Return each call and index of a pair of arguments to swap, in source order."""
    found = [
        (node, index)
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        for index in range(len(node.args) - 1)
        if not any(isinstance(arg, ast.Starred) for arg in node.args[index : index + 2])
        and shape(node.args[index]) != shape(node.args[index + 1])
    ]
    return sorted(
        found, key=lambda pair: (pair[0].args[pair[1]].lineno, pair[0].args[pair[1]].col_offset)
    )


def trees_with_one_change(source: str) -> list[str]:
    """Return a dump of the parsed source for each target, with only its two arguments swapped."""
    dumps = []
    for number in range(len(targets(ast.parse(source)))):
        tree = ast.parse(source)
        call, index = targets(tree)[number]
        call.args[index : index + 2] = reversed(call.args[index : index + 2])
        dumps.append(ast.dump(tree))
    return dumps


def checked_sources(source: str) -> list[str]:
    """Return the mutated sources, after checking that each swaps exactly one pair."""
    sources = [mutant.source for mutant in swapped_argument_mutants(source)]
    assert [ast.dump(ast.parse(text)) for text in sources] == trees_with_one_change(source)
    return sources


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("f(a, b)", ["f(b, a)"]),
        ("f(a, b, c)", ["f(b, a, c)", "f(a, c, b)"]),
        ("f(x, x, y)", ["f(x, y, x)"]),
        ("f([a], [a, b])", ["f([a, b], [a])"]),
        ("f(u'a', b'a')", ["f(b'a', u'a')"]),
        ("o.m(x.y, s[1:2])", ["o.m(s[1:2], x.y)"]),
        ("d[k](g(a), [i for i in y])", ["d[k]([i for i in y], g(a))"]),
        ("f(f'é{x}', lambda q: q + 1)", ["f(lambda q: q + 1, f'é{x}')"]),
        ("f(n := 1, a if b else c)", ["f(a if b else c, n := 1)"]),
        ("f(not x, -y)", ["f(-y, not x)"]),
        ("f((a), b)", ["f((b), a)"]),
        ("f(( a ), (b, c))", ["f(( (b, c) ), a)"]),
        ("f((x for x in y), z)", ["f(z, (x for x in y))"]),
        ("f((n := 1), {k: v})", ["f(({k: v}), n := 1)"]),
        ("f(é, ü)", ["f(ü, é)"]),
        ("f('a' 'b', c)", ["f(c, 'a' 'b')"]),
        ("f(1, 1.0)", ["f(1.0, 1)"]),
        ("f(1, True)", ["f(True, 1)"]),
        ("f(True, 1)", ["f(1, True)"]),
        ("f(s.x, s.y)", ["f(s.y, s.x)"]),
        ("f(g(a), g(b))", ["f(g(b), g(a))"]),
        ("f(a, b, k=1, **kw)", ["f(b, a, k=1, **kw)"]),
        ("f(a, *b, c, d, k=1)", ["f(a, *b, d, c, k=1)"]),
        ("f(a, b, *c)", ["f(b, a, *c)"]),
        ("f(*g(a), h[1], o.p, k=1)", ["f(*g(a), o.p, h[1], k=1)"]),
        ("x = f'{g(a, b)}'", ["x = f'{g(b, a)}'"]),
        (
            "@d(a, b)\ndef g(x=h(c, e)): pass",
            ["@d(b, a)\ndef g(x=h(c, e)): pass", "@d(a, b)\ndef g(x=h(e, c)): pass"],
        ),
        (
            "class C(A, B, metaclass=m(a, b)): x = f(c, d)",
            [
                "class C(A, B, metaclass=m(b, a)): x = f(c, d)",
                "class C(A, B, metaclass=m(a, b)): x = f(d, c)",
            ],
        ),
        ("[f(a, i) for i in y]", ["[f(i, a) for i in y]"]),
        ("g = lambda: f(a, b)", ["g = lambda: f(b, a)"]),
        ("async def g():\n    f(await a, b)\n", ["async def g():\n    f(b, await a)\n"]),
    ],
)
def test_each_pair_of_neighbours_is_swapped(source: str, expected: list[str]) -> None:
    assert checked_sources(source) == expected


@pytest.mark.parametrize(
    ("arguments", "expected"),
    [
        ("(yield), x", "(x), (yield)"),
        ("x, (yield)", "(yield), (x)"),
        ("(yield a), g(b)", "(g(b)), (yield a)"),
        ("(yield from a), b", "(b), (yield from a)"),
        ("a, (yield from b)", "(yield from b), (a)"),
        ("(yield a), (yield from b)", "((yield from b)), ((yield a))"),
    ],
)
def test_a_moved_yield_keeps_its_parentheses(arguments: str, expected: str) -> None:
    source = f"def g():\n    f({arguments})\n"
    assert checked_sources(source) == [f"def g():\n    f({expected})\n"]


@pytest.mark.parametrize(
    "source",
    [
        "",
        "f()",
        "f(a)",
        "f(g(a))",
        "f(x for x in y)",
        "f(x, x)",
        "f(x, (x))",
        "f(1, 0x1)",
        "f(1.0, 1.0)",
        "f(1000, 0x3E8)",
        "f(u'a', 'a')",
        "f(s.x, s.x)",
        "f(g(a)[1], (g(a)[1]))",
        "def g():\n    f((yield), (yield))\n",
        "f(*a, b)",
        "f(a, *b)",
        "f(*a, *b)",
        "f(*g(a), h[1])",
        "f(o.p, *s[1:])",
        "f(a, k=b)",
        "f(a, **kw)",
        "f(a, k=1, *b, **kw)",
        "f(a=1, b=2)",
        "f(**a, **b)",
        "class C(A, B): pass",
        "x[a, b]",
        "a - b",
        "a < b",
        "(a, b)",
        "# f(a, b)",
        "x = 'f(a, b)'",
    ],
)
def test_source_without_a_pair_to_swap_has_no_mutants(source: str) -> None:
    assert swapped_argument_mutants(source) == ()


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("f(a,b)", "f(b,a)"),
        ("f(a , b)", "f(b , a)"),
        ("f(a,\fb)", "f(b,\fa)"),
        ("f(a,  # c é\n  b)", "f(b,  # c é\n  a)"),
        ("f(a,  # c \\\n  b)", "f(b,  # c \\\n  a)"),
        ("f(a \\\n, b)", "f(b \\\n, a)"),
        ("f(a,\\\n b)", "f(b,\\\n a)"),
        ("f(\r\n    a,\r\n    b,\r\n)", "f(\r\n    b,\r\n    a,\r\n)"),
        ("f(\r    a,  # c\r    b\r)\r", "f(\r    b,  # c\r    a\r)\r"),
        ("f(a, [\n    1,\n])", "f([\n    1,\n], a)"),
        ("f((\n    a  # c\n), b)", "f((\n    b  # c\n), a)"),
    ],
)
def test_text_between_the_arguments_is_kept(source: str, expected: str) -> None:
    assert checked_sources(source) == [expected]


def test_an_argument_too_deep_for_recursion_is_swapped() -> None:
    chain = " + ".join(["a"] * 1000)
    mutants = swapped_argument_mutants(f"f({chain}, b)")
    assert [mutant.source for mutant in mutants] == [f"f(b, {chain})"]


def test_the_echoed_text_of_a_self_documenting_f_string_follows_the_change() -> None:
    assert [mutant.source for mutant in swapped_argument_mutants("f'{g(a, b)=}'")] == [
        "f'{g(b, a)=}'"
    ]


def test_calls_at_every_depth_are_mutated_in_source_order() -> None:
    assert checked_sources("f(g(a, b), c)") == ["f(c, g(a, b))", "f(g(b, a), c)"]
    assert checked_sources("f(a, b)(c, d)") == ["f(b, a)(c, d)", "f(a, b)(d, c)"]
    assert checked_sources("f(a, g(b, c))") == ["f(g(b, c), a)", "f(a, g(c, b))"]
    source = "x = f(\n    g(a, h(b, c)),\n    d,\n)\n"
    mutants = swapped_argument_mutants(source)
    assert [mutant.original for mutant in mutants] == [
        "g(a, h(b, c)),\n    d",
        "a, h(b, c)",
        "b, c",
    ]
    assert len(checked_sources(source)) == 3


def test_a_mutant_says_where_the_pair_is() -> None:
    (mutant,) = swapped_argument_mutants("é = 1; g(é,  # c\n  h(1))\n")
    assert mutant.operator == "swapped_arguments"
    assert mutant.start == Position(line=1, column=10)
    assert mutant.end == Position(line=2, column=7)
    assert mutant.original == "é,  # c\n  h(1)"
    assert mutant.replacement == "h(1),  # c\n  é"
    assert mutant.source == "é = 1; g(h(1),  # c\n  é)\n"


def test_a_mutant_with_a_yield_says_where_the_pair_is() -> None:
    (mutant,) = swapped_argument_mutants("def é():\n    f((yield é), x)\n")
    assert mutant.start == Position(line=2, column=8)
    assert mutant.end == Position(line=2, column=19)
    assert (mutant.original, mutant.replacement) == ("yield é), x", "x), (yield é)")


def test_source_that_does_not_parse_is_an_error() -> None:
    with pytest.raises(SyntaxError):
        swapped_argument_mutants("f(a, b")


NEWLINE = st.sampled_from(["\n", "\r\n", "\r"])
# Text written with "\n" only; each source turns it into one line ending. Continuation lines use
# spaces only, since a tab there can raise TabError.
COMMA = st.sampled_from(
    [", ", ",", " , ", ",\f", ",\n  ", ", # c é\n  ", ",  # c \\\n ", " \\\n, ", ",\\\n  "]
)
ATOM = st.sampled_from(
    [
        "x",
        "é",
        "1",
        "0x1",
        "1.0",
        "(x)",
        "( (x) )",
        "(a, b)",
        "(i for i in y)",
        "[i for i in y]",
        "(yield)",
        "(yield é)",
        "(yield from z)",
        "(n := 1)",
        "lambda: x",
        "a if b else c",
        "s[1:2]",
        "o.m",
        "f'é{x}'",
        "-x",
        "(\n x  # c\n)",
    ]
)


@st.composite
def call(draw: st.DrawFn, depth: int) -> str:
    """Return a call whose positional arguments may be starred or nested calls."""
    argument = st.one_of(ATOM, call(depth - 1)) if depth else ATOM
    # A bare ":=" is a valid positional argument, but not a keyword value or starred.
    bare = st.just("n := 2")
    positional = draw(st.lists(st.one_of(argument, bare, argument.map("*{}".format)), max_size=4))
    keywords = [f"k{index}={draw(argument)}" for index in range(draw(st.integers(0, 2)))]
    if draw(st.booleans()):
        keywords.append("**kw")
    text = ""
    for index, item in enumerate(positional + keywords):
        text += (draw(COMMA) if index else "") + item
    return draw(st.sampled_from(["f", "o.m", "g(a)", "d[k]"])) + f"({text})"


@st.composite
def sources(draw: st.DrawFn) -> str:
    """Return a generator function made of calls, with one line ending throughout."""
    lines = draw(st.lists(call(2), min_size=1, max_size=3))
    text = "def é():\n" + "".join(f"    x = {line}\n" for line in lines)
    return text.replace("\n", draw(NEWLINE))


def offset(source: str, position: Position) -> int:
    """Convert a position to a text offset, splitting lines as the Python parser does."""
    starts = [0, *(match.end() for match in re.finditer(r"\r\n|\r|\n", source))]
    return starts[position.line - 1] + position.column - 1


@given(sources())
def test_every_mutant_swaps_exactly_one_pair(source: str) -> None:
    mutants = swapped_argument_mutants(source)
    assert [ast.dump(ast.parse(mutant.source)) for mutant in mutants] == trees_with_one_change(
        source
    )
    for mutant in mutants:
        start, end = offset(source, mutant.start), offset(source, mutant.end)
        assert mutant.original == source[start:end]
        assert mutant.source == source[:start] + mutant.replacement + source[end:]
    positions = [(mutant.start.line, mutant.start.column) for mutant in mutants]
    assert positions == sorted(set(positions))
