"""Arithmetic mutants: which operators change, what they become, and that grouping is kept."""

import ast

import pytest
from hypothesis import given
from hypothesis import strategies as st

from redgreen_lm.mutation.arithmetic import arithmetic_mutants
from redgreen_lm.mutation.source import Position

SWAPPED: dict[type[ast.operator], type[ast.operator]] = {
    ast.Add: ast.Sub,
    ast.Sub: ast.Add,
    ast.Mult: ast.Div,
    ast.Div: ast.Mult,
    ast.FloorDiv: ast.Div,
    ast.Mod: ast.Mult,
    ast.Pow: ast.Mult,
}


def mutated_sources(source: str) -> list[str]:
    return [mutant.source for mutant in arithmetic_mutants(source)]


def trees_with_one_swap(source: str) -> list[str]:
    """Return a dump of the parsed source for each operator, with only that operator swapped."""
    count = sum(isinstance(node, ast.BinOp | ast.AugAssign) for node in ast.walk(ast.parse(source)))
    dumps = []
    for index in range(count):
        tree = ast.parse(source)
        nodes = [node for node in ast.walk(tree) if isinstance(node, ast.BinOp | ast.AugAssign)]
        nodes[index].op = SWAPPED[type(nodes[index].op)]()
        dumps.append(ast.dump(tree))
    return dumps


@pytest.mark.parametrize(
    ("original", "replacement"),
    [("+", "-"), ("-", "+"), ("*", "/"), ("/", "*"), ("//", "/"), ("%", "*")],
)
def test_each_operator_is_replaced_in_place(original: str, replacement: str) -> None:
    (mutant,) = arithmetic_mutants(f"ok = n {original} 10\n")
    assert mutant.operator == "arithmetic"
    assert (mutant.original, mutant.replacement) == (original, replacement)
    assert mutant.start == Position(line=1, column=8)
    assert mutant.end == Position(line=1, column=8 + len(original))
    assert mutant.source == f"ok = n {replacement} 10\n"


@pytest.mark.parametrize(
    ("original", "replacement"),
    [
        ("+=", "-="),
        ("-=", "+="),
        ("*=", "/="),
        ("/=", "*="),
        ("//=", "/="),
        ("%=", "*="),
        ("**=", "*="),
    ],
)
def test_augmented_assignments_are_replaced_in_place(original: str, replacement: str) -> None:
    (mutant,) = arithmetic_mutants(f"s[0] {original} 10\n")
    assert (mutant.original, mutant.replacement) == (original, replacement)
    assert mutant.start == Position(line=1, column=6)
    assert mutant.source == f"s[0] {replacement} 10\n"


def test_a_power_is_replaced_as_a_whole_in_parentheses() -> None:
    (_, mutant) = arithmetic_mutants("x = y\nx / (é)  ** 2")
    assert (mutant.original, mutant.replacement) == ("(é)  ** 2", "((é)  * 2)")
    assert mutant.start == Position(line=2, column=5)
    assert mutant.end == Position(line=2, column=14)
    assert mutant.source == "x = y\nx / ((é)  * 2)"


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("-a ** b", ["-(a * b)"]),
        ("a ** -b", ["(a * -b)"]),
        ("a ** b ** c", ["(a * b ** c)", "a ** (b * c)"]),
        ("a % b ** c", ["a * b ** c", "a % (b * c)"]),
        ("a - b + c", ["a + b + c", "a - b - c"]),
        ("a - (b + c)", ["a + (b + c)", "a - (b - c)"]),
    ],
)
def test_the_grouping_of_the_expression_is_kept(source: str, expected: list[str]) -> None:
    assert mutated_sources(source) == expected


@pytest.mark.parametrize(
    "source",
    [
        "",
        "-a, +a, ~a",
        "a | b & c ^ d",
        "a << b >> c",
        "a @ b",
        "a @= b",
        "a |= b",
        "f(*a, **b)",
        "a < b",
        "# a + b",
        "x = 'a + b'",
    ],
)
def test_source_without_arithmetic_has_no_mutants(source: str) -> None:
    assert arithmetic_mutants(source) == ()


@pytest.mark.parametrize(
    "source",
    [
        "'n: ' + n",
        "n + 'px' + m",
        "n + (m + b'')",
        "'%d of %d' % (i, n)",
        "'%(n)d' % {'n': n}",
        "'%(n)d' % {k: n for k in a}",
        "a % 'x'",
        "({1} | a) - b",
        "f'{n}' * 2",
        "[0] * n",
        "(a,) + b",
        "[i for i in a] + b",
        "a - {1}",
        "a - {i for i in b}",
        "text += 'x'",
        "text += n * ' '",
    ],
)
def test_arithmetic_on_written_out_collections_is_skipped(source: str) -> None:
    assert arithmetic_mutants(source) == ()


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("'%d items' % n", ["'%d items' * n"]),
        ("b'%d' % n + b", ["b'%d' * n + b"]),
        ("('%d' + s) % n", ["('%d' + s) * n"]),
        ("m @ [1, 2] + b", ["m @ [1, 2] - b"]),
        ("m @ [1, 2] @ b * c", ["m @ [1, 2] @ b / c"]),
    ],
)
def test_operators_whose_replacement_can_succeed_are_not_skipped(
    source: str, expected: list[str]
) -> None:
    assert mutated_sources(source) == expected


def test_the_echoed_text_of_a_self_documenting_f_string_follows_the_change() -> None:
    assert mutated_sources("f'{a + b=}'") == ["f'{a - b=}'"]


def test_arithmetic_inside_a_collection_is_mutated() -> None:
    assert mutated_sources("[a + 1] * n + f'{b - 1}' + s[c * 2]") == [
        "[a - 1] * n + f'{b - 1}' + s[c * 2]",
        "[a + 1] * n + f'{b + 1}' + s[c * 2]",
        "[a + 1] * n + f'{b - 1}' + s[c / 2]",
    ]


def test_nested_scopes_are_mutated_in_source_order() -> None:
    source = """\
class Grid:
    cells = width * 2

    def step(self, n=low - 1):
        total = 0
        for x in (y % 3 for y in n):
            total += x
        return lambda z: z // 5
"""
    mutants = arithmetic_mutants(source)
    assert [(mutant.start.line, mutant.original) for mutant in mutants] == [
        (2, "*"),
        (4, "-"),
        (6, "%"),
        (7, "+="),
        (8, "//"),
    ]


def test_a_long_sum_does_not_exhaust_the_stack() -> None:
    terms = 2000
    assert len(arithmetic_mutants(" + ".join(["a"] * terms))) == terms - 1
    assert arithmetic_mutants(" + ".join(["''", *["a"] * terms])) == ()


def test_source_that_does_not_parse_is_an_error() -> None:
    with pytest.raises(SyntaxError):
        arithmetic_mutants("a + ")


GAP = st.sampled_from(["", " ", "\n", " # + é **\n", " # x\r", "\x0c", "\\\n"])
OPERATOR = st.sampled_from(["+", "-", "*", "/", "//", "%", "**"])
LEAF = st.sampled_from(["a", "é", "1.5", "f(x)", "s[1:]", "-n", "~n"])


def compound(inner: st.SearchStrategy[str]) -> st.SearchStrategy[str]:
    """Build unparenthesised operator chains and the expressions that can hold them."""
    link = st.tuples(GAP, OPERATOR, GAP, inner).map("".join)
    chain = st.tuples(inner, st.lists(link, min_size=1, max_size=3).map("".join)).map("".join)
    return st.one_of(
        chain,
        chain.map("({})".format),
        chain.map("-({})".format),
        chain.map("f(lambda: {}, 0)".format),
    )


@given(st.recursive(LEAF, compound, max_leaves=10), st.sampled_from(["({})", "n **= ({})"]))
def test_every_mutant_swaps_exactly_one_operator(expression: str, template: str) -> None:
    source = template.format(expression)
    mutants = arithmetic_mutants(source)
    dumps = [ast.dump(ast.parse(mutant.source)) for mutant in mutants]
    assert sorted(dumps) == sorted(trees_with_one_swap(source))
    positions = [(mutant.start.line, mutant.start.column) for mutant in mutants]
    assert positions == sorted(set(positions))
