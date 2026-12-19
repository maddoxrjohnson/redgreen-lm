"""Comparison boundary mutants: which operators change, where, and that nothing else does."""

import ast

import pytest
from hypothesis import given
from hypothesis import strategies as st

from redgreen_lm.mutation.comparison import comparison_boundary_mutants
from redgreen_lm.mutation.source import Position, SourceText

SWAPPED: dict[type[ast.cmpop], type[ast.cmpop]] = {
    ast.Lt: ast.LtE,
    ast.LtE: ast.Lt,
    ast.Gt: ast.GtE,
    ast.GtE: ast.Gt,
}


def mutated_sources(source: str) -> list[str]:
    return [mutant.source for mutant in comparison_boundary_mutants(source)]


def starts(source: str) -> list[tuple[int, int]]:
    return [
        (mutant.start.line, mutant.start.column) for mutant in comparison_boundary_mutants(source)
    ]


def comparison_operators(tree: ast.AST) -> list[type[ast.cmpop]]:
    """Return every comparison operator in the tree, in the order ``ast.walk`` finds them."""
    return [type(op) for node in ast.walk(tree) if isinstance(node, ast.Compare) for op in node.ops]


@pytest.mark.parametrize(
    ("original", "replacement"), [("<", "<="), ("<=", "<"), (">", ">="), (">=", ">")]
)
def test_each_ordering_operator_swaps_with_its_boundary_neighbour(
    original: str, replacement: str
) -> None:
    (mutant,) = comparison_boundary_mutants(f"ok = n {original} 10\n")
    assert mutant.operator == "comparison_boundary"
    assert (mutant.original, mutant.replacement) == (original, replacement)
    assert mutant.start == Position(line=1, column=8)
    assert mutant.end == Position(line=1, column=8 + len(original))
    assert mutant.source == f"ok = n {replacement} 10\n"


@pytest.mark.parametrize(
    "source",
    [
        "",
        "total = a + b\n",
        "a == b != c\n",
        "a is b is not c\n",
        "a in b not in c\n",
        "a << b >> c\n",
        "def f(a) -> int: ...\n",
        "# a < b\n",
        "text = 'a < b'\n",
        "x: 'a < b' = 1\n",
        "f'{a:<10}'\n",
    ],
)
def test_source_without_ordering_comparisons_has_no_mutants(source: str) -> None:
    assert comparison_boundary_mutants(source) == ()


def test_a_chain_gets_one_mutant_per_ordering_operator() -> None:
    assert mutated_sources("0 <= i < n == m > k") == [
        "0 < i < n == m > k",
        "0 <= i <= n == m > k",
        "0 <= i < n == m >= k",
    ]


def test_comparisons_inside_comparisons_are_in_source_order() -> None:
    assert mutated_sources("(a < b) < f(c > d)") == [
        "(a <= b) < f(c > d)",
        "(a < b) <= f(c > d)",
        "(a < b) < f(c >= d)",
    ]


def test_nested_scopes_are_mutated_in_source_order() -> None:
    source = """\
@register(limit < 1)
class Window:
    wide = size > 2

    async def clip(self, n=low <= 3):
        def inner(x):
            return [y for y in x if y >= 4]

        return lambda z: z < 5


assert Window.wide > 6
"""
    mutants = comparison_boundary_mutants(source)
    assert [(mutant.start.line, mutant.original) for mutant in mutants] == [
        (1, "<"),
        (3, ">"),
        (5, "<="),
        (7, ">="),
        (9, "<"),
        (12, ">"),
    ]
    lines = source.splitlines()
    for mutant in mutants:
        changed = [
            number
            for number, (before, after) in enumerate(
                zip(lines, mutant.source.splitlines(), strict=True), start=1
            )
            if before != after
        ]
        assert changed == [mutant.start.line]


def test_text_between_the_operands_is_kept() -> None:
    source = "ok = (\n    (a)  # at most <=, not >\n    < # (strict)\n    (b)\n)\n"
    (mutant,) = comparison_boundary_mutants(source)
    assert mutant.start == Position(line=3, column=5)
    assert mutant.source == source.replace("    < #", "    <= #")


def test_a_line_continuation_can_surround_the_operator() -> None:
    assert mutated_sources("a \\\n  >= \\\n  b") == ["a \\\n  > \\\n  b"]


@pytest.mark.parametrize(
    ("source", "start"),
    [("(a\n< b)", (2, 1)), ("(a # x\r< b)", (2, 1)), ("(a \x0c< b)", (1, 5))],
)
def test_unusual_gaps_keep_exact_positions(source: str, start: tuple[int, int]) -> None:
    assert starts(source) == [start]
    assert mutated_sources(source) == [source.replace("<", "<=")]


def test_columns_count_characters_not_bytes() -> None:
    source = "é = '日本'; é < ß <= '🙂' > z"
    assert mutated_sources(source) == [
        "é = '日本'; é <= ß <= '🙂' > z",
        "é = '日本'; é < ß < '🙂' > z",
        "é = '日本'; é < ß <= '🙂' >= z",
    ]
    assert starts(source) == [(1, 13), (1, 17), (1, 24)]


def test_lines_are_counted_as_the_parser_counts_them() -> None:
    # Form feeds and other separators that str.splitlines honours do not end a Python line.
    source = "'\x0c\x1c\u2028'\ra < b\r\nc < d\n\x0ce < f"
    assert starts(source) == [(2, 3), (3, 3), (4, 4)]
    assert mutated_sources(source)[1] == source.replace("c < d", "c <= d")


def test_expressions_inside_f_strings_are_mutated() -> None:
    source = "f'é {a < b:<4} < {f\"{c > d}\"}'"
    assert mutated_sources(source) == [
        "f'é {a <= b:<4} < {f\"{c > d}\"}'",
        "f'é {a < b:<4} < {f\"{c >= d}\"}'",
    ]


def test_source_that_does_not_parse_is_an_error() -> None:
    with pytest.raises(SyntaxError):
        comparison_boundary_mutants("a < ")


@pytest.mark.parametrize(
    ("parsed", "text", "error"),
    [
        ("a <= b", "a <= b", "no single '<'"),
        ("a <   b", "a < , b", "no single '<'"),
        ("a   < b", "a , < b", "no single '<'"),
        ("a <   b", "a < < b", "no single '<'"),
        ("(a\n< b)", "a", "no line 2"),
        # Time must not grow exponentially with the length of a gap that does not match.
        (f"a{' ' * 5000}< b", f"a{' ' * 5000}, b", "no single '<'"),
    ],
)
def test_operands_without_the_operator_between_them_are_refused(
    parsed: str, text: str, error: str
) -> None:
    node = ast.parse(parsed, mode="eval").body
    assert isinstance(node, ast.Compare)
    with pytest.raises(ValueError, match=error):
        SourceText(text).operator_span(node.left, "<", node.comparators[0])


def test_operands_without_positions_are_refused() -> None:
    with pytest.raises(ValueError, match="no end position"):
        SourceText("a < b").operator_span(ast.Name("a"), "<", ast.Name("b"))


GAP = st.sampled_from(["", " ", "\n", " # < é\n", " # x\r", "\x0c", "\\\n", "\r\n\t"])
OPERATOR = st.sampled_from(["<", "<=", ">", ">=", "==", "!=", " in ", " is not "])
LEAF = st.sampled_from(["a", "é", "1.5", "'<日'", "f(x)", "s[1:]", "-n"])


def compound(inner: st.SearchStrategy[str]) -> st.SearchStrategy[str]:
    """Build comparison chains and the expressions that can hold them."""
    link = st.tuples(GAP, OPERATOR, GAP, inner).map("".join)
    chain = st.tuples(inner, st.lists(link, min_size=1, max_size=3).map("".join)).map("".join)
    return st.one_of(
        chain.map("({})".format),
        chain.map("(lambda: ({}))".format),
        chain.map("[y for y in z if ({})]".format),
    )


@given(st.recursive(LEAF, compound, max_leaves=12))
def test_every_mutant_changes_exactly_one_operator(expression: str) -> None:
    before = comparison_operators(ast.parse(expression))
    mutants = comparison_boundary_mutants(expression)
    assert len(mutants) == sum(op in SWAPPED for op in before)
    changed_at = []
    for mutant in mutants:
        after = comparison_operators(ast.parse(mutant.source))
        (index,) = (
            i for i, pair in enumerate(zip(before, after, strict=True)) if pair[0] is not pair[1]
        )
        assert after[index] is SWAPPED[before[index]]
        changed_at.append(index)
    assert len(set(changed_at)) == len(mutants)
    positions = [(mutant.start.line, mutant.start.column) for mutant in mutants]
    assert positions == sorted(set(positions))
