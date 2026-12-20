"""Logical mutants: which operators change, what they become, and that operands stay whole."""

import ast

import pytest
from hypothesis import given
from hypothesis import strategies as st

from redgreen_lm.mutation.logical import logical_mutants
from redgreen_lm.mutation.source import Position


def mutated_sources(source: str) -> list[str]:
    return [mutant.source for mutant in logical_mutants(source)]


def group(op: ast.boolop, values: list[ast.expr]) -> ast.expr:
    return values[0] if len(values) == 1 else ast.BoolOp(op, values)


class Swap(ast.NodeTransformer):
    """Swaps the logical operator with the given number, and counts the operators it passes."""

    def __init__(self, target: int) -> None:
        self.target = target
        self.count = 0

    def visit_BoolOp(self, node: ast.BoolOp) -> ast.expr:
        self.generic_visit(node)
        index = self.target - self.count
        self.count += len(node.values) - 1
        if not 0 <= index < len(node.values) - 1:
            return node
        before, after = node.values[: index + 1], node.values[index + 1 :]
        if isinstance(node.op, ast.And):
            return ast.BoolOp(ast.Or(), [group(ast.And(), before), group(ast.And(), after)])
        pair = ast.BoolOp(ast.And(), [before[-1], after[0]])
        return group(ast.Or(), [*before[:-1], pair, *after[1:]])


class Flatten(ast.NodeTransformer):
    """Merges nested chains of one operator, whose grouping has no effect."""

    def visit_BoolOp(self, node: ast.BoolOp) -> ast.expr:
        self.generic_visit(node)
        values: list[ast.expr] = []
        for value in node.values:
            if isinstance(value, ast.BoolOp) and type(value.op) is type(node.op):
                values.extend(value.values)
            else:
                values.append(value)
        return ast.BoolOp(node.op, values)


def flat_dump(tree: ast.AST) -> str:
    return ast.dump(Flatten().visit(tree))


def trees_with_one_swap(source: str) -> list[str]:
    """Return a dump of the parsed source for each operator, with only that operator swapped."""
    counter = Swap(-1)
    counter.visit(ast.parse(source))
    return [flat_dump(Swap(index).visit(ast.parse(source))) for index in range(counter.count)]


@pytest.mark.parametrize(("original", "replacement"), [("and", "or"), ("or", "and")])
def test_each_operator_is_replaced_in_place(original: str, replacement: str) -> None:
    (mutant,) = logical_mutants(f"ok = n {original} m\n")
    assert mutant.operator == "logical"
    assert (mutant.original, mutant.replacement) == (original, replacement)
    assert mutant.start == Position(line=1, column=8)
    assert mutant.end == Position(line=1, column=8 + len(original))
    assert mutant.source == f"ok = n {replacement} m\n"


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("a and b and c", ["a or (b and c)", "(a and b) or c"]),
        ("a or b or c", ["(a and b) or c", "a or (b and c)"]),
        ("a and b or c", ["(a or b) or c", "(a and b) and c"]),
        ("a or b and c", ["a and (b and c)", "a or (b or c)"]),
        ("(a or b) and c", ["(a and b) and c", "(a or b) or c"]),
        ("a or b and c or d", ["(a and b and c) or d", "a or b or c or d", "a or (b and c and d)"]),
        ("not a and b", ["(not a) or b"]),
        ("a == b or c", ["(a == b) and c"]),
        ("a if b and c else d", ["a if (b or c) else d"]),
        ("lambda: a or b", ["lambda: (a and b)"]),
    ],
)
def test_operands_are_never_split(source: str, expected: list[str]) -> None:
    mutants = [flat_dump(ast.parse(mutant)) for mutant in mutated_sources(source)]
    assert mutants == [flat_dump(ast.parse(text)) for text in expected]


@pytest.mark.parametrize(
    "source",
    [
        "",
        "not a",
        "a & b | c",
        "a < b < c",
        "a &= b",
        "any(a) if all(b) else android",
        "# a and b",
        "x = 'a or b'",
        "x: 'a or b' = 1",
    ],
)
def test_source_without_logical_operators_has_no_mutants(source: str) -> None:
    assert logical_mutants(source) == ()


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("0and b", "0 or b"),
        ("0x1or b", "0x1 and b"),
        ("0xfor b", "0xf and b"),
        ("0xFor b", "0xF and b"),
        ("1and b", "1 or b"),
        ("'a'and'b'", "'a'or'b'"),
        ("(a)or(b)", "(a)and(b)"),
        ("[a]and-b", "[a]or-b"),
        ("a or.5", "a and.5"),
    ],
)
@pytest.mark.filterwarnings("ignore:invalid (decimal|hexadecimal) literal:SyntaxWarning")
def test_touching_tokens_stay_apart(source: str, expected: str) -> None:
    assert mutated_sources(source) == [expected]
    assert flat_dump(ast.parse(expected)) == trees_with_one_swap(source)[0]


def test_operators_are_found_between_comments_and_line_breaks() -> None:
    source = "x = (é # and\r\n  and ( # or\n  b) \\\n  or c)\n"
    mutants = logical_mutants(source)
    assert [(mutant.start, mutant.end) for mutant in mutants] == [
        (Position(2, 3), Position(2, 6)),
        (Position(4, 3), Position(4, 5)),
    ]
    assert mutants[0].source == source.replace("  and (", "  or (")
    assert mutants[1].source == source.replace("  or c", "  and c")


def test_operators_inside_f_strings_are_swapped() -> None:
    source = "f'é and {a and b:<4} {c or d=}'"
    assert mutated_sources(source) == [
        source.replace("a and b", "a or b"),
        source.replace("c or d", "c and d"),
    ]


def test_nested_scopes_are_mutated_in_source_order() -> None:
    source = """\
class Grid:
    size = width or 2

    def step(self, n=low and 1):
        while n and self.size:
            n = [x for x in n if x or n]
        return lambda z: z and f(z or n)

limit = low or 9
"""
    mutants = logical_mutants(source)
    assert [(mutant.start.line, mutant.original) for mutant in mutants] == [
        (2, "or"),
        (4, "and"),
        (5, "and"),
        (6, "or"),
        (7, "and"),
        (7, "or"),
        (9, "or"),
    ]


def test_source_that_does_not_parse_is_an_error() -> None:
    with pytest.raises(SyntaxError):
        logical_mutants("a and ")


GAP = st.sampled_from(["", " ", "\n", " # and é\n", " # or\r", "\x0c", "\\\n"])
OPERATOR = st.sampled_from(["and", "or"])
LEAF = st.sampled_from(["a", "é", "1", "'<日'", "[b]", "f(x)", "-n", "not n", "a<b"])


def join(*parts: str) -> str:
    """Join source fragments, with a space only where two words would run together."""
    text = ""
    for part in parts:
        text += " " + part if text[-1:].isalnum() and part[:1].isalnum() else part
    return text


def compound(inner: st.SearchStrategy[str]) -> st.SearchStrategy[str]:
    """Build unparenthesised operator chains and the expressions that can hold them."""
    link = st.builds(join, GAP, OPERATOR, GAP, inner)
    links = st.lists(link, min_size=1, max_size=3).map(lambda parts: join(*parts))
    chain = st.builds(join, inner, links)
    return st.one_of(
        chain,
        chain.map("({})".format),
        chain.map("not({})".format),
        chain.map("f(lambda:({}), 0)".format),
        chain.map("(a if({})else b)".format),
    )


@given(st.recursive(LEAF, compound, max_leaves=10))
def test_every_mutant_swaps_exactly_one_operator(expression: str) -> None:
    source = f"({expression})"
    mutants = logical_mutants(source)
    dumps = [flat_dump(ast.parse(mutant.source)) for mutant in mutants]
    assert sorted(dumps) == sorted(trees_with_one_swap(source))
    positions = [(mutant.start.line, mutant.start.column) for mutant in mutants]
    assert positions == sorted(set(positions))
