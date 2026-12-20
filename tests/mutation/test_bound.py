"""Bound mutants: which range and slice bounds change, by how much, and that grouping is kept."""

import ast

import pytest
from hypothesis import given
from hypothesis import strategies as st

from redgreen_lm.mutation.bound import bound_mutants
from redgreen_lm.mutation.constant import constant_mutants
from redgreen_lm.mutation.source import Position


def mutated_sources(source: str) -> list[str]:
    return [mutant.source for mutant in bound_mutants(source)]


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("range(n)", ["range(n - 1)"]),
        ("range(i, n)", ["range(i + 1, n)", "range(i, n - 1)"]),
        ("range(i, n, -2)", ["range(i - 1, n, -2)", "range(i, n + 1, -2)"]),
        ("range(i, n, +2)", ["range(i + 1, n, +2)", "range(i, n - 1, +2)"]),
        ("range(n, -1, -1)", ["range(n - 1, -1, -1)", "range(n, 0, -1)"]),
        ("range(i, n, -k)", ["range(i + 1, n, -k)", "range(i, n - 1, -k)"]),
        ("xs[i:]", ["xs[i + 1:]"]),
        ("xs[:n]", ["xs[:n - 1]"]),
        ("xs[i:n:(-1)]", ["xs[i - 1:n:(-1)]", "xs[i:n + 1:(-1)]"]),
        ("a[i:, :m]", ["a[i + 1:, :m]", "a[i:, :m - 1]"]),
        ("xs[i:] = ys", ["xs[i + 1:] = ys"]),
        ("del xs[:n]", ["del xs[:n - 1]"]),
        ("xs[ys[i:]:n]", ["xs[ys[i:] + 1:n]", "xs[ys[i + 1:]:n]", "xs[ys[i:]:n - 1]"]),
        ("range(len(xs[:n]))", ["range(len(xs[:n]) - 1)", "range(len(xs[:n - 1]))"]),
        ("f'{xs[i:]:>{n}}'", ["f'{xs[i + 1:]:>{n}}'"]),
        ("f'é {xs[:n]=}'", ["f'é {xs[:n - 1]=}'"]),
    ],
)
def test_each_start_and_stop_is_off_by_one(source: str, expected: list[str]) -> None:
    assert mutated_sources(source) == expected


@pytest.mark.parametrize(
    "source",
    [
        "",
        "range(), range(a, b, c, d)",
        "range(*a), range(a, *b)",
        "range(a, stop=b), range(a, **b)",
        "range(x for x in xs)",
        "np.range(n)",
        "xs[:], xs[::k]",
        "xs[None:'a', b'a':f'{b}', 1.5:..., True:(x for x in ys)]",
        "xs[:1.5], xs[:2j], xs[:True]",
        "x = 'xs[:n]'  # range(n)",
    ],
)
def test_source_without_a_bound_to_change_has_no_mutants(source: str) -> None:
    assert bound_mutants(source) == ()


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("range(10)", ["range(9)"]),
        ("range(0, +10)", ["range(0, 9)"]),
        ("range(1_000)", ["range(999)"]),
        ("range(0)", ["range(-1)"]),
        ("range(0x10)", ["range(0x10 - 1)"]),
        ("range(_, __)", ["range(_ + 1, __)", "range(_, __ - 1)"]),
        ("range(- 3, n)", ["range(- 3 + 1, n)", "range(- 3, n - 1)"]),
        ("range(n * 4)", ["range(n * 4 - 1)"]),
        ("xs[:n - 1.5]", ["xs[:n - 1.5 - 1]"]),
        ("xs[:~3]", ["xs[:~3 - 1]"]),
        ("range(n + 1)", ["range(n + 1 - 1)"]),
        ("range(n - 1)", []),
        ("range(len(s) - 1, -1, -1)", ["range(len(s) - 1, 0, -1)"]),
        ("range(9, n, -1)", ["range(8, n, -1)", "range(9, n + 1, -1)"]),
        ("range(n, +1, -1)", ["range(n - 1, +1, -1)"]),
        ("xs[1:, +1:, i + 1:]", []),
        ("xs[i - 1:]", ["xs[i - 1 + 1:]"]),
        ("xs[i + True:]", ["xs[i + True + 1:]"]),
        ("xs[-3:]", ["xs[-2:]"]),
        ("xs[:-1]", []),
    ],
)
def test_bounds_with_integer_literals(source: str, expected: list[str]) -> None:
    assert mutated_sources(source) == expected


@pytest.mark.parametrize("bound", ["4", "+4", "-4", "n + 4", "n - 4", "n * 4", "(n + 4)"])
@pytest.mark.parametrize(
    "template",
    ["range({})", "range({}, 0)", "range({}, {}, -1)", "xs[{}:]", "xs[:{}]", "xs[{}::-1]"],
)
def test_a_final_literal_is_not_changed_twice_to_the_same_effect(template: str, bound: str) -> None:
    def bounds(source: str) -> str:
        names = {"range": lambda *args: args, "xs": range(50), "n": 10}
        return repr(eval(source, names))

    source = template.format(bound, bound)
    changed = {bounds(text) for text in mutated_sources(source)}
    assert changed.isdisjoint(bounds(mutant.source) for mutant in constant_mutants(source))
    assert bounds(source) not in changed


@pytest.mark.parametrize(
    ("bound", "expected"),
    [
        ("await a", "await a - 1"),
        ("-a ** b", "-a ** b - 1"),
        ("a // b % c / d @ e", "a // b % c / d @ e - 1"),
        ("(a) * b", "(a) * b - 1"),
        ("a if b else c", "(a if b else c) - 1"),
        ("(a if b else c)", "((a if b else c) - 1)"),
        ("a << 1", "(a << 1) - 1"),
        ("a >> 1", "(a >> 1) - 1"),
        ("a & b", "(a & b) - 1"),
        ("a ^ b", "(a ^ b) - 1"),
        ("a | b", "(a | b) - 1"),
        ("a < b", "(a < b) - 1"),
        ("(yield)", "((yield) - 1)"),
        ("(yield from a)", "((yield from a) - 1)"),
        ("not a", "(not a) - 1"),
        ("lambda: a", "(lambda: a) - 1"),
        ("(a := b)", "((a := b) - 1)"),
        ("a  # b)\n", "a - 1  # b)\n"),
        ("a  # b\n or c", "(a  # b\n or c) - 1"),
        ("a + \\\n b", "a + \\\n b - 1"),
    ],
)
def test_the_grouping_of_the_bound_is_kept(bound: str, expected: str) -> None:
    assert mutated_sources(f"range({bound})") == [f"range({expected})"]
    assert mutated_sources(f"xs[:{bound}]") == [f"xs[:{expected}]"]


@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r"])
def test_positions_count_characters_and_lines(newline: str) -> None:
    source = f"é = 'ü'{newline}é['ü', é  # ü{newline} or b:]{newline}"
    (mutant,) = bound_mutants(source)
    assert mutant.operator == "bound"
    assert mutant.original == f"é  # ü{newline} or b"
    assert mutant.replacement == f"(é  # ü{newline} or b) + 1"
    assert mutant.start == Position(line=2, column=8)
    assert mutant.end == Position(line=3, column=6)
    assert mutant.source == source.replace(mutant.original, mutant.replacement)


def test_nested_scopes_are_mutated_in_source_order() -> None:
    source = """\
class Grid:
    head = cells[:width]

    def step(self, n=tail[low:]):
        for i in range(n, high):
            yield lambda: self.rows[i:]
"""
    assert [(mutant.start.line, mutant.original) for mutant in bound_mutants(source)] == [
        (2, "width"),
        (4, "low"),
        (5, "n"),
        (5, "high"),
        (6, "i"),
    ]


def test_a_long_sum_does_not_exhaust_the_stack() -> None:
    total = " + ".join(["a"] * 2000)
    assert mutated_sources(f"range({total})") == [f"range({total} - 1)"]


def test_source_that_does_not_parse_is_an_error() -> None:
    with pytest.raises(SyntaxError):
        bound_mutants("xs[1:")


class Replace(ast.NodeTransformer):
    """Puts another node in place of one node."""

    def __init__(self, old: ast.expr, new: ast.expr) -> None:
        self.old, self.new = old, new

    def visit(self, node: ast.AST) -> ast.AST:
        return self.new if node is self.old else self.generic_visit(node)


def changes(tree: ast.AST) -> list[tuple[ast.expr, ast.operator]]:
    """Return each bound that should change, with the operator that should add or take 1."""
    found: list[tuple[ast.expr | None, ast.operator]] = []
    for node in ast.walk(tree):
        match node:
            case ast.Slice(start, stop, step):
                pass
            case ast.Call(ast.Name("range"), args, []) if "*a" not in map(ast.unparse, args):
                padded = [None, *args, None] if len(args) == 1 else [*args, None]
                start, stop, step = padded[:3]
            case _:
                continue
        signs = [ast.Add(), ast.Sub()]
        if step and ast.unparse(step) in ("-1", "-2"):
            signs.reverse()
        found += zip((start, stop), signs, strict=True)
    kept = []
    for bound, operator in found:
        match operator, bound:
            case _, None | ast.GeneratorExp() | ast.JoinedStr() | ast.Constant(None | str()):
                pass
            case ast.Add(), ast.Constant() | ast.UnaryOp(ast.UAdd(), ast.Constant()):
                pass
            case ast.Sub(), ast.UnaryOp(ast.USub(), ast.Constant()):
                pass
            case ast.Add(), ast.BinOp(_, ast.Add(), ast.Constant(int())):
                pass
            case ast.Sub(), ast.BinOp(_, ast.Sub(), ast.Constant(int())):
                pass
            case _, ast.expr():
                kept.append((bound, operator))
    return kept


def shifted(bound: ast.expr, operator: ast.operator) -> ast.expr:
    """Return the bound plus or minus 1, worked out if the bound is a plain integer."""
    try:
        value = ast.literal_eval(bound)
    except ValueError:
        return ast.BinOp(bound, operator, ast.Constant(1))
    value += 1 if isinstance(operator, ast.Add) else -1
    return ast.parse(str(value), mode="eval").body


def trees_with_one_change(source: str) -> list[str]:
    """Return a dump of the parsed source for each bound, with only that bound changed."""
    dumps = []
    for index in range(len(changes(ast.parse(source)))):
        tree = ast.parse(source)
        bound, operator = changes(tree)[index]
        dumps.append(ast.dump(Replace(bound, shifted(bound, operator)).visit(tree)))
    return dumps


GAP = st.sampled_from(["", " ", "\n", " # :é)\n", " # ]\r", "\r\n", "\x0c", "\\\n"])
LEAF = st.sampled_from(["n", "é", "0", "7", "-1", "+2", "~3", "None", "'é'", "a.b", "await f"])
TIGHT = ["+", "-", "*", "//", "@", "**"]
OPERATOR = st.sampled_from([*TIGHT, "<<", ">>", "&", "^", "|", "<", " or ", " if n else "])
WRAPPER = st.sampled_from(["{}", "{}", "{}", "({})", "not {}", "lambda: {}", "(n := {})"])
RANGES = ["range({})", "range({},{})", "range({},{},{})", "range({},{},-1)", "range(*a,{})"]
SLICES = ["xs[{}:{}]", "xs[{}:{}:{}]", "xs[{}:{}:(-2)]", "xs[{}:,:{}]", "f'é {xs[{}:{}]} {n}'"]
SITE = st.sampled_from([*RANGES, *SLICES, "range({} for n in a)"])


def compound(inner: st.SearchStrategy[str]) -> st.SearchStrategy[str]:
    """Build ranges and slices whose bounds are unparenthesised operator chains."""
    link = st.tuples(GAP, OPERATOR, GAP, inner).map("".join)
    chain = st.tuples(inner, st.lists(link, max_size=2).map("".join)).map("".join)
    wrapped = st.builds(lambda wrapper, text: wrapper.replace("{}", text), WRAPPER, chain)
    bound = st.tuples(GAP, wrapped, GAP).map("".join)
    return st.builds(fill, SITE, st.lists(bound, min_size=3, max_size=3))


def fill(template: str, values: list[str]) -> str:
    """Put the values in the slots, leaving the other braces of an f-string alone."""
    first, *rest = template.split("{}")
    return first + "".join(value + part for value, part in zip(values, rest, strict=False))


@given(compound(st.recursive(LEAF, compound, max_leaves=12)))
def test_every_mutant_changes_exactly_one_bound(expression: str) -> None:
    source = f"x = ({expression})"
    mutants = bound_mutants(source)
    dumps = [ast.dump(ast.parse(mutant.source)) for mutant in mutants]
    assert sorted(dumps) == sorted(trees_with_one_change(source))
    positions = [(mutant.start.line, mutant.start.column) for mutant in mutants]
    assert positions == sorted(set(positions))
