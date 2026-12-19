"""Negated-condition mutants: which conditions change, what they become, and nothing else does."""

import ast
import re

import pytest
from hypothesis import given
from hypothesis import strategies as st

from redgreen_lm.mutation.negation import negated_condition_mutants
from redgreen_lm.mutation.source import Position, SourceText

OPPOSITES: dict[type[ast.cmpop], type[ast.cmpop]] = {
    ast.Eq: ast.NotEq,
    ast.NotEq: ast.Eq,
    ast.Is: ast.IsNot,
    ast.IsNot: ast.Is,
    ast.In: ast.NotIn,
    ast.NotIn: ast.In,
}


def mutated_sources(source: str) -> list[str]:
    return [mutant.source for mutant in negated_condition_mutants(source)]


class Negate(ast.NodeTransformer):
    """Negates the condition with the given number, and counts the conditions it passes."""

    def __init__(self, target: int) -> None:
        self.target = target
        self.count = 0

    def hit(self) -> bool:
        self.count += 1
        return self.count - 1 == self.target

    def negated(self, test: ast.expr) -> ast.expr:
        if isinstance(test, ast.Compare) or not self.hit():
            return test
        return ast.UnaryOp(ast.Not(), test)

    def generic_visit(self, node: ast.AST) -> ast.AST:
        super().generic_visit(node)
        match node:
            case ast.Compare():
                node.ops = [
                    OPPOSITES[type(op)]() if type(op) in OPPOSITES and self.hit() else op
                    for op in node.ops
                ]
            case ast.If() | ast.While() | ast.Assert() | ast.IfExp():
                node.test = self.negated(node.test)
            case ast.comprehension():
                node.ifs = [self.negated(test) for test in node.ifs]
            case ast.match_case(guard=ast.expr() as guard):
                node.guard = self.negated(guard)
        return node


def trees_with_one_negation(source: str) -> list[str]:
    """Return a dump of the parsed source for each condition, with only that one negated."""
    counter = Negate(-1)
    counter.visit(ast.parse(source))
    return [ast.dump(Negate(index).visit(ast.parse(source))) for index in range(counter.count)]


@pytest.mark.parametrize(
    ("original", "replacement"),
    [
        ("==", "!="),
        ("!=", "=="),
        ("is", "is not"),
        ("is not", "is"),
        ("in", "not in"),
        ("not in", "in"),
    ],
)
def test_each_comparison_operator_is_replaced_by_its_opposite(
    original: str, replacement: str
) -> None:
    (mutant,) = negated_condition_mutants(f"ok = n {original} m\n")
    assert mutant.operator == "negated_condition"
    assert (mutant.original, mutant.replacement) == (original, replacement)
    assert mutant.start == Position(line=1, column=8)
    assert mutant.end == Position(line=1, column=8 + len(original))
    assert mutant.source == f"ok = n {replacement} m\n"


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("if a: pass", "if not (a): pass"),
        ("while a and b: pass", "while not (a and b): pass"),
        ("assert f(a), b", "assert not (f(a)), b"),
        ("x = a if b or c else d", "x = a if not (b or c) else d"),
        ("[a for a in b if a.c]", "[a for a in b if not (a.c)]"),
        ("if not a: pass", "if not (not a): pass"),
        ("if (a := b): pass", "if (not (a := b)): pass"),
        ("if a := b: pass", "if not (a := b): pass"),
        ("if (a, b): pass", "if not ((a, b)): pass"),
        ("while True: pass", "while not (True): pass"),
        ("if (a\n    and b): pass", "if (not (a\n    and b)): pass"),
    ],
)
def test_a_test_that_is_not_a_comparison_is_negated_as_a_whole(source: str, expected: str) -> None:
    assert mutated_sources(source) == [expected]


def test_every_branch_gets_its_own_mutant() -> None:
    source = "if a: pass\nelif é: pass\nelif c == d: pass\nelse: pass\n"
    mutants = negated_condition_mutants(source)
    assert [(mutant.start, mutant.end) for mutant in mutants] == [
        (Position(1, 4), Position(1, 5)),
        (Position(2, 6), Position(2, 7)),
        (Position(3, 8), Position(3, 10)),
    ]
    assert mutants[1].source == source.replace("é", "not (é)")


def test_a_case_guard_is_negated() -> None:
    source = "match a:\n    case 1 if b: pass\n    case 2 if b is c: pass\n    case 3: pass\n"
    assert mutated_sources(source) == [
        source.replace("if b:", "if not (b):"),
        source.replace("b is c", "b is not c"),
    ]


@pytest.mark.parametrize(
    "source",
    [
        "",
        "ok = not a",
        "ok = a and b",
        "a < b <= c",
        "if a < b: pass",
        "if a < b <= c: pass",
        "while a >= b: pass",
        "assert a > b",
        "for a in b: pass",
        "[a for a in b]",
        "def f(a=b): ...",
        "# a == b",
        "x = 'if a == b'",
        "x: 'a if b else c' = 1",
    ],
)
def test_source_without_a_condition_to_negate_has_no_mutants(source: str) -> None:
    assert negated_condition_mutants(source) == ()


def test_a_chain_gets_one_mutant_per_operator_that_has_an_opposite() -> None:
    assert mutated_sources("a == b < c is not d in e") == [
        "a != b < c is not d in e",
        "a == b < c is d in e",
        "a == b < c is not d not in e",
    ]


def test_a_comparison_inside_a_test_is_mutated_besides_the_test() -> None:
    assert mutated_sources("if a and b in c: pass") == [
        "if not (a and b in c): pass",
        "if a and b not in c: pass",
    ]


def test_every_filter_of_a_comprehension_is_negated() -> None:
    assert mutated_sources("[a for a in b if c == d if e]") == [
        "[a for a in b if c != d if e]",
        "[a for a in b if c == d if not (e)]",
    ]


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("(a is (not b))", "(a is not (not b))"),
        ("a is not (not b)", "a is (not b)"),
        ("(a is # not\n  not b)", "(a is b)"),
        ("a not \\\n  in b", "a in b"),
        ("(a) not\tin(b)", "(a) in(b)"),
        ("(a # is\r\nis # not\r\nnot # in\r\nb)", "(a # is\r\nis # in\r\nb)"),
    ],
)
def test_two_word_operators_are_found_whatever_stands_between_the_words(
    source: str, expected: str
) -> None:
    assert mutated_sources(source) == [expected]


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("if'a': pass", "if not ('a'): pass"),
        ("if-a: pass", "if not (-a): pass"),
        ("if(a): pass", "if(not (a)): pass"),
        ("while[a]: pass", "while not ([a]): pass"),
        ("assert{a}", "assert not ({a})"),
        ("a if'b'else c", "a if not ('b')else c"),
        ("'a'in'b'", "'a'not in'b'"),
        ("[a]is not[b]", "[a]is[b]"),
        ("1in b", "1not in b"),
        ("a==-b", "a!=-b"),
    ],
)
@pytest.mark.filterwarnings("ignore:invalid decimal literal:SyntaxWarning")
def test_touching_tokens_stay_apart(source: str, expected: str) -> None:
    assert mutated_sources(source) == [expected]


def test_conditions_inside_f_strings_are_negated() -> None:
    source = "f'é {a if b else c:<4} if {d!=e} {g==h=}'"
    assert mutated_sources(source) == [
        source.replace("if b", "if not (b)"),
        source.replace("d!=e", "d==e"),
        source.replace("g==h", "g!=h"),
    ]


def test_source_that_does_not_parse_is_an_error() -> None:
    with pytest.raises(SyntaxError):
        negated_condition_mutants("a == ")


@pytest.mark.parametrize(
    "text",
    [
        "a isnot b",
        "a is (not b",
        "a is nor b",
        "a not is b",
        # Time must not grow exponentially with the length of a gap that does not match.
        f"a is{' ' * 5000}, b",
    ],
)
def test_a_two_word_operator_must_match_word_by_word(text: str) -> None:
    node = ast.parse("a is not b", mode="eval").body
    assert isinstance(node, ast.Compare)
    right = node.comparators[0]
    right.col_offset = len(text) - 1
    with pytest.raises(ValueError, match=re.escape("no single 'is not'")):
        SourceText(text).operator_span(node.left, "is not", right)


GAP = st.sampled_from(["", " ", "\n", " # not é\n", " # in\r", "\x0c", "\\\n"])
OPERATOR = st.sampled_from(["==", "!=", "is", "in", "is{}not", "not{}in", "<", ">="])
LEAF = st.sampled_from(["a", "é", "1", "'<日'", "[b]", "f(x)", "-n", "(not n)"])
TEMPLATES = [
    "({})",
    "(not{})",
    "({}and{})",
    "({}if{}else{})",
    "[y for y in z if{}if{}]",
    "(lambda:{})",
]
STATEMENTS = [
    "x ={}",
    "if{}: pass\nelif{}: pass",
    "while{}: pass",
    "assert{},{}",
    "match m:\n    case 1 if{}: pass",
]


def join(*parts: str) -> str:
    """Join source fragments, with a space only where two words would run together."""
    text = ""
    for part in parts:
        text += " " + part if text[-1:].isalnum() and part[:1].isalnum() else part
    return text


def fill(template: str, *values: str) -> str:
    """Put the values in the template's slots; unlike ``str.format``, keep words apart."""
    first, *rest = template.split("{}")
    return join(first, *(part for pair in zip(values, rest, strict=False) for part in pair))


def compound(inner: st.SearchStrategy[str]) -> st.SearchStrategy[str]:
    """Build parenthesised comparison chains and the expressions that hold conditions."""
    # An empty gap inside a two-word operator would make one name of it.
    operator = st.builds(str.format, OPERATOR, GAP.filter(bool))
    link = st.builds(join, GAP, operator, GAP, inner)
    chain = st.builds(join, inner, link, st.one_of(st.just(""), link))
    held = st.builds(fill, st.sampled_from(TEMPLATES), inner, inner, inner)
    chain_held = st.builds(fill, st.sampled_from(TEMPLATES[2:5]), chain, chain, inner)
    return st.one_of(chain.map("({})".format), held, chain_held)


@given(st.recursive(LEAF, compound, max_leaves=10), st.sampled_from(STATEMENTS))
def test_every_mutant_negates_exactly_one_condition(expression: str, statement: str) -> None:
    source = fill(statement, expression, expression)
    mutants = negated_condition_mutants(source)
    dumps = [ast.dump(ast.parse(mutant.source)) for mutant in mutants]
    assert sorted(dumps) == sorted(trees_with_one_negation(source))
    positions = [(mutant.start.line, mutant.start.column) for mutant in mutants]
    assert positions == sorted(set(positions))
