"""Statement removal shared by the families that take code out: the caller's choice decides."""

import ast

import pytest
from blocks import COMPOUND, line_of, modules, trees_with_one_removal
from hypothesis import given
from hypothesis import strategies as st

from redgreen_lm.mutation.removal import removal_mutants
from redgreen_lm.mutation.source import Position


def test_the_operator_name_and_the_choice_come_from_the_caller() -> None:
    source = "def f():\n    pass\n    x = 1\n"
    (mutant,) = removal_mutants(source, "custom", lambda statement: isinstance(statement, ast.Pass))
    assert mutant.operator == "custom"
    assert (mutant.start, mutant.end) == (Position(2, 1), Position(3, 1))
    assert (mutant.original, mutant.replacement) == ("    pass\n", "")
    assert mutant.source == "def f():\n    x = 1\n"


def test_nothing_chosen_gives_no_mutant() -> None:
    assert removal_mutants("x = 1\nf(x)\n", "custom", lambda statement: False) == ()


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("if a: raise E\n", ["pass\n"]),
        ("if a:\n    raise E\nx = 1\n", ["x = 1\n"]),
        ("x = 1  # c\nif a:  # d\n    g()  # e; f\ny = 2\n", ["x = 1  # c\ny = 2\n"]),
        (
            "def f():\n    if a:  # why\n        g()\n    else:\n        x = 1\n    return x\n",
            ["def f():\n    return x\n"],
        ),
        (
            "if a:\n    if b:\n        raise E\n    h()\n",
            ["pass\n", "if a:\n    h()\n"],
        ),
        (
            "for i in r:\n    g(i)\nwhile c:\n    break\n",
            ["while c:\n    break\n", "for i in r:\n    g(i)\n"],
        ),
    ],
)
def test_compound_statements_go_whole(source: str, expected: list[str]) -> None:
    chosen = (ast.If, ast.For, ast.While)
    mutants = removal_mutants(source, "custom", lambda statement: isinstance(statement, chosen))
    assert [mutant.source for mutant in mutants] == expected
    for mutant in mutants:
        ast.parse(mutant.source)


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("if a:\n    x\nelif b:\n    y\nelif c:\n    z\n", ["pass\n"]),
        (
            "if a:\n    x\nelif b:\n    y\nelse:\n    if c:\n        z\nw\n",
            ["w\n", "if a:\n    x\nelif b:\n    y\nelse:\n    pass\nw\n"],
        ),
    ],
)
def test_an_elif_branch_stays_but_an_if_alone_under_else_goes(
    source: str, expected: list[str]
) -> None:
    mutants = removal_mutants(source, "custom", lambda statement: isinstance(statement, ast.If))
    assert [mutant.source for mutant in mutants] == expected


def test_a_decorated_definition_stays() -> None:
    source = (
        "@d\ndef f(): pass\ndef g(): pass\n@d\nasync def h(): pass\nasync def i(): pass\n"
        "@d\nclass C: pass\nclass D: pass\n"
    )
    chosen = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
    mutants = removal_mutants(source, "custom", lambda statement: isinstance(statement, chosen))
    assert [mutant.original for mutant in mutants] == [
        "def g(): pass\n",
        "async def i(): pass\n",
        "class D: pass\n",
    ]


SIMPLE = st.sampled_from(["x = 1", "f(é)", "del y", "pass", "'é;#'", "import os", "g(\n'''a;''')"])


@given(modules(line_of(SIMPLE), st.sampled_from(COMPOUND)))
def test_every_mutant_removes_exactly_one_chosen_statement(source: str) -> None:
    mutants = removal_mutants(source, "custom", lambda statement: True)
    dumps = [ast.dump(ast.parse(mutant.source)) for mutant in mutants]
    assert dumps == trees_with_one_removal(source, lambda statement: True)
    positions = [(mutant.start.line, mutant.start.column) for mutant in mutants]
    assert positions == sorted(set(positions))
