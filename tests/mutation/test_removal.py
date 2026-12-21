"""Statement removal shared by the families that take code out: the caller's choice decides."""

import ast
import re

import pytest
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


def is_elif(lines: list[bytes], statement: ast.stmt) -> bool:
    """Return whether the statement is an ``if`` that its line spells ``elif``."""
    line = lines[statement.lineno - 1][statement.col_offset :]
    return isinstance(statement, ast.If) and line.startswith(b"elif")


def is_decorated(statement: ast.stmt) -> bool:
    if isinstance(statement, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
        return len(statement.decorator_list) > 0
    return False


def targets(source: str, tree: ast.AST) -> list[tuple[list[ast.stmt], int]]:
    """Return each statement but an ``elif`` or a decorated one, as its body and index there."""
    lines = re.split(rb"\r\n|\r|\n", source.encode())
    found = []
    for node in ast.walk(tree):
        for _, value in ast.iter_fields(node):
            if isinstance(value, list):
                found += [
                    (value, i)
                    for i, item in enumerate(value)
                    if isinstance(item, ast.stmt)
                    and not is_elif(lines, item)
                    and not is_decorated(item)
                ]
    return sorted(
        found, key=lambda target: (target[0][target[1]].lineno, target[0][target[1]].col_offset)
    )


def trees_with_one_removal(source: str) -> list[str]:
    """Return a dump of the parsed source for each statement, with only that statement gone."""
    dumps = []
    for index in range(len(targets(source, ast.parse(source)))):
        tree = ast.parse(source)
        body, position = targets(source, tree)[index]
        body[position : position + 1] = [] if len(body) > 1 else [ast.Pass()]
        dumps.append(ast.dump(tree))
    return dumps


SIMPLE = st.sampled_from(["x = 1", "f(é)", "del y", "pass", "'é;#'", "import os", "g(\n'''a;''')"])
SEPARATOR = st.sampled_from(["; ", ";", " ;\t", "; \\\n  ", " \\\r; ", "\x0c;"])
ENDING = st.sampled_from(["", "", ";", "  # c; é", "; # c", " \\\n# c", "  # c\\"])
LINE = st.builds(
    lambda first, rest, ending: first + "".join(rest) + ending,
    SIMPLE,
    st.lists(st.tuples(SEPARATOR, SIMPLE).map("".join), max_size=2),
    ENDING,
)
# Clauses as their extra indentation and header. A clause followed by a deeper one, or one
# without a colon (a decorator), has no body of its own.
COMPOUND = st.sampled_from(
    [
        [(0, "if x:")],
        [(0, "if x:"), (0, "elif y:")],
        [(0, "if x:"), (0, "elif y:"), (0, "elif z:"), (0, "else:")],
        [(0, "if x:"), (0, "else:"), (1, "if y:"), (1, "elif z:")],
        [(0, "for i in z:"), (0, "else:")],
        [(0, "while y:"), (0, "else:")],
        [(0, "async def f():"), (1, "async for i in z:"), (1, "async with m:")],
        [(0, "def f():")],
        [(0, "@d"), (0, "def f():")],
        [(0, "@d"), (0, "@e.f"), (0, "async def f():")],
        [(0, "class C:")],
        [(0, "@d"), (0, "class C:")],
        [(0, "with m:")],
        [(0, "try:"), (0, "except E:"), (0, "else:"), (0, "finally:")],
        [(0, "try:"), (0, "except* E:")],
        [(0, "match k:"), (1, "case 1:"), (1, "case _:")],
    ]
)


@st.composite
def block(draw: st.DrawFn, depth: int) -> list[tuple[int, str]]:
    """Return logical lines as their indentation level and text, with nested blocks."""
    lines: list[tuple[int, str]] = []
    for _ in range(draw(st.integers(1, 3))):
        if not depth or draw(st.booleans()):
            lines.append((0, draw(LINE)))
            continue
        clauses = draw(COMPOUND)
        for index, (level, header) in enumerate(clauses):
            deeper = index + 1 < len(clauses) and clauses[index + 1][0] > level
            if deeper or not header.endswith(":"):
                lines.append((level, header))
            elif draw(st.booleans()):
                lines.append((level, f"{header} {draw(LINE)}"))
            else:
                lines.append((level, header))
                lines += [(level + 1 + inner, text) for inner, text in draw(block(depth - 1))]
    return lines


@st.composite
def sources(draw: st.DrawFn) -> str:
    """Return a module, with blank lines, comments and continuations between the lines."""
    text = draw(st.sampled_from(["", "", "\x0c", "\\\n"]))
    newline = ""
    unit = draw(st.sampled_from(["    ", "\t"]))
    for level, line in draw(block(2)):
        newline = draw(st.sampled_from(["\n", "\r\n", "\r"]))
        indent = draw(st.sampled_from(["", "\x0c"])) + unit * level
        text += draw(
            st.sampled_from(["", "", f"{newline}", f"  # é;\\{newline}", f"\x0c{newline}"])
        )
        # The tokenizer reports a TabError after a "\" line indented with tabs.
        text += f"{indent}\\{newline}" * draw(st.integers(0, 2 if unit == "    " else 0))
        text += indent + line + newline
    return text.removesuffix(newline) if draw(st.booleans()) else text


@given(sources())
def test_every_mutant_removes_exactly_one_chosen_statement(source: str) -> None:
    mutants = removal_mutants(source, "custom", lambda statement: True)
    dumps = [ast.dump(ast.parse(mutant.source)) for mutant in mutants]
    assert dumps == trees_with_one_removal(source)
    positions = [(mutant.start.line, mutant.start.column) for mutant in mutants]
    assert positions == sorted(set(positions))
