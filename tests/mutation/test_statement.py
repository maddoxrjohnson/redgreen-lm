"""Removed statement mutants: which statements go, and how the text around them is kept valid."""

import ast

import pytest
from hypothesis import given
from hypothesis import strategies as st

from redgreen_lm.mutation.source import Position
from redgreen_lm.mutation.statement import statement_mutants


def is_removable(statement: ast.stmt) -> bool:
    match statement:
        case ast.Expr(ast.Constant()) | ast.AnnAssign(value=None):
            return False
        case ast.Expr() | ast.Assign() | ast.AugAssign() | ast.AnnAssign() | ast.Delete():
            return True
        case ast.Break() | ast.Continue():
            return True
    return False


def targets(tree: ast.AST) -> list[tuple[list[ast.stmt], int]]:
    """Return each removable statement as its body and its index there, in source order."""
    found = []
    for node in ast.walk(tree):
        for _, value in ast.iter_fields(node):
            if isinstance(value, list):
                found += [(value, i) for i, item in enumerate(value) if is_removable(item)]
    return sorted(
        found, key=lambda target: (target[0][target[1]].lineno, target[0][target[1]].col_offset)
    )


def trees_with_one_removal(source: str) -> list[str]:
    """Return a dump of the parsed source for each statement, with only that statement gone."""
    dumps = []
    for index in range(len(targets(ast.parse(source)))):
        tree = ast.parse(source)
        body, position = targets(tree)[index]
        body[position : position + 1] = [] if len(body) > 1 else [ast.Pass()]
        dumps.append(ast.dump(tree))
    return dumps


def checked_sources(source: str) -> list[str]:
    """Return the mutated sources, after checking that each removes exactly one statement."""
    sources = [mutant.source for mutant in statement_mutants(source)]
    assert [ast.dump(ast.parse(text)) for text in sources] == trees_with_one_removal(source)
    return sources


@pytest.mark.parametrize(
    "statement",
    ["f(é)", "await g", "yield x", "f'{x}'", "x = y = 1", "x += 1", "x: int = 1", "del x, y"],
)
def test_each_statement_with_an_effect_is_removed(statement: str) -> None:
    assert checked_sources(f"a = 0\n{statement}\n") == [f"{statement}\n", "a = 0\n"]


def test_break_and_continue_are_removed() -> None:
    source = "for i in x:\n    break\n    continue\n"
    assert checked_sources(source) == ["for i in x:\n    continue\n", "for i in x:\n    break\n"]


def test_statements_without_an_effect_and_compound_statements_stay() -> None:
    source = """\
def f():
    '''Doc.'''
    global g
    ...
    pass
    x: int
    import os
    from a import b
    raise E
    assert x
    def h():
        nonlocal x
    return 1
type T = int
"""
    assert statement_mutants(source) == ()
    assert statement_mutants("") == ()


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("a = 1", ["pass"]),
        ("if x: a = 1\n", ["if x: pass\n"]),
        ("if x: f(1,\n  2);  # c\n", ["if x: pass;  # c\n"]),
        ("if x: a; b\n", ["if x: b\n", "if x: a\n"]),
        ("class C: x = 1; y = 2\n", ["class C: y = 2\n", "class C: x = 1\n"]),
        ("a; b; c\n", ["b; c\n", "a; c\n", "a; b\n"]),
        ("a ;\tb;\n", ["b;\n", "a;\n"]),
        ("a = 1; \\\n    b = 2\n", ["b = 2\n", "a = 1\n"]),
        ("a \\\n; b\n", ["b\n", "a\n"]),
        ("x = ';'; y = '#'  # ;\n", ["y = '#'  # ;\n", "x = ';'  # ;\n"]),
        ("é = 'ü'; ü = 1\n", ["ü = 1\n", "é = 'ü'\n"]),
    ],
)
def test_a_lone_statement_becomes_pass_and_a_joined_one_takes_a_semicolon(
    source: str, expected: list[str]
) -> None:
    assert checked_sources(source) == expected


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("a = 1;\nb = 2;  # c; d\n", ["b = 2;  # c; d\n", "a = 1;\n"]),
        ("a = 1\nb = 2;", ["b = 2;", "a = 1\n"]),
        ("a = 1\n\\\nb = 2", ["\\\nb = 2", "a = 1\n"]),
        (
            "if x:\n    a = 1\n    \\\n    b = 2\n",
            ["if x:\n    \\\n    b = 2\n", "if x:\n    a = 1\n"],
        ),
        ("a = 1 \\\n# c\nb = 2\n", ["b = 2\n", "a = 1 \\\n# c\n"]),
        (
            "a = 1  # \\\nb = 2\nc = 3",
            ["b = 2\nc = 3", "a = 1  # \\\nc = 3", "a = 1  # \\\nb = 2\n"],
        ),
        ("# \\\n\\\nb = 2\nc = 3", ["# \\\nc = 3", "# \\\n\\\nb = 2\n"]),
        ("f(1,\n  '''a;\n#b''')\ng()\n", ["g()\n", "f(1,\n  '''a;\n#b''')\n"]),
        ("x = 1\n@d\ndef f(): pass\n", ["@d\ndef f(): pass\n"]),
        ("@d\nclass C: pass\nx = 1\n", ["@d\nclass C: pass\n"]),
        ("'''Doc.'''\nf()\n", ["'''Doc.'''\n"]),
        ("def f():\n    '''Doc.'''\n    g()\n", ["def f():\n    '''Doc.'''\n"]),
        ("if x:\n\x0c  a = 1\n  b = 2\x0c\n", ["if x:\n  b = 2\x0c\n", "if x:\n\x0c  a = 1\n"]),
        ("x = 1; \\\r\nx = 1\n", ["x = 1\n", "x = 1\n"]),
        (
            "if x:\n\ta = 1\n\tb = 2\nc = 3\n",
            ["if x:\n\tb = 2\nc = 3\n", "if x:\n\ta = 1\nc = 3\n", "if x:\n\ta = 1\n\tb = 2\n"],
        ),
        ("\x0cx = 1\ny = 2", ["y = 2", "\x0cx = 1\n"]),
        ("\\\nx = 1\nx = 1", ["x = 1", "\\\nx = 1\n"]),
        ("x = 1\n\\\n\\\nx = 1\n", ["\\\n\\\nx = 1\n", "x = 1\n"]),
        ("x = 1\n\\\r\nx = 1\r\n", ["\\\r\nx = 1\r\n", "x = 1\n"]),
        ("x = 1\r\\\rx = 1\r", ["\\\rx = 1\r", "x = 1\r"]),
        ("a = 1\r\\\rb = 2\r", ["\\\rb = 2\r", "a = 1\r"]),
        ("a; b;\nif x: pass\n", ["b;\nif x: pass\n", "a;\nif x: pass\n"]),
        ("x = 1;\n@d\ndef f(): pass\n", ["@d\ndef f(): pass\n"]),
        (
            "x = 'é'\ny = 'ü'; z = 1\n",
            ["y = 'ü'; z = 1\n", "x = 'é'\nz = 1\n", "x = 'é'\ny = 'ü'\n"],
        ),
    ],
)
def test_a_statement_alone_on_its_line_goes_with_the_whole_line(
    source: str, expected: list[str]
) -> None:
    assert checked_sources(source) == expected


@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r"])
def test_every_line_ending_is_removed_with_its_line(newline: str) -> None:
    source = f"if x:{newline}    a = 1  # c{newline}    b = 2{newline}"
    assert checked_sources(source) == [
        f"if x:{newline}    b = 2{newline}",
        f"if x:{newline}    a = 1  # c{newline}",
    ]


def test_positions_count_characters() -> None:
    first, second = statement_mutants("é = 1; f(é)\n")
    assert first.operator == "statement"
    assert (first.original, first.replacement) == ("é = 1; ", "")
    assert (first.start, first.end) == (Position(1, 1), Position(1, 8))
    assert second.original == "; f(é)"
    assert (second.start, second.end) == (Position(1, 6), Position(1, 12))


def test_a_middle_statement_takes_the_semicolon_after_it() -> None:
    middle = statement_mutants("a; b; c\n")[1]
    assert (middle.original, middle.start, middle.end) == ("b; ", Position(1, 4), Position(1, 7))


def test_every_body_at_every_depth_is_mutated_in_source_order() -> None:
    source = """\
async def f():
    async for i in a:
        x = 1
    async with b:
        y = 2
    while c:
        break
    else:
        z = 3
    try:
        g()
    except* E:
        h()
    else:
        i()
    finally:
        j()
    match k:
        case [1]:
            del k
    class C:
        def m(self):
            n = 4
"""
    assert len(checked_sources(source)) == 10
    lines = [mutant.start.line for mutant in statement_mutants(source)]
    assert lines == [3, 5, 7, 9, 11, 13, 15, 17, 20, 23]


def test_source_that_does_not_parse_is_an_error() -> None:
    with pytest.raises(SyntaxError):
        statement_mutants("a = ")


REMOVED = [
    "x = 1",
    "f(é)",
    "del y",
    "x += 1",
    "y: int = 2",
    "break",
    "(yield)",
    "g(\n'''a;\n# b''')",
]
SIMPLE = st.sampled_from([*REMOVED, "z: int", "pass", "'é;#'", "...", "import os"])
SEPARATOR = st.sampled_from(["; ", ";", " ;\t", "; \\\n  ", " \\\r; ", "; \\\r\n", "\x0c;"])
ENDING = st.sampled_from(["", "", ";", "  # c; é", "; # c", " \\\n# c", "  # c\\"])
LINE = st.builds(
    lambda first, rest, ending: first + "".join(rest) + ending,
    SIMPLE,
    st.lists(st.tuples(SEPARATOR, SIMPLE).map("".join), max_size=2),
    ENDING,
)
COMPOUND = st.sampled_from(
    [
        [["if x:"]],
        [["if x:"], ["else:"]],
        [["while y:"], ["else:"]],
        [["for i in z:"]],
        [["@d", "def f():"]],
        [["class C:"]],
        [["with m:"]],
        [["try:"], ["except E:"], ["finally:"]],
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
        for *decorators, header in draw(COMPOUND):
            lines += [(0, decorator) for decorator in decorators]
            if draw(st.booleans()):
                lines.append((0, f"{header} {draw(LINE)}"))
            else:
                lines.append((0, header))
                lines += [(level + 1, text) for level, text in draw(block(depth - 1))]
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
def test_every_mutant_removes_exactly_one_statement(source: str) -> None:
    mutants = statement_mutants(source)
    checked_sources(source)
    positions = [(mutant.start.line, mutant.start.column) for mutant in mutants]
    assert positions == sorted(set(positions))
