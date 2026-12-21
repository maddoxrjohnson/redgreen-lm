"""Removed validation mutants: which asserts and guards go, and which checks stay."""

import ast
import re

import pytest
from hypothesis import given
from hypothesis import strategies as st

from redgreen_lm.mutation.source import Position
from redgreen_lm.mutation.validation import validation_mutants


def binds(node: ast.AST | None) -> bool:
    return node is not None and any(isinstance(item, ast.NamedExpr) for item in ast.walk(node))


def is_check(lines: list[bytes], statement: ast.stmt) -> bool:
    match statement:
        case ast.Assert(test=test, msg=message):
            return not binds(test) and not binds(message)
        case ast.If(test=test, body=body, orelse=[]):
            line = lines[statement.lineno - 1][statement.col_offset :]
            last = body[-1]
            if not isinstance(last, ast.Raise) or last.exc is None or line.startswith(b"elif"):
                return False
            raised = last.exc.func if isinstance(last.exc, ast.Call) else last.exc
            stops = isinstance(raised, ast.Name) and raised.id in (
                "StopIteration",
                "StopAsyncIteration",
            )
            main = ast.unparse(test) in ("__name__ == '__main__'", "'__main__' == __name__")
            return not stops and not main and not binds(test)
    return False


def targets(source: str, tree: ast.AST) -> list[tuple[list[ast.stmt], int]]:
    """Return each check as its body and its index there, in source order."""
    lines = re.split(rb"\r\n|\r|\n", source.encode())
    found = []
    for node in ast.walk(tree):
        for _, value in ast.iter_fields(node):
            if isinstance(value, list):
                found += [
                    (value, i)
                    for i, item in enumerate(value)
                    if isinstance(item, ast.stmt) and is_check(lines, item)
                ]
    return sorted(
        found, key=lambda target: (target[0][target[1]].lineno, target[0][target[1]].col_offset)
    )


def trees_with_one_removal(source: str) -> list[str]:
    """Return a dump of the parsed source for each check, with only that check gone."""
    dumps = []
    for index in range(len(targets(source, ast.parse(source)))):
        tree = ast.parse(source)
        body, position = targets(source, tree)[index]
        body[position : position + 1] = [] if len(body) > 1 else [ast.Pass()]
        dumps.append(ast.dump(tree))
    return dumps


def checked_sources(source: str) -> list[str]:
    """Return the mutated sources, after checking that each removes exactly one check."""
    sources = [mutant.source for mutant in validation_mutants(source)]
    assert [ast.dump(ast.parse(text)) for text in sources] == trees_with_one_removal(source)
    return sources


@pytest.mark.parametrize(
    "check",
    [
        "assert x",
        "assert x, f'{é}'",
        "assert (\n    x\n), 'a'",
        "if x: raise E",
        "if x: raise E('é')",
        "if x: raise E from y",
        "if x:\n    log(x)  # c\n    raise E",
        "if x:\n    raise E\n    raise F",
        "if not isinstance(x, int) or x < 0: raise TypeError(f'{x!r}')",
        "assert 0 <= i < len(a), (i, a)",
        "if [v for v in a if v] != a + b: raise E",
        "if f'{x}': raise E",
        "if any(v is None for v in a): raise self.errors[0]",
        "if (lambda: x)(): raise E",
        "if a[k].b: raise E",
        "if -x if y else z: raise mod.E",
        # Near the entry point and the end of an iteration, but still guards.
        "if __name__ != '__main__': raise E",
        "if __file__ == '__main__': raise E",
        "if __name__ == '__mian__': raise E",
        "if '__main__' == __file__: raise E",
        "if '__mian__' == __name__: raise E",
        "if '__main__' != __name__: raise E",
        "if __name__ == '__main__' == x: raise E",
        "if '__main__' == __name__ == x: raise E",
        "if __name__ == '__main__' and x: raise E",
        "if x: raise SystemExit(1)",
        "if x: raise x.StopIteration",
        "if x: raise StopError(v)",
    ],
)
def test_each_assert_and_guard_is_removed(check: str) -> None:
    assert checked_sources(f"a = 0\n{check}\n") == ["a = 0\n"]


def test_a_guard_on_await_or_yield_is_removed() -> None:
    source = "async def f():\n    if await ok(): raise E\n    if (yield): raise E\n"
    assert checked_sources(source) == [
        "async def f():\n    if (yield): raise E\n",
        "async def f():\n    if await ok(): raise E\n",
    ]


@pytest.mark.parametrize(
    "check",
    [
        "if __name__ == '__main__': raise SystemExit(main())",
        'if "__main__" == __name__: raise E',
        "if x: raise StopIteration",
        "if x: raise StopIteration(v)",
        "if x: raise StopAsyncIteration",
    ],
)
def test_an_entry_point_and_the_end_of_an_iteration_stay(check: str) -> None:
    assert validation_mutants(f"{check}\n") == ()


def test_other_checks_and_control_flow_stay() -> None:
    source = """\
raise E
if a:
    raise
if a:
    raise E
    x = 1
if a:
    raise E
else:
    pass
if a:
    raise E
elif b:
    pass
if a:
    return
if a:
    f()
while b:
    if a:
        continue
    raise E
for i in c:
    raise E
try:
    raise E
except E:
    raise F
match k:
    case 1:
        raise E
with m:
    raise E
"""
    assert validation_mutants(source) == ()
    assert validation_mutants("") == ()


def test_an_elif_guard_stays_but_a_guard_alone_under_else_goes() -> None:
    assert validation_mutants("if a:\n    x\nelif b:\n    raise E\n") == ()
    source = "if a:\n    x\nelse:\n    if b:\n        raise E\n"
    assert checked_sources(source) == ["if a:\n    x\nelse:\n    pass\n"]


@pytest.mark.parametrize(
    "check",
    [
        "assert (m := f())",
        "assert f(x) or (m := 1)",
        "assert x, (m := 1)",
        "assert x, [y for v in a if (y := v)]",
        "if (m := f()) is None: raise E",
        "if not g((m := 1)): raise E",
        "if any((y := v) for v in a): raise E",
        "if a:\n    raise E\nelse:\n    assert [y for v in a if (y := v)]",
    ],
)
def test_a_check_that_binds_a_name_stays(check: str) -> None:
    assert validation_mutants(f"{check}\n") == ()


def test_a_binding_in_the_body_of_a_guard_does_not_keep_it() -> None:
    assert checked_sources("if a:\n    raise E(m := 1)\nx = 1\n") == ["x = 1\n"]


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("def f(x):\n    assert x\n", ["def f(x):\n    pass\n"]),
        (
            "try:\n    f()\nexcept OSError as e:\n    if strict: raise ValueError(e) from e\n",
            ["try:\n    f()\nexcept OSError as e:\n    pass\n"],
        ),
        ("for i in x:\n    if i: raise E\n", ["for i in x:\n    pass\n"]),
        ("assert a; x = 1\n", ["x = 1\n"]),
        ("x = 1; assert a  # c\n", ["x = 1  # c\n"]),
        (
            "assert a; assert b; assert c\n",
            ["assert b; assert c\n", "assert a; assert c\n", "assert a; assert b\n"],
        ),
        ("if x: assert a; raise E\n", ["pass\n", "if x: raise E\n"]),
        ("x = 1  # c\nassert x  # why; not\ny = 2\n", ["x = 1  # c\ny = 2\n"]),
        ("if a:  # c\n    raise E(\n        'm'\n    )  # d\ny = 2\n", ["y = 2\n"]),
        ("x = 1\n\\\nassert x  # \\\ny = 2\n", ["x = 1\ny = 2\n"]),
        ("if a:\n\x0c  assert a\n  b = 2\x0c\n", ["if a:\n  b = 2\x0c\n"]),
        (
            "if a:\n    if b:\n        raise E\n    raise F\n",
            ["pass\n", "if a:\n    raise F\n"],
        ),
        ("if a:\n    if b:\n        raise E\n", ["if a:\n    pass\n"]),
    ],
)
def test_removed_text_follows_the_shared_rules(source: str, expected: list[str]) -> None:
    assert checked_sources(source) == expected


@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r"])
def test_every_line_ending_is_removed_with_its_line(newline: str) -> None:
    source = f"if x:{newline}    raise E  # c{newline}assert y{newline}z = 1{newline}"
    assert checked_sources(source) == [
        f"assert y{newline}z = 1{newline}",
        f"if x:{newline}    raise E  # c{newline}z = 1{newline}",
    ]


def test_positions_count_characters() -> None:
    first, second = validation_mutants("é = 1; assert é\nif é:\n    raise E('ü')\n")
    assert first.operator == "validation"
    assert (first.original, first.replacement) == ("; assert é", "")
    assert (first.start, first.end) == (Position(1, 6), Position(1, 16))
    assert second.original == "if é:\n    raise E('ü')\n"
    assert (second.start, second.end) == (Position(2, 1), Position(4, 1))


def test_every_body_at_every_depth_is_mutated_in_source_order() -> None:
    source = """\
async def f():
    async for i in a:
        assert i
    async with b:
        if b: raise E
    while c:
        assert c
    else:
        assert d
    try:
        assert e
    except* E:
        assert g
    else:
        assert h
    finally:
        assert j
    match k:
        case [1]:
            assert k
    class C:
        def m(self):
            assert n
"""
    assert len(checked_sources(source)) == 10
    lines = [mutant.start.line for mutant in validation_mutants(source)]
    assert lines == [3, 5, 7, 9, 11, 13, 15, 17, 20, 23]


def test_source_that_does_not_parse_is_an_error() -> None:
    with pytest.raises(SyntaxError):
        validation_mutants("assert ")


CONDITION = st.sampled_from(
    [
        "x",
        "not x or y < 0",
        "isinstance(x, int)",
        "a[k].b",
        "any(v for v in a)",
        "-x if y else z",
        "(y := x)",
        "__name__ == '__main__'",
    ]
)
RAISE = st.sampled_from(
    ["raise E", "raise E(é) from z", "raise mod.E('a;')", "raise", "raise StopIteration(v)"]
)
SIMPLE = st.one_of(
    st.sampled_from(["x = 1", "f(é)", "pass", "assert (\nx), f(\n'''a;\n# b''')"]),
    st.builds("assert {}{}".format, CONDITION, st.sampled_from(["", ", 'é;#'", ", (y := 1)"])),
    RAISE,
)
SEPARATOR = st.sampled_from(["; ", ";", " ;\t", "; \\\n  ", " \\\r; ", "; \\\r\n", "\x0c;"])
ENDING = st.sampled_from(["", "", ";", "  # c; é", "; # c", " \\\n# c", "  # c\\"])
LINE = st.builds(
    lambda first, rest, ending: first + "".join(rest) + ending,
    SIMPLE,
    st.lists(st.tuples(SEPARATOR, SIMPLE).map("".join), max_size=2),
    ENDING,
)
# A line whose last statement raises, to end the body of a guard.
RAISING = st.builds(
    lambda first, last, ending: first + last + ending,
    st.sampled_from(["", "f(é); ", "x = 1; \\\n  "]),
    RAISE,
    ENDING,
)
# Clauses as their extra indentation and header. A clause followed by a deeper one has no body
# of its own.
COMPOUND = st.sampled_from(
    [
        [(0, "if {}:")],
        [(0, "if {}:")],
        [(0, "if {}:")],
        [(0, "if x:"), (0, "else:"), (1, "if {}:")],
        [(0, "if {}:"), (0, "elif {}:")],
        [(0, "if {}:"), (0, "elif y:"), (0, "else:")],
        [(0, "if x:"), (0, "else:"), (1, "if {}:")],
        [(0, "if x:"), (0, "else:"), (1, "if y:"), (1, "elif {}:")],
        [(0, "for i in z:"), (0, "else:")],
        [(0, "def f():")],
        [(0, "try:"), (0, "except E:"), (0, "finally:")],
        [(0, "match k:"), (1, "case 1:")],
    ]
)


@st.composite
def block(draw: st.DrawFn, depth: int) -> list[tuple[int, str]]:
    """Return logical lines as their indentation level and text, with nested blocks."""
    lines: list[tuple[int, str]] = []
    for _ in range(draw(st.integers(1, 3))):
        if not depth or not draw(st.integers(0, 2)):
            lines.append((0, draw(LINE)))
            continue
        clauses = draw(COMPOUND)
        for index, (level, form) in enumerate(clauses):
            header = form.format(draw(CONDITION))
            if index + 1 < len(clauses) and clauses[index + 1][0] > level:
                lines.append((level, header))
            elif draw(st.booleans()):
                lines.append((level, f"{header} {draw(st.one_of(RAISING, LINE))}"))
            else:
                lines.append((level, header))
                lines += [(level + 1 + inner, text) for inner, text in draw(block(depth - 1))]
                # Most bodies end in a raise, so that most "if" statements are guards.
                if draw(st.integers(0, 3)) < 3:
                    lines.append((level + 1, draw(RAISING)))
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
def test_every_mutant_removes_exactly_one_check(source: str) -> None:
    mutants = validation_mutants(source)
    checked_sources(source)
    positions = [(mutant.start.line, mutant.start.column) for mutant in mutants]
    assert positions == sorted(set(positions))
