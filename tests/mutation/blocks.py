"""Random modules of nested statements, and what is left of one without one of its statements."""

import ast
import re
from collections.abc import Callable, Sequence

from hypothesis import strategies as st

type Clauses = Sequence[tuple[int, str]]
"""The clauses of a compound statement, as their extra indentation and header.

A clause followed by a deeper one, or one without a colon (a decorator), has no body of its own.
"""

SEPARATOR = st.sampled_from(["; ", ";", " ;\t", "; \\\n  ", " \\\r; ", "; \\\r\n", "\x0c;"])
ENDING = st.sampled_from(["", "", ";", "  # c; é", "; # c", " \\\n# c", "  # c\\"])
COMPOUND: list[Clauses] = [
    [(0, "if x:")],
    [(0, "if x:"), (0, "else:")],
    [(0, "if x:"), (0, "elif y:")],
    [(0, "if x:"), (0, "elif y:"), (0, "elif z:"), (0, "else:")],
    [(0, "if x:"), (0, "else:"), (1, "if y:"), (1, "elif z:")],
    [(0, "for i in z:")],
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
    [(0, "try:"), (0, "except E:"), (0, "finally:")],
    [(0, "try:"), (0, "except* E:")],
    [(0, "match k:"), (1, "case 1:"), (1, "case _:")],
]


def line_of(simple: st.SearchStrategy[str]) -> st.SearchStrategy[str]:
    """Build lines of one to three simple statements."""
    more = st.lists(st.tuples(SEPARATOR, simple).map("".join), max_size=2).map("".join)
    return st.tuples(simple, more, ENDING).map("".join)


@st.composite
def block(
    draw: st.DrawFn,
    depth: int,
    line: st.SearchStrategy[str],
    compound: st.SearchStrategy[Clauses],
    last: st.SearchStrategy[str] | None,
) -> list[tuple[int, str]]:
    """Return logical lines as their indentation level and text, with nested blocks."""
    lines: list[tuple[int, str]] = []
    for _ in range(draw(st.integers(1, 3))):
        if not depth or not draw(st.integers(0, 2)):
            lines.append((0, draw(line)))
            continue
        clauses = draw(compound)
        for index, (level, header) in enumerate(clauses):
            deeper = index + 1 < len(clauses) and clauses[index + 1][0] > level
            if deeper or not header.endswith(":"):
                lines.append((level, header))
            elif draw(st.booleans()):
                body = line if last is None else st.one_of(last, line)
                lines.append((level, f"{header} {draw(body)}"))
            else:
                lines.append((level, header))
                inner = draw(block(depth - 1, line, compound, last))
                lines += [(level + 1 + more, text) for more, text in inner]
                if last is not None and draw(st.integers(0, 3)) < 3:
                    lines.append((level + 1, draw(last)))
    return lines


@st.composite
def modules(
    draw: st.DrawFn,
    line: st.SearchStrategy[str],
    compound: st.SearchStrategy[Clauses],
    last: st.SearchStrategy[str] | None = None,
) -> str:
    """Return a module, with blank lines, comments and continuations between the lines.

    Most bodies end in a line of ``last``, if it is given.
    """
    text = draw(st.sampled_from(["", "", "\x0c", "\\\n"]))
    newline = ""
    unit = draw(st.sampled_from(["    ", "\t"]))
    for level, logical in draw(block(2, line, compound, last)):
        newline = draw(st.sampled_from(["\n", "\r\n", "\r"]))
        indent = draw(st.sampled_from(["", "\x0c"])) + unit * level
        text += draw(st.sampled_from(["", "", newline, f"  # é;\\{newline}", f"\x0c{newline}"]))
        # The tokenizer reports a TabError after a "\" line indented with tabs.
        text += f"{indent}\\{newline}" * draw(st.integers(0, 2 if unit == "    " else 0))
        text += indent + logical + newline
    return text.removesuffix(newline) if draw(st.booleans()) else text


def trees_with_one_removal(source: str, chosen: Callable[[ast.stmt], bool]) -> list[str]:
    """Return a dump of the parsed source for each chosen statement, with only that one gone.

    An ``elif`` or a decorated definition always stays. The dumps are in source order.
    """
    dumps = []
    for index in range(len(_targets(source, ast.parse(source), chosen))):
        tree = ast.parse(source)
        body, position = _targets(source, tree, chosen)[index]
        body[position : position + 1] = [] if len(body) > 1 else [ast.Pass()]
        dumps.append(ast.dump(tree))
    return dumps


def _targets(
    source: str, tree: ast.AST, chosen: Callable[[ast.stmt], bool]
) -> list[tuple[list[ast.stmt], int]]:
    """Return each statement that can go, as its body and its index there, in source order."""
    lines = re.split(rb"\r\n|\r|\n", source.encode())
    found = []
    for node in ast.walk(tree):
        for _, value in ast.iter_fields(node):
            if isinstance(value, list):
                found += [
                    (value, i)
                    for i, item in enumerate(value)
                    if isinstance(item, ast.stmt) and chosen(item) and not _stays(lines, item)
                ]
    return sorted(
        found, key=lambda target: (target[0][target[1]].lineno, target[0][target[1]].col_offset)
    )


def _stays(lines: list[bytes], statement: ast.stmt) -> bool:
    """Return whether the statement is decorated, or an ``if`` that its line spells ``elif``."""
    line = lines[statement.lineno - 1][statement.col_offset :]
    elif_branch = isinstance(statement, ast.If) and line.startswith(b"elif")
    return elif_branch or bool(getattr(statement, "decorator_list", []))
