"""Group near-duplicate corpus records.

Public datasets hold many functions that are almost the same: another name, another constant, the
opposite comparison. Two of them in different splits would let a model train on what it is tested
on, so every record gets a cluster, and a split must never cut one.
"""

import ast
import io
import re
import tokenize
from collections.abc import Iterable, Mapping, Set
from itertools import combinations

from redgreen_lm.mutation.source import quiet_compiler
from redgreen_lm.testgen.corpus.base import CorpusRecord

CODE_THRESHOLD = 0.5
"""Similarity from which the code of two records links them.

Chosen by reading pairs of MBPP functions. From 0.6 nearly all are variants of one another, and
between 0.5 and 0.6 about half are, such as the n largest and the n smallest items of a list. Some
pairs below 0.5 are variants too; most of those have similar descriptions. Linking two unrelated
functions only keeps them in the same split, but missing two related ones leaks.
"""

WORDS_THRESHOLD = 0.6
"""Similarity from which the descriptions of two records link them, whatever their code.

Chosen in the same way. From 0.6 most pairs are the same task, its opposite or a close relative. At
0.5 unrelated tasks begin to form large clusters.
"""

COMMON_WORDS = frozenset({
    "a", "an", "and", "by", "for", "from", "function", "given", "in", "is", "of", "on", "or",
    "python", "that", "the", "to", "using", "with", "write",
})  # fmt: skip
"""Words that do not count in a description."""

SHINGLE_TOKENS = 5
"""Length of the token runs that are compared."""

OWN = "_"
"""What every name that the code chose itself is replaced with."""


def cluster(records: Iterable[CorpusRecord]) -> dict[str, str]:
    """Return the id of each record's cluster, which is the smallest record id in it, by record id.

    Similarity is the share of elements that two sets have in common (Jaccard). Two records are
    linked by their code, compared as sets of runs of ``SHINGLE_TOKENS`` tokens, or by their
    descriptions, compared as sets of words. A cluster is every record that a chain of links
    reaches, so two records in it can be less similar than the thresholds.

    Names that the code chose itself do not count, nor do the names of keyword arguments, imports,
    annotations, docstrings and comments. A few rare names still do, such as those of attributes
    that are set in a class body.

    The result does not depend on the order of the records. The time grows with the square of
    their number: about two seconds for 1,300.

    Raises:
        ValueError: as ``code_runs``.
    """
    compared = {
        record.id: (
            code_runs(record),
            set(re.findall(r"\w+", record.description.lower())) - COMMON_WORDS,
        )
        for record in records
    }
    return link(
        {one: one for one in compared},
        (
            (one, other)
            for (one, first), (other, second) in combinations(compared.items(), 2)
            if _alike(first[0], second[0], CODE_THRESHOLD)
            or _alike(first[1], second[1], WORDS_THRESHOLD)
        ),
    )


def link(clusters: Mapping[str, str], pairs: Iterable[tuple[str, str]]) -> dict[str, str]:
    """Return clusters, by record id, after joining the two clusters of each pair of record ids.

    A joined cluster gets the smaller of the two cluster ids.
    """
    linked = dict(clusters)
    for one, other in pairs:
        new, old = sorted((linked[one], linked[other]))
        if new != old:
            linked.update((key, new) for key, value in linked.items() if value == old)
    return linked


def code_runs(record: CorpusRecord) -> set[tuple[str, ...]]:
    """Return the runs of ``SHINGLE_TOKENS`` tokens in the part of a record's code that counts.

    Raises:
        ValueError: if the code cannot be compared, with the record's id: it is nested too
            deeply, or an f-string has an escaped character that ``ast.unparse`` does not
            escape again.
    """
    try:
        tokens = _tokens(record.code)
    except (RecursionError, SyntaxError, tokenize.TokenError, UnicodeEncodeError) as error:
        raise ValueError(f"cannot compare the code of record {record.id}: {error}") from error
    return set(zip(*(tokens[start:] for start in range(SHINGLE_TOKENS)), strict=False))


def _alike[T](first: Set[T], second: Set[T], threshold: float) -> bool:
    """Return whether two sets share anything and their similarity is at least threshold."""
    if min(len(first), len(second)) < threshold * max(len(first), len(second)):
        return False  # they cannot share enough; this check is much faster
    shared = len(first & second)
    return shared > 0 and shared >= threshold * (len(first) + len(second) - shared)


def _tokens(code: str) -> list[str]:
    """Return the tokens of the code after everything that does not count is taken out of it."""
    with quiet_compiler():
        tree = ast.parse(code)
    own, members, imported = _bindings(tree)
    tree = _Bare().visit(tree)
    for node in ast.walk(tree):
        match node:
            case ast.Name():
                node.id = OWN if node.id in own else imported.get(node.id, node.id)
            case ast.Attribute() if node.attr in members:
                node.attr = OWN
            case ast.arg():
                node.arg, node.annotation = OWN, None
            case ast.keyword(arg=str()):
                node.arg = OWN
            case ast.FunctionDef() | ast.AsyncFunctionDef():
                node.name, node.returns, node.type_params = OWN, None, []
            case ast.ClassDef():
                node.name, node.type_params = OWN, []
            case ast.ExceptHandler() | ast.MatchAs() | ast.MatchStar() if node.name:
                node.name = OWN
            case ast.MatchMapping(rest=str()):
                node.rest = OWN
            case ast.Global() | ast.Nonlocal():
                node.names = [OWN for _ in node.names]
    layout = {tokenize.INDENT: "INDENT", tokenize.DEDENT: "DEDENT"}
    tokens = tokenize.generate_tokens(io.StringIO(ast.unparse(tree)).readline)
    return [text for token in tokens if (text := layout.get(token.type, token.string.strip()))]


def _bindings(tree: ast.AST) -> tuple[set[str], set[str], dict[str, str]]:
    """Return the names that the code chose, its own attributes and methods, and its imports.

    The imports map each name to the dotted path of what it stands for, so that different ways to
    import something look the same: ``path.join``, ``os.path.join`` and ``join``. They still differ
    if the code also assigns an attribute of the same name, such as ``self.path``.
    """
    own: set[str] = set()
    members: set[str] = set()
    imported: dict[str, str] = {}
    for node in ast.walk(tree):
        match node:
            case ast.Import():
                imported.update((one.asname, one.name) for one in node.names if one.asname)
            case ast.ImportFrom(module=module):
                for one in node.names:
                    path = f"{module}.{one.name}" if module else one.name
                    imported[one.asname or one.name] = path
            case ast.Attribute(attr=name, ctx=ast.Store()):
                members.add(name)
            case (
                ast.Name(id=name, ctx=ast.Store())
                | ast.arg(arg=name)
                | ast.FunctionDef(name=name)
                | ast.AsyncFunctionDef(name=name)
                | ast.ExceptHandler(name=str(name))
                | ast.MatchAs(name=str(name))
                | ast.MatchStar(name=str(name))
                | ast.MatchMapping(rest=str(name))
                | ast.TypeVar(name=name)
                | ast.ParamSpec(name=name)
                | ast.TypeVarTuple(name=name)
            ):
                own.add(name)
            case ast.ClassDef(name=name):
                own.add(name)
                members.update(
                    one.name
                    for one in node.body
                    if isinstance(one, ast.FunctionDef | ast.AsyncFunctionDef)
                )
    return own, members, imported


class _Bare(ast.NodeTransformer):
    """Removes statements that do not count: imports, constants, annotations without a value."""

    def visit_Import(self, node: ast.Import) -> None:
        """Remove the import."""

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        """Remove the import."""

    def visit_Expr(self, node: ast.Expr) -> ast.Expr | None:
        """Remove the statement if it is only a constant, such as a docstring."""
        return None if isinstance(node.value, ast.Constant) else node

    def visit_AnnAssign(self, node: ast.AnnAssign) -> ast.Assign | None:
        """Turn the statement into a plain assignment, or remove it if it assigns nothing."""
        if node.value is None:
            return None
        return ast.copy_location(ast.Assign(targets=[node.target], value=node.value), node)
