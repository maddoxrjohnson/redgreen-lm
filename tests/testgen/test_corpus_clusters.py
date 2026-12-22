"""Near-duplicate clusters, on made-up functions."""

from collections.abc import Sequence

import pytest
from hypothesis import given
from hypothesis import strategies as st

from redgreen_lm.common.hashing import content_id
from redgreen_lm.testgen.corpus import clusters
from redgreen_lm.testgen.corpus.base import CorpusRecord
from redgreen_lm.testgen.corpus.clusters import cluster

COUNT_UPPER = """\
def count(text):
    total = 0
    for char in text:
        if 'A' <= char <= 'Z':
            total += 1
    return total
"""
AREA = "import math\n\ndef f(radius):\n    return math.pi * radius ** 2\n"
MERGE = """\
def f(first, second):
    merged = dict(first)
    for key, value in second.items():
        merged.setdefault(key, []).append(value)
    return merged
"""


def record(code: str, description: str | None = None) -> CorpusRecord:
    """A record of a function; without a description it gets one that no other code has."""
    return CorpusRecord(
        dataset="made-up",
        source_id="1",
        source_url="https://example.com/d.jsonl",
        license="MIT",
        description=content_id(code).split(":")[1] if description is None else description,
        code=code,
        tests="import solution\n",
        entry_point="count" if "def count(" in code else "f",
    )


def groups(records: Sequence[CorpusRecord]) -> list[list[int]]:
    """The positions of the records in each cluster, in the order of their first record."""
    found = cluster(records)
    result: dict[str, list[int]] = {}
    for position, one in enumerate(records):
        result.setdefault(found[one.id], []).append(position)
    return list(result.values())


def linked(first: str, second: str) -> bool:
    """Whether two pieces of code are in one cluster."""
    return len(groups([record(first), record(second)])) == 1


def test_no_records_have_no_clusters() -> None:
    assert cluster([]) == {}


def test_variants_share_a_cluster_and_other_functions_do_not() -> None:
    digits = COUNT_UPPER.replace("'A'", "'0'").replace("'Z'", "'9'").replace("count", "f")
    codes = [COUNT_UPPER, AREA, digits, MERGE, AREA.replace("** 2", "* 2")]
    assert groups([record(code) for code in codes]) == [[0, 2], [1, 4], [3]]


def test_cluster_is_the_smallest_record_id_in_it() -> None:
    records = [record(COUNT_UPPER.replace("1", str(n))) for n in range(1, 6)]
    assert cluster(records) == dict.fromkeys(
        (one.id for one in records), min(one.id for one in records)
    )
    assert cluster(records[:1]) == {records[0].id: records[0].id}


@given(st.permutations([COUNT_UPPER, AREA, MERGE, COUNT_UPPER.replace("'Z'", "'F'"),
                        AREA.replace("2", "3"), "def f():\n    return 1\n"]))  # fmt: skip
def test_order_does_not_matter(codes: list[str]) -> None:
    assert cluster(record(code) for code in codes) == cluster(
        record(code) for code in sorted(codes)
    )


def test_repeated_record_keeps_its_cluster() -> None:
    first, second = sorted(
        (record(COUNT_UPPER), record(COUNT_UPPER.replace("1", "2"))), key=lambda one: one.id
    )
    for order in ([second, first, second], [first, second, first]):
        assert cluster(order) == {first.id: first.id, second.id: first.id}


def test_records_are_linked_through_others(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(clusters, "CODE_THRESHOLD", 0.6)
    middle = MERGE.replace("dict", "list")
    chain = [MERGE, middle, middle.replace("second.items()", "second")]
    assert not linked(chain[0], chain[2])
    for order in ([0, 1, 2], [0, 2, 1], [2, 0, 1]):
        assert groups([record(chain[n]) for n in order]) == [[0, 1, 2]]


@pytest.mark.parametrize(
    ("first", "second", "together"),
    [
        ("Merge two dicts.", "  merge\tTWO\nDicts", True),
        ("Write a function to merge two dicts.", "Merge the two given dicts using Python", True),
        # 3 of 5 words are the same, then 3 of 6.
        ("Sort words by length ascending.", "Sort words by length descending.", True),
        ("Sort words by length ascending.", "Sort words by length, longest first.", False),
        ("Merge two dicts.", "Count upper-case letters.", False),
        ("", " ", False),
        ("Write a function.", "write the function", False),
    ],
)
def test_similar_descriptions_link_different_code(first: str, second: str, together: bool) -> None:
    records = [record(MERGE, first), record(AREA, second), record(COUNT_UPPER)]
    assert groups(records) == ([[0, 1], [2]] if together else [[0], [1], [2]])


@pytest.mark.parametrize(
    ("first", "second"),
    [
        (COUNT_UPPER, COUNT_UPPER.replace("total", "n").replace("char", "c").replace("text", "s")),
        ("def f(a, sum): return a.sum(sum)", "def f(b, c): return b.sum(c)"),
        ("def f(a):\n  try: a()\n  except OSError as e: raise e",
         "def f(b):\n  try: b()\n  except OSError as error: raise error"),
        ("class A: 0\ndef f(): return A", "class B: 0\ndef f(): return B"),
        ("async def g(): 0\ndef f(): return g", "async def h(): 0\ndef f(): return h"),
        ("def f(a): return f'{a!a:>{a}}'", "def f(b): return f'{b!a:>{b}}'"),
        ("def f():\n  global a, b\n  a = b = 1", "def f():\n  global x, y\n  x = y = 1"),
        ("def f(a, key): return sorted(a, key=key)", "def f(b, k): return sorted(b, key=k)"),
        ("def f(a, **b): return dict(a, **b)", "def f(c, **d): return dict(c, **d)"),
        ("def g(a): return a\ndef f(): return g(a=1)",
         "def g(b): return b\ndef f(): return g(b=1)"),
        ("def f():\n  ...\n  return 1", "def f(): return 1"),
        ("class A:\n  def go(self): self.n = 1\ndef f(a): return a.go().n",
         "class A:\n  def run(me): me.size = 1\ndef f(a): return a.run().size"),
        ("class A:\n  async def go(self): 0\ndef f(a): return a.go",
         "class A:\n  async def run(self): 0\ndef f(a): return a.run"),
        ("def f(a):\n  match a:\n    case [b, *c]: return b, c",
         "def f(a):\n  match a:\n    case [d, *e]: return d, e"),
        ("def f(a):\n  match a:\n    case {'k': b, **c}: return b, c",
         "def f(a):\n  match a:\n    case {'k': d, **e}: return d, e"),
        ("def f(a):\n  match a:\n    case int() as b: return b",
         "def f(a):\n  match a:\n    case int() as c: return c"),
        ("def f[T](a: T): return T", "def f[S](a: S): return S"),
        ("def f[*T](a): return T", "def f[*S](a): return S"),
        ("def f[**T](a): return T", "def f[**S](a): return S"),
        ("class A[T]: 0\ndef f(): 0", "class A: 0\ndef f(): 0"),
        (MERGE, MERGE.replace("second):", "second):\n    '''Merge.'''\n    # Merge.")),
        ("def f(a): return a", "def f(a: int) -> int: return a"),
        ("async def f(a): return a", "async def f(a: int) -> int:\n  'Doc.'\n  return a"),
        ("def f():\n  a = 1\n  return a", "def f():\n  b: int\n  b: int = 1\n  return b"),
        ("def f(): return 1", "import re\ndef f():\n  from os import sep\n  return 1"),
    ],
)  # fmt: skip
def test_what_does_not_count(first: str, second: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(clusters, "CODE_THRESHOLD", 1)
    assert first != second
    assert linked(first, second)


@pytest.mark.parametrize(
    "code",
    [
        "import os.path as p\ndef f(a): return p.join(a)",
        "from os import path\ndef f(a): return path.join(a)",
        "from os import path as p\ndef f(a): return p.join(a)",
        "from os.path import join\ndef f(a): return join(a)",
        "def f(a):\n  from os.path import join as j\n  return j(a)",
    ],
)
def test_ways_to_import_look_the_same(code: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(clusters, "CODE_THRESHOLD", 1)
    assert linked("import os.path\ndef f(a): return os.path.join(a)", code)
    assert not linked("import os.path\ndef f(a): return os.path.split(a)", code)


def test_relative_import_is_known_by_its_name(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(clusters, "CODE_THRESHOLD", 1)
    assert linked("from . import a as b\ndef f(): return b", "import a\ndef f(): return a")


@pytest.mark.parametrize(
    ("first", "second"),
    [
        (MERGE, MERGE.replace("[]", "()")),
        (MERGE, MERGE.replace("setdefault", "get")),
        (MERGE, MERGE.replace("dict", "list")),
        (MERGE, MERGE.replace("second.items", "first.items").replace("dict(first)", "first")),
        (MERGE, MERGE.replace("    return merged", "        return merged")),
        ("def f(): return 0", "def f(): return 1"),
        ("def f(): return 'a'", "def f(): return 'b'"),
        ("def f(a, b): return dict(a, **b)", "def f(a, b): return dict(a, b=b)"),
        # An own name that is also imported is an own name.
        ("from re import sub\ndef f(sub): return sub", "from re import sub\ndef f(a): return sub"),
    ],
)
def test_what_counts(first: str, second: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(clusters, "CODE_THRESHOLD", 1)
    assert first != second
    assert not linked(first, second)


@pytest.mark.parametrize(
    ("second", "similarity", "by_default"),
    [
        # 9 tokens are 5 runs; the last 2 runs hold the constant.
        ("def f():\n    return 2\n", 3 / 7, False),
        # All 5 runs, and the 4 that cross into the second function.
        ("def f():\n    return 1\ndef g():\n    return 1\n", 5 / 9, True),
    ],
)
def test_similarity_at_the_threshold_links(
    second: str, similarity: float, by_default: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = "def f():\n    return 1\n"
    assert linked(first, second) == by_default
    monkeypatch.setattr(clusters, "CODE_THRESHOLD", similarity)
    assert linked(first, second)
    assert linked(second, first)
    monkeypatch.setattr(clusters, "CODE_THRESHOLD", similarity + 0.001)
    assert not linked(first, second)


@pytest.mark.parametrize(
    "code",
    [
        f"def f(a): return {'+'.join(['a'] * 900)}",
        # As deep as Python allows; ``ast.unparse`` puts the last body one level deeper.
        "def f(a):\n" + "".join(" " * n + "if a:\n" for n in range(1, 99)) + " " * 99 + "if a: a",
        r"def f(a): return f'{a:\x7b>5}'",
        r"def f(a): return f'{a:\ud800}'",
    ],
    ids=["deep", "indented", "brace", "surrogate"],
)
def test_code_that_cannot_be_compared_is_named(code: str) -> None:
    bad = record(code)
    with pytest.raises(ValueError, match=f"^cannot compare the code of record {bad.id}: "):
        cluster([record(AREA), bad])


@pytest.mark.filterwarnings("error")
def test_warnings_about_valid_code_are_silent() -> None:
    assert linked("def f(a): return '\\.'", "def f(b): return '\\.'")
