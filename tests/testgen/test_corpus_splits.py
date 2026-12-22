"""Splits of a corpus, on made-up functions."""

import re
from collections.abc import Iterable, Sequence
from itertools import pairwise

import pytest
from hypothesis import given
from hypothesis import strategies as st

from redgreen_lm.testgen.corpus import splits
from redgreen_lm.testgen.corpus.base import CorpusRecord
from redgreen_lm.testgen.corpus.clusters import cluster
from redgreen_lm.testgen.corpus.splits import KNOWN_TWINS, SLICE_TWINS, Place, assign


def record(
    dataset: str,
    code: Iterable[object],
    words: Iterable[object] | str | None = None,
    split: str | None = "train",
    source_id: str | None = None,
) -> CorpusRecord:
    """A record whose code calls one method per item of code, and with these words."""
    code = list(code)
    words = [f"about{one}" for one in code] if words is None else words
    return CorpusRecord(
        dataset=dataset,
        source_id=source_id or "-".join(map(str, code)),
        source_split=split if dataset == "mbpp" else None,
        source_url="https://example.com/d.jsonl",
        license="MIT",
        description=words if isinstance(words, str) else " ".join(map(str, words)),
        code=f"def f(a): return a{''.join(f'.do{one}()' for one in code)}\n",
        tests="import solution\n",
        entry_point="f",
    )


def unrelated(dataset: str, count: int, prefix: str = "") -> list[CorpusRecord]:
    """Records that have nothing in common."""
    return [
        record(dataset, [f"{prefix}{dataset[0]}{n}x{part}" for part in range(8)])
        for n in range(count)
    ]


def places(
    records: Sequence[CorpusRecord],
    failed: Sequence[CorpusRecord] = (),
    slice_size: int = 0,
    validation_share: float = 0,
) -> list[Place]:
    """The place of each record, where all but the failed ones pass their tests."""
    passed = {one.id: one not in failed for one in records if one.dataset != "humaneval"}
    found = assign(records, passed, slice_size=slice_size, validation_share=validation_share)
    assert found.keys() == {one.id for one in records}
    return [found[one.id] for one in records]


def test_no_records_have_no_places() -> None:
    assert assign([], {}, slice_size=0) == {}


def test_each_dataset_has_its_use() -> None:
    human, big, mbpp = (unrelated(name, 20) for name in ("humaneval", "bigcodebench", "mbpp"))
    found = places([*human, *big, *mbpp], slice_size=5, validation_share=0.2)
    assert found[:20] == ["test"] * 20
    assert found[20:40].count("test") == 5
    assert found[40:].count("test") == 0
    assert found.count("validation") == 7  # a fifth of the 35 others
    assert found.count("train") == 28


def test_defaults() -> None:
    records = [*unrelated("bigcodebench", 110), *unrelated("mbpp", 91)]
    found = list(assign(records, {one.id: True for one in records}).values())
    # 15% of the 101 others is 15.15.
    assert [found.count(place) for place in ("test", "validation", "train")] == [100, 16, 85]


@pytest.mark.parametrize(
    ("split", "place"),
    [("train", "train"), ("validation", "train"), ("test", "unused"), ("prompt", "unused")],
)
def test_only_some_splits_of_mbpp_are_used(split: str, place: Place) -> None:
    assert places([record("mbpp", range(9), split=split)]) == [place]


def test_records_that_fail_are_in_no_split_and_do_not_count_for_the_slice() -> None:
    big, mbpp = unrelated("bigcodebench", 9), unrelated("mbpp", 2)
    found = places([*big, *mbpp], failed=[*big[:4], mbpp[0]], slice_size=5)
    assert found == ["failed"] * 4 + ["test"] * 5 + ["failed", "train"]
    unused = record("mbpp", range(9), split="test")
    assert places([unused], failed=[unused]) == ["failed"]


def test_humaneval_is_test_whatever_its_result() -> None:
    human = unrelated("humaneval", 1)[0]
    assert assign([human], {human.id: False}, slice_size=0) == {human.id: "test"}


# How many of 40 calls and 40 words are the same. The code is 0.395 and 0.419 alike for 22 and 23
# calls, and the descriptions 0.374 and 0.399 for 24 and 25 words. Together: 0.592 and 0.613 for 18
# calls and 20 or 21 words, and 0.595 and 0.614 for 20 calls and 18 or 19 words.
@pytest.mark.parametrize(
    ("same_calls", "same_words", "near"),
    [
        (0, 0, False),
        (40, 0, True),
        (0, 40, True),
        (23, 0, True),
        (22, 0, False),
        (0, 25, True),
        (0, 24, False),
        (18, 21, True),
        (18, 20, False),
        (20, 19, True),
        (20, 18, False),
    ],
)
@pytest.mark.parametrize(
    ("dataset", "other"),
    [("humaneval", "mbpp"), ("humaneval", "bigcodebench"), ("bigcodebench", "mbpp")],
)
def test_near_a_test_record(
    dataset: str, other: str, same_calls: int, same_words: int, near: bool
) -> None:
    first = record(dataset, range(40), [f"w{n}" for n in range(40)])
    calls = [n if n < same_calls else f"other{n}" for n in range(40)]
    words = [f"w{n}" if n < same_words else f"other{n}" for n in range(40)]
    second = record(other, calls, words)
    size = 1 if dataset == "bigcodebench" else 0
    place = "near_test" if near else "train"
    assert places([first, second], slice_size=size) == ["test", place]
    assert places([second, first], slice_size=size) == [place, "test"]


def test_known_twins_are_near() -> None:
    human = record("humaneval", range(9), source_id="HumanEval/90")
    twin = record("mbpp", "abcdefghi", source_id="755")
    assert places([human, twin]) == ["test", "near_test"]
    assert places([human, record("mbpp", "abcdefghi", source_id="756")]) == ["test", "train"]
    other = record("bigcodebench", "abcdefghi", source_id="755")
    assert places([human, other]) == ["test", "train"]


@pytest.mark.parametrize(
    ("first", "second", "near"),
    [
        ("Join strings.", "Join strings. >>> f(1) 2 3 4 5 6 7", True),
        ("Join strings.", "Join strings.\nExample:\n1 2 3 4 5 6 7", True),
        ("Join strings.", "Join strings. For example, 1 2 3 4 5 6", True),
        ("Join strings.", "Join strings. EXAMPLES 1 2 3 4 5 6 7", True),
        ("Join strings.", "Join strings, e.g. 1 2 3 4 5 6 7", True),
        ("Join strings.", "Join strings. [1] -> 2 3 4 5 6 7 8", True),
        ("Join strings.", "Join strings. [1] => 2 3 4 5 6 7 8", True),
        ("Join strings.", "Join strings. [1] ➞ 2 3 4 5 6 7 8", True),
        ("Join strings.", "Join strings. f(1) == 2 3 4 5 6 7 8", True),
        ("Join strings.", "Join strings. 1 2 3 4 5 6 7 8 9", False),
        ("Join strings.", "Join strings. Counterexample 1 2 3 4 5 6 7", False),
        ("Join strings.", "Join strings. Exampled erg 1 2 3 4 5 6", False),
        ("Split it. >>> 1 2 3", "Join them. >>> 1 2 3", False),
        (">>> 1 2 3", ">>> 4 5 6", False),
        ("Merge LISTS", "merge list", True),
        ("Bits", "bit", True),
        ("Class of a gas", "Clas of a ga", False),
    ],
)
def test_how_descriptions_are_compared(first: str, second: str, near: bool) -> None:
    records = [record("humaneval", range(9), first), record("mbpp", "abcdefghi", second)]
    assert places(records) == ["test", "near_test" if near else "train"]


def test_rare_words_count_more() -> None:
    test = record("humaneval", range(9), "return the median")
    others = [record("mbpp", f"{n}abcdefgh", f"return the thing{n}") for n in "ijklmnopqrst"]
    same = record("mbpp", "uvwxyz", "find a median")
    assert places([test, *others, same]) == ["test", *["train"] * len(others), "near_test"]


def test_what_is_in_a_cluster_with_a_near_record_is_near_too() -> None:
    # The code of the first two is near, but not enough for a cluster. The descriptions put the
    # next two in a cluster with the second, the last one only through the other.
    human = record("humaneval", range(40), "")
    fails = record("mbpp", [*range(25), *range(40, 55)], "a1 b2 c3 d4 e5 f6 g7 h8")
    unused = record("mbpp", range(60, 90), "c3 d4 e5 f6 g7 h8 i9 j0", split="test")
    last = record("mbpp", range(90, 120), "e5 f6 g7 h8 i9 j0 k1 l2")
    other = record("mbpp", range(120, 150), "")
    clusters = cluster([human, fails, unused, last, other])
    assert clusters[fails.id] == clusters[last.id] != clusters[human.id]
    assert places([human, last, other]) == ["test", "train", "train"]
    assert places([human, fails, unused, last, other], failed=[fails]) == [
        "test", "failed", "unused", "near_test", "train",
    ]  # fmt: skip


def test_near_records_of_bigcodebench_stay_together() -> None:
    # 7 of 12 calls and words are the same in each pair: near, but not enough for a cluster.
    pairs = [
        [
            record("bigcodebench", [f"{n}{'same' if m < 7 else one}{m}" for m in range(12)])
            for one in ("first", "second")
        ]
        for n in range(12)
    ]
    records = [one for pair in pairs for one in pair]
    assert len(set(cluster(records).values())) == 24
    found = places(records, slice_size=7, validation_share=0.3)
    assert "near_test" not in found
    assert found.count("test") == 8
    assert found.count("validation") == 6  # 0.3 of the 16 others is 4.8
    assert found[::2] == found[1::2]


def test_known_twins_of_bigcodebench_stay_together() -> None:
    twins = [
        record("bigcodebench", range(9), source_id="BigCodeBench/712"),
        record("bigcodebench", "abcdefghi", source_id="BigCodeBench/857"),
    ]
    assert places(twins, slice_size=1) == ["test", "test"]


def test_twins_of_the_slice_are_dropped_but_do_not_change_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    human = record("humaneval", range(9), source_id="HumanEval/120")
    twin = record("bigcodebench", "abcdefghi", source_id="BigCodeBench/330")
    assert places([human, twin]) == ["test", "near_test"]

    first = record("bigcodebench", [f"a{n}" for n in range(9)], source_id="BigCodeBench/118")
    second = record("bigcodebench", [f"b{n}" for n in range(9)], source_id="BigCodeBench/391")
    others = [
        # In one cluster with the second and with the first.
        record("bigcodebench", [f"b{n}" for n in range(8)], source_id="BigCodeBench/9001"),
        record("bigcodebench", [f"a{n}" for n in range(8)], source_id="BigCodeBench/9002"),
        record("bigcodebench", [f"c{n}" for n in range(8)], source_id="BigCodeBench/9003"),
    ]
    records = [first, second, *others]
    assert places(records) == ["train"] * 5
    assert places(records, slice_size=1) == ["test", "near_test", "near_test", "test", "train"]
    assert places(records, slice_size=3) == ["test", "test", "test", "test", "train"]
    monkeypatch.setattr(splits, "SLICE_TWINS", frozenset())
    assert places(records, slice_size=1) == ["test", "train", "train", "test", "train"]


def test_lists_of_twins() -> None:
    assert (len(KNOWN_TWINS), len(SLICE_TWINS)) == (43, 23)
    names = "humaneval/HumanEval|mbpp|bigcodebench/BigCodeBench"
    for pair in KNOWN_TWINS | SLICE_TWINS:
        assert len(pair) == 2
        assert all(re.fullmatch(rf"({names})/[0-9]+", one) for one in pair)


def test_records_of_bigcodebench_stay_together_through_one_that_fails() -> None:
    first = record("bigcodebench", range(40), "")
    fails = record("bigcodebench", [*range(25), *range(40, 55)], "join two long lists")
    last = record("bigcodebench", range(60, 90), "join two long lists")
    assert places([first, last], slice_size=1).count("test") == 1
    assert places([first, fails, last], failed=[fails], slice_size=1) == ["test", "failed", "test"]


def test_order_in_which_clusters_are_taken() -> None:
    records = [
        *(record("bigcodebench", [f"b{n}x{m}" for m in range(8)], source_id=f"B/{n}")
          for n in range(8)),
        *(record("mbpp", [f"m{n}x{m}" for m in range(8)], source_id=str(n)) for n in range(8)),
    ]  # fmt: skip
    found = places(records, slice_size=3, validation_share=0.3)
    assert [n for n, place in enumerate(found) if place == "test"] == [1, 5, 7]
    assert [n for n, place in enumerate(found) if place == "validation"] == [0, 10, 12, 14]


def test_smallest_source_id_of_a_cluster_decides_when_it_is_taken() -> None:
    # Of the ids 0 to 9, 7 comes first, then 5 and 1; 9 is the eighth. It is in the cluster of 7.
    calls = [[f"b{n}x{m}" for m in range(8)] for n in range(9)]
    calls.append([*calls[7], "more"])
    records = [record("bigcodebench", one, source_id=f"B/{n}") for n, one in enumerate(calls)]
    found = places(records, slice_size=1)
    assert [n for n, place in enumerate(found) if place == "test"] == [7, 9]


def test_a_change_of_text_changes_no_place() -> None:
    records = [*unrelated("bigcodebench", 12), *unrelated("mbpp", 12)]
    changed = [one.model_copy(update={"tests": one.tests + "\n"}) for one in records]
    assert not {one.id for one in records} & {one.id for one in changed}
    expected = places(records, slice_size=4, validation_share=0.3)
    assert places(changed, slice_size=4, validation_share=0.3) == expected


def test_a_larger_slice_holds_a_smaller_one() -> None:
    big = unrelated("bigcodebench", 12)
    slices = [
        {n for n, place in enumerate(places(big, slice_size=size)) if place == "test"}
        for size in range(13)
    ]
    assert [len(one) for one in slices] == list(range(13))
    assert all(one < other for one, other in pairwise(slices))


MIXED = [
    *unrelated("humaneval", 2),
    *unrelated("bigcodebench", 6),
    *unrelated("mbpp", 6),
    record("mbpp", [f"h0x{part}" for part in range(7)]),
    record("mbpp", [f"m0x{part}" for part in range(7)]),
]


@given(st.permutations(MIXED))
def test_order_does_not_matter(records: list[CorpusRecord]) -> None:
    passed = {one.id: True for one in MIXED}
    expected = assign(MIXED, passed, slice_size=2, validation_share=0.3)
    assert set(expected.values()) == {"test", "near_test", "train", "validation"}
    assert assign(records, passed, slice_size=2, validation_share=0.3) == expected


def test_what_cannot_be_assigned_is_refused() -> None:
    big = unrelated("bigcodebench", 3)
    passed = {one.id: True for one in big}
    with pytest.raises(ValueError, match=r"^only 3 records for a test slice of 4$"):
        assign(big, passed, slice_size=4)
    with pytest.raises(ValueError, match=f"^no test result for record {big[2].id}$"):
        assign(big, {one.id: True for one in big[:2]}, slice_size=1)
    mbpp = record("mbpp", range(9))
    with pytest.raises(ValueError, match=f"^no test result for record {mbpp.id}$"):
        assign([mbpp], {}, slice_size=0)
    other = record("other", range(9))
    with pytest.raises(ValueError, match=f"^record {other.id} is of an unknown dataset: other$"):
        assign([other], {other.id: True}, slice_size=0)
