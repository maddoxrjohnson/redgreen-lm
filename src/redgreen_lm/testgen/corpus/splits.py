"""Decide which corpus records are for training, for validation and for the final test.

The test set is all of HumanEval and a slice of BigCodeBench. The rest of BigCodeBench and MBPP are
for training and validation, except what is too much like a test record. That is judged by a looser
rule than the one for clusters: a wrong match costs a training record, but a missed one is a leak.
"""

import math
import re
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Mapping
from itertools import combinations
from typing import Literal

from redgreen_lm.common.hashing import content_id
from redgreen_lm.common.records import ContentId, Name, Record
from redgreen_lm.testgen.corpus.base import CorpusRecord
from redgreen_lm.testgen.corpus.clusters import cluster, code_runs, link

type Place = Literal["train", "validation", "test", "near_test", "failed", "unused"]
"""Where a record goes: a split, or the reason why it is in none.

``near_test`` is too much like a test record, ``failed`` does not pass its own tests, and
``unused`` is in a part of its dataset that is not used.
"""

TEST, SLICED, TRAINING = "humaneval", "bigcodebench", "mbpp"
"""The dataset that is all test, the one that gives a slice, and the one that is never test."""

MBPP_SPLITS = frozenset({"train", "validation"})
"""The splits of MBPP that are used; the others are its own test and prompt rows."""

SLICE_SIZE = 100
"""Number of BigCodeBench records in the test set, at least."""

VALIDATION_SHARE = 0.15
"""Share of the records left for training and validation that goes to validation, at least."""

NEAR_CODE = 0.4
"""Similarity from which the code of two records makes them near, whatever their descriptions.

Compared as for clusters, where the threshold is higher. About a fifth of the pairs between the
two are variants of one another.
"""

NEAR_WORDS = 0.38
"""Similarity from which the descriptions of two records make them near, whatever their code.

Chosen by reading pairs of a test record and another one. Below it nearly all pairs are different
tasks.
"""

NEAR_BOTH = 0.6
"""Sum of the two similarities from which they make two records near together.

It finds the same task in other words and with other code, such as two Fibonacci functions.
"""

KNOWN_TWINS = frozenset(
    frozenset((f"{TEST}/HumanEval/{one}", f"{TRAINING}/{other}"))
    for one, other in (
        (5, 513), (18, 666), (22, 533), (27, 557), (34, 694), (40, 916), (43, 527), (43, 767),
        (57, 670), (57, 680), (59, 681), (60, 599), (61, 771), (65, 973), (84, 566), (84, 724),
        (90, 755), (114, 559), (114, 836), (124, 910), (126, 567), (154, 871),
    )
) | frozenset(
    frozenset((f"{SLICED}/BigCodeBench/{one}", f"{SLICED}/BigCodeBench/{other}"))
    for one, other in (
        (2, 5), (16, 785), (320, 745), (339, 505), (391, 712), (394, 858), (454, 712), (542, 545),
        (542, 739), (563, 712), (569, 570), (666, 668), (666, 670), (712, 857), (712, 962),
        (756, 857), (759, 965), (931, 932), (959, 960), (997, 1005), (1114, 1116),
    )
)  # fmt: skip
"""Pairs of records, by dataset and source id, that are near although no similarity shows it.

They do the same or nearly the same in other words and with other code. They were found by reading
the records that the thresholds would keep, so rows that are ``unused`` have not been read.
"""

SLICE_TWINS = frozenset(
    frozenset((f"{SLICED}/BigCodeBench/{one}", f"{SLICED}/BigCodeBench/{other}"))
    for one, other in (
        (98, 820), (118, 391), (118, 773), (130, 1132), (131, 1132), (265, 876), (305, 685),
        (305, 769), (358, 694), (665, 712), (665, 756), (665, 857), (708, 711), (716, 992),
        (820, 896), (928, 931), (930, 931), (997, 998), (1119, 1132), (1122, 1123),
    )
) | {
    frozenset((f"{TEST}/HumanEval/114", f"{SLICED}/BigCodeBench/670")),
    frozenset((f"{TEST}/HumanEval/120", f"{SLICED}/BigCodeBench/330")),
    frozenset((f"{TRAINING}/578", f"{SLICED}/BigCodeBench/22")),
}  # fmt: skip
"""More pairs like ``KNOWN_TWINS``, but they are near only if one of the two is a test record.

They were found by reading the records that were left once the slice was taken. They do not put
two BigCodeBench records in one cluster: that would change which clusters are in the slice, and
the new ones would not have been read.
"""


class SplitRecord(Record):
    """Where one corpus record goes.

    Attributes:
        record_id: Id of the corpus record.
        dataset: Its dataset.
        source_id: Its id within the dataset.
        place: What ``assign`` returned for it.
        lineage: Its cluster, from ``cluster``. ``assign`` never cuts one.
    """

    kind: Literal["split"] = "split"
    record_id: ContentId
    dataset: Name
    source_id: Name
    place: Place
    lineage: Name


EXAMPLE = re.compile(r">>>|[-=]>|==|➞|\b(?:examples?|e\.g)\b", re.IGNORECASE)
"""What marks an example in a description."""


def assign(
    records: Iterable[CorpusRecord],
    passed: Mapping[str, bool],
    *,
    slice_size: int = SLICE_SIZE,
    validation_share: float = VALIDATION_SHARE,
) -> dict[str, Place]:
    """Return the place of each record, by record id.

    No cluster is cut: if one of its records is a test record or near to one, none of its records
    is for training or validation. BigCodeBench records that are near to one another also count as
    one cluster, except for the pairs in ``SLICE_TWINS``. A validation record can be near to a
    training record, as long as they are not in one cluster.

    Which clusters are taken depends on a hash of the smallest dataset and source id in each, not
    on the order or the text of the records. A new or changed record therefore changes little: the
    clusters that it joins or leaves, and the last ones to be taken.

    Args:
        records: All records of the three datasets, also those that will not be used.
        passed: Whether a record passes its own tests, by record id. HumanEval records are test
            records in any case and need not be in it.
        slice_size: Number of BigCodeBench records to take for the test set. The last cluster
            taken can make it a few more.
        validation_share: Share of the other usable records to take for validation, likewise.

    Raises:
        ValueError: if a record is of another dataset, has no entry in ``passed`` or cannot be
            compared, or if there are too few BigCodeBench records for the slice.
    """
    found = {one.id: one for one in records}
    for key, one in found.items():
        if one.dataset not in (TEST, SLICED, TRAINING):
            raise ValueError(f"record {key} is of an unknown dataset: {one.dataset}")
        if one.dataset != TEST and key not in passed:
            raise ValueError(f"no test result for record {key}")
    near = _near(found.values())
    sliced = [key for key, one in found.items() if one.dataset == SLICED]
    clusters = link(
        cluster(found.values()), (pair for pair in combinations(sliced, 2) if near(*pair))
    )
    names = {key: _name(one) for key, one in found.items()}
    first: dict[str, str] = {}
    for key in sorted(names, key=names.__getitem__, reverse=True):
        first[clusters[key]] = names[key]
    clusters = {key: first[one] for key, one in clusters.items()}

    test = _take([key for key in sliced if passed[key]], clusters, slice_size, "test")
    if len(test) < slice_size:
        raise ValueError(f"only {len(test)} records for a test slice of {slice_size}")
    test |= {key for key, one in found.items() if one.dataset == TEST}
    closed = {
        clusters[key]
        for key in found
        if key in test
        or any(near(key, one) or {names[key], names[one]} in SLICE_TWINS for one in test)
    }

    places: dict[str, Place] = {}
    for key, one in found.items():
        if key in test:
            places[key] = "test"
        elif not passed[key]:
            places[key] = "failed"
        elif one.dataset == TRAINING and one.source_split not in MBPP_SPLITS:
            places[key] = "unused"
        elif clusters[key] in closed:
            places[key] = "near_test"
        else:
            places[key] = "train"
    rest = [key for key, place in places.items() if place == "train"]
    for key in _take(rest, clusters, math.ceil(validation_share * len(rest)), "validation"):
        places[key] = "validation"
    return places


def _take(keys: Iterable[str], clusters: Mapping[str, str], size: int, use: str) -> set[str]:
    """Return the keys in whole clusters, one cluster after another, until there are size keys."""
    members: dict[str, set[str]] = {}
    for key in keys:
        members.setdefault(clusters[key], set()).add(key)
    taken: set[str] = set()
    for one in sorted(members, key=lambda one: content_id({"cluster": one, "use": use})):
        if len(taken) >= size:
            break
        taken |= members[one]
    return taken


def _name(record: CorpusRecord) -> str:
    """Return the dataset and source id of a record, which stay the same if its text changes."""
    return f"{record.dataset}/{record.source_id}"


def _near(records: Collection[CorpusRecord]) -> Callable[[str, str], bool]:
    """Return a function that tells whether the records with two ids are near to each other.

    Descriptions are compared up to their first example, as sets of words in which rare words
    count more (cosine similarity, weighted by inverse document frequency in all the records).
    """
    names = {one.id: _name(one) for one in records}
    runs = {one.id: code_runs(one) for one in records}
    words = {one.id: _words(one.description) for one in records}
    counts = Counter(word for some in words.values() for word in some)
    weights = {word: math.log(1 + len(words) / count) ** 2 for word, count in counts.items()}

    def weight(some: Iterable[str]) -> float:
        return math.fsum(weights[word] for word in some)  # exact, so their order does not matter

    lengths = {key: math.sqrt(weight(some)) for key, some in words.items()}

    def near(one: str, other: str) -> bool:
        if {names[one], names[other]} in KNOWN_TWINS:
            return True
        shared = len(runs[one] & runs[other])
        code = shared / (len(runs[one]) + len(runs[other]) - shared or 1)
        text = weight(words[one] & words[other]) / (lengths[one] * lengths[other] or 1)
        return code >= NEAR_CODE or text >= NEAR_WORDS or code + text >= NEAR_BOTH

    return near


def _words(description: str) -> set[str]:
    """Return the words of a description before its first example, without a final ``s``."""
    text = EXAMPLE.split(description, maxsplit=1)[0].lower()
    return {
        word[:-1] if re.fullmatch(r"\w\w+[^s]s", word) else word
        for word in re.findall(r"\w+", text)
    }
