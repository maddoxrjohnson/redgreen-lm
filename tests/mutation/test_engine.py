"""The mutation entry point: family registry, selection, ordering and deduplication."""

import re
from collections.abc import Callable, Iterable

import pytest

from redgreen_lm.mutation import (
    arguments,
    arithmetic,
    bound,
    comparison,
    constant,
    engine,
    logical,
    negation,
    returns,
    statement,
    validation,
)
from redgreen_lm.mutation.engine import FAMILIES, mutate
from redgreen_lm.mutation.source import Mutant, Position

Family = Callable[[str], tuple[Mutant, ...]]

# The plan's order, written out by hand: name, module, function.
PLAN = [
    ("comparison_boundary", comparison, comparison.comparison_boundary_mutants),
    ("arithmetic", arithmetic, arithmetic.arithmetic_mutants),
    ("logical", logical, logical.logical_mutants),
    ("constant", constant, constant.constant_mutants),
    ("bound", bound, bound.bound_mutants),
    ("negated_condition", negation, negation.negated_condition_mutants),
    ("statement", statement, statement.statement_mutants),
    ("changed_return", returns, returns.changed_return_mutants),
    ("validation", validation, validation.validation_mutants),
    ("swapped_arguments", arguments, arguments.swapped_argument_mutants),
]

# Triggers every family; two mutants start together on line 4.
EVERYTHING = """\
def f(a, b):
    if a < 0:
        raise ValueError(a)
    for i in range(a, b + 1):
        x = a and b
        g(a, b)
    assert a == b
    return a - b
"""


def reference(source: str) -> tuple[Mutant, ...]:
    """Return the sorted, deduplicated union of the families, computed the long way."""
    entries = []
    for index, (_, _, family) in enumerate(PLAN):
        for order, mutant in enumerate(family(source)):
            start, end = mutant.start, mutant.end
            key = (start.line, start.column, end.line, end.column, index, order)
            entries.append((key, mutant))
    entries.sort(key=lambda entry: entry[0])
    kept: list[Mutant] = []
    for _, mutant in entries:
        if mutant.source != source and all(mutant.source != other.source for other in kept):
            kept.append(mutant)
    return tuple(kept)


def stub_mutant(operator: str, start: tuple[int, int], end: tuple[int, int], source: str) -> Mutant:
    """Return a mutant of a made-up program, positioned as given."""
    return Mutant(operator, Position(*start), Position(*end), "a", "b", source)


def stub_family(*mutants: Mutant, calls: list[str] | None = None) -> Family:
    """Return a family that gives ``mutants``, noting each call in ``calls``."""

    def family(source: str) -> tuple[Mutant, ...]:
        if calls is not None:
            calls.append(source)
        return mutants

    return family


def install(monkeypatch: pytest.MonkeyPatch, families: dict[str, Family]) -> None:
    """Make ``families`` the only families ``mutate`` knows."""
    monkeypatch.setattr(engine, "_FAMILIES", families)


def test_families_are_the_ten_in_plan_order() -> None:
    assert list(FAMILIES) == [name for name, _, _ in PLAN]
    for name, module, family in PLAN:
        assert name == module.OPERATOR_NAME
        assert FAMILIES[name] is family


def test_families_are_read_only() -> None:
    with pytest.raises(TypeError):
        FAMILIES["extra"] = comparison.comparison_boundary_mutants  # type: ignore[index]
    with pytest.raises(TypeError):
        del FAMILIES["constant"]  # type: ignore[attr-defined]
    assert len(FAMILIES) == 10


def test_every_family_is_applied_and_the_union_is_sorted_and_deduplicated() -> None:
    result = mutate(EVERYTHING)
    assert result == reference(EVERYTHING)
    assert [(m.operator, m.start.line, m.start.column) for m in result] == [
        ("validation", 2, 1),
        ("comparison_boundary", 2, 10),
        ("constant", 2, 12),
        ("bound", 4, 20),
        ("swapped_arguments", 4, 20),
        ("bound", 4, 23),
        ("arithmetic", 4, 25),
        ("constant", 4, 27),
        ("statement", 5, 1),
        ("logical", 5, 15),
        ("statement", 6, 1),
        ("swapped_arguments", 6, 11),
        ("validation", 7, 1),
        ("negated_condition", 7, 14),
        ("changed_return", 8, 12),
        ("arithmetic", 8, 14),
    ]
    assert {m.operator for m in result} == {name for name, _, _ in PLAN}


def test_mutants_are_in_non_decreasing_start_then_end_order() -> None:
    keys = [(m.start.line, m.start.column, m.end.line, m.end.column) for m in mutate(EVERYTHING)]
    assert keys == sorted(keys)
    assert len(keys) > 10


def test_a_tie_in_start_and_end_goes_to_the_earlier_family() -> None:
    result = mutate("if 1:\n    pass\n")
    assert [(m.operator, m.replacement) for m in result] == [
        ("constant", "2"),
        ("negated_condition", "not (1)"),
    ]


def test_a_tie_follows_the_plan_order_not_the_names() -> None:
    # "bound" sorts before "constant" by name, but comes after it in the plan.
    for operators in [["bound", "constant"], ["constant", "bound"]]:
        result = mutate("range(1)\n", operators)
        assert [m.operator for m in result] == ["constant", "bound"]


def test_a_tie_follows_the_registry_order_of_many_families(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    names = list("hgfedcba")
    install(
        monkeypatch, {name: stub_family(stub_mutant(name, (1, 1), (1, 2), name)) for name in names}
    )
    assert [m.operator for m in mutate("x")] == names
    assert [m.operator for m in mutate("x", reversed(names))] == names
    assert [m.operator for m in mutate("x", sorted(names))] == names


def test_end_position_orders_mutants_that_start_together(monkeypatch: pytest.MonkeyPatch) -> None:
    long = stub_mutant("first", (1, 1), (1, 5), "long")
    short = stub_mutant("second", (1, 1), (1, 3), "short")
    later_line = stub_mutant("second", (1, 1), (2, 1), "later line")
    install(monkeypatch, {"first": stub_family(later_line, long), "second": stub_family(short)})
    assert mutate("x") == (short, long, later_line)


def test_a_family_keeps_its_own_order_for_equal_positions(monkeypatch: pytest.MonkeyPatch) -> None:
    one = stub_mutant("first", (1, 1), (1, 2), "one")
    two = stub_mutant("first", (1, 1), (1, 2), "two")
    install(monkeypatch, {"first": stub_family(two, one)})
    assert mutate("x") == (two, one)


def test_a_repeated_statement_gives_one_mutant() -> None:
    result = mutate("x = 1\nx = 1\n", ["statement"])
    assert len(result) == 1
    assert (result[0].start, result[0].source) == (Position(1, 1), "x = 1\n")
    assert [m.operator for m in mutate("x = 1\nx = 1\n")] == ["statement", "constant", "constant"]


def test_the_original_is_never_returned(monkeypatch: pytest.MonkeyPatch) -> None:
    same = stub_mutant("first", (1, 1), (1, 2), "x = 1")
    other = stub_mutant("first", (1, 5), (1, 6), "x = 2")
    install(monkeypatch, {"first": stub_family(same, other)})
    assert mutate("x = 1") == (other,)


def test_a_repeated_program_is_kept_under_the_first_family_in_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    early_place = stub_mutant("second", (1, 1), (1, 2), "same")
    late_place = stub_mutant("first", (2, 1), (2, 2), "same")
    install(monkeypatch, {"first": stub_family(late_place), "second": stub_family(early_place)})
    assert mutate("x") == (early_place,)
    tie_first = stub_mutant("first", (1, 1), (1, 2), "same")
    tie_second = stub_mutant("second", (1, 1), (1, 2), "same")
    install(monkeypatch, {"first": stub_family(tie_first), "second": stub_family(tie_second)})
    assert mutate("x") == (tie_first,)


@pytest.mark.parametrize("name", [name for name, _, _ in PLAN])
def test_one_name_selects_one_family(name: str) -> None:
    result = mutate(EVERYTHING, [name])
    assert result
    assert result == tuple(m for m in mutate(EVERYTHING) if m.operator == name)


def test_several_names_select_those_families_whatever_their_order() -> None:
    wanted = {"validation", "arithmetic", "constant"}
    expected = tuple(m for m in mutate(EVERYTHING) if m.operator in wanted)
    assert {m.operator for m in expected} == wanted
    assert mutate(EVERYTHING, ["validation", "arithmetic", "constant"]) == expected
    assert mutate(EVERYTHING, ["constant", "validation", "arithmetic"]) == expected
    assert mutate(EVERYTHING, ["arithmetic", "arithmetic", "constant", "validation"]) == expected


@pytest.mark.parametrize(
    "kind", [tuple, list, set, frozenset, dict.fromkeys, lambda names: iter(list(names))]
)
def test_any_collection_of_names_works(kind: Callable[[Iterable[str]], Iterable[str]]) -> None:
    expected = tuple(m for m in mutate(EVERYTHING) if m.operator in {"logical", "bound"})
    assert mutate(EVERYTHING, kind(["logical", "bound"])) == expected


def test_no_names_gives_no_mutants_and_none_gives_all() -> None:
    assert mutate(EVERYTHING, []) == ()
    assert mutate(EVERYTHING, frozenset()) == ()
    assert mutate(EVERYTHING, None) == mutate(EVERYTHING, [name for name, _, _ in PLAN])
    assert mutate(EVERYTHING, None) == mutate(EVERYTHING)
    assert mutate(EVERYTHING)


def test_an_unknown_name_is_rejected_and_named() -> None:
    with pytest.raises(ValueError, match="'nope'"):
        mutate(EVERYTHING, ["constant", "nope"])
    with pytest.raises(ValueError, match="'nope'"):
        mutate(EVERYTHING, ["nope", "constant"])
    with pytest.raises(ValueError, match="'Constant'"):
        mutate(EVERYTHING, {"Constant"})
    with pytest.raises(ValueError, match="'nope'"):
        mutate(EVERYTHING, ["zzz", "nope"])
    many = ["zz", "yy", "nope", "xx", "ww", "vv", "uu", "tt"]
    listed = "'nope', 'tt', 'uu', 'vv', 'ww', 'xx', 'yy', 'zz'"
    known = ", ".join(name for name, _, _ in PLAN)
    message = f"unknown operator names: {listed}; known: {known}"
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        mutate(EVERYTHING, many)


@pytest.mark.parametrize("operators", [[1], ["constant", 1], [b"constant"], [None]])
def test_a_name_that_is_not_a_string_is_rejected(operators: list[object]) -> None:
    with pytest.raises(TypeError, match="only names"):
        mutate(EVERYTHING, operators)  # type: ignore[arg-type]


def test_a_source_that_is_not_a_string_is_rejected() -> None:
    for source in [b"x = 1\n", None]:
        for operators in [None, (), ["nope"], "constant", [1]]:
            with pytest.raises(TypeError, match="source must be a string"):
                mutate(source, operators)  # type: ignore[arg-type]


def test_a_single_string_is_rejected() -> None:
    for text in ["constant", "", "c", b"constant", bytearray(b"ab")]:
        with pytest.raises(TypeError, match=r"not a single string or bytes$"):
            mutate(EVERYTHING, text)  # type: ignore[arg-type]


@pytest.mark.parametrize("family", FAMILIES.values(), ids=FAMILIES)
def test_every_family_refuses_a_source_that_does_not_parse(family: Family) -> None:
    with pytest.raises(SyntaxError):
        family("x = (1 +")


def test_a_source_that_does_not_parse_raises_before_any_family_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    install(monkeypatch, {"first": stub_family(calls=calls), "second": stub_family(calls=calls)})
    for operators in [None, ["first"], ["first", "second"], []]:
        with pytest.raises(SyntaxError):
            mutate("def (:\n", operators)
    assert calls == []


def test_a_bad_operator_is_reported_before_a_bad_source(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    install(monkeypatch, {"first": stub_family(calls=calls)})
    with pytest.raises(ValueError, match="'nope'"):
        mutate("def (:\n", ["first", "nope"])
    with pytest.raises(TypeError):
        mutate("def (:\n", "first")
    assert calls == []
