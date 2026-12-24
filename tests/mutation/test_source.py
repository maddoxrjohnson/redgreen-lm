"""The shared source text: finding operators, keeping words apart and building mutants."""

import ast
import re
import threading
import warnings

import pytest

from redgreen_lm.mutation.source import Mutant, Position, SourceText, quiet_compiler


def test_quiet_compiler_hides_only_syntax_warnings() -> None:
    with warnings.catch_warnings(record=True) as shown:
        warnings.simplefilter("always")
        with quiet_compiler():
            warnings.warn("hidden", SyntaxWarning, stacklevel=1)
            warnings.warn("kept", DeprecationWarning, stacklevel=1)
    assert [str(warning.message) for warning in shown] == ["kept"]


def test_threads_take_turns_in_quiet_compiler() -> None:
    entered = threading.Event()

    def enter() -> None:
        with quiet_compiler():
            entered.set()

    before = list(warnings.filters)
    other = threading.Thread(target=enter)
    with quiet_compiler():
        other.start()
        with quiet_compiler():  # the same thread can go in again
            assert not entered.wait(0.1)
    other.join()
    assert entered.is_set()
    assert list(warnings.filters) == before


@pytest.mark.parametrize(
    ("text", "start", "replacement", "expected"),
    [
        ("if-x: pass", 2, "not (-x)", " not (-x)"),
        ("0and x", 1, "or", " or"),
        ("é[1]", 1, "None", " None"),
        ("if x: pass", 3, "not (x)", "not (x)"),
        ("if-x: pass", 2, "(x)", "(x)"),
        ("x)", 1, "", ""),
        ("x = a", 0, "b", "b"),  # nothing comes before the start, whatever the text ends with
    ],
)
def test_a_replacement_is_kept_apart_from_a_word_before_it(
    text: str, start: int, replacement: str, expected: str
) -> None:
    assert SourceText(text).apart(start, replacement) == expected


def test_edits_become_mutants_in_source_order() -> None:
    text = SourceText("a\nbc")
    assert text.mutants("op", [((2, 4), "x"), ((0, 1), "z"), ((0, 1), "")]) == (
        Mutant("op", Position(1, 1), Position(1, 2), "a", "", "\nbc"),
        Mutant("op", Position(1, 1), Position(1, 2), "a", "z", "z\nbc"),
        Mutant("op", Position(2, 1), Position(2, 3), "bc", "x", "a\nx"),
    )
    assert text.mutants("op", []) == ()
    # A replacement goes in as given: keeping it apart from a word is up to the caller.
    (joined,) = SourceText("ab").mutants("op", [((1, 2), "c")])
    assert joined.source == "ac"


@pytest.mark.parametrize(
    ("parsed", "text", "error"),
    [
        ("a <= b", "a <= b", "no single '<'"),
        ("a <   b", "a < , b", "no single '<'"),
        ("a   < b", "a , < b", "no single '<'"),
        ("a <   b", "a < < b", "no single '<'"),
        ("(a\n< b)", "a", "no line 2"),
        # Time must not grow exponentially with the length of a gap that does not match.
        (f"a{' ' * 5000}< b", f"a{' ' * 5000}, b", "no single '<'"),
    ],
)
def test_operands_without_the_operator_between_them_are_refused(
    parsed: str, text: str, error: str
) -> None:
    node = ast.parse(parsed, mode="eval").body
    assert isinstance(node, ast.Compare)
    with pytest.raises(ValueError, match=error):
        SourceText(text).operator_span(node.left, "<", node.comparators[0])


def test_operands_without_positions_are_refused() -> None:
    with pytest.raises(ValueError, match="no end position"):
        SourceText("a < b").operator_span(ast.Name("a"), "<", ast.Name("b"))


@pytest.mark.parametrize(
    "text",
    [
        "a isnot b",
        "a is (not b",
        "a is nor b",
        "a not is b",
        # Time must not grow exponentially with the length of a gap that does not match.
        f"a is{' ' * 5000}, b",
    ],
)
def test_a_two_word_operator_must_match_word_by_word(text: str) -> None:
    node = ast.parse("a is not b", mode="eval").body
    assert isinstance(node, ast.Compare)
    right = node.comparators[0]
    right.col_offset = len(text) - 1
    with pytest.raises(ValueError, match=re.escape("no single 'is not'")):
        SourceText(text).operator_span(node.left, "is not", right)
