"""Compare the surviving mutants of a record with its real code, on the inputs of ``fuzz``.

A mutant is told apart, or it is the same on all inputs, or neither can be said. As ``same`` is
used to presume that a mutant is equivalent, whatever leaves a doubt is ``unclear``, such as code
that writes to a file. But ``same`` does not show that every part of a changed line ran, such as
both sides of ``a if x else b``.
"""

from collections.abc import Sequence
from typing import Literal, Self

from pydantic import BaseModel, model_validator

from redgreen_lm.common.records import (
    STRICT_CONFIG,
    ContentId,
    MutantRunRecord,
    Name,
    NonNegInt,
    Record,
)
from redgreen_lm.sandbox.api import Sandbox
from redgreen_lm.testgen.corpus.base import CorpusRecord
from redgreen_lm.testgen.fuzz import NoAnswer, Outcome, behaviour, replay
from redgreen_lm.testgen.hidden_tests import mutated

MAX_SLOW = 3
"""How many slow inputs end the run of a mutant, as one that hangs often does so on many inputs."""


class FuzzedMutant(BaseModel):
    """What the inputs of a record say about one of its mutants.

    Attributes:
        mutant_id: ``MutantRunRecord.mutant_id`` of its run.
        verdict: ``told_apart`` if some input gives another outcome than on the real code, twice;
            ``same`` if none does, at least one runs a changed line, and the outcomes show all
            that was done, as far as ``Outcome.hidden`` can tell; else ``unclear``.
        inputs: Positions of the inputs that tell it apart, rising, set exactly for ``told_apart``.
        reason: Why nothing can be said, set exactly for ``unclear``.
    """

    model_config = STRICT_CONFIG

    mutant_id: ContentId
    verdict: Literal["told_apart", "same", "unclear"]
    inputs: tuple[NonNegInt, ...] = ()
    reason: Name | None = None

    @model_validator(mode="after")
    def _check_verdict(self) -> Self:
        """Check which fields go with the verdict."""
        if bool(self.inputs) != (self.verdict == "told_apart"):
            raise ValueError('inputs must be set exactly when verdict is "told_apart"')
        if (self.reason is not None) != (self.verdict == "unclear"):
            raise ValueError('reason must be set exactly when verdict is "unclear"')
        if list(self.inputs) != sorted(set(self.inputs)):
            raise ValueError("inputs must be rising")
        return self


class FuzzRecord(Record):
    """The inputs of one corpus record, and what they say about its surviving mutants.

    Attributes:
        record_id: Id of the corpus record.
        inputs: Its inputs, from ``behaviour``.
        outcomes: What the real code does on each input, or None where nothing is compared.
        mutants: The mutants, in the order of their runs.
    """

    kind: Literal["fuzz"] = "fuzz"
    record_id: ContentId
    inputs: tuple[str, ...]
    outcomes: tuple[Outcome | None, ...]
    mutants: tuple[FuzzedMutant, ...]

    @model_validator(mode="after")
    def _check_positions(self) -> Self:
        """Check that inputs and outcomes match and that each verdict has outcomes behind it."""
        if len(self.inputs) != len(self.outcomes):
            raise ValueError("there must be as many outcomes as inputs")
        for at in (at for mutant in self.mutants for at in mutant.inputs):
            if at >= len(self.outcomes) or self.outcomes[at] is None:
                raise ValueError(f"input {at} has no outcome to differ from")
        if not any(self.outcomes) and any(mutant.verdict == "same" for mutant in self.mutants):
            raise ValueError("a mutant cannot be the same without any outcome")
        return self


def fuzz_survivors(
    sandbox: Sandbox, record: CorpusRecord, runs: Sequence[MutantRunRecord]
) -> FuzzRecord:
    """Return what the inputs of a record say about the mutants of the given runs.

    A mutant that differs is run again, and only what differs both times counts. After the last
    mutant the real code runs once more, and no input counts on which it is not as before: such an
    outcome depends on the time or on chance. No mutant is run if there is nothing to compare with.

    Raises:
        ValueError: if a run is not of the record.
        RuntimeError: if the sandbox failed, twice in a row.
    """
    codes = [mutated(record, run) for run in runs]
    inputs: list[str] = []
    outcomes: list[Outcome | None] = []
    nothing = "there are no inputs"
    try:
        for text, one in behaviour(sandbox, record):
            inputs.append(text)
            outcomes.append(one)
            nothing = "the real code has no outcome that is the same in each run"
    except NoAnswer as error:
        nothing = f"no answer of the real code: {error}"

    def differing(code: str) -> tuple[set[int], str | None, set[int]]:
        """Return the inputs with another outcome, why the run is cut short, and those that hide."""
        try:
            found = replay(sandbox, code, record.entry_point, inputs, max_slow=MAX_SLOW)
        except NoAnswer as error:
            return set(), f"no answer: {error}", set()
        pairs = enumerate(zip(found, outcomes, strict=False))
        differs = {at for at, (one, real) in pairs if real and one != real}
        doubt = "too many inputs were slow" if len(found) < len(inputs) else None
        return differs, doubt, {at for at, one in enumerate(found) if one.hidden}

    seen: list[tuple[set[int], str | None, set[int]]] = []
    if any(outcomes):
        for code in codes:
            differs, doubt, hiding = differing(code)
            if differs:
                again, why, _ = differing(code)
                differs, doubt = differs & again, why or "a difference was not there again"
            seen.append((differs, doubt, hiding))
        try:
            control = replay(sandbox, record.code, record.entry_point, inputs)
        except NoAnswer as error:
            nothing, outcomes = f"no answer of the real code: {error}", [None] * len(inputs)
        else:
            pairs = zip(control, outcomes, strict=True)
            outcomes = [real if one == real else None for one, real in pairs]
    counted = {at for at, one in enumerate(outcomes) if one}
    if not counted:
        seen = [(set(), nothing, set())] * len(runs)
    lines = {line for one in outcomes if one for line in one.lines}
    hidden = {at for at, one in enumerate(outcomes) if one and one.hidden}
    mutants = []
    for run, (differs, doubt, hiding) in zip(runs, seen, strict=True):
        told = tuple(sorted(differs & counted))
        # A removed line ends at the start of the next one, which is not changed.
        after = run.end_line + (run.end_column > 1 or run.end_line == run.start_line)
        if told:
            doubt = None
        elif differs:
            doubt = "the real code also gave another outcome there"
        elif doubt is None and lines.isdisjoint(range(run.start_line, after)):
            doubt = "no input runs a changed line"
        elif doubt is None and hidden | hiding & counted:
            doubt = "the outcomes do not show all that the function does"
        mutants.append(
            FuzzedMutant(
                mutant_id=run.mutant_id,
                verdict="told_apart" if told else "unclear" if doubt else "same",
                inputs=told,
                reason=doubt,
            )
        )
    return FuzzRecord(
        record_id=record.id, inputs=tuple(inputs), outcomes=tuple(outcomes), mutants=tuple(mutants)
    )
