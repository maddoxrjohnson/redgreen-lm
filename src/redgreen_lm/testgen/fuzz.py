"""Find out what a function does on many inputs, to compare changed code with it later.

The inputs start from the calls that a record's own tests make, and more come from small changes to
them. An outcome is what the function returns or raises, what it prints, and its arguments if it
changed them. Of most other things that it does, such as writing to a file or to standard error, it
is only noted that there was one. Changes to the state of a module are not seen at all.

The code runs in the sandbox only. An input is the text of a literal, ``([arguments], {keywords})``.
What comes back from the sandbox is checked and never run. A run without a usable answer raises
``NoAnswer``, so that it cannot pass for one in which there was nothing to see.
"""

import ast
import json
import math
import random
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import FailFast, Field, TypeAdapter, ValidationError

from redgreen_lm.common.records import PositiveInt
from redgreen_lm.mutation.runner import DEFAULT_ARGV, JOB_ENV
from redgreen_lm.mutation.source import quiet_compiler
from redgreen_lm.sandbox.api import (
    OUTPUT_FILE_BYTES_CEILING,
    TIMEOUT_S_CEILING,
    Sandbox,
    SandboxJob,
    SandboxLimits,
)
from redgreen_lm.testgen import fuzz_record, fuzz_replay
from redgreen_lm.testgen.corpus.base import CODE_PATH, CorpusRecord

CANDIDATES = 300
"""How many inputs are tried on the real code, as some are too slow."""

INPUTS = 200
"""Most inputs of a record: the first candidates that are not too slow."""

CANDIDATE_S = 0.2
"""Seconds that a candidate may take."""

INPUT_S = 2.0
"""Seconds that an input may take. It is far more than a candidate gets, so that a busy machine does
not make an input slow."""

HASH_SEED = 0
TIME_ZONE = "AAA+12"
"""Hash seed and time zone of the outcomes. Runs to compare with them must use the same."""

OTHER_HASH_SEED = 1
OTHER_TIME_ZONE = "AAA-14"
"""Hash seed and time zone of a second look. The local date there is another one at any moment.

What depends on the date in UTC, or only on the weekday, the month or the year, may go unnoticed.
"""

RECORD_LIMITS = SandboxLimits(timeout_s=120, cpu_s=120, output_file_bytes=OUTPUT_FILE_BYTES_CEILING)
"""Limits of the tests while their calls are recorded."""

START_S = 60.0
"""Seconds that a job gets on top of the time of its inputs."""

FORK_S = 0.05
"""Seconds added to each input for its process."""

OTHER_TYPE = 0.05
"""Share of the changes that put in a value of another type."""

_TEMPORARY = re.compile(r"(?<=/)tmp[a-z0-9_]{8}(?![a-z0-9_])")
"""A random name that ``tempfile`` gives to a file or folder."""

_Call = tuple[list[Any], dict[str, Any]]
_Text = Annotated[str, Field(max_length=fuzz_replay.MAX_TEXT + 200)]


class NoAnswer(Exception):
    """The code ran, but the job ended without a usable answer. The message says how it ended.

    For a changed function this shows no difference, as the job may have failed for another reason.
    """


@dataclass(frozen=True, kw_only=True)
class Outcome:
    """What a function did on one input. Two are equal if nothing tells them apart.

    Attributes:
        kind: ``unclear`` if the value cannot be compared, such as one that shows an address;
            ``crashed`` if the process ended without an answer.
        text: The value returned, with its types at every level, or the type of the exception, with
            its arguments if the code itself raised it. As in the next fields, long text ends with
            a hash of all of it.
        source: The value as a literal, if it is a short one. It comes from the sandbox, so read it
            with ``ast.literal_eval`` only. It is not compared, as the order of a set may differ.
        changed: The arguments after the call, if they are not as before.
        printed: What was printed.
        lines: The lines of the function's module that the call ran, in order; none for the last
            three kinds. They are not compared.
        hidden: Whether the call did something that the other fields do not show: it wrote to a file
            or to standard error, started a process, used the network, or gave a value that has no
            full text. It is not compared, and false for the last three kinds. Not noticed is what
            goes through a stream or file that was opened on import, what a C library writes, such
            as that of ``dbm``, and what happens after the call.
    """

    kind: Literal["returned", "raised", "timeout", "crashed", "unclear"]
    text: _Text
    source: _Text | None = field(default=None, compare=False)  # record files leave None out
    changed: _Text | None = None
    printed: _Text
    lines: Annotated[tuple[PositiveInt, ...], FailFast()] = field(compare=False)
    hidden: bool = field(compare=False)


# At the first error, as output of the wrong form can have millions of them.
_CALLS = TypeAdapter(Annotated[list[str], FailFast()])
_OUTCOMES = TypeAdapter(Annotated[tuple[Outcome, ...], FailFast()])


def recorded_calls(sandbox: Sandbox, record: CorpusRecord) -> tuple[str, ...]:
    """Return the different calls that the record's tests make to its function, in order.

    Calls with arguments that are not literals are left out, and so are those that the function
    makes to itself. The tests may fail. The random names that ``tempfile`` gives by default are
    replaced by fixed ones, so that they do not make the calls of each run different.

    Raises:
        NoAnswer: if the run ended before pytest did, such as by the timeout.
        RuntimeError: if the sandbox failed, twice in a row.
    """
    job = SandboxJob(
        image="python",
        argv=(*DEFAULT_ARGV, "-p", "fuzz_record"),
        files={
            **record.files,
            "fuzz_record.py": _text_of(fuzz_record.__file__),
            fuzz_record.SETTINGS: json.dumps({"entry_point": record.entry_point}),
        },
        env=dict(JOB_ENV),
        outputs=(fuzz_record.OUTPUT,),
        limits=RECORD_LIMITS,
    )
    names: dict[str, str] = {}

    def fixed(name: re.Match[str]) -> str:
        return names.setdefault(name[0], f"tmp{len(names):08}")

    texts = _answer(sandbox, job, _CALLS)[: fuzz_record.MAX_CALLS]
    calls = [_parse(_TEMPORARY.sub(fixed, text)) for text in texts]
    written = (_write(call) for call in calls if call)
    return tuple(dict.fromkeys(text for text in written if text))


def make_inputs(record: CorpusRecord, calls: Sequence[str], count: int) -> tuple[str, ...]:
    """Return different inputs, at most ``count``: the calls, then changed ones.

    The same arguments always give the same inputs. There are fewer than ``count`` if the function
    has too few possible ones, and none without calls.
    """
    bases: list[_Call] = []
    found: dict[str, None] = {}
    for call in map(_parse, calls):
        if call and (text := _write(call)):
            bases.append(call)
            found[text] = None
    varier = _Varier(record, bases)
    for _ in range(count * 20):
        if not bases or len(found) >= count:
            break
        call, same_types = varier.call(varier.rng.choice(bases))
        text = _write(call)
        if text and text not in found:
            found[text] = None
            if same_types:
                bases.append(call)
    return tuple(found)[:count]


def replay(
    sandbox: Sandbox,
    code: str,
    entry_point: str,
    inputs: Sequence[str],
    *,
    seconds: float = INPUT_S,
    max_slow: int = INPUTS,
    hash_seed: int = HASH_SEED,
    time_zone: str = TIME_ZONE,
) -> tuple[Outcome, ...]:
    """Return the outcomes of a function on the inputs, in order, each in a process of its own.

    There are fewer than inputs only if ``max_slow`` of them took too long, the last one included.

    Args:
        sandbox: The sandbox to run in.
        code: Text of the module that defines the function.
        entry_point: Name of the function.
        inputs: Inputs from ``make_inputs``.
        seconds: Wall-clock seconds that each input may take.
        max_slow: How many inputs that take longer end the run.
        hash_seed: Value of ``PYTHONHASHSEED``.
        time_zone: Value of ``TZ``.

    Raises:
        NoAnswer: if the code cannot be imported, the job ran out of time or memory, or its output
            is not one outcome for each input.
        RuntimeError: if the sandbox failed, twice in a row.
    """
    settings = {
        "entry_point": entry_point, "inputs": list(inputs), "seconds": seconds,
        "max_slow": max_slow,
    }  # fmt: skip
    timeout_s = min(START_S + len(inputs) * (seconds + FORK_S), TIMEOUT_S_CEILING)
    job = SandboxJob(
        image="python",
        argv=("python", "fuzz_replay.py"),
        files={
            CODE_PATH: code,
            "fuzz_replay.py": _text_of(fuzz_replay.__file__),
            fuzz_replay.SETTINGS: json.dumps(settings),
        },
        env={**JOB_ENV, "PYTHONHASHSEED": str(hash_seed), "TZ": time_zone},
        outputs=(fuzz_replay.OUTPUT,),
        limits=SandboxLimits(
            timeout_s=timeout_s,
            cpu_s=math.ceil(timeout_s),
            memory_mb=1536,  # one call, what it writes to files, and the script
            output_file_bytes=OUTPUT_FILE_BYTES_CEILING,
        ),
    )
    found = _answer(sandbox, job, _OUTCOMES)
    slow = [one.kind == "timeout" for one in found]
    stopped = len(found) < len(inputs) and sum(slow) == max_slow and slow[-1]
    if len(found) != len(inputs) and not stopped:
        raise NoAnswer(f"{len(found)} outcomes for {len(inputs)} inputs")
    return found


def behaviour(sandbox: Sandbox, record: CorpusRecord) -> tuple[tuple[str, Outcome | None], ...]:
    """Return the record's inputs, each with its outcome, or None where nothing is to be compared.

    An outcome is only given if three runs agree on it, one of them with another hash seed and in
    another time zone. If the two others do not agree on some input, no outcome is given at all: the
    function depends on chance or time, and one with few different values also agrees with itself
    by chance. An outcome that depends on the hash seed or the date can still be given, if it is the
    same by chance in the third run. So a run to compare with it must get all the inputs in this
    order, with ``HASH_SEED`` and ``TIME_ZONE``. The result is empty if there are no calls to start
    from, or if all inputs are too slow.

    Raises:
        NoAnswer: as for ``recorded_calls`` and ``replay``.
        RuntimeError: if the sandbox failed, twice in a row.
    """
    candidates = make_inputs(record, recorded_calls(sandbox, record), CANDIDATES)
    if not candidates:
        return ()
    first = replay(
        sandbox, record.code, record.entry_point, candidates,
        seconds=CANDIDATE_S, max_slow=len(candidates),
    )  # fmt: skip
    quick = [
        (text, found)
        for text, found in zip(candidates, first, strict=True)
        if found.kind != "timeout"
    ][:INPUTS]
    if not quick:
        return ()
    inputs = [text for text, _ in quick]
    second = replay(sandbox, record.code, record.entry_point, inputs)
    third = replay(
        sandbox, record.code, record.entry_point, inputs,
        hash_seed=OTHER_HASH_SEED, time_zone=OTHER_TIME_ZONE,
    )  # fmt: skip
    runs = [*zip(inputs, (found for _, found in quick), second, third, strict=True)]
    # A timeout says that the machine was busy, as the input was quick before.
    steady = all(one == two for _, one, two, _ in runs if two.kind != "timeout")
    return tuple(
        (
            text,
            two if steady and one == two == three and two.kind in ("returned", "raised") else None,
        )
        for text, one, two, three in runs
    )


def _answer[T](sandbox: Sandbox, job: SandboxJob, form: TypeAdapter[T]) -> T:
    """Return the job's only output in the given form.

    How the job ended does not matter if the output is there, as it is written at the very end.
    """
    for _ in range(2):
        results = sandbox.run([job])
        if len(results) != 1 or not results[0].answers(job):
            raise RuntimeError(f"the sandbox did not answer job {job.job_id}")
        result = results[0]
        if result.error is None:
            break
    else:
        raise RuntimeError(f"the sandbox failed on job {job.job_id}: {result.error}")
    text = result.outputs.get(job.outputs[0])
    if text is None:
        how = (
            "timeout" if result.timed_out
            else "out of memory" if result.oom_killed
            else f"signal {result.signal}" if result.exit_code is None
            else f"exit {result.exit_code}"
        )  # fmt: skip
        raise NoAnswer(f"{how}: {result.stderr[-200:]}")
    try:
        return form.validate_json(text, strict=True)
    except ValidationError as error:
        raise NoAnswer("the output is not of the expected form") from error


def _text_of(path: str) -> str:
    """Return the text of a file of this package."""
    return Path(path).read_text(encoding="utf-8")


def _parse(text: str) -> _Call | None:
    """Return the arguments and keywords of a call, or None if the text is not one."""
    if len(text) > fuzz_record.MAX_CHARS:
        return None
    try:
        with quiet_compiler():
            value = ast.literal_eval(text)
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        return None
    match value:
        case (list(), dict()) if type(value) is tuple and all(type(key) is str for key in value[1]):
            return value
    return None


def _write(call: _Call) -> str | None:
    """Return a call as text, or None if it has no such text, as with ``inf``, or a too long one."""
    try:
        text = _source(call)
    except (ValueError, RecursionError):  # repr refuses an int of more than 4,300 digits
        return None
    return text if _parse(text) else None


def _source(value: Any) -> str:
    """Return a literal as source. Sets are sorted, as their order depends on the hash seed."""
    if type(value) is list:
        return f"[{', '.join(map(_source, value))}]"
    if type(value) is tuple:
        return f"({', '.join(map(_source, value))}{',' if len(value) == 1 else ''})"
    if type(value) is dict:
        return f"{{{', '.join(f'{_source(k)}: {_source(v)}' for k, v in value.items())}}}"
    if type(value) is set and value:
        return f"{{{', '.join(sorted(map(_source, value)))}}}"
    return repr(value)


class _Varier:
    """Makes small changes to calls. It never changes a value in place, as calls share values."""

    def __init__(self, record: CorpusRecord, calls: Sequence[_Call]) -> None:
        self.rng = random.Random(record.id)
        self.pool: dict[type, list[Any]] = {}
        for args, kwargs in calls:
            for value in (*args, *kwargs.values()):
                self._collect(value)
        for value in (None, True, 0, 1.5, "", [], *_constants(record.code)):
            self._collect(value)
        self.letters = "".join(self.pool[str]) or "ab 1"

    def _collect(self, value: Any) -> None:
        """Put a value and all values in it into the pool of their types."""
        self.pool.setdefault(type(value), []).append(value)
        if isinstance(value, dict):
            for part in (*value, *value.values()):
                self._collect(part)
        elif isinstance(value, list | tuple | set):
            for part in sorted(value, key=_source) if isinstance(value, set) else value:
                self._collect(part)

    def call(self, base: _Call) -> tuple[_Call, bool]:
        """Return a changed call, and whether its arguments still have the types they had."""
        args, kwargs = [*base[0]], {**base[1]}
        slots: list[tuple[Any, Any]] = [(args, at) for at in range(len(args))]
        slots += [(kwargs, key) for key in kwargs]
        same_types = True
        for _ in range(self.rng.choice([1, 1, 1, 2, 3]) if slots else 0):
            into, key = self.rng.choice(slots)
            if self.rng.random() < OTHER_TYPE:
                other = self.rng.choice([kind for kind in self.pool if kind is not type(into[key])])
                into[key] = self.rng.choice(self.pool[other])
                same_types = False
                continue
            try:
                into[key] = self.vary(into[key])
            except (TypeError, ValueError, OverflowError):
                continue  # such as a list put into a set, or a sort of mixed types
        return (args, kwargs), same_types

    def vary(self, value: Any) -> Any:
        """Return a value of the same type, mostly another one."""
        rng, kind = self.rng, type(value)
        if rng.random() < 0.1 and kind in self.pool:
            return rng.choice(self.pool[kind])
        if kind is bool:
            return not value
        if kind is int:
            return rng.choice(
                [value + 1, value - 1, 0, 1, -value, value * 2, value // 2,
                 value + rng.randint(-10, 10), rng.randint(-5, 30), 10 ** rng.randint(1, 4)]
            )  # fmt: skip
        if kind is float:
            return rng.choice(
                [value + 1, value - 1, 0.0, -value, value * 2, value / 2, value + 0.5,
                 float(round(value)), round(rng.uniform(-10, 10), 2)]
            )  # fmt: skip
        if kind is str:
            return self._string(value)
        if kind is list or kind is tuple:
            return kind(self._items([*value]))
        if kind is set:
            return set(self._items(sorted(value, key=_source)))
        if kind is dict:
            return dict(self._items([*value.items()]))
        return value

    def _string(self, value: str) -> str:
        """Return a changed string."""
        rng = self.rng
        at = rng.randrange(len(value) + 1)
        one = rng.choice([rng.choice(self.letters), rng.choice("aZ09 _-.,!\n")])
        return rng.choice(
            ["", value[:at] + value[at + 1 :], value[:at] + one + value[at:],
             value[:at] + one + value[at + 1 :], value[:at], value[at:], value + value, value[::-1],
             value.upper(), value.lower(), value.swapcase(), value[:at] + value[max(at - 1, 0) :]]
        )  # fmt: skip

    def _items(self, items: list[Any]) -> list[Any]:
        """Return a changed list; a tuple in it, such as an item of a dict, keeps its length."""
        if not items:
            return items
        rng = self.rng
        at, other = rng.randrange(len(items)), rng.randrange(len(items))
        match rng.randrange(10):
            case 0:
                return []
            case 1:
                return items[:at] + items[at + 1 :]
            case 2:
                return items[: at + 1] + items[at:]
            case 3:
                items[at], items[other] = items[other], items[at]
                return items
            case 4:
                return items[::-1]
            case 5:
                return items[: at + 1]
            case 6:
                return sorted(items, reverse=rng.random() < 0.3)
            case 7:
                return [*items, self._item(items[at])]
        return [*items[:at], self._item(items[at]), *items[at + 1 :]]

    def _item(self, item: Any) -> Any:
        """Return a changed item of a list."""
        if type(item) is not tuple or not item:
            return self.vary(item)
        at = self.rng.randrange(len(item))
        return (*item[:at], self.vary(item[at]), *item[at + 1 :])


def _constants(code: str) -> list[Any]:
    """Return the short strings and the numbers in the code, and the integers next to them."""
    found: list[Any] = []
    with quiet_compiler():
        tree = ast.parse(code)
    for node in ast.walk(tree):
        value = node.value if isinstance(node, ast.Constant) else None
        if type(value) is int and abs(value) < 10**6:
            found += [value - 1, value, value + 1, -value]
        elif type(value) is float or (type(value) is str and len(value) < 40):
            found.append(value)
    return found
