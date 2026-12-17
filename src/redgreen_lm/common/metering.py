"""Offline cost estimates, measured call costs and numeric ledger summaries.

Token rates cover global Batch API requests with no cache reads or writes.
Usage.output_tokens already includes reasoning tokens, so reasoning is never added twice.
An estimate describes one request repeated count times, preserving prompt-length pricing.
"""

import argparse
import csv
import sys
import tomllib
from collections.abc import Callable
from dataclasses import dataclass
from decimal import Context, Decimal, DecimalException, Inexact, InvalidOperation, localcontext
from functools import partial
from importlib.resources import files
from pathlib import Path
from typing import TextIO

from redgreen_lm.common.records import Usage

MILLION = Decimal(1_000_000)
LEDGER_FIELDS = (
    "date",
    "milestone",
    "provider",
    "what",
    "quantity",
    "unit",
    "list_price_usd",
    "cash_usd",
    "credit_source",
    "notes",
)


def amount(value: str) -> Decimal:
    """Parse a finite nonnegative decimal without exposing the supplied value."""
    try:
        result = Decimal(value)
    except InvalidOperation:
        raise ValueError("invalid amount") from None
    if not result.is_finite() or result < 0 or abs(result.adjusted()) > 24:
        raise ValueError("invalid amount")
    return result


def _exact(calculate: Callable[[], Decimal]) -> Decimal:
    with localcontext(Context(prec=28)) as context:
        context.traps[Inexact] = True
        try:
            return calculate()
        except DecimalException:
            raise ValueError("inexact or invalid cost") from None


@dataclass(frozen=True)
class Meter:
    """Measured usage and submit-to-result latency, with list price in USD."""

    usage: Usage
    latency_ms: Decimal
    list_price_usd: Decimal


class Prices:
    """Load the packaged dated price snapshot."""

    def __init__(self) -> None:
        """Read the packaged TOML snapshot."""
        self._data = tomllib.loads(files("redgreen_lm.common").joinpath("prices.toml").read_text())
        self.date: str = self._data["date"]

    def tokens(self, model: str, usage: Usage) -> Decimal:
        """Price one uncached request, including reported reasoning in output."""
        if usage.cached_input_tokens:
            raise ValueError("cached usage is unsupported")
        if usage.reasoning_tokens > usage.output_tokens:
            raise ValueError("reasoning must be included in output tokens")
        try:
            rate = self._data["models"][model]
        except KeyError:
            raise ValueError("unsupported model") from None
        long = "threshold" in rate and usage.input_tokens > rate["threshold"]
        input_rate = Decimal(rate["long_input"] if long else rate["input"])
        output_rate = Decimal(rate["long_output"] if long else rate["output"])
        return _exact(
            lambda: (usage.input_tokens * input_rate + usage.output_tokens * output_rate) / MILLION
        )

    def gpu(self, seconds: Decimal) -> Decimal:
        """Price L4 GPU seconds only, excluding CPU, RAM and storage."""
        duration = amount(str(seconds))
        return _exact(lambda: duration * Decimal(self._data["gpu"]["l4_second"]))

    def measure(self, model: str, usage: Usage, latency_ms: Decimal) -> Meter:
        """Attach a list price to measured usage and submit-to-result latency."""
        return Meter(usage, amount(str(latency_ms)), self.tokens(model, usage))


def confirmed_batch[T](
    model: str, usage: Usage, *, count: int, confirm: bool, run: Callable[[], T], stream: TextIO
) -> T:
    """Print tokens and list price before executing an explicitly confirmed batch."""
    if type(count) is not int or count < 1:
        raise ValueError("count must be positive")
    cost = _exact(lambda: Prices().tokens(model, usage) * count)
    print(
        f"Estimated input tokens {usage.input_tokens * count}, "
        f"output tokens {usage.output_tokens * count}, list price USD {cost}",
        file=stream,
        flush=True,
    )
    if confirm is not True:
        raise ValueError("batch requires --confirm")
    return run()


def ledger_summary(path: Path) -> str:
    """Aggregate numeric totals only, keeping ledger descriptions and metadata private."""
    cash, listed, count = Decimal(0), Decimal(0), 0
    try:
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle, strict=True)
            if reader.fieldnames != list(LEDGER_FIELDS):
                raise ValueError("invalid ledger")
            for row in reader:
                if set(row) != set(LEDGER_FIELDS) or any(v is None for v in row.values()):
                    raise ValueError("invalid ledger")
                amount(row["quantity"])
                cash = _exact(partial(Decimal.__add__, cash, amount(row["cash_usd"])))
                listed = _exact(partial(Decimal.__add__, listed, amount(row["list_price_usd"])))
                count += 1
    except (OSError, UnicodeError, csv.Error, ValueError, TypeError):
        raise ValueError("invalid ledger") from None
    return f"Runs {count}\nCash USD {cash}\nList price USD {listed}\n"


def main(argv: list[str] | None = None) -> int:
    """Run an offline batch estimate or generate a numeric ledger summary."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    estimate = commands.add_parser("estimate", allow_abbrev=False)
    estimate.add_argument("--model", required=True)
    estimate.add_argument("--input-tokens", type=int, required=True)
    estimate.add_argument("--output-tokens", type=int, required=True)
    estimate.add_argument("--count", type=int, default=1)
    estimate.add_argument("--confirm", action="store_true")
    summary = commands.add_parser("summary", allow_abbrev=False)
    summary.add_argument("ledger", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "summary":
            print(ledger_summary(args.ledger), end="")
        else:
            if args.count < 1:
                raise ValueError("count must be positive")
            usage = Usage(input_tokens=args.input_tokens, output_tokens=args.output_tokens)
            prices = Prices()
            confirmed_batch(
                args.model,
                usage,
                count=args.count,
                confirm=args.confirm,
                run=lambda: None,
                stream=sys.stdout,
            )
            print(f"Offline estimate only, prices dated {prices.date}")
    except ValueError:
        print("Invalid input or missing --confirm", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
