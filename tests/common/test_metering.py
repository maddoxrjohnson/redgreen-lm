import io
from decimal import Decimal
from pathlib import Path

import pytest

from redgreen_lm.common.metering import (
    LEDGER_FIELDS,
    Prices,
    amount,
    confirmed_batch,
    ledger_summary,
    main,
)
from redgreen_lm.common.records import Usage


@pytest.mark.parametrize(
    ("model", "inputs", "expected"),
    [
        ("claude-haiku-5-5", 100000, "0.255"),
        ("claude-haiku-5-5", 100001, "1.27500025"),
        ("claude-sonnet-5-5", 2000000, "7"),
        ("claude-opus-5-5", 2000000, "14"),
    ],
)
def test_request_price(model: str, inputs: int, expected: str) -> None:
    usage = Usage(input_tokens=inputs, output_tokens=1000000, reasoning_tokens=300000)
    assert Prices().tokens(model, usage) == Decimal(expected)


def test_measured_cost_and_gpu() -> None:
    usage = Usage(input_tokens=1000000, output_tokens=1000000)
    result = Prices().measure("claude-opus-5-5", usage, Decimal("123.5"))
    assert result.usage == usage
    assert result.latency_ms == Decimal("123.5")
    assert result.list_price_usd == Decimal("12")
    assert Prices().gpu(Decimal(3600)) == Decimal("0.741600")
    assert Prices().date == "2026-12-17"


@pytest.mark.parametrize("value", ["NaN", "Infinity", "-1", "bad", "-Infinity"])
def test_invalid_numbers(value: str) -> None:
    with pytest.raises(ValueError, match="invalid amount"):
        amount(value)
    with pytest.raises(ValueError, match="invalid amount"):
        Prices().gpu(Decimal(value) if value != "bad" else Decimal("-1"))


def test_unsupported_usage() -> None:
    prices = Prices()
    reasoned = Usage(input_tokens=0, output_tokens=4, reasoning_tokens=4)
    assert prices.tokens("claude-haiku-5-5", reasoned) == Decimal("0.000001")
    with pytest.raises(ValueError, match="unsupported model"):
        prices.tokens("unknown", Usage(input_tokens=1, output_tokens=1))
    with pytest.raises(ValueError, match="cached usage"):
        prices.tokens(
            "claude-haiku-5-5", Usage(input_tokens=1, output_tokens=1, cached_input_tokens=1)
        )
    with pytest.raises(ValueError, match="reasoning"):
        prices.tokens(
            "claude-haiku-5-5", Usage(input_tokens=1, output_tokens=1, reasoning_tokens=2)
        )
    with pytest.raises(ValueError, match="invalid amount"):
        prices.measure("claude-haiku-5-5", Usage(input_tokens=0, output_tokens=0), Decimal(-1))


def test_confirmation_precedes_execution() -> None:
    class Output(io.StringIO):
        flushed = False

        def flush(self) -> None:
            self.flushed = True

    output = Output()
    calls = []

    def run() -> int:
        assert output.flushed
        assert "input tokens 2000000" in output.getvalue()
        assert "output tokens 6000000" in output.getvalue()
        assert "USD 64" in output.getvalue()
        calls.append(True)
        return 42

    with pytest.raises(ValueError, match="--confirm"):
        confirmed_batch(
            "claude-opus-5-5",
            Usage(input_tokens=1000000, output_tokens=3000000),
            count=2,
            confirm=False,
            run=run,
            stream=output,
        )
    assert calls == []
    assert (
        confirmed_batch(
            "claude-opus-5-5",
            Usage(input_tokens=1000000, output_tokens=3000000),
            count=2,
            confirm=True,
            run=run,
            stream=output,
        )
        == 42
    )
    assert calls == [True]


@pytest.mark.parametrize("count", [0, -1, True, 2.0])
def test_a_batch_needs_a_positive_count(count: int) -> None:
    with pytest.raises(ValueError, match="count must be positive"):
        confirmed_batch(
            "claude-opus-5-5",
            Usage(input_tokens=1, output_tokens=1),
            count=count,
            confirm=True,
            run=lambda: pytest.fail("ran"),
            stream=io.StringIO(),
        )


def test_ledger_columns() -> None:
    # Ledger files already written have these columns, in this order.
    assert ",".join(LEDGER_FIELDS) == (
        "date,milestone,provider,what,quantity,unit,list_price_usd,cash_usd,credit_source,notes"
    )


def test_summary_only_exports_totals(tmp_path: Path) -> None:
    path = tmp_path / "ledger.csv"
    path.write_text(
        ",".join(LEDGER_FIELDS)
        + "\n2026-12-17,private,private,private,1,hour,0.7416,0,private,private"
        + "\n2026-12-17,private,private,private,2,call,1.25,0.25,private,private\n"
    )
    assert ledger_summary(path) == "Runs 2\nCash USD 0.25\nList price USD 1.9916\n"
    path.write_text(",".join(LEDGER_FIELDS) + "\n")
    assert ledger_summary(path) == "Runs 0\nCash USD 0\nList price USD 0\n"


@pytest.mark.parametrize(
    "row",
    [
        "bad",
        "a,b",
        "a,b,c,d,-1,f,1,2,i,j",
        "a,b,c,d,1,f,NaN,2,i,j",
        "a,b,c,d,1,f,1,Infinity,i,j",
        "a,b,c,d,1,f,1,2,i,j,k",
    ],
)
def test_malformed_ledger_is_private(tmp_path: Path, row: str) -> None:
    path = tmp_path / "ledger.csv"
    path.write_text(",".join(LEDGER_FIELDS) + "\n" + row + "\n")
    with pytest.raises(ValueError, match=r"^invalid ledger$"):
        ledger_summary(path)


def test_missing_ledger(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"^invalid ledger$"):
        ledger_summary(tmp_path / "missing")


def test_cli(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    args = [
        "estimate",
        "--model",
        "claude-haiku-5-5",
        "--input-tokens",
        "100000",
        "--output-tokens",
        "1000000",
        "--count",
        "2",
    ]
    assert main(args) == 2
    printed = capsys.readouterr()
    assert "USD 0.510" in printed.out
    assert printed.err == "Invalid input or missing --confirm\n"
    assert main([*args[:-2], "--confirm"]) == 0  # one request unless --count says otherwise
    assert "USD 0.255\n" in capsys.readouterr().out
    assert main([*args, "--confirm"]) == 0
    assert "Offline estimate only" in capsys.readouterr().out
    assert main([*args, "--count", "0", "--confirm"]) == 2
    assert main([*args, "--input-tokens", "-1", "--confirm"]) == 2
    path = tmp_path / "ledger.csv"
    path.write_text("wrong header\n")
    assert main(["summary", str(path)]) == 2
    path.write_text(",".join(LEDGER_FIELDS) + "\n")
    assert main(["summary", str(path)]) == 0
    assert "Runs 0" in capsys.readouterr().out


@pytest.mark.parametrize("value", ["1e9999999999999999999", "1e25", "1e-25"])
def test_extreme_amounts(value: str) -> None:
    assert (amount("9e24"), amount("1e-24")) == (Decimal("9e24"), Decimal("1e-24"))
    with pytest.raises(ValueError, match="invalid amount"):
        amount(value)


def test_confirmation_requires_full_flag(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit, match="2"):
        main(
            [
                "estimate",
                "--model",
                "claude-haiku-5-5",
                "--input-tokens",
                "1",
                "--output-tokens",
                "1",
                "--conf",
            ]
        )
    assert "unrecognized arguments" in capsys.readouterr().err


def test_inexact_prices_are_rejected() -> None:
    prices = Prices()
    with pytest.raises(ValueError, match="inexact"):
        prices.tokens("claude-opus-5-5", Usage(input_tokens=10**30 + 1, output_tokens=1))
    with pytest.raises(ValueError, match="inexact"):
        prices.gpu(Decimal("1.12345678901234567890123456789"))
    with pytest.raises(ValueError, match="inexact"):
        confirmed_batch(
            "claude-opus-5-5",
            Usage(input_tokens=1, output_tokens=1),
            count=10**30 + 1,
            confirm=True,
            run=lambda: pytest.fail("ran"),
            stream=io.StringIO(),
        )


@pytest.mark.parametrize("column", ["cash_usd", "list_price_usd"])
def test_inexact_ledger_totals_are_rejected(tmp_path: Path, column: str) -> None:
    path = tmp_path / "ledger.csv"
    row = dict.fromkeys(LEDGER_FIELDS, "1")
    most = "1.123456789012345678901234567"  # 28 digits
    row[column] = most
    path.write_text(",".join(LEDGER_FIELDS) + "\n" + ",".join(row.values()) + "\n")
    assert f"USD {most}\n" in ledger_summary(path)
    row[column] = most + "8"
    path.write_text(",".join(LEDGER_FIELDS) + "\n" + ",".join(row.values()) + "\n")
    with pytest.raises(ValueError, match=r"^invalid ledger$"):
        ledger_summary(path)
