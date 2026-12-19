# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["modal==1.7.1"]
# ///
"""Estimate an L4 timing run with ``uv run tools/modal_timing.py``.

Add ``--run`` to start one ephemeral Modal job using the default trainer settings.
Requires a configured Modal account. The estimate covers GPU, CPU and memory at
listed rates checked 2026-12-18. Use ``--fallback`` to preview L4, A10 and L40S.
``--run --fallback --max-estimate-usd 1.30`` allows candidates within that estimate.
This filters a 2,102-second compute estimate, not the invoice. Build, storage,
transfer and other costs are additional. Keep a $0 dashboard spend limit for
credit-only use. Progress goes to stderr and the result JSON goes to stdout.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import re
import sys
import tomllib
from collections.abc import Sequence
from contextlib import redirect_stdout
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

TRAINER = Path(__file__).with_name("train_timing.py")
TIMEOUT = 1800
STARTUP_TIMEOUT = 300
SCALEDOWN = 2
GPU_RATES = {"L4": Decimal("0.000206"), "A10": Decimal("0.000275"), "L40S": Decimal("0.000553")}
CPU_MEMORY_RATE = 2 * Decimal("0.0000131") + 16 * Decimal("0.00000222")


class EstimateLimit(argparse.Action):
    """Accept one unambiguous decimal limit per invocation."""

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: Any,
        option_string: str | None = None,
    ) -> None:
        """Reject duplicate and malformed limits before provider access."""
        if getattr(namespace, self.dest) is not None:
            parser.error("--max-estimate-usd may only be supplied once")
        if not re.fullmatch(r"[+]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?", values):
            parser.error("maximum estimate must be a nonnegative decimal number")
        setattr(namespace, self.dest, values)


def resource_estimate(gpu: str) -> Decimal:
    """Compute the selection estimate without floating-point rounding."""
    return (GPU_RATES[gpu] + CPU_MEMORY_RATE) * (TIMEOUT + STARTUP_TIMEOUT + SCALEDOWN)


def candidates(fallback: bool, maximum: Decimal | None) -> tuple[str, ...]:
    """Select only requested GPUs within the supplied estimate limit."""
    if maximum is not None and (not maximum.is_finite() or maximum < 0):
        raise ValueError("maximum estimate must be finite and nonnegative")
    allowed = tuple(GPU_RATES) if fallback else ("L4",)
    selected = tuple(gpu for gpu in allowed if maximum is None or resource_estimate(gpu) <= maximum)
    if not selected:
        raise ValueError("no requested GPU fits the maximum estimate")
    return selected


def estimate(gpu: str = "L4") -> dict[str, object]:
    """Report resource estimates without contacting Modal or reading credentials."""
    per_second = GPU_RATES[gpu] + CPU_MEMORY_RATE
    return {
        "gpu": gpu,
        "physical_cpu_cores": 2,
        "memory_gib": 16,
        "usd_per_hour": float(per_second * 3600),
        "timeout_seconds": TIMEOUT,
        "startup_timeout_seconds": STARTUP_TIMEOUT,
        "resource_estimate_usd": float(resource_estimate(gpu)),
        "note": "Estimate only. Build, storage, transfer and other charges are additional.",
    }


def dependencies(trainer: Path) -> list[str]:
    """Read the trainer's inline requirements so the image uses the same pins."""
    lines = trainer.read_text().splitlines()
    start = lines.index("# /// script") + 1
    end = lines.index("# ///", start)
    metadata = tomllib.loads("\n".join(line.removeprefix("# ") for line in lines[start:end]))
    packages = metadata["dependencies"]
    if not isinstance(packages, list) or not all(isinstance(item, str) for item in packages):
        raise ValueError("trainer dependencies must be a list of strings")
    return packages


def remote_timing() -> dict[str, object]:
    """Execute the isolated trainer installed in the image."""
    import runpy

    trainer = runpy.run_path("/opt/train_timing.py")
    result: dict[str, object] = trainer["run"](trainer["Config"]())
    return result


def run(gpus: tuple[str, ...] = ("L4",)) -> Any:
    """Start one ephemeral job with bounded resources and no automatic retries."""
    modal: Any = importlib.import_module("modal")
    image = (
        modal.Image.debian_slim(python_version="3.12")
        .uv_pip_install(*dependencies(TRAINER))
        .add_local_file(TRAINER, "/opt/train_timing.py", copy=True)
    )
    app = modal.App("qlora-timing")
    function = app.function(
        image=image,
        gpu=list(gpus) if len(gpus) > 1 else gpus[0],
        cpu=(2, 2),
        memory=(16384, 16384),
        max_containers=1,
        retries=0,
        timeout=TIMEOUT,
        startup_timeout=STARTUP_TIMEOUT,
        scaledown_window=SCALEDOWN,
        serialized=True,
        include_source=False,
    )(remote_timing)
    print(
        json.dumps({"candidate_estimates": [estimate(gpu) for gpu in gpus]}),
        file=sys.stderr,
        flush=True,
    )
    with redirect_stdout(sys.stderr), modal.enable_output(), app.run():
        result = function.remote()
    name = result.get("gpu", "")
    actual = next((gpu for gpu in GPU_RATES if name in (gpu, f"NVIDIA {gpu}")), None)
    result["pricing"] = {
        "gpu_type": actual,
        "usd_per_hour": estimate(actual)["usd_per_hour"] if actual else None,
        "measured_compute_estimate_usd": None,
        "note": "Measured steps only. Excludes setup, warmup, idle and other charges.",
    }
    elapsed = result.get("elapsed_seconds")
    if actual and isinstance(elapsed, (float, int)) and math.isfinite(elapsed) and elapsed > 0:
        result["pricing"]["measured_compute_estimate_usd"] = float(
            (GPU_RATES[actual] + CPU_MEMORY_RATE) * Decimal(str(elapsed))
        )
    return result


def main(argv: Sequence[str] | None = None) -> int:
    """Print an estimate by default, or explicitly execute the timing job."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--run", action="store_true", help="start one billed Modal job")
    parser.add_argument("--fallback", action="store_true", help="allow L4, A10 and L40S in order")
    parser.add_argument(
        "--max-estimate-usd",
        action=EstimateLimit,
        help="maximum compute estimate per candidate, in USD",
    )
    args = parser.parse_args(argv)
    try:
        maximum = Decimal(args.max_estimate_usd) if args.max_estimate_usd is not None else None
        if args.run and args.fallback and maximum is None:
            raise ValueError("--run --fallback requires --max-estimate-usd")
        gpus = candidates(args.fallback, maximum)
    except (InvalidOperation, ValueError) as error:
        parser.error(str(error))
    report = (
        {"candidate_estimates": [estimate(gpu) for gpu in gpus]} if args.fallback else estimate()
    )
    print(json.dumps(run(gpus) if args.run else report, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
