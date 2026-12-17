# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["modal==1.7.1"]
# ///
"""Estimate an L4 timing run with ``uv run tools/modal_timing.py``.

Add ``--run`` to start one ephemeral Modal job using the default trainer settings.
Requires a configured Modal account. The estimate covers GPU, CPU and memory at
listed rates checked 2026-12-17. Build, storage and transfer costs are additional.
"""

from __future__ import annotations

import argparse
import importlib
import json
import tomllib
from collections.abc import Sequence
from pathlib import Path
from typing import Any

TRAINER = Path(__file__).with_name("train_timing.py")
TIMEOUT = 1800
STARTUP_TIMEOUT = 300
SCALEDOWN = 2


def estimate() -> dict[str, object]:
    """Report resource estimates without contacting Modal or reading credentials."""
    per_second = 0.000206 + 2 * 0.0000131 + 16 * 0.00000222
    return {
        "gpu": "L4",
        "physical_cpu_cores": 2,
        "memory_gib": 16,
        "usd_per_hour": per_second * 3600,
        "timeout_seconds": TIMEOUT,
        "startup_timeout_seconds": STARTUP_TIMEOUT,
        "resource_estimate_usd": per_second * (TIMEOUT + STARTUP_TIMEOUT + SCALEDOWN),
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


def run() -> Any:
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
        gpu="L4",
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
    with app.run():
        return function.remote()


def main(argv: Sequence[str] | None = None) -> int:
    """Print an estimate by default, or explicitly execute the timing job."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--run", action="store_true", help="start one billed Modal job")
    args = parser.parse_args(argv)
    print(json.dumps(run() if args.run else estimate(), allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
