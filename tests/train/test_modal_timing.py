import importlib.util
import json
from decimal import Decimal
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

spec = importlib.util.spec_from_file_location(
    "modal_timing", Path(__file__).resolve().parents[2] / "tools" / "modal_timing.py"
)
assert spec is not None
assert spec.loader is not None
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)


def test_default_is_offline(monkeypatch: pytest.MonkeyPatch, capsys: Any) -> None:
    def forbidden(name: str) -> None:
        pytest.fail("dry run imported Modal")

    monkeypatch.setattr(launcher.importlib, "import_module", forbidden)
    assert launcher.main([]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["usd_per_hour"] == pytest.approx(0.963792)
    assert report["resource_estimate_usd"] == pytest.approx(0.56274744)
    assert report["timeout_seconds"] == 1800
    assert "additional" in report["note"]


def test_uses_current_trainer_requirements(tmp_path: Path) -> None:
    path = tmp_path / "trainer.py"
    path.write_text('# /// script\n# dependencies = ["torch==99.0"]\n# ///\n')
    assert launcher.dependencies(path) == ["torch==99.0"]
    assert "torch==2.16.0" in launcher.dependencies(launcher.TRAINER)


def test_one_ephemeral_call_has_resource_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    modal = MagicMock()
    monkeypatch.setattr(launcher.importlib, "import_module", lambda name: modal)
    app = modal.App.return_value
    function = app.function.return_value.return_value
    function.remote.return_value = {"tokens_per_second": 123.0}
    assert launcher.run()["tokens_per_second"] == 123.0
    modal.Image.debian_slim.assert_called_once_with(python_version="3.12")
    base = modal.Image.debian_slim.return_value
    base.uv_pip_install.assert_called_once_with(*launcher.dependencies(launcher.TRAINER))
    base.uv_pip_install.return_value.add_local_file.assert_called_once_with(
        launcher.TRAINER, "/opt/train_timing.py", copy=True
    )
    options = app.function.call_args.kwargs
    assert options == {
        "image": base.uv_pip_install.return_value.add_local_file.return_value,
        "gpu": "L4",
        "cpu": (2, 2),
        "memory": (16384, 16384),
        "max_containers": 1,
        "retries": 0,
        "timeout": 1800,
        "startup_timeout": 300,
        "scaledown_window": 2,
        "serialized": True,
        "include_source": False,
    }
    app.function.return_value.assert_called_once_with(launcher.remote_timing)
    app.run.return_value.__enter__.assert_called_once()
    function.remote.assert_called_once_with()
    app.run.return_value.__exit__.assert_called_once()


def test_explicit_run_prints_result(monkeypatch: pytest.MonkeyPatch, capsys: Any) -> None:
    run = MagicMock(return_value={"elapsed_seconds": 4})
    monkeypatch.setattr(launcher, "run", run)
    assert launcher.main(["--run"]) == 0
    run.assert_called_once_with(("L4",))
    assert json.loads(capsys.readouterr().out) == {"elapsed_seconds": 4}


def test_remote_executes_default_trainer(monkeypatch: pytest.MonkeyPatch) -> None:
    import runpy

    config = MagicMock()
    run = MagicMock(return_value={"elapsed_seconds": 2})
    loader = MagicMock(return_value={"run": run, "Config": config})
    monkeypatch.setattr(runpy, "run_path", loader)
    assert launcher.remote_timing() == {"elapsed_seconds": 2}
    loader.assert_called_once_with("/opt/train_timing.py")
    config.assert_called_once_with()
    run.assert_called_once_with(config.return_value)


@pytest.mark.parametrize("argument", ["--r", "--ru"])
def test_run_requires_complete_flag(monkeypatch: pytest.MonkeyPatch, argument: str) -> None:
    run = MagicMock()
    monkeypatch.setattr(launcher, "run", run)
    with pytest.raises(SystemExit, match="2"):
        launcher.main([argument])
    run.assert_not_called()


@pytest.mark.parametrize(
    ("maximum", "expected"),
    [
        ("0.56274744", ["L4"]),
        ("0.70778544", ["L4", "A10"]),
        ("1.29214144", ["L4", "A10", "L40S"]),
        ("0.707785439999999999999", ["L4"]),
    ],
)
def test_fallback_offline_exact_limits(
    monkeypatch: pytest.MonkeyPatch, capsys: Any, maximum: str, expected: list[str]
) -> None:
    def forbidden(name: str) -> None:
        pytest.fail("offline estimate imported Modal")

    monkeypatch.setattr(launcher.importlib, "import_module", forbidden)
    assert launcher.main(["--fallback", "--max-estimate-usd", maximum]) == 0
    report = json.loads(capsys.readouterr().out)
    assert [item["gpu"] for item in report["candidate_estimates"]] == expected


def test_fallback_preview_without_limit(capsys: Any) -> None:
    launcher.main(["--fallback"])
    report = json.loads(capsys.readouterr().out)
    assert [item["gpu"] for item in report["candidate_estimates"]] == ["L4", "A10", "L40S"]


@pytest.mark.parametrize(
    "maximum", ["-1", "NaN", "sNaN", "Infinity", "-Infinity", "oops", "0", "0_1", "1__0"]
)
@pytest.mark.parametrize("fallback", [[], ["--fallback"]])
def test_invalid_limit_never_launches(
    monkeypatch: pytest.MonkeyPatch, maximum: str, fallback: list[str]
) -> None:
    run = MagicMock()
    monkeypatch.setattr(launcher, "run", run)
    with pytest.raises(SystemExit, match="2"):
        launcher.main(["--run", *fallback, "--max-estimate-usd", maximum])
    run.assert_not_called()


@pytest.mark.parametrize("argument", ["--fall", "--max-est", "--max-estimate"])
def test_option_abbreviations_never_launch(monkeypatch: pytest.MonkeyPatch, argument: str) -> None:
    run = MagicMock()
    monkeypatch.setattr(launcher, "run", run)
    with pytest.raises(SystemExit, match="2"):
        launcher.main(["--run", argument, "1.30"])
    run.assert_not_called()


def test_fallback_run_requires_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    run = MagicMock()
    monkeypatch.setattr(launcher, "run", run)
    with pytest.raises(SystemExit, match="2"):
        launcher.main(["--run", "--fallback"])
    run.assert_not_called()


@pytest.mark.parametrize(
    ("name", "gpu"),
    [("NVIDIA L4", "L4"), ("NVIDIA A10", "A10"), ("NVIDIA L40S", "L40S"), ("unknown", None)],
)
def test_fallback_one_call_reports_actual_gpu(
    monkeypatch: pytest.MonkeyPatch, capsys: Any, name: str, gpu: str | None
) -> None:
    modal = MagicMock()
    monkeypatch.setattr(launcher.importlib, "import_module", lambda _: modal)
    function = modal.App.return_value.function.return_value.return_value

    def remote() -> dict[str, object]:
        print("provider progress")
        return {"gpu": name, "elapsed_seconds": 50.0}

    function.remote.side_effect = remote
    result = launcher.run(("L4", "A10", "L40S"))
    modal.App.return_value.function.assert_called_once()
    options = modal.App.return_value.function.call_args.kwargs
    assert options["gpu"] == ["L4", "A10", "L40S"]
    assert options["retries"] == 0
    assert options["max_containers"] == 1
    function.remote.assert_called_once_with()
    modal.enable_output.assert_called_once_with()
    modal.enable_output.return_value.__enter__.assert_called_once()
    output = capsys.readouterr()
    assert output.out == ""
    assert "provider progress" in output.err
    assert '"candidate_estimates"' in output.err
    assert result["gpu"] == name
    assert result["pricing"]["gpu_type"] == gpu
    if gpu:
        assert result["pricing"]["usd_per_hour"] == launcher.estimate(gpu)["usd_per_hour"]
        assert result["pricing"]["measured_compute_estimate_usd"] == float(
            (launcher.GPU_RATES[gpu] + launcher.CPU_MEMORY_RATE) * Decimal("50")
        )
    else:
        assert result["pricing"]["usd_per_hour"] is None
        assert result["pricing"]["measured_compute_estimate_usd"] is None


def test_fallback_launch_filters_before_remote(
    monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    run = MagicMock(return_value={"gpu": "NVIDIA A10"})
    monkeypatch.setattr(launcher, "run", run)
    launcher.main(["--run", "--fallback", "--max-estimate-usd", "0.71"])
    run.assert_called_once_with(("L4", "A10"))
    assert json.loads(capsys.readouterr().out) == {"gpu": "NVIDIA A10"}


def test_repeated_limit_rejected_before_launch(monkeypatch: pytest.MonkeyPatch) -> None:
    run = MagicMock()
    monkeypatch.setattr(launcher, "run", run)
    with pytest.raises(SystemExit, match="2"):
        launcher.main(["--run", "--max-estimate-usd", "0.71", "--max-estimate-usd", "1.30"])
    run.assert_not_called()


def test_estimates_visible_before_app_starts(monkeypatch: pytest.MonkeyPatch, capsys: Any) -> None:
    modal = MagicMock()
    monkeypatch.setattr(launcher.importlib, "import_module", lambda _: modal)
    modal.App.return_value.function.return_value.return_value.remote.return_value = {}

    def starting() -> None:
        assert '"candidate_estimates"' in capsys.readouterr().err

    modal.App.return_value.run.return_value.__enter__.side_effect = starting
    launcher.run()
