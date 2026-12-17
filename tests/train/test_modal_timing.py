import importlib.util
import json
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
    assert launcher.run() == {"tokens_per_second": 123.0}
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
    run.assert_called_once_with()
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
