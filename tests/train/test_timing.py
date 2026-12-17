import importlib.util
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

spec = importlib.util.spec_from_file_location(
    "train_timing", Path(__file__).resolve().parents[2] / "tools" / "train_timing.py"
)
assert spec is not None
assert spec.loader is not None
timing = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = timing
spec.loader.exec_module(timing)


def test_masks_only_prompt_and_preserves_answer() -> None:
    config = timing.Config(sequence_length=16, answer_tokens=4)
    tokens, labels = timing.dummy_example(config, 100)
    assert labels[:12] == [-100] * 12
    assert labels[12:] == tokens[12:]
    assert len(tokens) == 16
    assert all(0 <= token < 100 for token in tokens)
    assert timing.dummy_example(config, 100) == (tokens, labels)
    assert timing.dummy_example(timing.Config(seed=43), 100)[0][:16] != tokens


@pytest.mark.parametrize(
    "kwargs",
    [
        {"steps": 0},
        {"warmup_steps": -1},
        {"sequence_length": 2049},
        {"sequence_length": 1},
        {"answer_tokens": 0},
        {"answer_tokens": 2048},
        {"rank": 8},
    ],
)
def test_rejects_invalid_workload(kwargs: dict[str, int]) -> None:
    with pytest.raises(ValueError, match=r"steps|sequence_length|answer_tokens|rank"):
        timing.Config(**kwargs)


def test_token_rates_exclude_warmup_and_count_answer_separately() -> None:
    result = timing.measurements(timing.Config(steps=2), 4.0, [2.0, 1.0])
    assert result["processed_tokens"] == 4096
    assert result["supervised_tokens"] == 512
    assert result["tokens_per_second"] == 1024
    assert result["supervised_tokens_per_second"] == 128
    assert result["last_loss"] == 1.0


@pytest.mark.parametrize("elapsed", [0, -1, math.inf, math.nan])
def test_rejects_invalid_elapsed(elapsed: float) -> None:
    with pytest.raises(ValueError, match="elapsed"):
        timing.measurements(timing.Config(steps=1), elapsed, [1.0])


@pytest.mark.parametrize("losses", [[], [1.0, 2.0], [math.nan], [math.inf]])
def test_requires_one_finite_loss_per_step(losses: list[float]) -> None:
    with pytest.raises(ValueError, match="loss"):
        timing.measurements(timing.Config(steps=1), 1.0, losses)


def test_cli_passes_config_and_emits_json(monkeypatch: pytest.MonkeyPatch, capsys: Any) -> None:
    def fake_run(config: Any) -> dict[str, object]:
        assert config.steps == 2
        assert config.rank == 32
        return {"ok": True}

    monkeypatch.setattr(timing, "run", fake_run)
    assert timing.main(["--steps", "2", "--rank", "32"]) == 0
    assert json.loads(capsys.readouterr().out) == {"ok": True}


def test_cli_rejects_invalid_config_before_run(monkeypatch: pytest.MonkeyPatch) -> None:
    def forbidden_run(config: Any) -> dict[str, object]:
        pytest.fail("invalid config reached training")

    monkeypatch.setattr(timing, "run", forbidden_run)
    with pytest.raises(SystemExit, match="2"):
        timing.main(["--steps", "0"])


def test_rejects_machine_without_cuda_before_loading_model(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = MagicMock()
    torch.cuda.is_available.return_value = False
    monkeypatch.setattr(timing.importlib, "import_module", lambda name: torch)
    with pytest.raises(RuntimeError, match="NVIDIA CUDA"):
        timing.run(timing.Config())


def test_rejects_degenerate_vocabulary() -> None:
    with pytest.raises(ValueError, match="vocabulary"):
        timing.dummy_example(timing.Config(), 1)


@pytest.mark.parametrize(("bf16", "skip_at"), [(True, None), (False, None), (False, 1), (False, 3)])
def test_run_training_contract(
    monkeypatch: pytest.MonkeyPatch, bf16: bool, skip_at: int | None
) -> None:
    events: list[str] = []
    torch = MagicMock(__version__="torch-test", bfloat16="bf16", float16="fp16")
    torch.cuda.is_bf16_supported.return_value = bf16
    torch.cuda.synchronize.side_effect = lambda: events.append("sync")
    torch.cuda.reset_peak_memory_stats.side_effect = lambda: events.append("reset")
    torch.cuda.max_memory_allocated.return_value = 100
    torch.cuda.max_memory_reserved.return_value = 200
    torch.tensor.side_effect = lambda data, **kwargs: data
    transformer = MagicMock(__version__="transformer-test")
    peft = MagicMock(__version__="peft-test")
    model = transformer.AutoModelForCausalLM.from_pretrained.return_value
    model.config.vocab_size = 100
    peft.prepare_model_for_kbit_training.return_value = model
    peft.get_peft_model.return_value = model
    model.parameters.return_value = [SimpleNamespace(requires_grad=True)]
    loss = model.return_value.loss
    loss.item.return_value = 1.0
    loss.detach.return_value = loss
    loss.backward.side_effect = lambda: events.append("backward")

    def forward(**kwargs: Any) -> Any:
        events.append("forward")
        return SimpleNamespace(loss=loss)

    model.side_effect = forward
    optimizer = torch.optim.AdamW.return_value
    optimizer.zero_grad.side_effect = lambda **kwargs: events.append("zero")
    scaler = torch.amp.GradScaler.return_value
    scaler.scale.return_value = loss
    attempts = 0

    def optimizer_step(opt: Any) -> None:
        nonlocal attempts
        attempts += 1
        if attempts != skip_at:
            events.append("update")
            optimizer.register_step_post_hook.call_args.args[0](opt, (), {})

    scaler.step.side_effect = optimizer_step
    modules = {"torch": torch, "transformers": transformer, "peft": peft}
    monkeypatch.setattr(timing.importlib, "import_module", modules.__getitem__)
    times = iter([10.0, 14.0])

    def clock() -> float:
        events.append("clock")
        return next(times)

    monkeypatch.setattr(timing.time, "perf_counter", clock)
    config = timing.Config(steps=2, warmup_steps=1, sequence_length=8, answer_tokens=2)
    if skip_at is not None:
        with pytest.raises(RuntimeError, match="optimizer update skipped"):
            timing.run(config)
        return
    result = timing.run(config)
    dtype = "bf16" if bf16 else "fp16"
    transformer.BitsAndBytesConfig.assert_called_once_with(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=dtype,
    )
    assert (
        transformer.AutoModelForCausalLM.from_pretrained.call_args.kwargs["revision"]
        == timing.REVISION
    )
    peft.prepare_model_for_kbit_training.assert_called_once_with(
        model, use_gradient_checkpointing=True
    )
    assert peft.LoraConfig.call_args.kwargs["target_modules"] == list(timing.TARGETS)
    torch.amp.GradScaler.assert_called_once_with("cuda", enabled=not bf16)
    tokens, labels = timing.dummy_example(config, 100)
    assert model.call_count == 3
    assert model.call_args.kwargs == {"input_ids": [tokens], "labels": [labels]}
    assert loss.backward.call_count == 3
    assert scaler.step.call_count == 3
    assert scaler.update.call_count == 3
    step = ["zero", "forward", "backward", "update"]
    assert events == step + ["sync", "reset", "clock"] + step * 2 + ["sync", "clock"]
    assert result["elapsed_seconds"] == 4.0
    assert result["processed_tokens"] == 16
    assert result["tokens_per_second"] == 4.0
    assert result["peak_allocated_bytes"] == 100
    assert result["peak_reserved_bytes"] == 200
