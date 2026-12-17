# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "torch==2.16.0",
#   "transformers==5.27.1",
#   "peft==0.22.0",
#   "bitsandbytes==0.51.0",
#   "accelerate==1.16.0",
# ]
# ///
"""Time dummy QLoRA training with ``uv run tools/train_timing.py`` on NVIDIA.

Downloads the pinned base into the Hugging Face cache. Prints JSON measurements,
without saving weights. Synthetic tokens measure throughput, not model quality.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import random
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

MODEL = "Qwen/Qwen3-4B-Instruct-2507"
REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


@dataclass(frozen=True)
class Config:
    """Timing parameters, with one optimizer step per example."""

    steps: int = 50
    sequence_length: int = 2048
    answer_tokens: int = 256
    rank: int = 16
    seed: int = 42
    warmup_steps: int = 3

    def __post_init__(self) -> None:
        """Reject empty workloads and configurations outside the experiment."""
        if self.steps < 1 or self.warmup_steps < 0:
            raise ValueError("steps must be positive and warmup nonnegative")
        if not 2 <= self.sequence_length <= 2048:
            raise ValueError("sequence_length must be between 2 and 2048")
        if not 1 <= self.answer_tokens < self.sequence_length:
            raise ValueError("answer_tokens must leave at least one prompt token")
        if self.rank not in (16, 32):
            raise ValueError("rank must be 16 or 32")


def dummy_example(config: Config, vocab_size: int) -> tuple[list[int], list[int]]:
    """Produce reproducible dummy tokens with prompt positions masked from loss."""
    if vocab_size < 2:
        raise ValueError("vocabulary must contain at least two tokens")
    rng = random.Random(config.seed)
    tokens = [rng.randrange(vocab_size) for _ in range(config.sequence_length)]
    prompt_length = config.sequence_length - config.answer_tokens
    labels = [-100] * prompt_length + tokens[prompt_length:]
    return tokens, labels


def measurements(config: Config, elapsed: float, losses: list[float]) -> dict[str, object]:
    """Validate measured steps and distinguish processed tokens from loss tokens."""
    if not math.isfinite(elapsed) or elapsed <= 0:
        raise ValueError("elapsed time must be finite and positive")
    if len(losses) != config.steps or any(not math.isfinite(loss) for loss in losses):
        raise ValueError("each measured step must produce a finite loss")
    return {
        "config": asdict(config),
        "model": MODEL,
        "revision": REVISION,
        "elapsed_seconds": elapsed,
        "processed_tokens": config.steps * config.sequence_length,
        "supervised_tokens": config.steps * config.answer_tokens,
        "tokens_per_second": config.steps * config.sequence_length / elapsed,
        "supervised_tokens_per_second": config.steps * config.answer_tokens / elapsed,
        "last_loss": losses[-1],
        "microbatch_size": 1,
        "gradient_accumulation_steps": 1,
    }


def run(config: Config) -> dict[str, object]:
    """Load the quantized base and measure synchronized forward/backward updates."""
    torch: Any = importlib.import_module("torch")
    transformers: Any = importlib.import_module("transformers")
    peft: Any = importlib.import_module("peft")
    if not torch.cuda.is_available():
        raise RuntimeError("an NVIDIA CUDA GPU is required")
    torch.manual_seed(config.seed)
    torch.cuda.manual_seed_all(config.seed)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model = transformers.AutoModelForCausalLM.from_pretrained(
        MODEL,
        revision=REVISION,
        trust_remote_code=False,
        device_map={"": 0},
        dtype=dtype,
        use_safetensors=True,
        attn_implementation="sdpa",
        quantization_config=transformers.BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        ),
    )
    model.config.use_cache = False
    model = peft.prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = peft.get_peft_model(
        model,
        peft.LoraConfig(
            r=config.rank,
            lora_alpha=2 * config.rank,
            lora_dropout=0.0,
            target_modules=list(TARGETS),
            bias="none",
            task_type="CAUSAL_LM",
        ),
    )
    model.train()
    tokens, labels = dummy_example(config, model.config.vocab_size)
    inputs = torch.tensor([tokens], dtype=torch.long, device="cuda:0")
    targets = torch.tensor([labels], dtype=torch.long, device="cuda:0")
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad), lr=2e-4
    )
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)

    completed_updates = 0

    def count_update(*args: Any, **kwargs: Any) -> None:
        nonlocal completed_updates
        completed_updates += 1

    optimizer.register_step_post_hook(count_update)

    def step() -> Any:
        previous_updates = completed_updates
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=dtype):
            loss = model(input_ids=inputs, labels=targets).loss
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        if completed_updates != previous_updates + 1:
            raise RuntimeError("optimizer update skipped, timing run is incomplete")
        return loss.detach()

    for _ in range(config.warmup_steps):
        if not math.isfinite(float(step().item())):
            raise RuntimeError("nonfinite warmup loss")
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    losses = [step() for _ in range(config.steps)]
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    result = measurements(config, elapsed, [float(loss.item()) for loss in losses])
    result.update(
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        gpu=torch.cuda.get_device_name(0),
        torch_version=str(torch.__version__),
        transformers_version=str(transformers.__version__),
        peft_version=str(peft.__version__),
        compute_dtype=str(dtype),
    )
    return result


def main(argv: Sequence[str] | None = None) -> int:
    """Run the timing command and write one JSON result to standard output."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--sequence-length", type=int, default=2048)
    parser.add_argument("--answer-tokens", type=int, default=256)
    parser.add_argument("--rank", type=int, choices=(16, 32), default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--warmup-steps", type=int, default=3)
    args = parser.parse_args(argv)
    try:
        config = Config(**vars(args))
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps(run(config), allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
