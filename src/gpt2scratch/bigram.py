"""Character-level bigram language model and its training loop.

A single embedding table maps each token to the logits of the next token. It is
the smallest model that can be trained end to end, and it exists to prove the
whole loop — batching, cross-entropy, AdamW, evaluation, sampling and
checkpointing — before attention makes debugging harder.

Usage::

    gpt2-data                      # download and tokenise TinyShakespeare
    gpt2-bigram --steps 3000       # train, evaluate and sample
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from gpt2scratch.data import (
    DEFAULT_DATA_DIR,
    CharMeta,
    load_meta,
    load_split,
    prepare,
)

DEFAULT_CHECKPOINT = Path("checkpoints/bigram.pt")


@dataclass(frozen=True)
class TrainConfig:
    """Everything that affects a training run, so a run can be replayed."""

    steps: int = 3000
    batch_size: int = 256
    learning_rate: float = 1e-2
    eval_interval: int = 250
    eval_batches: int = 20
    seed: int = 1337
    device: str = "auto"


def resolve_device(requested: str) -> torch.device:
    """`auto` means CUDA when it exists, CPU otherwise."""
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return device


class BigramLanguageModel(nn.Module):
    """Next-token logits from the current token alone."""

    def __init__(self, vocab_size: int) -> None:
        super().__init__()
        if vocab_size <= 0:
            raise ValueError("vocab_size must be positive")
        self.vocab_size = vocab_size
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)
        # Small init keeps the first predictions close to uniform, so the model
        # starts from ln(vocab_size) instead of an arbitrary confident guess.
        nn.init.normal_(self.token_embedding_table.weight, mean=0.0, std=0.02)

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        logits = self.token_embedding_table(idx)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, self.vocab_size),
                targets.reshape(-1),
            )
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        *,
        temperature: float = 1.0,
        top_k: int | None = None,
    ) -> torch.Tensor:
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens must not be negative")
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        for _ in range(max_new_tokens):
            logits, _ = self(idx[:, -1:])
            logits = logits[:, -1, :] / temperature
            if top_k is not None:
                k = min(top_k, logits.size(-1))
                values, _ = torch.topk(logits, k)
                logits = logits.masked_fill(logits < values[:, [-1]], float("-inf"))
            probabilities = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probabilities, num_samples=1)
            idx = torch.cat((idx, next_token), dim=1)
        return idx


def load_tokens(data_dir: Path, split: str) -> torch.Tensor:
    """Read one split into an int64 tensor ready for indexing."""
    array = np.array(load_split(data_dir, split), dtype=np.int64, copy=True)
    if array.size < 2:
        raise ValueError(f"the {split} split is too small for language modelling")
    return torch.from_numpy(array)


def get_batch(
    data: torch.Tensor,
    batch_size: int,
    device: torch.device,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample `batch_size` next-token pairs from a flat token stream."""
    if data.numel() < 2:
        raise ValueError("need at least two tokens to form a batch")
    starts = torch.randint(
        data.numel() - 1,
        (batch_size,),
        generator=generator,
    )
    inputs = data[starts].to(device)
    targets = data[starts + 1].to(device)
    return inputs, targets


@torch.no_grad()
def estimate_loss(
    model: BigramLanguageModel,
    splits: dict[str, torch.Tensor],
    *,
    batch_size: int,
    eval_batches: int,
    device: torch.device,
    generator: torch.Generator | None = None,
) -> dict[str, float]:
    """Average the loss over a fixed number of batches per split."""
    model.eval()
    losses: dict[str, float] = {}
    for name, data in splits.items():
        total = 0.0
        for _ in range(eval_batches):
            inputs, targets = get_batch(data, batch_size, device, generator)
            _, loss = model(inputs, targets)
            assert loss is not None
            total += loss.item()
        losses[name] = total / eval_batches
    model.train()
    return losses


def train(
    config: TrainConfig,
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    checkpoint_path: Path = DEFAULT_CHECKPOINT,
    model: BigramLanguageModel | None = None,
    progress: Callable[[dict[str, float]], None] | None = None,
) -> dict[str, object]:
    """Train the bigram model and write a checkpoint; return the run summary."""
    torch.manual_seed(config.seed)
    generator = torch.Generator().manual_seed(config.seed)
    device = resolve_device(config.device)

    meta = load_meta(data_dir)
    splits = {name: load_tokens(data_dir, name) for name in ("train", "val")}
    model = model or BigramLanguageModel(meta.vocab_size)
    model.to(device)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)

    history: list[dict[str, float]] = []
    started = time.perf_counter()
    for step in range(1, config.steps + 1):
        inputs, targets = get_batch(splits["train"], config.batch_size, device, generator)
        _, loss = model(inputs, targets)
        assert loss is not None
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        if step == 1 or step % config.eval_interval == 0:
            evaluated = estimate_loss(
                model,
                splits,
                batch_size=config.batch_size,
                eval_batches=config.eval_batches,
                device=device,
                generator=generator,
            )
            record = {"step": float(step), **evaluated}
            history.append(record)
            if progress is not None:
                progress(record)

    elapsed = time.perf_counter() - started
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "config": asdict(config),
            "chars": meta.chars,
            "version": 1,
        },
        checkpoint_path,
    )
    return {
        "history": history,
        "final": history[-1] if history else {},
        "elapsed_seconds": elapsed,
        "checkpoint": checkpoint_path,
        "model": model,
        "meta": meta,
    }


def load_checkpoint(path: Path) -> tuple[BigramLanguageModel, CharMeta]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    meta = CharMeta(chars=payload["chars"])
    model = BigramLanguageModel(len(meta.chars))
    model.load_state_dict(payload["model"])
    model.eval()
    return model, meta


def sample_text(
    model: BigramLanguageModel,
    meta: CharMeta,
    *,
    prompt: str = "\n",
    max_new_tokens: int = 300,
    temperature: float = 0.8,
    top_k: int | None = 40,
    seed: int | None = None,
) -> str:
    if not prompt:
        raise ValueError("prompt cannot be empty")
    if seed is not None:
        torch.manual_seed(seed)
    ids = torch.tensor([meta.encode(prompt)], dtype=torch.long)
    model.eval()
    output = model.generate(ids, max_new_tokens, temperature=temperature, top_k=top_k)
    return meta.decode(output[0].tolist())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train the character-level bigram baseline.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--steps", type=int, default=TrainConfig.steps)
    parser.add_argument("--batch-size", type=int, default=TrainConfig.batch_size)
    parser.add_argument("--lr", type=float, default=TrainConfig.learning_rate)
    parser.add_argument("--eval-interval", type=int, default=TrainConfig.eval_interval)
    parser.add_argument("--eval-batches", type=int, default=TrainConfig.eval_batches)
    parser.add_argument("--seed", type=int, default=TrainConfig.seed)
    parser.add_argument("--device", default=TrainConfig.device)
    parser.add_argument("--sample-tokens", type=int, default=400)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--sample-only", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.sample_only is not None:
        model, meta = load_checkpoint(args.sample_only)
        text = sample_text(
            model,
            meta,
            max_new_tokens=args.sample_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            seed=args.seed,
        )
        print(text)
        return 0

    if not (args.data_dir / "meta.json").exists():
        print("preparing TinyShakespeare...")
        prepare(data_dir=args.data_dir)

    config = TrainConfig(
        steps=args.steps,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        eval_interval=args.eval_interval,
        eval_batches=args.eval_batches,
        seed=args.seed,
        device=args.device,
    )
    summary = train(
        config,
        data_dir=args.data_dir,
        checkpoint_path=args.checkpoint,
        progress=lambda record: print(
            f"step {int(record['step']):>5}  train {record['train']:.4f}  val {record['val']:.4f}"
        ),
    )

    print(f"training time: {summary['elapsed_seconds']:.1f}s")
    final = summary["final"]
    print(
        f"final: train {final.get('train', float('nan')):.4f}"
        f"  val {final.get('val', float('nan')):.4f}"
    )
    model = summary["model"]
    meta = summary["meta"]
    assert isinstance(model, BigramLanguageModel) and isinstance(meta, CharMeta)
    print("\nsample:\n")
    print(
        sample_text(
            model,
            meta,
            max_new_tokens=args.sample_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
        )
    )
    print(f"\ncheckpoint: {summary['checkpoint']}")
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    raise SystemExit(main())
