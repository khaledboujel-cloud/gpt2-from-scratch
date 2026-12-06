from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from gpt2scratch.bigram import (
    BigramLanguageModel,
    TrainConfig,
    estimate_loss,
    get_batch,
    load_checkpoint,
    sample_text,
    train,
)
from gpt2scratch.data import build_char_dataset, load_meta


def test_forward_shapes_and_loss() -> None:
    model = BigramLanguageModel(vocab_size=11)
    inputs = torch.randint(0, 11, (4, 5))
    targets = torch.randint(0, 11, (4, 5))

    logits, loss = model(inputs, targets)

    assert logits.shape == (4, 5, 11)
    assert loss is not None
    assert loss.ndim == 0
    assert math.isfinite(loss.item())


def test_random_model_starts_near_uniform_loss() -> None:
    torch.manual_seed(0)
    model = BigramLanguageModel(vocab_size=64)
    inputs = torch.randint(0, 64, (16,))
    targets = torch.randint(0, 64, (16,))

    _, loss = model(inputs, targets)

    assert loss is not None
    # A freshly initialised table is close to uniform, so the loss is close to
    # ln(64) = 4.16; the exact value depends on the initialisation scale.
    assert 3.9 < loss.item() < 4.4


def test_get_batch_returns_shifted_pairs() -> None:
    data = torch.arange(100)
    generator = torch.Generator().manual_seed(3)

    inputs, targets = get_batch(
        data, batch_size=32, device=torch.device("cpu"), generator=generator
    )

    assert inputs.shape == targets.shape == (32,)
    assert torch.equal(targets, inputs + 1)


def test_get_batch_rejects_tiny_streams() -> None:
    with pytest.raises(ValueError):
        get_batch(torch.tensor([1]), batch_size=2, device=torch.device("cpu"))


def test_generate_extends_the_prompt() -> None:
    torch.manual_seed(1)
    model = BigramLanguageModel(vocab_size=5)
    prompt = torch.zeros((1, 1), dtype=torch.long)

    output = model.generate(prompt, 12, temperature=0.7, top_k=3)

    assert output.shape == (1, 13)
    assert torch.equal(output[:, 0], prompt[:, 0])


def test_generate_is_reproducible_with_a_seed() -> None:
    model = BigramLanguageModel(vocab_size=8)
    prompt = torch.ones((2, 3), dtype=torch.long)
    torch.manual_seed(7)
    first = model.generate(prompt, 10, top_k=None)
    torch.manual_seed(7)
    second = model.generate(prompt, 10, top_k=None)

    assert torch.equal(first, second)


def test_generate_rejects_bad_parameters() -> None:
    model = BigramLanguageModel(vocab_size=4)
    prompt = torch.zeros((1, 1), dtype=torch.long)
    with pytest.raises(ValueError):
        model.generate(prompt, 2, temperature=0.0)
    with pytest.raises(ValueError):
        model.generate(prompt, -1)


def alternating_dataset(tmp_path: Path, length: int = 4000) -> Path:
    build_char_dataset("ab" * (length // 2), tmp_path, val_fraction=0.1)
    return tmp_path


def test_training_learns_a_deterministic_sequence(tmp_path: Path) -> None:
    data_dir = alternating_dataset(tmp_path)
    config = TrainConfig(
        steps=80,
        batch_size=32,
        learning_rate=0.1,
        eval_interval=20,
        eval_batches=5,
        seed=0,
        device="cpu",
    )

    summary = train(config, data_dir=data_dir, checkpoint_path=tmp_path / "model.pt")

    history = summary["history"]
    assert len(history) == 5
    assert history[0]["val"] > history[-1]["val"]
    assert history[-1]["val"] < 0.1, f"bigram should nail 'ab' cycles, got {history[-1]['val']}"
    assert (tmp_path / "model.pt").exists()


def test_checkpoint_round_trip(tmp_path: Path) -> None:
    data_dir = alternating_dataset(tmp_path)
    config = TrainConfig(
        steps=1,
        batch_size=8,
        eval_interval=1,
        eval_batches=1,
        seed=2,
        device="cpu",
    )
    summary = train(config, data_dir=data_dir, checkpoint_path=tmp_path / "model.pt")
    model = summary["model"]

    restored, meta = load_checkpoint(tmp_path / "model.pt")

    assert meta.vocab_size == 2
    probe = torch.tensor([[0, 1, 0]])
    with torch.no_grad():
        original_logits, _ = model(probe)
        restored_logits, _ = restored(probe)
    assert torch.allclose(original_logits, restored_logits)


def test_estimate_loss_covers_every_split(tmp_path: Path) -> None:
    data_dir = alternating_dataset(tmp_path, length=500)
    model = BigramLanguageModel(vocab_size=load_meta(data_dir).vocab_size)
    splits = {
        "train": torch.zeros(100, dtype=torch.long),
        "val": torch.ones(100, dtype=torch.long),
    }

    losses = estimate_loss(
        model,
        splits,
        batch_size=8,
        eval_batches=3,
        device=torch.device("cpu"),
    )

    assert set(losses) == {"train", "val"}
    assert all(math.isfinite(value) for value in losses.values())


def test_sample_text_starts_with_the_prompt(tmp_path: Path) -> None:
    data_dir = alternating_dataset(tmp_path, length=1000)
    config = TrainConfig(steps=1, batch_size=8, eval_interval=1, eval_batches=1, device="cpu")
    summary = train(config, data_dir=data_dir, checkpoint_path=tmp_path / "model.pt")

    text = sample_text(summary["model"], summary["meta"], prompt="a", max_new_tokens=5, seed=0)

    assert text.startswith("a")
    assert set(text) <= {"a", "b"}
    with pytest.raises(ValueError):
        sample_text(summary["model"], summary["meta"], prompt="")
