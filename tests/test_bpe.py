from __future__ import annotations

import json
from pathlib import Path

import pytest

from gpt2scratch.bpe import BASE_VOCAB_SIZE, BPETokenizer

TEXTS = [
    "",
    "hello world",
    "  leading and trailing  ",
    "line one\nline two\r\n\ttabbed\n\n",
    "Le cœur déçu mais l'âme plutôt naïve — à l'œuvre.",
    "Emoji: 😀 😅 🧑‍💻 🇫🇷 and combining accents: e\u0301",
    "日本語のテキストも扱えます。",
    "numbers 1234567890 and punctuation!!! ??? ...",
]


@pytest.mark.parametrize("text", TEXTS)
def test_round_trip_is_exact(text: str) -> None:
    tokenizer = BPETokenizer.train(
        "the quick brown fox jumps over the lazy dog\n" * 20, vocab_size=300
    )

    tokens = tokenizer.encode(text)

    assert tokenizer.decode(tokens) == text


def test_vocabulary_size_and_merges() -> None:
    tokenizer = BPETokenizer.train("ababababab " * 30, vocab_size=260)

    assert tokenizer.vocab_size == BASE_VOCAB_SIZE + tokenizer.merges_count
    assert tokenizer.merges_count <= 4


def test_training_compresses_repetitive_text() -> None:
    text = "ab" * 500
    tokenizer = BPETokenizer.train(text, vocab_size=258)

    tokens = tokenizer.encode(text)

    assert tokenizer.decode(tokens) == text
    assert len(tokens) < len(text) // 2


def test_training_is_deterministic() -> None:
    text = "the quick brown fox jumps over the lazy dog. " * 40
    first = BPETokenizer.train(text, vocab_size=300)
    second = BPETokenizer.train(text, vocab_size=300)

    assert first.merges == second.merges
    assert first.encode(text[:500]) == second.encode(text[:500])


def test_without_merges_tokens_are_bytes() -> None:
    tokenizer = BPETokenizer()

    tokens = tokenizer.encode("hé")

    assert tokens == list("hé".encode())
    assert tokenizer.decode(tokens) == "hé"


def test_encode_is_cache_consistent() -> None:
    tokenizer = BPETokenizer.train("banana bandana " * 50, vocab_size=280)
    text = "banana bandana banana"

    first = tokenizer.encode(text)
    second = tokenizer.encode(text)

    assert first == second
    assert tokenizer.decode(first) == text


def test_save_and_load_round_trip(tmp_path: Path) -> None:
    tokenizer = BPETokenizer.train("to be or not to be " * 30, vocab_size=280)
    path = tmp_path / "nested" / "bpe.json"

    tokenizer.save(path)
    restored = BPETokenizer.load(path)

    assert restored.merges == tokenizer.merges
    assert restored.encode("to be or not to be") == tokenizer.encode("to be or not to be")
    assert json.loads(path.read_text(encoding="utf-8"))["version"] == 1


def test_invalid_files_are_rejected(tmp_path: Path) -> None:
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"version": 2, "merges": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported"):
        BPETokenizer.load(path)

    path.write_text(json.dumps({"version": 1}), encoding="utf-8")
    with pytest.raises(ValueError, match="merge list"):
        BPETokenizer.load(path)

    path.write_text(json.dumps({"version": 1, "merges": [[256, 65]]}), encoding="utf-8")
    with pytest.raises(ValueError, match="do not exist yet"):
        BPETokenizer.load(path)


def test_decode_rejects_invalid_tokens() -> None:
    tokenizer = BPETokenizer()

    with pytest.raises(ValueError):
        tokenizer.decode([999_999])
    with pytest.raises(ValueError):
        tokenizer.decode([1.5])  # type: ignore[list-item]


def test_training_rejects_unusable_input() -> None:
    with pytest.raises(ValueError):
        BPETokenizer.train("abc", vocab_size=256)
    with pytest.raises(ValueError):
        BPETokenizer.train("", vocab_size=300)
    with pytest.raises(ValueError):
        BPETokenizer.train("abc" * 10, vocab_size=300, max_chars=0)


def test_whitespace_runs_stay_intact() -> None:
    tokenizer = BPETokenizer.train("a    b\tc\n\n d" * 20, vocab_size=270)
    text = "a    b\tc\n\n d"

    assert tokenizer.decode(tokenizer.encode(text)) == text
