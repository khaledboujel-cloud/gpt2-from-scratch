from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from gpt2scratch.data import (
    META_FILE,
    TRAIN_FILE,
    VAL_FILE,
    CharMeta,
    build_char_dataset,
    download_corpus,
    load_meta,
    load_split,
)

SAMPLE = "Bonjour, ça va? 😀\nOui, très bien!\n"


def test_vocabulary_is_sorted_and_unique() -> None:
    meta = CharMeta(chars="".join(sorted(set(SAMPLE))))

    assert meta.vocab_size == len(set(SAMPLE))
    assert meta.chars == "".join(sorted(set(SAMPLE)))
    assert list(meta.chars) == sorted(meta.chars)


def test_encode_decode_round_trip_including_unicode() -> None:
    meta = CharMeta(chars="".join(sorted(set(SAMPLE))))

    ids = meta.encode(SAMPLE)

    assert all(isinstance(token, int) for token in ids)
    assert meta.decode(ids) == SAMPLE


def test_unknown_characters_are_reported() -> None:
    meta = CharMeta(chars="ab")

    with pytest.raises(ValueError, match="not in the vocabulary"):
        meta.encode("abc")
    with pytest.raises(ValueError, match="not in the vocabulary"):
        meta.decode([0, 5])


def test_build_writes_both_splits_and_the_meta_file(tmp_path: Path) -> None:
    text = SAMPLE * 50

    meta = build_char_dataset(text, tmp_path, val_fraction=0.2)

    assert (tmp_path / TRAIN_FILE).exists()
    assert (tmp_path / VAL_FILE).exists()
    assert load_meta(tmp_path) == meta

    train = load_split(tmp_path, "train")
    val = load_split(tmp_path, "val")
    assert train.dtype == np.uint16
    assert len(train) + len(val) == len(text)
    assert len(val) == pytest.approx(len(text) * 0.2, abs=1)
    assert meta.decode([int(token) for token in train[:40]]) == text[:40]


def test_build_rejects_unusable_input(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        build_char_dataset("", tmp_path)
    with pytest.raises(ValueError):
        build_char_dataset("abc", tmp_path, val_fraction=0.0)
    with pytest.raises(ValueError):
        build_char_dataset("a", tmp_path, val_fraction=0.5)


def test_meta_json_round_trip() -> None:
    meta = CharMeta(chars="aé😀 ")

    restored = CharMeta.from_json(meta.to_json())

    assert restored == meta


def test_existing_download_is_reused(tmp_path: Path) -> None:
    target = tmp_path / "corpus.txt"
    target.write_text("already here", encoding="utf-8")

    result = download_corpus(target, url="https://invalid.invalid/never", min_bytes=1)

    assert result == target
    assert target.read_text(encoding="utf-8") == "already here"


def test_short_download_is_rejected(tmp_path: Path) -> None:
    source = tmp_path / "source.txt"
    source.write_text("too short", encoding="utf-8")

    with pytest.raises(RuntimeError, match="expected at least"):
        download_corpus(tmp_path / "copy.txt", url=source.as_uri(), min_bytes=10_000)


def test_load_split_validates_the_name(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        load_split(tmp_path, "test")


def test_meta_file_is_written_as_utf8(tmp_path: Path) -> None:
    build_char_dataset(SAMPLE * 20, tmp_path)

    assert (tmp_path / META_FILE).read_text(encoding="utf-8") == load_meta(tmp_path).to_json()
