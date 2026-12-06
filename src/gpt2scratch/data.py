"""Corpus download and character-level dataset preparation.

The pipeline mirrors what a token-level run needs, at a smaller scale: download
once, tokenise once, write the ids to flat binary files, then memory-map them
during training. Nothing is tokenised twice, and the train/validation split is
a single deterministic cut so results are reproducible.

For the first milestone the "tokeniser" is a character vocabulary, which keeps
the data code independent from BPE while that is still being built.
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

TINY_SHAKESPEARE_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
)
DEFAULT_DATA_DIR = Path("data/processed/tinyshakespeare")
META_FILE = "meta.json"
TRAIN_FILE = "train.bin"
VAL_FILE = "val.bin"
_HTTP_TIMEOUT_SECONDS = 60


@dataclass(frozen=True)
class CharMeta:
    """Character vocabulary of a dataset, stored next to the binary splits."""

    chars: str

    @property
    def vocab_size(self) -> int:
        return len(self.chars)

    @property
    def stoi(self) -> dict[str, int]:
        return {char: index for index, char in enumerate(self.chars)}

    @property
    def itos(self) -> dict[int, str]:
        return {index: char for index, char in enumerate(self.chars)}

    def encode(self, text: str) -> list[int]:
        table = self.stoi
        try:
            return [table[char] for char in text]
        except KeyError as err:
            raise ValueError(f"character {err.args[0]!r} is not in the vocabulary") from err

    def decode(self, tokens: list[int]) -> str:
        table = self.itos
        try:
            return "".join(table[token] for token in tokens)
        except KeyError as err:
            raise ValueError(f"token {err.args[0]} is not in the vocabulary") from err

    def to_json(self) -> str:
        return json.dumps({"chars": self.chars}, ensure_ascii=False, indent=2)

    @classmethod
    def from_json(cls, text: str) -> CharMeta:
        return cls(chars=json.loads(text)["chars"])


def download_corpus(
    destination: Path,
    *,
    url: str = TINY_SHAKESPEARE_URL,
    min_bytes: int = 1_000_000,
) -> Path:
    """Download `url` to `destination` unless it is already there.

    A size floor catches truncated downloads and accidental HTML error pages.
    """
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size >= min_bytes:
        return destination

    request = urllib.request.Request(url, headers={"User-Agent": "gpt2-scratch/0.1"})
    with urllib.request.urlopen(request, timeout=_HTTP_TIMEOUT_SECONDS) as response:
        payload = response.read()
    if len(payload) < min_bytes:
        raise RuntimeError(
            f"downloaded only {len(payload)} bytes from {url}; expected at least {min_bytes}"
        )
    destination.write_bytes(payload)
    return destination


def build_char_dataset(
    text: str,
    out_dir: Path,
    *,
    val_fraction: float = 0.1,
) -> CharMeta:
    """Write `train.bin`, `val.bin` and `meta.json` for a character vocabulary."""
    if not text:
        raise ValueError("dataset text is empty")
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction must be between 0 and 1")

    meta = CharMeta(chars="".join(sorted(set(text))))
    ids = np.asarray(meta.encode(text), dtype=np.uint16)
    if ids.size != len(text):
        raise AssertionError("encoding changed the length of the corpus")

    split = int(len(ids) * (1.0 - val_fraction))
    if split == 0 or split == len(ids):
        raise ValueError("dataset is too small for the requested split")

    out_dir.mkdir(parents=True, exist_ok=True)
    ids[:split].tofile(out_dir / TRAIN_FILE)
    ids[split:].tofile(out_dir / VAL_FILE)
    (out_dir / META_FILE).write_text(meta.to_json(), encoding="utf-8")
    return meta


def load_meta(data_dir: Path) -> CharMeta:
    return CharMeta.from_json((data_dir / META_FILE).read_text(encoding="utf-8"))


def load_split(data_dir: Path, split: str) -> np.ndarray:
    """Memory-map one split; the array is read-only and never copied."""
    if split not in {"train", "val"}:
        raise ValueError(f"unknown split {split!r}")
    path = data_dir / (TRAIN_FILE if split == "train" else VAL_FILE)
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist; run `gpt2-data` first")
    return np.memmap(path, dtype=np.uint16, mode="r")


def prepare(
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    url: str = TINY_SHAKESPEARE_URL,
    val_fraction: float = 0.1,
) -> CharMeta:
    """Download the corpus if needed and build the binary splits."""
    raw_dir = data_dir.parent.parent / "raw"
    raw_path = download_corpus(raw_dir / "tinyshakespeare.txt", url=url)
    text = raw_path.read_text(encoding="utf-8")
    return build_char_dataset(text, data_dir, val_fraction=val_fraction)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare the TinyShakespeare character dataset.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--url", default=TINY_SHAKESPEARE_URL)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    args = parser.parse_args(argv)

    meta = prepare(data_dir=args.data_dir, url=args.url, val_fraction=args.val_fraction)
    train = load_split(args.data_dir, "train")
    val = load_split(args.data_dir, "val")
    print(f"vocabulary: {meta.vocab_size} characters")
    print(f"train tokens: {len(train):,}  val tokens: {len(val):,}")
    print(f"written to {args.data_dir}")
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    raise SystemExit(main())
