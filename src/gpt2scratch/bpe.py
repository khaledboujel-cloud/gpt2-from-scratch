"""Byte-level byte-pair encoding, written from scratch.

The algorithm is the one used by GPT-2, minus the regex library-specific
pre-tokenisation: text is split into runs of whitespace and runs of
non-whitespace, and merges are learned inside each run. Splitting keeps spaces
attached to the neighbouring chunk, guarantees that decoding is exact, and lets
encoding cache the result per chunk.

Training is the simple version of BPE: count adjacent pairs, merge the most
frequent one, repeat. It is O(merges x corpus) and therefore runs on a prefix of
the corpus (``max_chars``) rather than the whole thing. That trade-off is stated
in the README; the point of this milestone is a correct, well-tested tokenizer,
not the fastest trainer in the world.

Usage::

    gpt2-bpe --input data/raw/tinyshakespeare.txt --vocab-size 512 --output data/bpe.json
"""

from __future__ import annotations

import argparse
import json
import re
import time
from collections.abc import Iterable, Sequence
from pathlib import Path

BASE_VOCAB_SIZE = 256
SENTINEL = -1
_CHUNK_PATTERN = re.compile(r"\s+|\S+")
_CACHE_LIMIT = 200_000
DEFAULT_VOCAB_SIZE = 512
DEFAULT_MAX_CHARS = 200_000


class BPETokenizer:
    """A byte-level BPE vocabulary defined by an ordered list of merges."""

    def __init__(self, merges: Iterable[Sequence[int]] = ()) -> None:
        self.merges: list[tuple[int, int]] = [(int(a), int(b)) for a, b in merges]
        self._validate_merges()
        self._byte_pieces: list[bytes] = [bytes([index]) for index in range(BASE_VOCAB_SIZE)]
        for left, right in self.merges:
            self._byte_pieces.append(self._byte_pieces[left] + self._byte_pieces[right])
        self._ranks: dict[tuple[int, int], int] = {
            pair: rank for rank, pair in enumerate(self.merges)
        }
        self._cache: dict[str, tuple[int, ...]] = {}

    def _validate_merges(self) -> None:
        for rank, (left, right) in enumerate(self.merges):
            limit = BASE_VOCAB_SIZE + rank
            if not (0 <= left < limit and 0 <= right < limit):
                raise ValueError(
                    f"merge {rank} references token ids {left}, {right} that do not exist yet"
                )

    @property
    def vocab_size(self) -> int:
        return len(self._byte_pieces)

    @property
    def merges_count(self) -> int:
        return len(self.merges)

    # -- training ----------------------------------------------------------

    @classmethod
    def train(
        cls,
        text: str,
        *,
        vocab_size: int = DEFAULT_VOCAB_SIZE,
        max_chars: int = DEFAULT_MAX_CHARS,
        verbose: bool = False,
    ) -> BPETokenizer:
        """Learn merges from a prefix of `text` until the vocabulary is full."""
        if vocab_size <= BASE_VOCAB_SIZE:
            raise ValueError(f"vocab_size must be greater than {BASE_VOCAB_SIZE}")
        if max_chars <= 0:
            raise ValueError("max_chars must be positive")

        sample = text[:max_chars]
        ids: list[int] = []
        for chunk in _CHUNK_PATTERN.findall(sample):
            ids.extend(chunk.encode("utf-8"))
            ids.append(SENTINEL)
        if len(ids) < 2:
            raise ValueError("training text is too short")

        merges: list[tuple[int, int]] = []
        started = time.perf_counter()
        for _ in range(vocab_size - BASE_VOCAB_SIZE):
            counts: dict[tuple[int, int], int] = {}
            previous = ids[0]
            for current in ids[1:]:
                if previous != SENTINEL and current != SENTINEL:
                    pair = (previous, current)
                    counts[pair] = counts.get(pair, 0) + 1
                previous = current
            if not counts:
                break
            # Deterministic tie-break: highest count, then lowest token ids.
            pair = max(counts.items(), key=lambda item: (item[1], -item[0][0], -item[0][1]))[0]
            if counts[pair] < 2:
                break
            new_id = BASE_VOCAB_SIZE + len(merges)
            merges.append(pair)
            ids = _merge_all(ids, pair, new_id)
            if verbose and len(merges) % 64 == 0:
                elapsed = time.perf_counter() - started
                vocab = BASE_VOCAB_SIZE + len(merges)
                print(f"merges {len(merges):>4}  vocab {vocab:>4}  {elapsed:.1f}s")

        return cls(merges)

    # -- encoding ----------------------------------------------------------

    def encode(self, text: str) -> list[int]:
        tokens: list[int] = []
        for chunk in _CHUNK_PATTERN.findall(text):
            cached = self._cache.get(chunk)
            if cached is None:
                cached = tuple(self._encode_chunk(chunk))
                if len(self._cache) >= _CACHE_LIMIT:
                    self._cache.clear()
                self._cache[chunk] = cached
            tokens.extend(cached)
        return tokens

    def _encode_chunk(self, chunk: str) -> list[int]:
        ids = list(chunk.encode("utf-8"))
        while len(ids) > 1:
            best_rank: int | None = None
            best_pair: tuple[int, int] | None = None
            for index in range(len(ids) - 1):
                pair = (ids[index], ids[index + 1])
                rank = self._ranks.get(pair)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_pair = pair
            if best_pair is None or best_rank is None:
                break
            ids = _merge_all(ids, best_pair, BASE_VOCAB_SIZE + best_rank)
        return ids

    def decode(self, tokens: Sequence[int]) -> str:
        pieces: list[bytes] = []
        for token in tokens:
            if not isinstance(token, int):
                raise ValueError(f"token {token!r} is not an integer")
            if not 0 <= token < len(self._byte_pieces):
                raise ValueError(f"token {token} is outside the vocabulary")
            pieces.append(self._byte_pieces[token])
        try:
            return b"".join(pieces).decode("utf-8")
        except UnicodeDecodeError as err:
            raise ValueError("token sequence is not valid UTF-8") from err

    # -- persistence -------------------------------------------------------

    def to_json(self) -> str:
        return json.dumps(
            {
                "version": 1,
                "pattern": _CHUNK_PATTERN.pattern,
                "merges": [list(pair) for pair in self.merges],
            },
            indent=2,
        )

    @classmethod
    def from_json(cls, text: str) -> BPETokenizer:
        payload = json.loads(text)
        if payload.get("version") != 1:
            raise ValueError(f"unsupported tokenizer version {payload.get('version')!r}")
        merges = payload.get("merges")
        if not isinstance(merges, list):
            raise ValueError("tokenizer file has no merge list")
        return cls(merges)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_json(), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> BPETokenizer:
        return cls.from_json(path.read_text(encoding="utf-8"))


def _merge_all(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    """Replace every non-overlapping occurrence of `pair` with `new_id`."""
    left, right = pair
    merged: list[int] = []
    index = 0
    length = len(ids)
    while index < length:
        if index + 1 < length and ids[index] == left and ids[index + 1] == right:
            merged.append(new_id)
            index += 2
        else:
            merged.append(ids[index])
            index += 1
    return merged


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train a byte-level BPE tokenizer.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("data/bpe.json"))
    parser.add_argument("--vocab-size", type=int, default=DEFAULT_VOCAB_SIZE)
    parser.add_argument("--max-chars", type=int, default=DEFAULT_MAX_CHARS)
    parser.add_argument(
        "--text", type=Path, default=None, help="optional text to encode afterwards"
    )
    args = parser.parse_args(argv)

    text = args.input.read_text(encoding="utf-8")
    tokenizer = BPETokenizer.train(
        text,
        vocab_size=args.vocab_size,
        max_chars=args.max_chars,
        verbose=True,
    )
    tokenizer.save(args.output)
    print(f"vocab {tokenizer.vocab_size} ({tokenizer.merges_count} merges) -> {args.output}")

    if args.text is not None:
        sample = args.text.read_text(encoding="utf-8")
        tokens = tokenizer.encode(sample)
        assert tokenizer.decode(tokens) == sample
        ratio = len(sample.encode("utf-8")) / max(1, len(tokens))
        raw_bytes = len(sample.encode("utf-8"))
        print(f"encoded {raw_bytes:,} bytes into {len(tokens):,} tokens ({ratio:.2f} bytes/token)")
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    raise SystemExit(main())
