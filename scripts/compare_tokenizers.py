#!/usr/bin/env python
"""Compare the hand-written BPE with GPT-2's tokenizer on the same corpus.

The vocabularies are deliberately different sizes (512 versus 50,257), so equal
token counts are not the goal. The comparison checks what should hold: both
tokenizers round-trip exactly, and it records the compression ratio of each so
the gap is a number instead of a feeling.

Usage::

    python scripts/compare_tokenizers.py --corpus data/raw/tinyshakespeare.txt \
        --json benchmarks/tokenizer-comparison.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from gpt2scratch.bpe import BPETokenizer


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=Path("data/raw/tinyshakespeare.txt"))
    parser.add_argument("--vocab-size", type=int, default=512)
    parser.add_argument("--max-chars", type=int, default=120_000)
    parser.add_argument("--eval-chars", type=int, default=200_000)
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args(argv)

    text = args.corpus.read_text(encoding="utf-8")[: args.eval_chars]
    raw_bytes = len(text.encode("utf-8"))

    started = time.perf_counter()
    tokenizer = BPETokenizer.train(text, vocab_size=args.vocab_size, max_chars=args.max_chars)
    train_seconds = time.perf_counter() - started
    ours = tokenizer.encode(text)
    assert tokenizer.decode(ours) == text

    try:
        import tiktoken
    except ImportError:
        print("tiktoken is not installed: pip install -e '.[dev]'")
        return 2
    gpt2 = tiktoken.get_encoding("gpt2")
    reference = gpt2.encode(text)
    assert gpt2.decode(reference) == text

    print(f"corpus: {raw_bytes:,} bytes")
    print(
        f"ours   : vocab {tokenizer.vocab_size:>6}  tokens {len(ours):>9,}"
        f"  {raw_bytes / len(ours):.2f} bytes/token"
    )
    print(
        f"gpt2   : vocab {gpt2.n_vocab:>6}  tokens {len(reference):>9,}"
        f"  {raw_bytes / len(reference):.2f} bytes/token"
    )
    print(f"training time: {train_seconds:.1f}s on {min(len(text), args.max_chars):,} characters")

    if args.json:
        payload = {
            "corpus": args.corpus.as_posix(),
            "bytes": raw_bytes,
            "trained_on_chars": min(len(text), args.max_chars),
            "ours": {
                "vocab_size": tokenizer.vocab_size,
                "tokens": len(ours),
                "bytes_per_token": round(raw_bytes / len(ours), 3),
                "train_seconds": round(train_seconds, 2),
            },
            "gpt2": {
                "vocab_size": gpt2.n_vocab,
                "tokens": len(reference),
                "bytes_per_token": round(raw_bytes / len(reference), 3),
            },
        }
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
