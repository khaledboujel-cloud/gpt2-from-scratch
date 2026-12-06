# gpt2-from-scratch

Rebuilding a GPT-2 style language model from first principles: autograd, a
byte-level BPE tokenizer, the transformer, the training loop and the evaluation
harness, each written and tested before the next one is added.

The destination is a reproduced GPT-2 small (124M parameters) with a validation
loss comparable to the original, then a small instruction-tuned assistant. The
repository is organised so that every milestone is usable and measured on its
own.

## Status

| # | Milestone | State |
| --- | --- | --- |
| 1 | Scalar autograd engine and a model that demonstrably learns | done |
| 1b | Character-level bigram baseline on TinyShakespeare | done |
| 2 | Hand-written byte-level BPE, exact round-trip, compared with GPT-2 | done |
| 3 | Data pipeline: download, tokenise once, binary splits, batched loading | partial (TinyShakespeare) |
| 4 | Decoder-only transformer: attention, MLP, LayerNorm, weight tying | not started |
| 5 | Full training loop: warmup, cosine decay, clipping, accumulation, bf16 | bigram loop only |
| 6 | Sampling with temperature, top-k, top-p and a KV cache | bigram sampling only |
| 7 | Validation loss, perplexity, HellaSwag, GPT-2 weight loading | bigram loss only |
| 8 | Modern blocks: RoPE, RMSNorm, SwiGLU, grouped-query attention | not started |
| 9 | Supervised fine-tuning into a small assistant | not started |

There is no transformer yet, and this README does not claim otherwise. What
exists is the foundation the transformer will be judged against: a tested
autograd engine, a proven training loop, and a tokenizer that round-trips any
UTF-8 input exactly.

## Why this order

A language model is a stack of assumptions. If the tokenizer drops a byte, the
loss is wrong. If the training loop mis-handles a mask, the model learns to
cheat. Building and measuring the small pieces first makes each later failure
local and diagnosable, and it makes the final numbers trustworthy.

The autograd engine is not used by the transformer (PyTorch handles that), but
it is the reason the backward pass is not a black box: the same chain rule is
implemented here in about two hundred lines, checked numerically, and used to
train a network that solves XOR.

## Architecture

```
src/gpt2scratch/
├── autograd.py     Value, reverse-mode backward, gradient accumulation
├── nn.py           Neuron, Layer, MLP, softmax cross-entropy, SGD
├── data.py         corpus download, character vocabulary, .bin splits
├── bigram.py       PyTorch bigram model, training loop, sampling, checkpoints
└── bpe.py          byte-level BPE: train, encode, decode, save, load

tests/              73 tests: gradients, learning, batching, unicode, persistence
scripts/
└── compare_tokenizers.py   ours versus GPT-2's tokenizer on the same bytes
benchmarks/         machine-readable results
data/bpe.json       tokenizer trained on TinyShakespeare (512 tokens)
```

## Installation

```bash
git clone git@github.com:khaledboujel-cloud/gpt2-from-scratch.git
cd gpt2-from-scratch
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

On a CPU-only machine, install the CPU wheel first so pip does not pull the
CUDA build:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
```

The code runs on CPU for tests and on CUDA for training; the device is selected
automatically and can be forced with `--device cpu` or `--device cuda`.

## Quick start

```bash
# 1. Download TinyShakespeare and write the character-level binary splits
gpt2-data

# 2. Train the bigram baseline (a few seconds on CPU)
gpt2-bigram --steps 3000

# 3. Train a 512-token BPE vocabulary
gpt2-bpe --input data/raw/tinyshakespeare.txt --vocab-size 512 --max-chars 120000 \
    --output data/bpe.json

# 4. Compare it with GPT-2's tokenizer
python scripts/compare_tokenizers.py --corpus data/raw/tinyshakespeare.txt \
    --max-chars 120000
```

`gpt2-bigram --sample-only checkpoints/bigram.pt --sample-tokens 300` samples
from a saved checkpoint.

## Results

### The training loop learns (TinyShakespeare, character level)

65-character vocabulary, 1,003,854 training tokens, 111,540 validation tokens,
3,000 steps, batch 256, AdamW, CPU.

| Step | Train loss | Validation loss |
| --- | --- | --- |
| 1 | 4.1647 | 4.1649 |
| 500 | 2.5721 | 2.5564 |
| 1,500 | 2.4901 | 2.4819 |
| 3,000 | 2.4433 | 2.4573 |

A uniform guess over 65 characters costs `ln(65) = 4.17`, which is exactly where
the model starts. The final loss is 2.46, so the loop, the loss and the
optimiser all work. Total training time: 2.3 s. The sample text is bigram-level
gibberish, as expected from a one-token context.

### Tokenizer (TinyShakespeare, 200,000 bytes)

| Tokenizer | Vocabulary | Tokens | Bytes per token |
| --- | --- | --- | --- |
| ours (BPE, trained on 120k chars) | 512 | 120,548 | 1.66 |
| GPT-2 (tiktoken) | 50,257 | 60,826 | 3.29 |

Both tokenizers round-trip the corpus exactly; the script asserts it. GPT-2
compresses twice as well because its vocabulary is roughly a hundred times
larger. Closing that gap is a matter of vocabulary size and training data, not
of correctness, and the comparison is recorded in
`benchmarks/tokenizer-comparison.json`.

On the full 1,115,394-byte corpus, the shipped 512-token tokenizer produces
714,359 tokens (1.56 bytes per token) and round-trips it exactly. Training it
took about 5 s on 120,000 characters.

## Design notes

**Autograd.** Each operation stores a closure that pushes the output gradient
back to its inputs; `backward` builds a reverse topological order iteratively so
a deep graph cannot overflow the stack, and gradients accumulate on reused
nodes. Every operation is checked against a central finite difference, and the
MLP is checked by learning XOR.

**BPE.** Text is split into runs of whitespace and runs of non-whitespace.
Merges are learned inside those runs and encoding caches the result per run,
which keeps decoding exact (no byte is added or lost) and makes encoding fast on
natural text. Ties between equally frequent pairs are broken by token id, so
training is deterministic.

**Initialisation.** The bigram embedding starts with `N(0, 0.02²)` rather than
PyTorch's default, so the first loss is `ln(vocab_size)` instead of an arbitrary
confident guess. The transformer will use the same scale.

## Testing

```bash
pytest                    # 73 tests
ruff check .              # lint
ruff format --check .     # formatting
```

The suite covers:

- **Gradient correctness**: nine composite expressions compared with central
  differences, gradient accumulation on reused nodes, a 2,000-node chain.
- **Learning**: XOR to below 0.05 loss with all four examples correct; the
  bigram reaching below 0.1 on a deterministic two-token cycle.
- **Shapes and losses**: attention-free tensor shapes, cross-entropy against its
  analytic value, invariance to a constant logit shift.
- **Unicode**: round-trip of accents, emoji with zero-width joiners, CJK,
  combining marks, empty strings and whitespace-heavy text.
- **Persistence and determinism**: checkpoints reproduce logits exactly,
  tokenizer files reload to identical merges, training and sampling are
  reproducible under a seed.

## Roadmap

Each step is gated by a measurable check, not by "it runs".

1. **Transformer block** — causal self-attention, MLP, LayerNorm, residuals,
   weight tying, GPT-2 style initialisation. Gate: the causal mask test (changing
   a future token cannot change an earlier position's logits) and overfitting a
   single batch to near-zero loss.
2. **Training loop** — AdamW with weight decay, warmup and cosine decay, gradient
   clipping and accumulation, bf16 autocast, `torch.compile`, checkpoints and
   resume. Gate: identical loss curve within tolerance for a resumed run.
3. **Generation** — temperature, top-k, top-p and a KV cache. Gate: cached and
   uncached generation produce identical tokens for the same seed.
4. **Scaling** — small model first, then GPT-2 small. Gate: validation loss and
   perplexity curves, and HellaSwag accuracy comparable to the reference.
5. **Correctness proof** — load OpenAI's GPT-2 weights into this architecture
   and match its outputs. Gate: token-level agreement on held-out prompts.
6. **Modernisation and fine-tuning** — RoPE, RMSNorm, SwiGLU and grouped-query
   attention as measured ablations, then supervised fine-tuning with optional
   LoRA.

The 124M run needs a CUDA GPU; this development machine is CPU-only, so the
scaling milestone is planned for rented hardware or Colab and will be reported
with its exact configuration.

## Reproducibility

- Splits are a deterministic 90/10 cut of the corpus.
- Datasets are tokenised once and memory-mapped afterwards.
- Tokenizer ties are broken deterministically; training and sampling take a seed.
- Benchmark results are JSON files written next to the scripts that produce them.

## License

MIT. See [LICENSE](LICENSE).
