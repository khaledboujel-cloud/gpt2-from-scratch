# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-06

Foundations: the parts a transformer needs before it can be trusted.

### Added

- Scalar reverse-mode autograd engine (`Value`) with addition, subtraction,
  multiplication, division, powers, `exp`, `log`, `tanh` and ReLU. The backward
  pass uses an iterative reverse topological order and accumulates gradients on
  reused nodes.
- Tiny neural network layers on top of the engine: `Neuron`, `Layer`, `MLP`,
  numerically stable softmax cross-entropy, SGD and mean loss.
- Character-level data pipeline: TinyShakespeare download, deterministic 90/10
  split, `uint16` binary files and memory-mapped loading.
- PyTorch bigram language model with a complete training loop (AdamW, periodic
  evaluation, checkpointing), temperature/top-k sampling and a `--sample-only`
  mode. Small embedding initialisation keeps the first loss at `ln(vocab_size)`.
- Hand-written byte-level BPE tokenizer: training, encoding with a per-chunk
  cache, decoding, JSON persistence and merge validation.
- Comparison script against GPT-2's tokenizer, with a JSON result file.
- 73 tests and CI on Python 3.11-3.13.

### Verified

- Nine autograd expressions match central finite differences; a 2,000-node
  graph backpropagates without recursion.
- The MLP learns XOR to below 0.05 loss with all four cases correct.
- The bigram drops TinyShakespeare validation loss from 4.1649 to 2.4573 in
  3,000 steps and 2.3 s on CPU.
- BPE round-trips ASCII, French accents, emoji with zero-width joiners, CJK,
  combining marks and empty input; training and persistence are deterministic.
- On 200,000 bytes of TinyShakespeare, the 512-token tokenizer produces 1.66
  bytes per token against 3.29 for GPT-2's 50,257-token vocabulary.

### Notes

- The development machine has no CUDA device; the 124M training milestone will
  be run on rented hardware and reported with its configuration.
- The transformer block, the full training loop and evaluation suites are the
  next milestone and are not part of this release.
