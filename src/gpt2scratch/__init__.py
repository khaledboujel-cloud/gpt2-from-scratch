"""Rebuilding a GPT-2 style language model from first principles.

The package is organised by the order in which the pieces are built:

* :mod:`gpt2scratch.autograd` — a scalar reverse-mode autograd engine;
* :mod:`gpt2scratch.nn` — tiny layers and a cross-entropy loss on top of it;
* :mod:`gpt2scratch.data` — corpus preparation and character-level datasets;
* :mod:`gpt2scratch.bigram` — a PyTorch bigram baseline that proves the
  training loop works before any attention exists;
* :mod:`gpt2scratch.bpe` — a byte-level BPE tokenizer written by hand.
"""

from gpt2scratch.autograd import Value
from gpt2scratch.nn import MLP, Layer, Neuron, softmax_cross_entropy

__all__ = ["MLP", "Layer", "Neuron", "Value", "softmax_cross_entropy"]

__version__ = "0.1.0"
