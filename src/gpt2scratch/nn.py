"""Minimal neural network layers built on :mod:`gpt2scratch.autograd`.

The aim is the same as the autograd engine: make the mechanics visible. Each
layer is a handful of scalars, parameters are plain :class:`Value` objects, and
there is no hidden magic between a call and its gradient.
"""

from __future__ import annotations

import random

from gpt2scratch.autograd import Value, sum_values


class Module:
    """Base class: something with parameters that can be called."""

    def parameters(self) -> list[Value]:
        return []

    def zero_grad(self) -> None:
        for parameter in self.parameters():
            parameter.grad = 0.0

    def __call__(self, inputs: list[Value]) -> list[Value] | Value:
        return self.forward(inputs)

    def forward(self, inputs: list[Value]) -> list[Value] | Value:
        raise NotImplementedError


class Neuron(Module):
    """A single unit: weighted sum, optional tanh."""

    def __init__(
        self,
        inputs: int,
        *,
        activation: bool = True,
        seed: int | None = None,
    ) -> None:
        if inputs <= 0:
            raise ValueError("a neuron needs at least one input")
        rng = random.Random(seed)
        # Uniform in [-1, 1] scaled by 1/sqrt(fan_in): keeps the pre-activation
        # variance roughly constant as the fan-in grows.
        scale = inputs**-0.5
        self.weights = [Value(rng.uniform(-scale, scale), label=f"w{i}") for i in range(inputs)]
        self.bias = Value(0.0, label="b")
        self.activation = activation

    def forward(self, inputs: list[Value]) -> Value:
        if len(inputs) != len(self.weights):
            raise ValueError(f"expected {len(self.weights)} inputs, got {len(inputs)}")
        total = sum_values(
            weight * value for weight, value in zip(self.weights, inputs, strict=True)
        )
        total = total + self.bias
        return total.tanh() if self.activation else total

    def parameters(self) -> list[Value]:
        return [*self.weights, self.bias]

    def __repr__(self) -> str:
        kind = "tanh" if self.activation else "linear"
        return f"Neuron({len(self.weights)}, {kind})"


class Layer(Module):
    """A row of neurons reading the same inputs."""

    def __init__(
        self, inputs: int, outputs: int, *, activation: bool = True, seed: int = 0
    ) -> None:
        self.neurons = [
            Neuron(inputs, activation=activation, seed=seed + index) for index in range(outputs)
        ]

    def forward(self, inputs: list[Value]) -> list[Value]:
        return [neuron(inputs) for neuron in self.neurons]

    def parameters(self) -> list[Value]:
        return [parameter for neuron in self.neurons for parameter in neuron.parameters()]

    def __repr__(self) -> str:
        return f"Layer({len(self.neurons)} neurons)"


class MLP(Module):
    """A stack of layers with tanh hidden activations and linear output.

    A linear output layer is the right default for a softmax classifier and for
    the language model head: the loss applies the softmax itself.
    """

    def __init__(self, sizes: list[int], *, seed: int = 0) -> None:
        if len(sizes) < 2:
            raise ValueError("an MLP needs at least an input and an output size")
        self.layers: list[Layer] = []
        for index in range(len(sizes) - 1):
            last = index == len(sizes) - 2
            self.layers.append(
                Layer(
                    sizes[index],
                    sizes[index + 1],
                    activation=not last,
                    seed=seed + 1000 * index,
                )
            )

    def forward(self, inputs: list[Value]) -> list[Value]:
        activations = inputs
        for layer in self.layers:
            activations = layer(activations)
        return activations

    def parameters(self) -> list[Value]:
        return [parameter for layer in self.layers for parameter in layer.parameters()]

    def __repr__(self) -> str:
        return f"MLP({[len(layer.neurons) for layer in self.layers]})"


def softmax_cross_entropy(logits: list[Value], target: int) -> Value:
    """Cross-entropy of a single example, computed stably in log space."""
    if not logits:
        raise ValueError("logits cannot be empty")
    if not 0 <= target < len(logits):
        raise ValueError(f"target {target} is outside the {len(logits)} classes")
    # Subtract the maximum before exponentiating: exp(large) would overflow
    # float64 long before it would change the result.
    maximum = max(logit.data for logit in logits)
    shifted = [logit - maximum for logit in logits]
    exponentials = [value.exp() for value in shifted]
    total = sum_values(exponentials)
    return -(shifted[target] - total.log())


def sgd_step(parameters: list[Value], learning_rate: float) -> None:
    """Plain gradient descent, in place."""
    if learning_rate <= 0:
        raise ValueError("learning rate must be positive")
    for parameter in parameters:
        parameter.data -= learning_rate * parameter.grad


def mean_loss(losses: list[Value]) -> Value:
    if not losses:
        raise ValueError("cannot average an empty list of losses")
    return sum_values(losses) / len(losses)
