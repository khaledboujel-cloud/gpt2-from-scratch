"""A small reverse-mode automatic differentiation engine.

Every operation records how to push a gradient from its output back to its
inputs. Calling :meth:`Value.backward` walks the graph in reverse topological
order and accumulates gradients, which is exactly what PyTorch does at a much
larger scale.

The engine is intentionally tiny: scalars only, no tensors, no broadcasting. It
exists to make backpropagation explicit and testable before the transformer is
built on top of PyTorch's tensor autograd.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable

Number = int | float


class Value:
    """A scalar node in the computation graph."""

    __slots__ = ("_backward", "_op", "_prev", "data", "grad", "label")

    def __init__(
        self,
        data: Number,
        children: tuple[Value, ...] = (),
        op: str = "",
        label: str | None = None,
    ) -> None:
        self.data = float(data)
        self.grad = 0.0
        self.label = label
        self._prev = children
        self._backward: Callable[[], None] = lambda: None
        self._op = op

    # -- graph helpers -----------------------------------------------------

    def __repr__(self) -> str:
        label = f" {self.label!r}" if self.label else ""
        return f"Value(data={self.data:.6f}, grad={self.grad:.6f}{label})"

    def __add__(self, other: Value | Number) -> Value:
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), "+")

        def _backward() -> None:
            self.grad += out.grad
            other.grad += out.grad

        out._backward = _backward
        return out

    def __radd__(self, other: Value | Number) -> Value:
        return self + other

    def __sub__(self, other: Value | Number) -> Value:
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data - other.data, (self, other), "-")

        def _backward() -> None:
            self.grad += out.grad
            other.grad -= out.grad

        out._backward = _backward
        return out

    def __rsub__(self, other: Value | Number) -> Value:
        return Value(other) - self

    def __neg__(self) -> Value:
        return self * -1

    def __mul__(self, other: Value | Number) -> Value:
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), "*")

        def _backward() -> None:
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad

        out._backward = _backward
        return out

    def __rmul__(self, other: Value | Number) -> Value:
        return self * other

    def __truediv__(self, other: Value | Number) -> Value:
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data / other.data, (self, other), "/")

        def _backward() -> None:
            self.grad += out.grad / other.data
            other.grad -= out.grad * self.data / (other.data * other.data)

        out._backward = _backward
        return out

    def __rtruediv__(self, other: Value | Number) -> Value:
        return Value(other) / self

    def __pow__(self, exponent: Number) -> Value:
        if isinstance(exponent, Value):
            raise TypeError("only constant exponents are supported")
        if self.data == 0.0 and exponent < 1:
            raise ValueError("0 cannot be raised to a negative or fractional power")
        out = Value(self.data**exponent, (self,), f"**{exponent}")

        def _backward() -> None:
            if exponent == 0:
                return
            self.grad += exponent * self.data ** (exponent - 1) * out.grad

        out._backward = _backward
        return out

    def log(self) -> Value:
        if self.data <= 0.0:
            raise ValueError("log is only defined for positive values")
        out = Value(math.log(self.data), (self,), "log")

        def _backward() -> None:
            self.grad += out.grad / self.data

        out._backward = _backward
        return out

    def exp(self) -> Value:
        out = Value(math.exp(self.data), (self,), "exp")

        def _backward() -> None:
            self.grad += out.data * out.grad

        out._backward = _backward
        return out

    def tanh(self) -> Value:
        t = math.tanh(self.data)
        out = Value(t, (self,), "tanh")

        def _backward() -> None:
            self.grad += (1.0 - t * t) * out.grad

        out._backward = _backward
        return out

    def relu(self) -> Value:
        out = Value(max(0.0, self.data), (self,), "relu")

        def _backward() -> None:
            self.grad += (out.data > 0.0) * out.grad

        out._backward = _backward
        return out

    # -- backward pass -----------------------------------------------------

    def backward(self, seed: float = 1.0) -> None:
        """Accumulate gradients for every node that contributed to this one."""
        order: list[Value] = []
        visited: set[int] = set()
        stack: list[tuple[Value, bool]] = [(self, False)]
        while stack:
            node, expanded = stack.pop()
            if expanded:
                order.append(node)
                continue
            if id(node) in visited:
                continue
            visited.add(id(node))
            stack.append((node, True))
            for child in node._prev:
                if id(child) not in visited:
                    stack.append((child, False))

        self.grad = seed
        for node in reversed(order):
            node._backward()

    def zero_grad(self) -> None:
        for node in self.closure():
            node.grad = 0.0

    def closure(self) -> list[Value]:
        """All nodes reachable from this one, including itself."""
        seen: set[int] = set()
        result: list[Value] = []
        stack = [self]
        while stack:
            node = stack.pop()
            if id(node) in seen:
                continue
            seen.add(id(node))
            result.append(node)
            stack.extend(node._prev)
        return result


def sum_values(values: Iterable[Value]) -> Value:
    total = Value(0.0)
    for value in values:
        total = total + value
    return total
