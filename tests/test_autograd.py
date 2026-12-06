from __future__ import annotations

import math

import pytest

from gpt2scratch.autograd import Value, sum_values


def numeric_gradient(build, x: float, eps: float = 1e-6) -> float:
    """Central difference of a scalar function built twice, once per side."""
    plus = build(Value(x + eps)).data
    minus = build(Value(x - eps)).data
    return (plus - minus) / (2 * eps)


def assert_gradient_matches(build, x: float, tolerance: float = 1e-5) -> None:
    node = Value(x)
    build(node).backward()
    assert node.grad == pytest.approx(numeric_gradient(build, x), abs=tolerance)


def test_add_mul_and_chain_rule() -> None:
    a, b = Value(2.0), Value(-3.0)
    c = a * b
    d = c + a

    d.backward()

    # d = a*b + a, so dd/da = b + 1 and dd/db = a
    assert a.grad == pytest.approx(-2.0)
    assert b.grad == pytest.approx(2.0)
    assert d.data == pytest.approx(-4.0)


@pytest.mark.parametrize(
    "build",
    [
        lambda x: (x * 3.0 + 1.0) * (x - 2.0),
        lambda x: 5.0 - x * x,
        lambda x: (x + 1.0) / (x * x + 2.0),
        lambda x: 1.0 / (x + 3.0),
        lambda x: x**3 - 2.0 * x,
        lambda x: ((x * 2.0 + 1.0).tanh() + 2.0).log(),
        lambda x: (x - 0.5).exp() / (1.0 + (x - 0.5).exp()),
        lambda x: (x + 1.0).relu(),
        lambda x: (x - 1.0).relu() + x,
    ],
)
def test_operations_match_numeric_gradient(build) -> None:
    assert_gradient_matches(build, 1.7)


def test_power_of_zero_has_no_gradient() -> None:
    x = Value(2.0)

    y = x**0

    y.backward()
    assert x.grad == 0.0
    assert y.data == 1.0


def test_reused_nodes_accumulate_gradients() -> None:
    x = Value(3.0)

    y = x * x + x

    y.backward()
    assert x.grad == pytest.approx(7.0)


def test_diamond_graph_accumulates_once_per_path() -> None:
    x = Value(1.5)
    left = x * 2.0
    right = x * 3.0

    (left + right).backward()

    assert x.grad == pytest.approx(5.0)


def test_backward_seed_scales_the_gradient() -> None:
    x = Value(2.0)

    (x * 3.0).backward(seed=2.0)

    assert x.grad == pytest.approx(6.0)


def test_deep_graph_does_not_recurse() -> None:
    x = Value(1.0)
    y = x
    for _ in range(2000):
        y = y + 1.0

    y.backward()

    assert x.grad == pytest.approx(1.0)
    assert y.data == pytest.approx(2001.0)


def test_zero_grad_clears_every_node() -> None:
    a = Value(1.0)
    b = Value(2.0)
    c = a * b + a

    c.backward()
    c.zero_grad()

    assert a.grad == 0.0
    assert b.grad == 0.0


def test_sum_values() -> None:
    values = [Value(1.0), Value(2.0), Value(3.0)]

    total = sum_values(values)
    total.backward()

    assert total.data == pytest.approx(6.0)
    assert all(value.grad == pytest.approx(1.0) for value in values)


def test_log_requires_positive_input() -> None:
    with pytest.raises(ValueError):
        Value(0.0).log()
    with pytest.raises(ValueError):
        Value(-1.0).log()


def test_fractional_power_of_zero_is_rejected() -> None:
    with pytest.raises(ValueError):
        Value(0.0) ** 0.5


def test_python_scalars_work_on_both_sides() -> None:
    x = Value(2.0)

    left = 1.0 - x
    right = 1.0 / x

    assert left.data == pytest.approx(-1.0)
    assert right.data == pytest.approx(0.5)


def test_tanh_gradient_never_exceeds_one() -> None:
    x = Value(0.0)

    x.tanh().backward()

    assert x.grad == pytest.approx(1.0)
    assert math.isfinite(x.grad)
