from __future__ import annotations

import math

import pytest

from gpt2scratch.autograd import Value
from gpt2scratch.nn import MLP, Layer, Neuron, mean_loss, sgd_step, softmax_cross_entropy


def test_neuron_shapes_and_parameters() -> None:
    neuron = Neuron(3)

    output = neuron([Value(1.0), Value(2.0), Value(-1.0)])

    assert isinstance(output, Value)
    assert len(neuron.parameters()) == 4  # three weights and a bias


def test_neuron_rejects_wrong_input_count() -> None:
    with pytest.raises(ValueError):
        Neuron(3)([Value(1.0)])


def test_linear_neuron_returns_the_raw_sum() -> None:
    neuron = Neuron(2, activation=False, seed=0)
    neuron.weights[0].data = 2.0
    neuron.weights[1].data = -1.0
    neuron.bias.data = 0.5

    output = neuron([Value(3.0), Value(1.0)])

    assert output.data == pytest.approx(5.5)


def test_layer_and_mlp_parameter_counts() -> None:
    layer = Layer(2, 4, seed=1)

    assert len(layer([Value(1.0), Value(2.0)])) == 4
    assert len(layer.parameters()) == 4 * 3

    mlp = MLP([2, 4, 2], seed=1)
    # 4 inputs of 2+1, then 2 inputs of 4+1
    assert len(mlp.parameters()) == 4 * 3 + 2 * 5
    assert len(mlp([Value(1.0), Value(2.0)])) == 2


def test_mlp_requires_two_sizes() -> None:
    with pytest.raises(ValueError):
        MLP([3])


def test_cross_entropy_matches_the_analytic_value() -> None:
    logits = [Value(1.0), Value(2.0), Value(3.0)]

    loss = softmax_cross_entropy(logits, target=2)

    expected = math.log(math.exp(1) + math.exp(2) + math.exp(3)) - 3.0
    assert loss.data == pytest.approx(expected)


def test_cross_entropy_is_invariant_to_a_constant_shift() -> None:
    base = softmax_cross_entropy([Value(1.0), Value(2.0), Value(3.0)], 1)
    shifted = softmax_cross_entropy([Value(101.0), Value(102.0), Value(103.0)], 1)

    assert shifted.data == pytest.approx(base.data)


def test_cross_entropy_gradient_matches_numeric_difference() -> None:
    def loss_at(x: float) -> float:
        return softmax_cross_entropy([Value(x), Value(1.0), Value(-1.0)], 0).data

    logit = Value(0.5)
    softmax_cross_entropy([logit, Value(1.0), Value(-1.0)], 0).backward()

    eps = 1e-6
    numeric = (loss_at(0.5 + eps) - loss_at(0.5 - eps)) / (2 * eps)
    assert logit.grad == pytest.approx(numeric, abs=1e-5)


def test_cross_entropy_rejects_bad_targets() -> None:
    with pytest.raises(ValueError):
        softmax_cross_entropy([Value(1.0)], 1)
    with pytest.raises(ValueError):
        softmax_cross_entropy([], 0)


def test_sgd_step_moves_against_the_gradient() -> None:
    parameter = Value(1.0)
    (parameter * 5.0).backward()

    sgd_step([parameter], learning_rate=0.1)

    assert parameter.data == pytest.approx(0.5)
    assert parameter.grad == pytest.approx(5.0)


def test_sgd_rejects_non_positive_learning_rate() -> None:
    with pytest.raises(ValueError):
        sgd_step([Value(1.0)], 0.0)


def test_mean_loss() -> None:
    assert mean_loss([Value(1.0), Value(3.0)]).data == pytest.approx(2.0)
    with pytest.raises(ValueError):
        mean_loss([])


def test_mlp_learns_xor() -> None:
    """The classic non-linearly-separable toy problem."""
    inputs = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]
    targets = [0, 1, 1, 0]

    model = MLP([2, 6, 2], seed=42)
    parameters = model.parameters()

    losses: list[float] = []
    for _ in range(1200):
        outputs = [
            softmax_cross_entropy(model([Value(a), Value(b)]), target)
            for (a, b), target in zip(inputs, targets, strict=True)
        ]
        loss = mean_loss(outputs)
        model.zero_grad()
        loss.backward()
        sgd_step(parameters, learning_rate=0.2)
        losses.append(loss.data)

    assert losses[-1] < 0.05, f"final loss {losses[-1]:.4f} is too high"
    assert losses[0] > losses[-1]
    for (a, b), target in zip(inputs, targets, strict=True):
        output = model([Value(a), Value(b)])
        prediction = max(range(2), key=lambda index: output[index].data)
        assert prediction == target
