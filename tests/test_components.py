import pytest
import tensorflow as tf
from src.components import (Swish, HardSwish, ResidualConv, SqueezeExcite2D,
                            LabelSmoothingCrossEntropy, FocalLossMulticlass, MacroF1, TopKAccuracy)
from src.models import build_baseline, build_custom, build_transfer


@pytest.mark.parametrize("layer", [Swish(), Swish(True), HardSwish()])
def test_activation(layer):
    x = tf.Variable([-2., -1., 0., 1., 2.])
    with tf.GradientTape() as tape:
        y = layer(x)
        loss = tf.reduce_sum(y)
    grads = tape.gradient(loss, [x] + layer.trainable_variables)
    assert y.shape == x.shape
    expected = x * tf.nn.relu6(x + 3) / 6 if isinstance(layer, HardSwish) else tf.nn.swish(x)
    tf.debugging.assert_near(y, expected)
    for grad in grads:
        assert grad is not None
        tf.debugging.assert_all_finite(grad, "Invalid activation gradient")


@pytest.mark.parametrize("layer", [ResidualConv(), SqueezeExcite2D(16)])
def test_custom_layer(layer):
    x = tf.Variable(tf.random.normal((2, 8, 8, 16)))
    with tf.GradientTape() as tape:
        y = layer(x)
        loss = tf.reduce_sum(y)
    assert y.shape == x.shape
    tf.debugging.assert_all_finite(y, "Invalid output")
    for grad in tape.gradient(loss, [x] + layer.trainable_variables):
        assert grad is not None
        tf.debugging.assert_all_finite(grad, "Invalid gradient")


@pytest.mark.parametrize("loss_fn", [LabelSmoothingCrossEntropy(), FocalLossMulticlass()])
def test_loss(loss_fn):
    y = tf.one_hot([0], 7)
    good = tf.Variable([[2., 0., 0., 0., 0., 0., 0.]])
    bad = tf.constant([[0., 2., 0., 0., 0., 0., 0.]])
    with tf.GradientTape() as tape:
        loss = loss_fn(y, good)
    assert loss < loss_fn(y, bad)
    tf.debugging.assert_all_finite(tape.gradient(loss, good), "Invalid loss gradient")
    tf.debugging.assert_all_finite(loss_fn(y, bad * 1000), "Unstable loss")


def test_metrics():
    metric = MacroF1()
    y = tf.eye(7)
    metric.update_state(y[:3], y[:3])
    metric.update_state(y[3:], y[3:])
    tf.debugging.assert_near(metric.result(), 1.)
    metric.reset_state()
    metric.update_state(y, tf.roll(y, 1, axis=1))
    tf.debugging.assert_near(metric.result(), 0.)
    for k in [1, 5]:
        top = TopKAccuracy(k)
        top.update_state(y, y)
        tf.debugging.assert_near(top.result(), 1.)


def test_smoke():
    for model in [build_baseline(), build_custom(), build_custom(use_custom=False)]:
        assert model(tf.zeros((2, 48, 48, 1))).shape == (2, 7)
    model, _ = build_transfer(weights=None)
    assert model(tf.zeros((1, 224, 224, 3))).shape == (1, 7)
