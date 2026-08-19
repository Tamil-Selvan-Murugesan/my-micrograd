"""Numerical gradient checks for the Value engine."""
from my_micrograd.engine import Value


def build(vals):
    a, b, c = [Value(v) for v in vals]
    # exercises +, -, *, /, **, exp, tanh, and a node reused several times
    out = (a * b + c.tanh()) * (a ** 3) + (b / c) + (a - b).exp() + (2 - a) + (4 / c)
    return [a, b, c], out


def numeric_grad(vals, i, eps=1e-6):
    up, down = list(vals), list(vals)
    up[i] += eps
    down[i] -= eps
    return (build(up)[1].data - build(down)[1].data) / (2 * eps)


def test_gradients_match_numerical():
    vals = [1.5, -2.0, 3.0]
    params, out = build(vals)
    out.backward()
    for i, p in enumerate(params):
        assert abs(p.grad - numeric_grad(vals, i)) < 1e-4


def test_reverse_ops():
    a = Value(4.0)
    assert (10 - a).data == 6.0
    assert (10 / Value(2.0)).data == 5.0
    assert (10 + a).data == 14.0
    assert (10 * a).data == 40.0


def test_gradient_accumulates_for_reused_node():
    a = Value(3.0)
    (a + a).backward()
    assert a.grad == 2.0
