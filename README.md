# my-micrograd

A scalar-valued automatic differentiation engine, written from scratch in Python — plus a small neural network library on top of it. No PyTorch, no TensorFlow, no NumPy.

Built by hand while working through Andrej Karpathy's [micrograd video](https://www.youtube.com/watch?v=VMj-3S1tku0). Each piece was implemented before looking at his version.

## What's in here

| File | What it does |
|---|---|
| `src/my_micrograd/engine.py` | The `Value` class — scalar autograd, computational graph, backprop |
| `src/my_micrograd/nn.py` | `Neuron`, `Layer`, `MLP` built on top of `Value` |
| `src/train.py` | Trains a small MLP on a toy dataset |
| `tests/test_engine.py` | Checks the analytic gradients against numerical ones |

## Install

```bash
git clone https://github.com/Tamil-Selvan-Murugesan/my-micrograd
cd my-micrograd
uv sync
```

## Example

```python
from my_micrograd import Value

a = Value(2.0)
b = Value(-3.0)
c = Value(10.0)
d = a * b + c

d.backward()

print(d.data)   # 4.0
print(a.grad)   # -3.0  (dd/da = b)
print(b.grad)   # 2.0   (dd/db = a)
print(c.grad)   # 1.0   (dd/dc = 1)
```

Every `Value` records the values that produced it and the operation that did so, building a graph as the forward pass runs. `backward()` topologically sorts that graph and applies the chain rule in reverse.

## Training an MLP

```bash
uv run src/train.py
```

Weights are initialised randomly, so the exact numbers vary per run, but the loss should fall steadily:

```
0 1.591888960597485
1 0.7127167179554826
2 0.38804697910024677
...
19 0.02564354127658716
```

## Tests

```bash
uv run --with pytest pytest
```

## How it works

Write-up here: [**What actually happens when you call `loss.backward()`**](https://tamil-selvan-murugesan.bearblog.dev/what-actually-happens-when-you-call-loss-backward/)
