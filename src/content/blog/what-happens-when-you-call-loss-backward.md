---
title: "What Actually Happens When You Call loss.backward()?"
description: "Tracing reverse-mode automatic differentiation hop by hop — from a scalar DAG to a vectorized Tensor engine with im2col convolutions and torch.autograd.gradcheck."
pubDate: 2026-12-08
readTime: "7 min read"
tags: ["autograd", "deep-learning", "numpy", "systems"]
draft: false
---

![Dynamic Autograd Computational Graph](/images/cover-autograd-dag.jpg)

When you train a model in PyTorch, the entire backward pass hides behind a single line:

```python
loss.backward()
```

You call it, and milliseconds later every weight matrix in your network has its exact gradient populated in `.grad`.

I wanted to stop treating that line as magic. So I built an autograd and neural network engine from scratch using only Python and NumPy—then wired it directly into PyTorch's `torch.autograd.gradcheck` to prove every derivative mathematically.

**Code & 44 verification tests:** [github.com/Sanskar6000/autograd-engine](https://github.com/Sanskar6000/autograd-engine)

Let's trace what actually happens in memory, hop by hop, from the moment an operation runs forward to the moment `.grad` is updated.

---

## Hop 1: The Forward Pass Leaves Breadcrumbs in Memory

A dynamic autograd engine ("define-by-run") doesn't compile a graph ahead of time. It builds a Directed Acyclic Graph (DAG) silently while your regular Python math executes.

At the smallest level (like Karpathy's `micrograd`), every number is wrapped in a `Value` node carrying four things:

```python
class Value:
    def __init__(self, data, _children=(), _op=''):
        self.data = float(data)
        self.grad = 0.0
        self._backward = lambda: None
        self._prev = set(_children)
        self._op = _op
```

The exact moment you write `out = a * b`, two things happen:

1. Forward math executes (`a.data * b.data`).
2. A tiny closure `_backward()` is attached to `out` that locks in references to `a`, `b`, and `out`, encoding the local chain rule:

```python
def _backward():
    self.grad += other.data * out.grad
    other.grad += self.data * out.grad
```

Notice the `+=`, not `=`. If a variable flows into two branches (like `y = x + x`), overwriting with `=` silently deletes half the gradient. The multivariate chain rule requires **accumulating** sensitivities across every outgoing path.

When `loss.backward()` finally runs, it performs a Depth-First Search over `_prev` to build a **topological ordering**, seeds `loss.grad = 1.0`, and invokes `_backward()` in reverse order so every downstream node finishes accumulating before passing sensitivities upstream.

---

## Hop 2: Why Scalars Hit a Memory Wall (Moving to `Tensor`)

Scalar graphs make the chain rule obvious, and immediately collapse under real workloads.

Pass a single $28 \times 28$ image into a 128-neuron linear layer and a scalar engine allocates **100,000+ Python `Value` objects**, `set` instances, and lambda closures on the heap for one layer. Python spends almost its entire budget chasing pointers instead of multiplying floats.

In `src/tensor.py`, we replace scalar floats with contiguous NumPy `float64` arrays:

- **One DAG node = one entire $N$-dimensional array.**
- **`requires_grad` gating:** Raw inputs (`X`) set `requires_grad=False`, so forward ops between non-trainable tensors skip allocating `_backward` closures altogether.

That single shift brings two immediate math problems in the backward pass: **broadcasting** and **Jacobians**.

---

## Hop 3: The Broadcasting Trap (`_unbroadcast`)

In the forward pass, NumPy silently stretches smaller arrays to match larger ones:

```python
A = Tensor([[1.0], [2.0], [3.0]], requires_grad=True)       # (3, 1)
B = Tensor([[10.0, 20.0, 30.0, 40.0]], requires_grad=True)  # (1, 4)
C = A + B                                                   # (3, 4)
```

During `.backward()`, `out.grad` arrives with shape `(3, 4)`—which doesn't fit into `A.grad` `(3, 1)` or `B.grad` `(1, 4)`.

![Forward Broadcasting vs Backward Unbroadcasting](/images/diagram-broadcasting.jpg)

Because each element of `A` was replicated across 4 columns in the forward pass, its total gradient is the **sum** of all 4 incoming column gradients. The rule is always symmetric:

> **Forward stretches $\implies$ Backward sums.**

Our `_unbroadcast(grad, target_shape)` helper handles arbitrary ranks in two passes:

1. Sum out any extra leading dimensions prepended during broadcasting.
2. Sum (with `keepdims=True`) along any axis where the original `target_shape` had size `1` while `grad` had size `> 1`.

```python
def _unbroadcast(grad: np.ndarray, target_shape: tuple) -> np.ndarray:
    if grad.shape == target_shape:
        return grad

    if grad.ndim > len(target_shape):
        leading_axes = tuple(range(grad.ndim - len(target_shape)))
        grad = np.sum(grad, axis=leading_axes)

    axes_to_sum = [
        i for i, (g_dim, t_dim) in enumerate(zip(grad.shape, target_shape))
        if t_dim == 1 and g_dim > 1
    ]
    if axes_to_sum:
        grad = np.sum(grad, axis=tuple(axes_to_sum), keepdims=True)

    return grad.reshape(target_shape)
```

---

## Hop 4: Matrix Multiplication Without Exploding RAM (VJPs)

For $C = A \cdot B$ where $A \in \mathbb{R}^{M \times K}$ and $B \in \mathbb{R}^{K \times N}$, textbook calculus asks for the Jacobian $\frac{\partial C}{\partial A}$.

At transformer scale ($M=2048, K=4096, N=4096$), the full Jacobian contains $(M \cdot N) \times (M \cdot K) \approx 7 \times 10^{13}$ floats—**~280 Terabytes of RAM for a single layer**.

Reverse-mode autograd never materializes the Jacobian. Given the upstream scalar-loss gradient $\frac{\partial L}{\partial C}$ of shape `(M, N)`, we compute the **Vector-Jacobian Product (VJP)** directly:

$$\frac{\partial L}{\partial A} = \frac{\partial L}{\partial C} \cdot B^T \qquad \frac{\partial L}{\partial B} = A^T \cdot \frac{\partial L}{\partial C}$$

Check the shapes: `(M, N) @ (N, K) -> (M, K)` and `(K, M) @ (M, N) -> (K, N)`. Swapping the last two axes (`np.swapaxes(..., -1, -2)`) extends this cleanly to batched 3D+ multiplications, with `_unbroadcast` collapsing any broadcasted batch dimensions.

---

## Hop 5: Turning 7-Loop `Conv2d` Into One Matrix Multiply (`im2col` / `col2im`)

Writing 2D convolution naively takes 6–7 nested Python loops over batch, channels, spatial height/width, and kernel height/width—painfully slow even on tiny $8 \times 8$ tensors.

Instead, `src/tensor.py` lowers convolution to a single BLAS GEMM via `im2col`:

![2D Convolution via im2col and col2im](/images/diagram-im2col.jpg)

1. **Forward (`im2col_indices`):** Unroll every `(C_in, kH, kW)` receptive-field patch into a row of a 2D matrix `cols` of shape `(N * H_out * W_out, C_in * kH * kW)`. Flatten the kernel weights into `(C_out, C_in * kH * kW)`. Now the entire convolution is just:
   ```python
   out = cols @ w_flat.T
   ```
2. **Backward (`col2im_indices`):**
   - Weight gradient: `d_out_flat.T @ cols`
   - Bias gradient: `np.sum(out.grad, axis=(0, 2, 3))`
   - Input gradient: compute `d_cols = d_out_flat @ w_flat`, then fold it back into `(N, C_in, H, W)` by **accumulating (`+=`)** overlapping patches back onto shared pixels and slicing off padding.

Across strides `1, 2` and paddings `0, 1, 2`, both forward values and gradients match `torch.nn.functional.conv2d` within `< 1e-12`.

---

## Hop 6: GELU, Optimizers, and The Bug `gradcheck` Caught

On top of the tensor DAG, I added `Linear`, `Conv2d`, `ReLU`, `GELU` (both exact `erf` and tanh approximation), `MSELoss`, numerically stable `CrossEntropyLoss` (log-sum-exp trick), `SGD` with Momentum/Nesterov, and `Adam` (with $\frac{1}{1 - \beta^t}$ cold-start bias correction).

To verify nothing was subtly broken inside `_backward()`, I bridged our `Tensor` engine directly into PyTorch's `torch.autograd.gradcheck` via a custom `torch.autograd.Function`:

![Bridging Custom Tensor Engine into PyTorch gradcheck](/images/diagram-gradcheck.jpg)

The very first run immediately failed with:

```text
GradcheckError: Backward is not reentrant
```

Why? PyTorch's `gradcheck` executes `.backward()` **twice on the exact same graph** to verify determinism. Because autograd accumulates gradients with `+=`, calling `.backward()` a second time without wiping intermediate `.grad` tensors doubled every gradient.

Adding a recursive `reset_grads(ctx.our_out)` traversal inside `PyTorchGradcheckWrapper.backward` fixed reentrancy—and `matmul`, `conv2d`, `relu`, exact/approx `gelu`, and multi-layer MLP pipelines all passed `torch.autograd.gradcheck` against two-sided central finite differences ($O(\epsilon^2)$ truncation error).

---

## Takeaways

Building `.backward()` from scratch changes how you look at deep learning frameworks:

- **Autograd is small.** The core dynamic DAG + topological sort is ~40 lines of Python.
- **Shape plumbing is the real work.** `_unbroadcast`, `im2col`/`col2im`, and tensor transposes are where subtle gradient bugs hide.
- **`gradcheck` is non-negotiable.** Forward tests won't catch a missing `+=` or a bad axis sum; numerical finite differences in `float64` will.

All code, 44 pytest checks, and 9 detailed math notes live here: **[github.com/Sanskar6000/autograd-engine](https://github.com/Sanskar6000/autograd-engine)**.

*Next up: tracing what happens inside `model.generate()` by building a Transformer with a hand-rolled KV cache from scratch.*
