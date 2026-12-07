---
title: "Micrograd: What It Is, Why Karpathy Built It, and How I Extended It to a Full Tensor Engine"
description: "The history and core idea behind Andrej Karpathy's micrograd, how scalar reverse-mode autograd works under the hood, and how I scaled it into a vectorized NumPy Tensor engine with Conv2d, GELU, Adam, and torch.autograd.gradcheck."
pubDate: 2026-12-08
readTime: "8 min read"
tags: ["micrograd", "autograd", "deep-learning", "numpy", "systems"]
draft: false
---

![Dynamic Autograd Computational Graph](/images/cover-autograd-dag.jpg)

Most engineers learn deep learning from the top down: import PyTorch, stack `nn.Linear` layers, call `loss.backward()`, and let the framework handle the calculus. It works—until something breaks, memory blows up, or you want to understand what is actually executing under the hood.

In **April 2020**, Andrej Karpathy released a tiny open-source repository to fix that gap: **`micrograd`**.

I used `micrograd` as my starting point, built the scalar autograd engine from scratch, and then pushed past its scalar limits—extending it into a vectorized NumPy `Tensor` engine with matrix multiplication, `im2col` 2D convolutions, GELU, Momentum/Adam optimizers, and automated verification against PyTorch's `torch.autograd.gradcheck`.

**Full code, 44 verification tests, and 9 math notes:** [github.com/Sanskar6000/autograd-engine](https://github.com/Sanskar6000/autograd-engine)

---

## What Is Micrograd?

**`micrograd` is a minimalist, scalar-valued reverse-mode automatic differentiation (autograd) engine written in pure Python.**

Instead of operating on multi-dimensional GPU tensors, `micrograd` operates on **individual scalar floating-point numbers**. Every addition, multiplication, power, or ReLU inside a neural network becomes its own tiny node in a dynamic Directed Acyclic Graph (DAG).

The entire library consists of just two files totaling roughly **100–150 lines of Python**:
1. **`engine.py`:** A `Value` class that wraps a scalar float, remembers its parent nodes, and executes reverse-mode backpropagation via topological sort.
2. **`nn.py`:** A PyTorch-flavored neural network API (`Module`, `Neuron`, `Layer`, `MLP`) built directly on top of `Value`.

No C++, no CUDA, no BLAS, no NumPy—just pure Python closures and high-school chain rule.

---

## The History Behind Micrograd

Back in 2020, deep learning frameworks like TensorFlow and PyTorch had grown into massive codebases spanning hundreds of thousands of lines of C++, CUDA, and Python. For software engineers coming into AI, backpropagation felt like a mysterious black box locked inside compiled binaries.

Karpathy built `micrograd` with one goal: **strip away every performance optimization and tensor abstraction to expose the exact algorithmic core of neural network training.**

Two years later, in **2022**, he made `micrograd` the very first episode of his landmark *"Neural Networks: Zero to Hero"* series. That single codebase also became the blueprint for his entire "build to understand" lineage:
- **`micrograd` (2020):** Scalar autograd (~100 lines of Python).
- **`makemore` & `nanoGPT` (2022–2023):** Character models and GPT transformers in clean PyTorch.
- **`llm.c` (2024):** Stripping training down to raw C/CUDA.
- **`microgpt` (2026):** Packing an entire GPT + tokenizer + autograd + Adam into ~200 lines of dependency-free Python.

`micrograd` proved that the mathematical heart of PyTorch isn't magic—it fits on a single screen.

---

## How We Built Part 1: The Scalar Engine (`Value`)

At the core of our `src/engine.py` is `Value`. Every scalar node carries four critical pieces of state:

```python
class Value:
    def __init__(self, data, _children=(), _op='', label=''):
        self.data = float(data)         # Forward numerical value
        self.grad = 0.0                 # d(Loss) / d(this Value)
        self._backward = lambda: None   # Closure applying local chain rule
        self._prev = set(_children)     # Parent nodes in the dynamic DAG
        self._op = _op
        self.label = label
```

Every time regular Python math executes—say `out = a * b`—two things happen automatically:
1. **Forward execution:** Computes `a.data * b.data`.
2. **Graph & closure capture:** Records `(a, b)` in `out._prev` and attaches a tiny `_backward()` closure that locks in references to `a`, `b`, and `out`:

```python
def _backward():
    self.grad += other.data * out.grad
    other.grad += self.data * out.grad
```

Notice the `+=`, not `=`. By the **multivariate chain rule**, if a variable feeds multiple branches (such as `y = x + x`), overwriting with `=` silently destroys half the gradient. Every node must **accumulate** incoming sensitivities across all outgoing paths (which is also why calling `model.zero_grad()` before each training step is mandatory).

When `loss.backward()` runs, it runs a Depth-First Search over `_prev` to construct a **topological ordering**, seeds `loss.grad = 1.0`, and calls `_backward()` in reverse order—guaranteeing every downstream child finishes accumulating before passing gradients upstream.

On top of `Value`, `Neuron`, `Layer`, and `MLP` compose cleanly in ~80 lines of Python.

---

## How We Extended It: Moving From Scalar Micrograd to a Vectorized `Tensor` Engine

Scalar `micrograd` is unmatched for understanding the chain rule, but it hits an immediate memory wall on real workloads.

Feed a single $28 \times 28$ image into a 128-neuron layer, and a scalar engine allocates **over 100,000 Python `Value` objects**, `set` instances, and closures on the heap for one layer. Python spends almost its entire runtime chasing pointers instead of doing math.

To turn this into a practical deep learning engine (`src/tensor.py`, `src/nn.py`, `src/optim.py`), we scaled the exact same DAG architecture from scalar floats to contiguous NumPy `float64` arrays—and solved four real systems problems along the way.

### 1. The Broadcasting Trap (`_unbroadcast`)

In NumPy, adding a `(3, 1)` column vector to a `(1, 4)` row vector silently broadcasts both to `(3, 4)` in the forward pass.

During `.backward()`, `out.grad` comes back as `(3, 4)`—which cannot fit directly into `A.grad` `(3, 1)` or `B.grad` `(1, 4)`.

![Forward Broadcasting vs Backward Unbroadcasting](/images/diagram-broadcasting.jpg)

Because each element of `A` was replicated across 4 columns in the forward pass, its total gradient is the **sum** of all 4 incoming column gradients:

> **Forward stretches $\implies$ Backward sums.**

Our `_unbroadcast(grad, target_shape)` helper collapses extra leading dimensions and sums along any axis where `target_shape` was `1` with `keepdims=True`:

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

We also added a `requires_grad` flag so non-trainable inputs (`X`) skip building backward closures entirely.

### 2. Matrix Multiplication Without Exploding RAM (VJPs)

For $C = A \cdot B$ with $A \in \mathbb{R}^{M \times K}$ and $B \in \mathbb{R}^{K \times N}$, materializing the full mathematical Jacobian $\frac{\partial C}{\partial A}$ at transformer scale ($M=2048, K=4096, N=4096$) would consume **~280 Terabytes of RAM** for a single layer.

Instead, reverse-mode autograd computes **Vector-Jacobian Products (VJPs)** directly from the upstream gradient $\frac{\partial L}{\partial C}$:

$$\frac{\partial L}{\partial A} = \frac{\partial L}{\partial C} \cdot B^T \qquad \frac{\partial L}{\partial B} = A^T \cdot \frac{\partial L}{\partial C}$$

Using `np.swapaxes(..., -1, -2)` generalizes this immediately to batched 3D+ tensor products.

### 3. Vectorizing `Conv2d` With `im2col` & `col2im`

A textbook 2D convolution takes 6–7 nested loops over batch, channels, spatial height/width, and kernel dimensions—painfully slow in Python.

To make `Conv2d` fast, we lowered convolutions to a single BLAS matrix multiplication using **`im2col`**:

![2D Convolution via im2col and col2im](/images/diagram-im2col.jpg)

- **Forward (`im2col_indices`):** Unroll every `(C_in, kH, kW)` receptive-field patch into a row of a 2D matrix `cols`, flatten the weights into `w_flat`, and run `cols @ w_flat.T`.
- **Backward (`col2im_indices`):** Weight gradients are `d_out_flat.T @ cols`; input gradients compute `d_cols = d_out_flat @ w_flat` and fold overlapping patches back into `(N, C_in, H, W)` by **accumulating (`+=`)** gradients on shared pixels.

Across strides `1, 2` and paddings `0, 1, 2`, both forward outputs and gradients match `torch.nn.functional.conv2d` within `< 1e-12`.

### 4. Modern Activations, Optimizers & Passing `torch.autograd.gradcheck`

To complete the stack, we added:
- **Activations & Losses:** `ReLU`, exact (`erf`) and `tanh`-approximate `GELU`, `MSELoss`, and numerically stable `CrossEntropyLoss` (using the log-sum-exp trick).
- **Optimizers (`src/optim.py`):** `SGD` (with Momentum, Nesterov acceleration, and $L_2$ weight decay) and `Adam` (with 1st/2nd moment estimates and $\frac{1}{1 - \beta^t}$ bias correction).

Finally, to prove every `_backward()` closure was mathematically bug-free, we built both a pure-NumPy two-sided finite-difference checker ($O(\epsilon^2)$ truncation error) and a `torch.autograd.Function` bridge (`PyTorchGradcheckWrapper`) that feeds our `Tensor` engine directly into PyTorch's official `torch.autograd.gradcheck`:

![Bridging Custom Tensor Engine into PyTorch gradcheck](/images/diagram-gradcheck.jpg)

Running `gradcheck` caught a real bug on the very first run:

```text
GradcheckError: Backward is not reentrant
```

PyTorch invokes `.backward()` **twice on the same graph** to verify determinism. Because our engine accumulates gradients with `+=`, running `.backward()` twice without clearing intermediate `.grad` fields doubled every gradient. Adding a recursive `reset_grads(ctx.our_out)` pass inside the wrapper fixed reentrancy, and all operations—including multi-layer `Linear -> GELU -> Linear -> ReLU` pipelines and `Conv2d`—now pass `torch.autograd.gradcheck`.

---

## What Building This Taught Me

Starting from Karpathy's ~100-line `micrograd` and extending it into a vectorized `Tensor` engine makes one thing clear:
- **The core autograd engine is surprisingly small.** A dynamic DAG with topological sorting takes a few dozen lines of Python.
- **Shape and memory plumbing is where the real engineering lives.** Unbroadcasting, `im2col`/`col2im`, and reentrant gradient verification are where silent bugs hide.

All source code, 44 pytest verification tests, and 9 step-by-step math notes are open-source here: **[github.com/Sanskar6000/autograd-engine](https://github.com/Sanskar6000/autograd-engine)**.

*Next up: building a minimal decoder-only Transformer in PyTorch with an explicit KV cache to trace what happens during `model.generate()`.*
