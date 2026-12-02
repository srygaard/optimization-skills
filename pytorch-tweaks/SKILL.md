---
name: pytorch-tweaks
description: >-
  One-line PyTorch settings that speed up training or inference or cut GPU
  memory, each a flag, env var or context manager: TF32, autocast,
  cudnn.benchmark, PYTORCH_ALLOC_CONF allocator options, inference_mode,
  zero_grad(set_to_none=True), fill_uninitialized_memory. Use when reviewing
  a script for cheap wins or when one of these settings comes up.
metadata:
  version: 1.0.0
---

# PyTorch one-line tweaks

Most of these are off by default for a reason: they are experimental, or
trade precision, reproducibility or debuggability for speed. Read the caveats,
change one at a time, and time the step before and after. Each heading links
the PyTorch 2.15 docs, checked 2026-12-02.

## [TF32 for FP32 matmuls and convolutions](https://docs.pytorch.org/docs/2.15/notes/cuda.html)

```python
torch.backends.cuda.matmul.fp32_precision = "tf32"
torch.backends.cudnn.conv.fp32_precision = "tf32"
```

Runs FP32 matmuls and convolutions on tensor cores (Ampere or newer), with
inputs rounded to 10 mantissa bits; tensors stay FP32. Matmuls default to full
FP32; convolutions already allow TF32.
- For FP32 models, and for the FP32 ops autocast leaves. Skip it when results
  must match full FP32 closely.
- Don't mix with the old `allow_tf32` flags, which are being deprecated.

## [Mixed precision](https://docs.pytorch.org/docs/2.15/amp.html)

```python
with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
    output = model(input)
    loss = loss_fn(output, target)
loss.backward()
optimizer.step()
```

Matmuls and convolutions run in bf16; softmax, norms, reductions and most
losses stay in FP32 automatically. Usually a bigger win than TF32.
- Wrap only the forward pass and loss; `backward()` goes outside.
- bf16 keeps FP32's exponent range, so it needs no `GradScaler` (reasoning:
  the docs say so only for CPU). Without `dtype`, CUDA uses fp16, which needs
  `torch.amp.GradScaler("cuda")`.
- `torch.cuda.amp.*` is deprecated. `BCELoss` raises; use `BCEWithLogitsLoss`.

## [cuDNN autotuning](https://docs.pytorch.org/docs/2.15/backends.html)

```python
torch.backends.cudnn.benchmark = True
```

Times several convolution algorithms and keeps the fastest.
- For fixed input shapes: every new shape is tuned again.
- The chosen algorithm can differ between runs; skip it when you need
  run-to-run reproducibility.

## [Allocator options](https://docs.pytorch.org/docs/2.15/notes/cuda.html)

```bash
PYTORCH_ALLOC_CONF=expandable_segments:True,garbage_collection_threshold:0.8 python train.py
```

`PYTORCH_CUDA_ALLOC_CONF` is the older alias.
- `expandable_segments` (experimental) grows one segment per stream instead
  of one per allocation. For an OOM with large "reserved but unallocated"
  memory, typically from shapes that vary between steps.
- `garbage_collection_threshold` (0–1, off at 1.0) frees cached blocks once
  usage passes that fraction, before an allocation fails and forces a costly
  sync-and-free-all. For jobs near the memory limit whose
  `torch.cuda.memory_stats()["num_alloc_retries"]` keeps rising.

## [Eval without autograd](https://docs.pytorch.org/docs/2.15/generated/torch.autograd.grad_mode.inference_mode.html)

```python
with torch.inference_mode():
    y = model(x)
```

Like `no_grad`, minus view tracking and version-counter bumps. Also a
decorator: `@torch.inference_mode()`.
- Its outputs can't enter autograd-recorded computation later, e.g. a frozen
  model's outputs feeding a loss being trained. Use `no_grad` there.
- It does not call `model.eval()`.

## [Gradients set to None](https://docs.pytorch.org/docs/2.15/generated/torch.optim.Optimizer.zero_grad.html)

```python
optimizer.zero_grad()  # set_to_none=True is the default
```

Saves the memory and the fill of zeroed grads: remove `set_to_none=False` and
manual `p.grad.zero_()` loops.
- A parameter with no gradient keeps `.grad = None`, and `torch.optim` skips
  its step instead of stepping with zeros.
- Code that reads `.grad` (custom clipping, grad-norm logging) must handle
  `None`.

## [Deterministic mode without the memory fill](https://docs.pytorch.org/docs/2.15/deterministic.html)

```python
torch.use_deterministic_algorithms(True)
torch.utils.deterministic.fill_uninitialized_memory = False
```

With deterministic algorithms on, `torch.empty`-style ops and `resize_` fill
new memory (NaN for floats, max value for ints) by default, which costs time.
- Turn the fill off once the program is known not to read uninitialized
  memory; results stay deterministic.
- Leave it on while hunting a NaN or nondeterminism: such reads show up as NaN.
