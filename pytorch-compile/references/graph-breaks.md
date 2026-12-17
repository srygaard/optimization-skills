# Graph breaks

A graph break splits one compiled region into two, with eager Python in between.
The cost is not the break itself — it is fragmentation: fewer fusion
opportunities across the boundary, and **one recompile set per fragment per
shape** instead of one for the whole model.

---

## 1. See them

```bash
TORCH_LOGS="graph_breaks" python train.py 2> run.err      # near-free
TORCHDYNAMO_VERBOSE=1 TORCH_LOGS="graph_breaks" ...       # full tracebacks
python3 scripts/log_triage.py run.err
```

Output is on **stderr**. `TORCH_LOGS=recompiles` alone shows **zero** breaks even
when there are dozens — they are separate log channels.

From torch 2.10, most breaks carry a stable ID in their docs URL (`…/gb/gb4818.html`).
`log_triage.py` groups breaks by that ID and picks each break's fix by its ID, else
by its reason and torch's `Developer debug context` line.
torch's `GBnnnn` IDs name the cause; this skill's `SKB-N` IDs name the fix (§3).

In-process, when you cannot set environment variables:

```python
expl = torch._dynamo.explain(fn)(*args)
expl.graph_break_count, expl.break_reasons, expl.graphs
torch._dynamo.utils.counters["graph_break"]     # {reason: count}
```

To turn the *next* break into an exception instead of a silent split:
`torch.compile(..., fullgraph=True)`, or
`torch._dynamo.config.error_on_graph_break = True` on newer builds.

**The traceback is the whole point.** A break reported inside `inspect.py` or a
library file is usually reached from *your* call site — and only the full
traceback shows which one. One break assumed for weeks to be library plumbing
turned out to originate three frames up in the model's own code, and was fixable.
Turn on `TORCHDYNAMO_VERBOSE` before concluding a break is out of scope.

---

## 2. Count them reproducibly

This protocol is what makes a fix defensible:

```bash
grep -c 'Graph break in user code at' before.err        # total
grep -c '<the specific reason string>' before.err       # the ones you target
grep -c 'gb0124.html' before.err                         # or by torch ID, when the break has one
# ... apply fix, rerun with the SAME TORCH_LOGS ...
grep -c '<the specific reason string>' after.err        # expect 0
grep -c 'Graph break in user code at' after.err         # expect before - N
```

A good fix removes the targeted lines **and no others**. Two traps:

- Adding lines to a file shifts every later break's reported line number by the
  same delta. That is not a new break.
- Fixing one noisy break *unmasks* others that were always there. They are
  pre-existing, not introduced.

---

## 3. The catalogue

| reason text in the log | torch ID (2.10+) | mechanism | fix |
|---|---|---|---|
| `torch.* op returned non-Tensor bool call_function <name>` | GB0208 | device/capability query returning a Python scalar inside `forward` | [SKB-1](fix-patterns.md#skb-1--hoist-constant-capabilityconfig-queries-out-of-forward) |
| `Dynamic shape operator` on `aten.nonzero.default` | GB0036, GB0037 | boolean-mask fancy-index **scatter** — lowers to `nonzero` regardless of the values | [SKB-2](fix-patterns.md#skb-2--replace-boolean-mask-scatter-with-a-dense-mask--torchwhere) |
| `Data-dependent branching` (+ the *"fundamental … use `torch.cond`"* hint) | GB0170, GB0035 | `if some_tensor.any():` | [SKB-3](fix-patterns.md#skb-3--delete-data-dependent-branches-that-only-skip-compute) |
| `call_id with args (NestedUserFunctionVariable(),)` in `inspect.py` | GB0141, GB0176, GB0191 | a library calls `inspect.signature`/`id()` on a fresh nested closure | [SKB-4](fix-patterns.md#skb-4--give-callables-a-stable-identity-or-stop-tracing-into-the-caller) |
| `hasattr UserDefinedClassVariable __get__` in `inspect.py` (torch 2.10+: `Unsupported hasattr call`, `__get__` in its Hint) | GB0150, shared by every unsupported `hasattr` | the same reflection, now breaking on a `functools.partial`'s *type* | SKB-4, step 2 |
| `Attempted to inline function marked as skipped`, ``Skip calling `torch.compiler.disable()`d function`` | GB0007–GB0009, GB0098 | `@torch.compiler.disable`, or Dynamo's skip list | [SKB-5](fix-patterns.md#skb-5--accept-the-break) — usually correct |
| `Unsupported Tensor.item() call with capture_scalar_outputs=False` (torch 2.6: `Tensor.item`); in a profile, long blocking gaps at `.item()` / `.cpu()` / `bool(t)` | GB0124 | host–device sync draining the queued stream | [SKB-6](fix-patterns.md#skb-6--hoist-hostdevice-syncs-out-of-per-block-code) |
| `call to a callable object with no traceable __call__`, or a traceback ending inside a third-party package | GB4818 | an external kernel or C extension Dynamo cannot trace | [SKB-7](fix-patterns.md#skb-7--wrap-an-external-kernel-as-a-custom-op-opaque-and-in-graph) |
| `assert_size_stride` while tracing an extern op | — | the op's fake/meta kernel disagrees with the real kernel | [SKB-7](fix-patterns.md#skb-7--wrap-an-external-kernel-as-a-custom-op-opaque-and-in-graph) |

---

## 4. Decide whether to fix

**Not every break is worth removing, and break count is a bad target.**

A break where the code already runs eagerly costs about nothing; Dynamo failing
to trace past it, again on every call, can cost more than the break. Measured on
one workload: collapsing 11 library-internal breaks into 1 at the call site made
a 90.7 ms step about 7% faster, and in three matched pairs one such break,
present or absent, stayed within run-to-run variance.

Rank breaks by what they fragment, not by how many there are:

1. **Inside the repeated block** (per layer, per head) — worst. Splits the model
   into N fragments, multiplies recompiles by N, kills cross-layer fusion. Fix.
2. **Once per forward, mid-model** — splits the graph in two. Worth fixing if the
   halves would fuse.
3. **At an already-eager boundary** (a mask builder, a metrics callback, a
   `@torch.compiler.disable`d helper) — free. Accept.
4. **Before the first real op or after the last** — free.

---

## 5. Choosing the boundary

When Dynamo cannot trace a callee, choose where the boundary goes instead of
chasing the next failure inside it:

- **Tensors in and out** (an external kernel): custom op, no break at all, glue
  stays compiled — [SKB-7](fix-patterns.md#skb-7--wrap-an-external-kernel-as-a-custom-op-opaque-and-in-graph).
  The one to use inside the repeated block.
- **Python objects in or out** (library reflection, a mask builder):
  `@torch.compiler.disable`, N messy breaks become 1 clean one — SKB-4 step 2.
- **Upstream limitation, measured free**: leave it — [SKB-5](fix-patterns.md#skb-5--accept-the-break).

---

## 6. Verify

Re-run with the same `TORCH_LOGS`. Then:

- `grep -c '<targeted reason>'` → `0`
- `grep -c 'Graph break in user code at'` → dropped by exactly the number targeted
- no *new* reason strings appear
- if you were also chasing recompiles: re-count those too. Removing breaks reduces
  the number of frames, which reduces recompile events per shape change — often
  by more than the break fix itself seemed worth.
