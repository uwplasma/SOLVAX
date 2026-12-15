# Memory-efficient autodiff

Reverse mode can exhaust memory in two different ways: a long recurrence can
retain every state, and a dense Jacobian can batch too many cotangent
directions. SOLVAX provides separate controls for both cases.

## Checkpointed recurrences

Use `checkpointed_fori_loop` for a fixed-length, JAX-traceable recurrence when
you need the exact derivative of the finite algorithm:

```python
def step(index, state):
    return advance_one_timestep(state, parameters, index)

final_state = sx.checkpointed_fori_loop(0, steps, step, initial_state)
loss = objective(final_state)
gradient = jax.grad(run)(parameters)
```

For $N$ steps and checkpoint width $C$, the reverse pass retains state at the
segment boundaries and replays one segment at a time. Recurrence-state storage
therefore scales as

$$
M(C)=O(N/C+C),
$$

instead of $O(N)$. The default $C=\lceil\sqrt{N}\rceil$ balances the two
terms; pass `checkpoint_size=` to select another static memory/recomputation
trade-off. The primal, JVP, and VJP are unchanged to floating-point precision.
Only reverse mode performs the replay.

This is a deliberately simple two-level schedule built from `jax.checkpoint`
and static `jax.lax.fori_loop` bounds. More elaborate binomial schedules can
reduce recomputation under a hard checkpoint budget {cite}`griewank2000`;
the explicit width here keeps compilation, cost, and retained state easy to
predict. Use implicit differentiation for a converged equilibrium or linear
solve: replaying its iterations computes the derivative of the stopping
algorithm and wastes both time and memory.

Discrete loop counts and checkpoint widths are static configuration. Gradients
flow through array/pytree state and differentiable values closed over by
`body_fun`; they do not flow through those discrete controls.

### Full segments and the final tail

Complete segments execute without a per-step bounds conditional. A partial final
segment has its own static bounds and checkpoint, so no transition outside
`[lower, upper)` is evaluated. The recurrence, JVP/VJP contract and retained-state
bound are unchanged. The separate tail can increase compilation work, so this is
a tradeoff for repeated execution, not a claim of faster cold solves.

A SPECTRAX plasma comparison on one NVIDIA RTX A4000 used float64/complex128,
JAX 0.9.2, a 32² spatial grid, 4³ Hermite modes per species and eight controls.
The released baseline was SOLVAX 0.20.0. Isolated-process results were:

| RK4 steps | Released gradient seconds | Full/tail gradient seconds | Peak allocator MiB, both |
|---:|---:|---:|---:|
| 64 | 0.2842 | 0.2726 | 66 |
| 65 | 0.2883 | 0.2767 | 66 |
| 256 | 1.1300 | 1.1040 | 66 |

A separate interleaved ten-sample comparison at 64 steps, after vectorizing the
same initial-condition construction in both paths, measured 0.28146 versus
0.27190 seconds: **3.40% lower steady gradient time**. Gradients agree within
rtol=1e-10/atol=1e-12. Compilation took 16.38 versus 18.39 seconds in that run;
roughly 210 repeated gradient evaluations amortize this measured difference.
Compilation timing depends on host load. The partial-tail isolated case compiled
in 29.41 seconds versus 20.81 seconds. Do not omit compilation when evaluating a
short optimization workflow.

These are modest workload-specific improvements. Peak GPU allocator usage did
not decrease. The XLA buffer estimate at 256 steps increased from 60.80 to
63.35 MiB, despite the unchanged allocator peak. Allocator peaks exclude device
context/driver memory and differ from compiler estimates.
The interleaved samples and compile times behind the 3.40%, 16.38 versus 18.39
seconds and about 210 evaluations appear in the
[archived benchmark results](https://github.com/uwplasma/SOLVAX/blob/b91adfa0c9c858fff2234faef41b9dcf549f4e49/benchmarks/results/checkpointed_loop_spectrax/interleaved.json). The isolated-process
table, the 60.80 to 63.35 MiB buffer estimates and the 29.41 versus 20.81 second
compile times were measured in the same study and are not recorded in this repository.

The implementation passes all 44 autodiff tests on CPU and GPU, including complex
real-linear states, exact segments, partial tails, clamping and nonzero bounds.
Two SPECTRAX tests compare complex plasma gradients and streamed
window objectives against taped and fixed-budget references. SPECTRAX's
[PR #42](https://github.com/uwplasma/SPECTRAX/pull/42) contains the plasma model,
independent derivative checks and broader memory/optimization study.

The full/tail loop does not add an implicit solver,
continuous adjoint, or backward reconstruction of a dissipative trajectory.

## Chunked Jacobians

`jax.jacfwd` and `jax.jacrev` batch all basis directions by default. If a
single derivative evaluation has large intermediates, full batching can exceed
device memory even when the final Jacobian fits.

SOLVAX chunks the derivative basis while preserving JAX's Jacobian layout.

## Forward and reverse mode

For $f:\mathbb{R}^n\to\mathbb{R}^m$:

- forward mode evaluates Jacobian columns and is usually favored when $n$ is
  small relative to $m$;
- reverse mode evaluates Jacobian rows and is usually favored when $m$ is
  small relative to $n$.

```python
J_fwd = sx.chunked_jacfwd(f, chunk_size=8)(x)
J_rev = sx.chunked_jacrev(f, chunk_size=8)(x)
J_auto = sx.chunked_jacobian(f, mode="auto", chunk_size="auto")(x)
```

The output shape follows JAX:

$$
\operatorname{shape}(J)=
\operatorname{shape}(f(x))+\operatorname{shape}(x).
$$

`argnums` selects the differentiated positional argument.

## Chunking model

Let $q$ be the number of basis directions and $c$ the chunk size. SOLVAX uses
`vmap` inside each width-$c$ block and `jax.lax.map` across blocks. A useful
cost model is

$$
M(c)\approx M_0+cM_1,
\qquad
T(c)\approx T_0+\left\lceil\frac{q}{c}\right\rceil T_1.
$$

Larger chunks expose more parallelism and use more memory. `chunk_size=None`
is the unchunked extreme; `chunk_size=1` minimizes batched intermediate state.

## Automatic chunk size

```python
chunk = sx.auto_chunk_size(
    dim=q,
    output_size=other_dimension,
    max_memory_bytes=None,
    element_bytes=8,
    memory_fraction=0.5,
)
```

With an explicit memory budget, the policy chooses the largest estimated chunk
fitting the chosen fraction. Without one, it uses $\lceil\sqrt q\rceil$,
balancing chunk width and chunk count. The automatic default is intentionally
device-independent: reported accelerator capacity cannot account for the
larger intermediates of an arbitrary traced program. Pass a byte budget
explicitly to opt into the wider policy.
`sx.available_memory(device)` measures one: the free bytes of an
accelerator's allocator, or the host's available memory for `None` or a CPU,
and `None` when nothing is measurable (then the square-root rule applies):

```python
import jax
import solvax as sx

budget = sx.available_memory(jax.devices()[0])
chunk = sx.auto_chunk_size(4096, 8 * 4096, max_memory_bytes=budget, element_bytes=1)
```

When multiple processes on a node size work from host memory, pass the number
of local processes as `sx.available_memory(local_tasks=local_process_count)`.
Each process gets a share of the node's available memory, capped by its own limits.

## General chunked mapping

```python
ys = sx.chunk_map(expensive_function, xs, chunk_size=16)
```

`xs` may be an array or a pytree with a common leading axis. `None` performs a
single `vmap`; an integer uses batched `lax.map`, including internal handling
of a short final chunk. This helper is useful for parameter scans and batched
local physics even when no Jacobian is formed.

In reverse mode a chunked map stores every chunk's residuals in stacked
buffers and copies them through the loop, so `chunk_size` alone can use more
memory than one `vmap`. `checkpoint=True` stores
only each item's inputs and recomputes the rest chunk by chunk:

```python
import jax
import jax.numpy as jnp
import solvax as sx

xs = jnp.linspace(0.0, 1.0, 4096)
loss = lambda s: jnp.sum(sx.chunk_map(lambda x: jnp.sin(s * x) ** 2, xs, chunk_size=256, checkpoint=True))
jax.grad(loss)(1.3)
```

On one A100 (measured with a separate script) a Biot-Savart sum over 12288 coil segments at 16384 points took
14.5 GB of compiled temporaries as one `vmap` (39 ms per gradient) and 0.23 to
0.91 GB with `checkpoint=True` at 64 to 16 chunks (50 to 51 ms). It is a memory
option: it is never faster than a `vmap` that fits. See {doc}`sharding` for
its cost on other devices and with `mesh=`.

## Backends

Chunking has two interchangeable implementations, selected with `backend=`:

| | `"native"` (default) | `"adv"` (optional) |
|---|---|---|
| dependency | JAX only | `adv-jax-math` |
| JAX versions | whatever SOLVAX supports | narrower; see below |
| in-chunk `reduction` | no | yes |
| explicit `shard`/`mesh` | no | yes |

The native backend is the default and always available. It is built only on
`jax.vmap` and `jax.lax.map`, so it places **no constraint on which JAX version
a downstream code may use**, a deliberate policy for a library that other
solvers depend on.

The optional backend wraps
[`adv-jax-math`](https://pypi.org/project/adv-jax-math/) and adds capability the
native path does not have. Install it with:

```bash
pip install solvax[adv]
```

Be aware that `adv-jax-math` currently requires `jax>=0.6.2` and excludes
several later releases, which is narrower than the range SOLVAX itself
supports; installing the extra therefore constrains your environment, which is
why it is opt-in.

Select per call, or set `SOLVAX_CHUNK_BACKEND` to change the default:

```python
import solvax as sx

sx.chunked_jacfwd(f, chunk_size=16)                    # native
sx.chunked_jacfwd(f, chunk_size=16, backend="adv")     # optional backend
sx.chunked_jacfwd(f, chunk_size=16, backend="auto")    # adv if importable
```

Installing the extra never changes a default: `backend="auto"` is the only
setting that prefers it, and options the native path cannot honour raise
`TypeError` rather than being silently ignored.

### In-chunk reduction

The one capability worth reaching for the extra to get. `jax.lax.map` always
materializes the stacked `(n, *out_shape)` result; when the caller only wants a
reduction of it, that array is pure waste. The optional backend folds each
chunk into an accumulator instead:

```python
import jax.numpy as jnp

# stack all 256 outer products, then sum  -> 262 232 bytes of temporaries
jnp.sum(sx.chunk_map(f, xs, chunk_size=8), axis=0)

# fold each chunk into a running sum      ->  16 024 bytes
sx.chunk_map(f, xs, chunk_size=8, backend="adv",
             reduction=jnp.add, chunk_reduction=lambda y: jnp.sum(y, 0))
```

On a 256-term outer-product sum that is a
**16.4x** reduction in compiled temporary memory on that problem and machine,
with the two results agreeing to floating-point tolerance (1.5e-05 in float32;
they are not bit-identical, since the reduction is associated differently). See `examples/27_chunked_jacobian_backends.py` for
a runnable version.

## Numerical equivalence

Chunking changes batching, not the JVP or VJP being evaluated. Results should
match `jax.jacfwd`/`jax.jacrev` to normal floating-point tolerance. Different
batching may change reduction order inside user code, so bitwise identity is
not a portable guarantee.

## Comparison with other memory strategies

| Strategy | Saves memory by | Trade-off |
|---|---|---|
| checkpointed recurrence | storing segment boundaries and replaying one segment | additional transition evaluations in reverse mode |
| chunked Jacobian | reducing simultaneous derivative directions | more sequential chunks |
| matrix-free JVP/VJP | never materializing the Jacobian | only operator actions are available |
| rematerialization/checkpointing | recomputing primal intermediates | extra primal work |
| finite differences | avoiding AD trace | truncation error and one solve per direction |

If the consumer is a Krylov method, prefer a matrix-free JVP over materializing
the full Jacobian. Use chunked Jacobians when the matrix itself is required by
a direct factorization, export, or dense diagnostic.

## Failure and tuning guidance

- `mode="auto"` selects by input/output sizes, not by the cost of the traced
  function. Benchmark both modes for unusual programs.
- A device memory statistic may be unavailable or may not reflect concurrent
  allocations. Pass an explicit budget for predictable jobs.
- Chunk size is static under `jit`; changing it produces a different
  compilation.
- Choose `element_bytes` consistent with the differentiated dtype.

## API summary

- {func}`solvax.autodiff.checkpointed_fori_loop`
- {func}`solvax.autodiff.chunk_map`
- {func}`solvax.autodiff.auto_chunk_size`
- {func}`solvax.autodiff.chunked_jacfwd`
- {func}`solvax.autodiff.chunked_jacrev`
- {func}`solvax.autodiff.chunked_jacobian`

Runnable counterpart: `examples/15_chunked_jacobian.py`.
