# Sharding and communication

SOLVAX solvers run unchanged on sharded inputs: pass leaves placed with a
`NamedSharding` and the solve compiles to SPMD code on the mesh. Two design
rules make this work and are enforced by tests:

- **No flattening.** Pytree Krylov (GMRES, PCG) builds its basis leaf by leaf
  and never concatenates operands, so each leaf keeps its own sharding through
  the whole solve — solutions come back with the input's sharding.
- **Static shapes, pure collectives.** All communication a solve performs is
  whatever XLA emits for its inner products; there are no host round-trips.

```python
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

mesh = Mesh(np.array(jax.devices()), axis_names=("i",))
b = jax.device_put(b, NamedSharding(mesh, P("i")))
solution = jax.jit(lambda rhs: sx.pcg(matvec, rhs, single_reduction=True))(b)
```

## Independent batches

Named sharding describes where an array lives. It does not always force the
compiler to run only the local batch items. Use `shard_batch` when each device
must execute its own independent cases:

```python
def integrate_local(local_cases):
    return time_integrator(local_cases)

integrate = sx.shard_batch(
    integrate_local,
    mesh=mesh,
    input_rank=4,
    output_rank=5,
    output_batch_axis=0,
)
result = jax.jit(integrate)(cases)
```

`integrate_local` sees the local part of input axis 0. The matching output axis
stays sharded. No collective is needed when the local program does not add
one. The test records zero collectives and checks the local batch size on an
eight-device mesh.

A `custom_linear_solve` in the local program needs `check_vma=False`.
`sx.chunk_map(fun, xs, chunk_size=k, mesh=mesh, checkpoint=True)` does the same
for per-item functions with any batch length: it pads an uneven tail by
repeating the last item, evaluates those padded items, and trims their
results. `checkpoint=True` wraps each item in `jax.checkpoint`, so reverse mode
stores the items' inputs and recomputes their intermediates instead of keeping
every item's.

## Multi-node runs

Call `jax.distributed.initialize()` once at startup, before any JAX computation.
Under `srun` with one task per GPU, JAX reads the Slurm environment itself (node
list, task count, rank, coordinator port), so no arguments are needed.
`chunk_map(..., mesh=mesh, checkpoint=True)` then shards over `jax.devices()` of
all processes.

```bash
srun -N 2 -n 8 --gpus-per-node=4 --gpu-bind=none python run.py
```

Each task takes the GPU with index `SLURM_LOCALID`, so every task must see all
GPUs of its node (`--gpu-bind=none`). Call it only inside a launched step of
several tasks: in the batch shell of an allocation, without `srun`, it fails
(`ValueError: coordinator_address should be defined` on an HPC system with 4
A100 GPUs per node, JAX 0.12.1, `KeyError: 'SLURM_STEP_NODELIST'` with JAX
0.4.38). CPU tasks also need
`jax.config.update("jax_cpu_collectives_implementation", "gloo")` before the
call. Checked there with 4 to 16 GPU tasks on 1 to 4 nodes and with 4 CPU tasks
on 2 nodes.

`checkpoint=True` lowers reverse-mode memory only together with `chunk_size`.
Without `checkpoint`, `chunk_size` makes reverse mode worse than one `vmap`: the
scan keeps every chunk's intermediates, about twice the compiled temporaries
(830 against 407 MB in the float32 case below), and it ran 1.8 times slower on
the A4000 and 1.9 times slower on an Apple-silicon laptop.
It stores each item's inputs for the backward pass and recomputes the
intermediates, which costs a second forward evaluation. A test compares the
compiled temporary memory of the gradient with and without it.
`benchmarks/benchmark_chunk_map_checkpoint.py` times it. On one RTX A4000, 16384
items of 12 matrix-vector layers of width 512, chunks of 512, `value_and_grad`:

| dtype | `checkpoint` | warm time | compiled temporary memory |
|---|---|---|---|
| float32 | False | 31 ms | 830 MB |
| float32 | True | 37 ms | 30 MB |
| float64 | False | 0.71 s | 1659 MB |
| float64 | True | 1.07 s | 57 MB |

The time cost is 1.2 times in float32 and 1.5 times in float64. On CPUs the
same case with 4096 items of width 256 in float64 took 0.25 to 0.58 s, faster or
slower with `checkpoint` by up to 15 % depending on the machine, while the
compiled temporaries fell from 209 to 8.4 MB. On one A100, a
Biot-Savart sum over 12288 coil segments at 16384 points in float64 took 39 ms
and 14.5 GB of compiled temporaries as one `vmap`, 103 ms and 24 GB with
`chunk_size` alone, and 50 ms and 0.9 GB (16 chunks) or 0.23 GB (64 chunks)
with `checkpoint`. The first compile of a chunked gradient took up to 8 s on the
A100 with or without `checkpoint`, and 10 to 40 s with it on the A4000 (GEMM
autotuning); the persistent compilation cache (`jax_compilation_cache_dir`)
keeps it across runs.

## Independent Python tasks

`sx.map_independent(fn, items, workers=None, executor="thread")` is for work
that cannot share one compiled program, such as whole solves. It keeps input
order and defaults to `sx.available_cpus()` workers, which respects affinity,
cgroup quotas and Slurm, PBS, SGE and LSF allocations. Threads overlap
GIL-releasing XLA execution. `executor="process"` always uses `spawn` children.

## Counting communication

Because solves are jit-compiled, their communication is inspectable: count the
collective operations (`all-reduce`, `all-gather`, ...) in the optimized HLO of
the compiled function. `benchmarks/benchmark_collectives.py` does exactly this,
and `tests/test_sharding.py` pins the results on an eight-device emulated CPU
mesh:

| case | collectives (primal) | collectives (adjoint) |
|---|---|---|
| batched tridiagonal, batch axis sharded | 0 | 0 |
| PCG | 3 | 6 |
| PCG, `single_reduction=True` | 2 | 4 |
| FGMRES via `linear_solve` | 6 | 12 |

Counts are independent of the device count — communication *volume* scales,
the number of synchronization points does not.

## The adjoint stays in the primal's communication class

The table's right column is the point: reverse-mode differentiation of a solve
costs **exactly one extra solve's worth of collectives** (the implicit
transposed solve), never a different communication pattern. Embarrassingly
parallel structured solves (batched tridiagonal lines sharded across columns)
are collective-free and *stay collective-free under* `jax.grad`, because the
adjoint of a columnwise solve is columnwise too. Deviations would indicate a
flattening or an unintended resharding — the tests fail on any such
regression.

Two measurement notes, learned the honest way: differentiate a *nonlinear*
functional of the solution (a linear loss has a constant cotangent and XLA
folds the entire adjoint solve out of the module), and pass sharded operands as
runtime arguments rather than closure constants (embedded constants may be
replicated).

## Reductions per iteration

`pcg(single_reduction=True)` rewrites the CG recurrence so the three inner
products of an iteration batch into one fused all-reduce — the measured 3→2
collective reduction above, preserved at 6→4 through the adjoint. On
high-latency meshes this halves the number of synchronization points per
iteration at identical arithmetic.

One honest caveat, pinned by the version-gated test: the rewrite is
*algebraically* single-reduction, but whether the compiled module realizes the
fusion depends on the XLA partitioner. JAX 0.7 and later fuse; 0.4.38 to 0.6.2
do not (7 collectives against 6), where the rewrite neither helps nor hurts.
Collective counts are a property of the algorithm *and* the compiler — which is
exactly why they are measured, not asserted from the algebra.

## Scope

The in-repo tests emulate an eight-device mesh on CPU. They check named
sharding, explicit batch maps, gradients, and communication counts without
requiring accelerators. Downstream codes test the same API on multi-GPU and
multi-process meshes.
