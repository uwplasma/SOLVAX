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

## Multi-node HPC startup

Call `sx.initialize_distributed()` first in the script, before any JAX
computation: JAX cannot start its distributed runtime once a backend exists.
It returns `(rank, world)` and does nothing, returning `(0, 1)`, unless `srun`
or `mpirun` launched more than one task (`SLURM_STEP_NUM_TASKS` or
`OMPI_COMM_WORLD_SIZE` above 1) or a coordinator is given. A plain `python` in
a batch script is one task whatever `SLURM_NTASKS` says, so it stays
single-process. Without a launcher, set `JAX_COORDINATOR_ADDRESS`,
`JAX_NUM_PROCESSES` and `JAX_PROCESS_ID` on every process.

```python
import numpy as np
import jax
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import solvax as sx

rank, world = sx.initialize_distributed()
mesh = Mesh(np.asarray(jax.devices(), dtype=object), ("d",))

# On multi-process runs, promote host arrays to global JAX arrays before jit:
def to_global(arr):
    if world == 1:
        return jax.device_put(arr, NamedSharding(mesh, P()))
    return jax.make_array_from_process_local_data(NamedSharding(mesh, P()), arr)

out = sx.chunk_map(fn, to_global(xs), chunk_size=1024, mesh=mesh, checkpoint=True)
```

Key parameters and environment settings for HPC and multi-device runs:

| Parameter / Setting | Role & Recommended Value |
|---|---|
| `sx.chunk_map(..., chunk_size=, mesh=, checkpoint=True)` | `chunk_size` caps per-device working set; `mesh` shards axis 0 across devices; `checkpoint=True` bounds reverse-mode AD VRAM to one chunk per device. |
| `sx.initialize_distributed(coordinator_address=, num_processes=, process_id=, local_device_ids=)` | All args optional; starts the runtime for an `srun`/`mpirun` step of several tasks or a given coordinator and returns `(rank, world)`. |
| `sx.pcg(..., single_reduction=True)` | Fuses inner-product collectives (3→2 primal, 6→4 adjoint), halving multi-node latency per iteration. |
| `sx.map_independent(..., workers=None, executor="thread")` | `workers=None` uses `sx.available_cpus()` (honors Slurm/cgroup/affinity); `"thread"` overlaps XLA, `"process"` uses `spawn`. |
| `XLA_FLAGS="--xla_force_host_platform_device_count=N"` | Exposes `N` logical CPU devices before importing JAX (on multi-core CPUs without GPUs). |
| `JAX_ENABLE_X64=1`, `XLA_PYTHON_CLIENT_PREALLOCATE=false` | Enables float64 across ranks and avoids OOM when multiple processes share GPUs. |
| `--module=gpu,nccl-cu13-plugin` (Perlmutter Shifter) | Enables Slingshot-11 RDMA collectives; omitting it falls back to TCP. |

Multi-node Slurm launch (one process per GPU):

```bash
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
srun -N 2 -n 8 --gpus-per-node=4 --gpu-bind=none \
  shifter --module=gpu,nccl-cu13-plugin --image=nvcr.io/nvidia/jax:26.10-py3 \
  python3 run_job.py
```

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
