# Getting started

## Installation

Install the JAX-native core from PyPI:

```bash
pip install solvax
```

The optional native bridge needs SciPy:

```bash
pip install "solvax[native]"
```

Install a JAX accelerator build separately, following the JAX instructions for
the target CUDA or TPU platform. SOLVAX does not select the JAX backend.

The v0.7.3 wheel built from this tree is 54 KiB. Core dependencies are JAX and
Equinox; SciPy remains optional for the host-side native bridge. SOLVAX does
not depend on a second linear-operator package, which keeps installation and
operator ownership explicit.

### Supported JAX versions

SOLVAX supports Python 3.10 and later with JAX 0.4.38 and later. JAX 0.5.0 to
0.8.1 (on Python 3.10 the newest is 0.6.2) constant-fold, on CPU, a gather along
a non-leading axis of an array captured by `jax.jit` and followed by an
elementwise operation to wrong values, with no error
([jax-ml/jax#33479](https://github.com/jax-ml/jax/issues/33479), fixed in JAX
0.8.2). In SOLVAX this reaches `jax.vmap` of `csr_matvec` over captured probe
vectors. Pass such arrays to the jitted function as arguments instead of closing
over them, or set `XLA_FLAGS=--xla_disable_hlo_passes=constant_folding`.
SOLVAX warns at import on these versions.

Some programs stop for ever on the CPU with JAX older than 0.12: batched linear
algebra that is ready together (0.10.0 to 0.11.0), FFTs that are ready together
(0.11.1 and 0.11.2), and JAX work inside a host callback while other programs
wait (all older versions). `import solvax` works around the three by smaller
batches, single-threaded FFTs, and waiting for each CPU program that has a host
callback, so an error in the callback is raised at the call. JAX 0.12 and later
are left as they are. Set
`SOLVAX_DISABLE_CPU_HANG_GUARDS=1` before the import to turn this off.

This changes the whole process, not only calls to SOLVAX, and covers programs
traced after the import. Import SOLVAX in every process; ordered callbacks over
several processes are not supported by JAX itself. Some cases are not covered:

- A function traced before the import, exported without SOLVAX, or exported with
  open matrix sizes keeps its linear algebra as it is.
- A function with `jax.pure_callback` that was called before the import is not
  waited for.
- `xla_cpu_multi_thread_eigen=true`, in `XLA_FLAGS` or in the `compiler_options`
  of `jax.jit`, turns the FFT threads on again on 0.11.1 and 0.11.2 and can hang.
- On 0.11.1 and 0.11.2 the thread setting applies to every CPU program, not only
  to those with FFTs.
- A callback that waits for something the calling thread does later never ends,
  because the call now waits for the callback.
- With JAX 0.4.38, callbacks started from several threads, or nested ones, can
  still use up a small thread pool.
- With JAX 0.10.0 to 0.11.0, a large batch sharded over several CPU devices
  outside `shard_map` is copied whole to each device and needs the memory for it.

## The operator contract

Most iterative SOLVAX routines accept a callable `matvec` implementing

$$
v \longmapsto A v.
$$

The matrix does not need to exist as an array:

```python
def matvec(v):
    return diffusion(v) + advection(v) + reaction * v
```

This contract supports dense arrays, stencil applications, spectral
transforms, and nested solver calls without changing the outer method. GMRES
and PCG accept arbitrary JAX pytrees, provided `matvec`, `precond`, `b`, and
`x0` all preserve the same tree structure. GCROT currently operates on flat
one-dimensional arrays.

## Preconditioner contract

The `precond` argument is an *inverse action*:

$$
r \longmapsto M^{-1}r,
$$

not the matrix $M$. SOLVAX FGMRES uses right preconditioning,

$$
A M^{-1} y = b, \qquad x=M^{-1}y,
$$

while PCG applies a positive-definite preconditioner to the residual. A direct
SOLVAX factorization can therefore become an iterative preconditioner by
closing over its factors:

```python
factors = sx.block_thomas_factor(lower, diagonal, upper)

def precondition(r):
    shaped = r.reshape(n_blocks, block_size)
    return sx.block_thomas_solve(factors, shaped).reshape(-1)
```

See {doc}`preconditioners` for construction patterns.

## Tolerances and stopping

The linear iterative solvers use the residual criterion

$$
\lVert b-Ax_k\rVert_2
\leq \max\!\left(\mathtt{atol},\mathtt{rtol}\lVert b\rVert_2\right).
$$

Consequences:

- Use `atol > 0` when a zero or tiny right-hand side is meaningful.
- A small relative tolerance cannot overcome an inaccurate or unstable
  preconditioner.
- Always inspect `converged` and the true final residual; reaching an iteration
  limit is a valid result state, not an exception.

Fixed-point acceleration uses the true map residual
$\lVert G(x)-x\rVert_2$ and scales its relative tolerance with
$\max(\lVert x_0\rVert_2,1)$.

## Shape conventions

| Method | Principal shape convention |
|---|---|
| `block_thomas*` | `(n_blocks, block_size[, n_rhs])` |
| `tridiagonal_solve` | system dimension first; all trailing axes are batched |
| `solve_fourier_helmholtz` | real `(nx, nz)` with the periodic axis last |
| `gmres`, `pcg` | array or arbitrary matching pytree |
| `gcrot` | flat `(n,)` vector |
| `anderson_mixing` | history on axis 0 |
| `checkpointed_fori_loop` | arbitrary matching pytree state; static bounds |
| `chunked_jacfwd/rev` | same output layout as the corresponding JAX transform |

For block tridiagonal storage, `lower[0]` and `upper[-1]` are unused but must be
present. For banded storage, the main diagonal is row `upper_bw`, matching the
SciPy banded convention.

## Result objects

### Krylov results

`gmres` and `gcrot` return `KrylovSolution`:

```python
solution.x
solution.residual_norm
solution.iterations
solution.converged
solution.recycle       # None for GMRES; (C, U) for GCROT
```

### PCG results

`pcg` and `pcg_linear_solve` return `PCGSolution`, adding relative residual,
status, and a fixed-shape residual history. Convert a materialized status to a
name with `status_name` outside a JAX trace.

### Fixed-point results

`fixed_point_iteration` and `aitken_fixed_point` return the iterate, measured
residual norm, iteration count, convergence flag, and relaxation parameter.

### Newton--Krylov results

`newton_krylov` returns `NewtonKrylovSolution`, containing the final PyTree
iterate, true nonlinear residual norm, Newton and total GMRES iteration counts,
and separate nonlinear and linear convergence flags. The solve is matrix-free;
pass `precond=` for a right preconditioner and `inner_product=` for weighted or
distributed Krylov products.

## JAX transforms

All core routines are intended for `jit`; static algorithm sizes such as
`restart`, `m`, `k`, `max_steps`, and refinement counts determine compiled
shapes and should not vary inside a trace.

```python
solve = jax.jit(lambda rhs: sx.gmres(matvec, rhs, restart=30).x)
batched = jax.vmap(solve)(stacked_rhs)
```

Differentiating directly through a converged iterative method also
differentiates its algorithm. For gradients of the mathematical solution, use
`linear_solve`, `root_solve`, or `pcg_linear_solve`; see
{doc}`solvers/implicit`.

Derivative semantics are explicit. `pcg_linear_solve`, `linear_solve`,
`affine_fixed_point_gmres` and `root_solve` give a converged-equation derivative
that does not tape iterations. Raw PCG/GMRES/GCROT, relaxed/Aitken iterations
and Newton--Krylov are primal algorithms. Direct and truncated structured
solvers document whether their derivative is taped, implicit, exact-window or
reverse-only.

Three exceptions to transform transparency:

- the exact-window reverse rule is a `custom_vjp`, so `jax.jacfwd` and `jax.jvp`
  raise on it rather than falling back to the taped path; pass the full window,
  or differentiate the untruncated entry point, when forward mode is needed;
- `eigenpair_reverse` supports reverse mode but orchestrates
  application-supplied eigensolvers on the host, so their compiled kernels sit
  inside rather than around that dispatcher. Its condition-number gate reads
  the pair the caller supplies and is bounded by that solver's accuracy: near
  an exceptional point the solver degrades first and can make the condition
  number look acceptable. Treat a value within an order of magnitude of the
  limit as unconfirmed;
- `solvax.native` host primitives refuse direct tracing while still composing
  as external primals with `eigenpair_reverse`.

Complex-valued GMRES/GCROT, tridiagonal solves and fixed-point acceleration use
Hermitian inner products and real-valued safeguards. GCROT takes arrays of any
rank but not multi-leaf pytrees; GMRES is pytree-native.

## Checking a solve

During development, check the residual independently:

```python
x = solution.x
absolute = jnp.linalg.norm(b - matvec(x))
relative = absolute / jnp.maximum(jnp.linalg.norm(b), jnp.finfo(b.dtype).tiny)
```

For a structured direct solver, also compare a small instance against
`jnp.linalg.solve`. A small dense reference is a test oracle, not a production
strategy.
