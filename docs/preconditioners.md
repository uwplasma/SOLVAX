# Preconditioners

A preconditioner is an inexpensive inverse action $M^{-1}$ chosen so the
preconditioned operator has a more favorable spectrum. It need not reproduce
$A^{-1}$ accurately in every direction; it should remove the error components
that make the outer iteration slow.

SOLVAX builders return callables suitable for `precond=`.

## Jacobi scaling

For $M=\operatorname{diag}(A)$,

$$
M^{-1}r=r\oslash\operatorname{diag}(A).
$$

```python
precond = sx.jacobi(diagonal)
```

Jacobi is cheap, parallel, and useful for scale disparity. It cannot represent
strong off-diagonal or within-cell coupling. Zero diagonal entries are a model
error and should be addressed explicitly.

## Block Jacobi

Partition the unknown into independent preconditioning blocks:

$$
M=\operatorname{blockdiag}(D_0,\ldots,D_{N-1}).
$$

```python
precond = sx.block_jacobi(blocks)  # (N, m, m)
```

Each dense block is LU-factored and applied in a batch. This is effective when
within-point physics is stiff but inter-point coupling is weaker. It costs more
than point Jacobi but often reduces Krylov iterations substantially.

## Coarse or simplified operator

Let $A_s$ retain dominant physics and discard expensive weak couplings. Then

$$
A A_s^{-1}=I+(A-A_s)A_s^{-1}.
$$

If the second term is small in the difficult subspace, eigenvalues cluster near
one. `coarse_operator` documents and returns an existing solve action:

```python
factors = sx.block_thomas_factor(*local_bands)
solve_local = lambda r: sx.block_thomas_solve(factors, r)
precond = sx.coarse_operator(solve_local)
```

This is the preferred production pattern for a structured local principal part
plus nonlocal, nonlinearized, or dense-tail corrections.

## Line smoother

For anisotropic operators, point smoothers leave error that varies slowly along
the strongly coupled direction. A line solve updates

$$
x\leftarrow x+\omega_iM_i^{-1}(b-Ax)
$$

for each selected direction $i$ and sweep.

```python
precond = sx.line_smoother(
    matvec,
    [x_line_inverse, y_line_inverse],
    omega=[0.8, 0.8],
    sweeps=2,
)
```

The line inverses often use `tridiagonal_solve` or banded LU. Alternating
directions treats mixed anisotropy better than a single line family
{cite}`trottenberg2001`.

## Symmetric additive composition

For fixed self-adjoint positive-definite inverse actions $B_i$ and positive
weights $w_i$, the sum $B=\sum_i w_iB_i$ remains self-adjoint positive definite
and is therefore suitable for PCG. `additive_preconditioner` defaults to the
arithmetic mean and accepts arrays or arbitrary matching pytrees:

```python
precond = sx.additive_preconditioner([x_line_inverse, y_line_inverse])
solution = sx.pcg(matvec, rhs, precond=precond)
```

This composes existing axis, block, or Schwarz inverse actions; geometry and
component construction stay with the caller. Use positive custom weights only
after verifying that every component is symmetric positive definite.

For structured arrays, SOLVAX can build those components directly from
nonperiodic tridiagonal bands and an optional cyclic final axis:

```python
precond = sx.additive_tridiagonal_line_preconditioner(
    diagonal,
    [(0, lower_x, upper_x), (1, lower_y, upper_y)],
    periodic_last_axis=(lower_z, upper_z),
)
solution = sx.pcg(matvec, rhs, precond=precond)
```

All arrays retain their original layout outside each batched line solve. The
builder is JIT- and gradient-transparent; the caller remains responsible for
coefficient boundary entries and component positive definiteness.

## Multigrid V-cycle

Let level $\ell$ have operator $A_\ell$, smoother $S_\ell$, restriction
$R_\ell$, and prolongation $P_\ell$. A V-cycle performs:

1. pre-smoothing on $A_\ell x=b$;
2. residual restriction $r_{\ell+1}=R_\ell(b-A_\ell x)$;
3. recursive coarse correction;
4. prolongation $x\leftarrow x+P_\ell e_{\ell+1}$;
5. post-smoothing.

```python
precond = sx.p_multigrid(
    matvecs=[A_fine, A_medium],
    restricts=[R_fine, R_medium],
    prolongs=[P_fine, P_medium],
    coarse_solve=solve_coarse,
    smoothers=[fine_diagonal, medium_smoother],
    cycles=1,
)
```

Despite its historical name, the routine is agnostic to whether levels arise
from mesh spacing $h$, polynomial degree $p$, spectral truncation, or a physics
coarsening. The caller owns consistency of shapes and transfer operators.

`multigrid` is the same cycle written over a list of `MultigridLevel` entries
and adds the remaining cycle parameters:

```python
precond = sx.multigrid(
    hierarchy.levels,
    coarse_solve,
    cycle="f",          # "v" (gamma = 1), "w" (gamma = 2) or the F-cycle
    cycle_index=None,   # or an explicit gamma, scalar or per level
    pre_smooth=2,
    post_smooth=1,
)
```

Arrays supplied as smoothers are interpreted as damped-diagonal smoothers,
with the weight set by `damping`; callables may implement richer applications.
Multigrid quality depends on complementary smoothing and coarse correction,
not the recursion alone {cite}`trottenberg2001`. The recursion is unrolled at
trace time, so a W-cycle over $L$ levels emits $2^{L-1}$ coarse solves into
the program; prefer the F-cycle for deep hierarchies.

## Geometric transfers and semicoarsening

`solvax.transfer` builds the restriction and prolongation of a structured
tensor-product grid as one small matrix per coarsened axis, applied as a
sequence of per-axis contractions. No N-D transfer operator is ever formed,
and an axis excluded by the mask is not contracted at all.

```python
restrict, prolong = sx.grid_transfer(
    (64, 64, 16),
    coarsen=(True, True, False),      # semicoarsening: the last axis stays fine
    boundary=("periodic", "periodic", "dirichlet"),
)
```

Three closures are available per axis, `"periodic"` ($n_f$ even, coarse point
$i$ at fine point $2i$), `"dirichlet"` ($n_f$ odd, interior unknowns only,
coarse point $i$ at fine point $2i+1$), and `"reflective"` (cell-centered with
a mirror closure), with `"full_weighting"` or `"injection"` restriction and
`"linear"` or `"injection"` prolongation. The default pair satisfies the
variational relation

$$
R = 2^{-d}P^{\mathsf T}
$$

exactly over the $d$ coarsened axes, and arrays may carry extra trailing field
axes, which ride along untouched.

Semicoarsening (coarsening only the axes along which the operator is strongly
coupled) is what makes multigrid work for anisotropic and convection-dominated
operators. Under full coarsening those problems leave error components that no
local relaxation can damp, because they are inexpensive for the operator yet
invisible to the coarse grid {cite}`trottenberg2001`. `coarsening_plan` handles
the bookkeeping, stopping each axis as its parity or minimum size runs out
while the others continue.

`semicoarsening_hierarchy` assembles a complete level list. Coarse operators
are obtained by **rediscretization** (rebuilding the same discrete physics on
each coarse grid) rather than by the Galerkin product $RAP$: it is cheaper and
it keeps every coarse operator in the structured (tridiagonal, banded) form the
smoothers need.

```python
def rediscretize(shape):
    matvec, bands = build_operator(shape)          # your own discretization
    return matvec, sx.tridiagonal_smoother(*bands, axis=0, periodic=True)

hierarchy = sx.semicoarsening_hierarchy(
    (128, 16), coarsen=(True, False), rediscretize=rediscretize, levels=4
)
coarsest, _ = build_operator(hierarchy.shapes[-1])
precond = sx.multigrid(
    hierarchy.levels,
    sx.dense_coarse_solve(coarsest, hierarchy.shapes[-1]),
)
```

The recursion has to bottom out on an *exact* solve, or the cycle inherits the
coarsest level's condition number {cite}`trottenberg2001`. `dense_coarse_solve`
supplies one without asking for an assembled matrix: it probes the same
matrix-free operator with unit vectors, factors the result once with a dense
LU, and closes over the factors. Coarsest grids are tiny by construction, so
the cubic cost is irrelevant, and when semicoarsening has left leading axes
the operator does not couple (per species, per energy, per wavenumber),
`batch_dims=k` probes and factors one small block per index instead of the
whole level.

## Smoothers

`solvax.smoothers` builds relaxation sweeps in the multigrid protocol
`smooth(matvec, x, b) -> x`, which improves a running iterate rather than
applying a fixed inverse to a right-hand side. `relaxation` converts any
approximate inverse into one:

| builder | inverts | use when |
|---|---|---|
| `jacobi_smoother` | $\operatorname{diag}(A)$ | isotropic coupling |
| `chebyshev_smoother` | $\operatorname{diag}(A)$ or any $M^{-1}$, polynomial in $M^{-1}A$ | isotropic coupling, more damping per matvec than damped Jacobi |
| `block_jacobi_smoother` | dense blocks along one axis | stiff within-cell physics |
| `tridiagonal_smoother` | lines along one axis | one strongly coupled direction |
| `plane_smoother` | whole 2-D planes | two strongly coupled directions |
| `upwind_smoother` | the upstream-triangular part | streaming/advection |
| `alternating_smoother` | composition of the above | mixed or unknown anisotropy |

Choose the Chebyshev interval to cover the modes that coarsening discards.
For the periodic five-point Laplacian with diagonal scaling, the eigenvalues
are $1-(\cos\theta_x+\cos\theta_y)/2$. Halving both grid dimensions
makes a mode high frequency when either absolute angle reaches $\pi/2$.
These eigenvalues span $[0.5,2]$, so the ratio is 4. The degree-three
worst-case error factor on this band is 0.074 with ratio 4 and 0.275
with the default ratio 10 at the same upper endpoint.

```python
import jax.numpy as jnp
import solvax as sx

lap = lambda u: 4.0 * u - sum(jnp.roll(u, k, a) for a in (0, 1) for k in (1, -1))
diag = jnp.full((64, 64), 4.0)
smooth = sx.chebyshev_smoother(diag, 2.0, ratio=4.0, degree=3)
rhs = (-1.0) ** jnp.indices(diag.shape).sum(axis=0)
x = smooth(lap, jnp.zeros_like(rhs), rhs)
```

When the spectrum is unknown, `lambda_max_estimate` depends on the start
vector and the iteration count. Each step needs one sum reduction for the
norm. When the sum of squares overflows, underflows or is zero, that step
first divides by the largest entry magnitude, so extreme finite scales give
finite results. A zero result can mean a zero start or a
nullspace direction. Retry with an independent start and check convergence.
A factor of 1.1 can still miss the top eigenvalue. Prefer an analytic bound
when available.

On a periodic 2-D Poisson problem preconditioned by a V(1,1) cycle, CG reached
1e-10 in 7 iterations with degree 3 against 8 with three damped-Jacobi sweeps
(the same matvecs). At degree 2 the default ratio 10 needed 9 to 10 against 9,
and ratios 3.3 to 4 needed 8; ratio 30 needed up to twice as many. The error
polynomial matches the
scaled Chebyshev polynomial to round-off, as does pyamg's `polynomial`
smoother on the same interval.

For a streaming operator the sweep *order* is what matters: relaxation must
visit points downstream, otherwise the error is simply transported back in
{cite}`brandt1993`. `upwind_smoother` expresses that ordering pointwise.
Keeping only the coupling to the upstream neighbour makes the swept operator
triangular in the flow direction, so a single batched tridiagonal solve
performs the whole ordered sweep with no sequential grid loop.

Measure, do not guess. `smoothing_factor` estimates Brandt's smoothing factor
{cite}`brandt1977`, the asymptotic error reduction restricted to the modes the
coarsening cannot represent, by power iteration on the Fourier-projected error
propagation operator:

```python
mu = sx.smoothing_factor(smooth, matvec, shape, key=key, coarsen=(True, False))
```

A smoother with $\mu$ near one will not be rescued by a better cycle, more
levels, or a stronger coarse solve.

## Randomized Nystrom preconditioning

When no grid hierarchy or structured coarse operator exists, a rank-$\ell$
randomized Nystrom approximation $A_{\mathrm{nys}}=U\Lambda U^T$ built from
$\ell$ operator applications gives the SPD preconditioner

$$
P^{-1}v=U\,\frac{\lambda_\ell+\mu}{\Lambda+\mu}\,U^Tv+(v-UU^Tv)
$$

for the regularized system $(A+\mu I)x=b$. When $\ell$ exceeds about twice
the $\mu$-effective dimension of $A$, the preconditioned condition number is
bounded by a small constant in expectation, independently of how the spectrum
decays {cite}`frangella2023`.

```python
precond = sx.nystrom_preconditioner(matvec, n, rank, jax.random.PRNGKey(0), mu=mu)
solution = sx.pcg(lambda v: matvec(v) + mu * v, b, precond=precond)
```

The sketch key is explicit, so construction is deterministic, jit-able, and
differentiable through both the sketch and the eigenfactors, gradients flow
through the preconditioner exactly like every other SOLVAX component. On a
decaying-spectrum SPD operator with a flat tail the test suite pins at least a
2x PCG iteration reduction; the target regime is fast spectral decay ahead of
a regularization shift.

The sketch applies `matvec` through `jax.vmap` over `rank` columns at once, so
the caller's operator is evaluated as a matrix product even when it is a plain
matvec on a single vector. On Ampere and later NVIDIA GPUs XLA satisfies an
unpinned matrix product on the tensor cores in TF32, which keeps 10 mantissa
bits, so the sketch can arrive with ~5e-04 relative error unless the operator
pins its own contractions with `precision=jax.lax.Precision.HIGHEST`. The
stabilizing shift is floored at the rounding actually measured on the core, so
a low-precision sketch costs approximation quality rather than producing a NaN
factorization, but it does cost it, and eigenvalues below that error level are
not resolvable. Pin the operator when the retained spectrum matters.

### Choosing the rank

The bound is stated in terms of the $\mu$-effective dimension, which a caller
does not usually know. `spectrum_span` is the posterior read: the smallest
retained eigenvalue over the largest. Near zero the sketch has reached into the
decaying tail and the approximation is capturing structure; near one the
spectrum inside the sketch is flat, which means the rank is too small to be
preconditioning anything and the bound's precondition is not met.

```python
precond = sx.nystrom_preconditioner(matvec, n, rank, key, mu=mu)
print(float(precond.spectrum_span))  # << 1 means the sketch reached the tail
```

`nystrom_preconditioner_adaptive` acts on that reading, doubling the rank until
the span clears a target and returning the rank it used:

```python
precond, rank = sx.nystrom_preconditioner_adaptive(matvec, n, key, mu=mu, span_target=1e-2)
```

The loop is ordinary Python, because each rank is a different static shape and
the growth cannot happen inside one traced computation. Build the
preconditioner when the operator changes, not inside a hot loop; each
individual build is pure JAX and the result is traceable as usual. On a
spectrum decaying geometrically the loop stops at rank 16; on a flat one it
grows to the cap and returns that rank, which is the honest report, no rank
preconditions a flat spectrum, and the caller learns that rather than paying
for a sketch that cannot help.

## Symmetric Galerkin deflation

PCG needs a fixed symmetric positive-definite preconditioner. Given a symmetric
smoother $S$, prolongation $P$, and Galerkin coarse operator
$A_c=P^TAP$, `galerkin_deflation` applies the balanced two-level inverse

$$
S + (I-SA)P A_c^{-1}P^T(I-AS).
$$

```python
coarse_template = jnp.zeros(coarse_shape)
precond = sx.galerkin_deflation(
    A_fine,
    symmetric_smoother,
    prolong,
    solve_galerkin_coarse,
    coarse_template,
)
```

Restriction is generated as the exact linear transpose of `prolong`, avoiding
an inconsistent transfer pair. The caller still owns the symmetry and positive
definiteness of $A$, $S$, and the coarse solve. Use the general V-cycle with a
flexible Krylov method when these requirements do not hold.

## Kronecker preconditioning

For a separable approximation $A\approx A_1\otimes A_2$,

$$
(A_1\otimes A_2)^{-1}=A_1^{-1}\otimes A_2^{-1}.
$$

`kronecker_nkp` accepts LU factors for the two factors and applies the inverse
through reshaping and two small solves:

```python
precond = sx.kronecker_nkp(lu_factor(A1), lu_factor(A2))
```

For a small dense matrix, `nearest_kronecker(matrix, na, nb)` obtains a
rank-one Kronecker approximation from the leading singular triplet of the Van
Loan-Pitsianis rearrangement {cite}`vanloan1993`.

The extraction itself requires the dense matrix and is therefore a model or
setup tool, not a large matrix-free operation.

## Mixed-precision wrapper

```python
precond32 = sx.mixed_precision(precond64, dtype=jnp.float32)
```

Inputs are cast down for the preconditioner and results cast back. Flexible
GMRES can tolerate this varying/inexact action. PCG requires additional care:
the effective preconditioner must remain positive definite.

## Float32 factors inside a float64 Krylov solve (GMRES-IR)

Plain iterative refinement with float32 factors contracts the error by about
`kappa * eps32` per sweep and stalls or diverges once that nears one. Used as the
fixed preconditioner of a float64 GCROT/FGMRES solve, the same factors still
reach a float64 residual, because the Krylov method only needs `M^{-1} A` to be
well clustered:

```python
low = sx.direct.block_thomas_factor(*(a.astype(jnp.float32) for a in (lower, diag, upper)))
precond = lambda r: sx.direct.block_thomas_solve(low, r.astype(jnp.float32)).astype(r.dtype)
sol = sx.gcrot(apply, b, precond=precond, rtol=1e-12, fixed_precond=True)
```

Float32 values passed to `sparse_solve` give float32 SuperLU/MUMPS factors the
same way. The block-tridiagonal solvers request their block products at
`jax.lax.Precision.HIGHEST`, so on GPUs, where JAX's default float32 matmul
precision may be TF32, the float32 factors keep float32 accuracy instead of
about three digits. Other float32 and complex64 matrix products, in your
operator, in GCROT recycling, in the eigensolvers' Gram matrices and in periodic
banded solves with several right-hand sides, still follow
`jax_default_matmul_precision`; on Ampere and later GPUs, set it to `"highest"`
if they matter. Measured with
`benchmarks/benchmark_gmres_ir.py`, 8 CPU cores and an RTX A4000: the float32
preconditioner reaches 1e-12 in 9-21 GCROT iterations where two refinement sweeps
stop between 1e-6 and 1e-11. It pays on the CPU only where the float64
factorization dominates (128 blocks of 256: 3.9 s float64 factor against
0.9 s + 1.7 s); on the A4000 the float32 factor is 2-3x faster but the Krylov
iterations cost more than the float64 substitution (0.42 s against 0.21 s in
total at 128 blocks of 256), so float64 block Thomas remains the faster route there.

## Constraint-aware preconditioning

For bordered systems, use `schur_projected_precond`; see {doc}`operators`.
It incorporates the small constraint Schur complement rather than ignoring
Lagrange multipliers.

## How to evaluate a preconditioner

Measure:

- outer iterations and true residual;
- setup/factorization time;
- application time per iteration;
- memory and compilation cost;
- convergence across the full parameter regime.

A preconditioner that halves iterations but costs ten operator applications per
use is not an improvement. Benchmark complete solves, including setup reuse.

## Compatibility table

| Preconditioner | FGMRES | GCROT | PCG |
|---|---|---|---|
| Jacobi | yes | yes | yes if positive |
| Block Jacobi | yes | yes | yes if HPD |
| changing/inexact nested solve | yes | yes | generally no |
| positive additive composition | yes | yes | yes if components are SPD |
| line smoother | yes | yes | only if resulting action is SPD |
| V-cycle | yes | yes | only with a symmetric positive cycle |
| balanced Galerkin deflation | yes | yes | yes if components are SPD |
| mixed precision | yes | yes | validate positivity carefully |

## API summary

- {func}`solvax.precond.jacobi`
- {func}`solvax.precond.block_jacobi`
- {func}`solvax.precond.coarse_operator`
- {func}`solvax.precond.line_smoother`
- {func}`solvax.precond.additive_preconditioner`
- {func}`solvax.precond.p_multigrid`
- {func}`solvax.precond.galerkin_deflation`
- {func}`solvax.randomized.nystrom_preconditioner`
- {func}`solvax.precond.mixed_precision`
- {func}`solvax.precond.kronecker_nkp`
- {func}`solvax.precond.nearest_kronecker`

Runnable counterparts: examples 02, 07, 08, 09, 10, 11, and 12.
