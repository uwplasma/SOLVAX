# FGMRES and GCROT recycling

SOLVAX provides restarted flexible GMRES for general matrix-free systems and a
GCROT-style extension for sequences of related systems. Both use right
preconditioning, and both preserve the operand's layout: a state of any rank is
handed to the operator in its own shape, never raveled and unraveled around
each application. GMRES supports arbitrary matching JAX pytrees;
GCROT takes a single array (its recycle pair, being a basis rather than a
state, is stored as flat `(n, k)` columns).

## Flexible GMRES

Given $A x=b$ and an initial guess $x_0$, form $r_0=b-Ax_0$ and
$v_1=r_0/\beta$, where $\beta=\lVert r_0\rVert_2$. At Arnoldi step $j$,

$$
z_j=M_j^{-1}v_j, \qquad w_j=A z_j.
$$

Orthogonalization produces

$$
A Z_m=V_{m+1}\bar H_m,
$$

where $Z_m=[z_1,\ldots,z_m]$, $V_{m+1}$ has orthonormal columns, and
$\bar H_m$ is upper Hessenberg. The correction is

$$
x_m=x_0+Z_my_m,
\qquad
y_m=\arg\min_y\lVert\beta e_1-\bar H_my\rVert_2.
$$

Storing $Z_m$ instead of assuming a fixed $M^{-1}$ makes the method flexible:
the preconditioner may change at every step {cite}`saad2003`.

SOLVAX uses two passes of classical Gram-Schmidt (CGS2) and incremental Givens
rotations. For complex inputs, projections are Hermitian and the rotations use
a scaled unitary LAPACK-style convention. The true residual is recomputed at
restart boundaries and after the final cycle.

## API usage

```python
solution = sx.gmres(
    matvec,
    b,
    x0=None,
    precond=None,
    restart=30,
    rtol=1e-8,
    atol=0.0,
    max_restarts=None,
    max_steps=None,
    fixed_work=False,
)
```

### Inputs

| Input | Meaning |
|---|---|
| `matvec` | pure JAX callable `v -> A v` preserving the operand structure |
| `b` | array or matching-leaf pytree right-hand side, real or complex |
| `x0` | optional initial guess; zero by default |
| `precond` | right inverse action `v -> M_j^{-1}v`; identity by default |
| `restart` | maximum Arnoldi steps per cycle |
| `rtol`, `atol` | true residual stopping tolerances |
| `max_restarts` | maximum number of Arnoldi cycles (50 when `max_steps` is omitted) |
| `max_steps` | optional exact cap on total Arnoldi steps across all cycles |
| `fixed_work` | use fixed-length scans and mask converged slots |

The optimized array path expects a flat one-dimensional right-hand side. For
a three-dimensional field, either flatten before calling `gmres` and reshape
the solution afterward, or supply an `inner_product` such as
`lambda left, right: jnp.vdot(left, right)`. Supplying `inner_product` selects
the shape-general PyTree path and the operator, initial guess, and
preconditioner must preserve that array/PyTree structure.

Inside `shard_map`, pass `axis_name=` when `b` is a flat local shard. GMRES
then stays on its matrix path and makes two reductions per iteration: one for
the first Gram-Schmidt pass, one for the second pass and the norm. Call
`shard_map` with `check_vma=False`.

### Output

`KrylovSolution` contains `x`, true `residual_norm`, total inner
`iterations`, `converged`, and `recycle=None`.

### Fixed-work embedding

Set `fixed_work=True` when a solve must sit inside `jax.lax.scan` with a
static reverse-mode cost. SOLVAX then executes fixed-length scan control for
all configured restart and Arnoldi slots and masks state updates after
convergence. `iterations` continues to report useful Arnoldi updates, not
padded slots, and the returned solution and true-residual test are unchanged.
The default remains the lower-work early-exit path.

Differentiating a converged equation is usually better conditioned and cheaper
than differentiating Krylov arithmetic. Wrap GMRES with `linear_solve` for the
implicit derivative; direct differentiation through `fixed_work=True` is
available for deliberately unrolled algorithms and is guarded at happy
breakdown and a zero right-hand side.

## Restart trade-off

Unrestarted GMRES minimizes over an expanding Krylov space but stores
$O(nm)$ basis data and performs $O(nm^2)$ orthogonalization through $m$ steps.
Restarting caps memory and compiled shapes, but discards spectral information
and can stagnate. Increase `restart` when memory permits and convergence stalls;
improve the preconditioner before relying on very large restart spaces.

## GCROT-style recycling

For a sequence $A_i x_i=b_i$, retain source and image bases $(U,C)$ satisfying

$$
A U=C,\qquad C^HC=I.
$$

Before each Arnoldi cycle, project the residual over the recycled space:

$$
x\leftarrow x+UC^Hr,\qquad
r\leftarrow(I-CC^H)r.
$$

The new Arnoldi cycle is built for the deflated operator

$$
(I-CC^H)AZ_m=V_{m+1}\bar H_m.
$$

Two strategies decide what the recycle space keeps, selected with
`recycle_strategy`.

**`"fifo"`** (default) inserts the cycle's normalized correction into a
fixed-size FIFO recycle space. It costs $O(nk)$ and retains what restarting
would discard, but deflates slow eigenmodes only indirectly.

**`"harmonic"`** is deflated restarting (GCRO-DR). Over the augmented space
$W=[U,Z_m]$, the stored relations $AU=C$ and $AZ_m=CB_m+V_{m+1}\bar H_m$ give

$$
AW=Y\bar G,\qquad Y=[C,V_{m+1}],\qquad
\bar G=\begin{pmatrix} I_k & B_m\\ 0 & \bar H_m\end{pmatrix},
$$

so the harmonic Ritz condition $AWg-\theta Wg\perp\operatorname{range}(AW)$
becomes the small dense problem $\bar G^H\bar Gg=\theta\bar G^HY^HWg$, solved
for $\mu=1/\theta$ and truncated to the $k$ largest $|\mu|$, the eigenvalues
nearest the origin, which are what make a restarted method stall. The new pair
is reconstructed as $U_{\text{new}}=WG$ and $C_{\text{new}}=Y\bar GG=AU_{\text{new}}$,
so deflated restarting needs no extra operator applications
{cite}`parks2006,morgan2002`. Augmenting with $U$ is what lets the space
accumulate across cycles rather than being rebuilt from a Krylov space the
deflation has already emptied.

On a spectrum with a handful of eigenvalues decades below the bulk, the test
suite pins `"harmonic"` at under three quarters of the FIFO matvec count
(measured 42 against 90, with unpreconditioned GMRES not converging at all).
The small eigenproblem uses `jnp.linalg.eig`, which JAX implements on CPU;
`"harmonic"` is not intended to be differentiated through, take gradients
with `linear_solve` or `recycled_linear_solve`, which need no derivative of
the solver.

When a recycle pair is supplied for a changed operator, either strategy
recomputes $AU$ and uses a thin QR factorization to restore $AU=C$ for the
current system.

```python
recycle = None
for parameter in scan:
    solution = sx.gcrot(
        make_matvec(parameter),
        b,
        m=30,
        k=10,
        recycle=recycle,
        rtol=1e-10,
    )
    recycle = solution.recycle
```

`m` is the inner FGMRES cycle length and `k` is the fixed recycle dimension.
The returned `recycle` arrays have shape `(n, k)` and may contain zero-padded
unused columns.

### Recycling across optimization, and the drift diagnostic

A gradient-based optimization loop solves *two* slowly varying families: the
primal ``A(theta_j) x = b`` and the adjoint ``A(theta_j)^T lam = g``. Each is
its own sequence, carry one recycle pair per direction:

```python
primal = sx.gcrot(matvec, b, m=30, k=10, recycle=primal_pair)
adjoint = sx.gcrot(matvec_t, g, m=30, k=10, recycle=adjoint_pair)
primal_pair, adjoint_pair = primal.recycle, adjoint.recycle
```

On a warm start the solution reports `recycle_drift`: the mean principal-angle
sine between the incoming recycle image space and its re-established span
under the current operator. It is zero for an unchanged operator, and grows
*linearly* with the operator step ``||A(theta_{j+1}) - A(theta_j)||`` (a
Davis–Kahan subspace-rotation effect), so it tells the caller directly whether
the optimizer's step size keeps the recycled space useful, small drift and
falling iteration counts, or drift near one and a pair no better than a cold
start. On the continuation family in `benchmarks/benchmark_recycling.py`, both
carried pairs collapse the per-step iterations from 32 to 2–3 within four
steps (a 3.3× total matvec reduction over ten steps) at measured drift
~1e-3 per step, while per-step cold GCROT shows no gain at all, the carrying
is the mechanism, not the deflation itself. The 3.3× figure comes from
`benchmarks/results/gpu/recycling.json` (`n=200`, `m=30`, `k=10`,
`rtol=1e-10`): ten cold FGMRES solves take 320 iterations, against 97 for the
recycled primal solves and 98 for the recycled adjoint solves.

### When to drop the pair

The diagnostic reports; it does not decide. `RECYCLE_DRIFT_ADVISORY` is a
calibrated answer to the question it raises, measured on a continuation of a
200×200 diagonally dominant operator perturbed along a fixed direction with
`m=20`, `k=8`, `rtol=1e-10`, comparing a warm-started solve against a cold one
at the same parameter:

| drift | warm / cold iterations | verdict |
|---|---|---|
| 3.5e-05 | 12 / 21 | reuse helps |
| 3.5e-03 | 16 / 21 | reuse helps |
| 3.5e-02 | 18 / 21 | reuse helps |
| 0.33 | 28 / 30 | reuse helps |
| 0.58 | 69 / 70 | reuse helps |
| 0.73 | 449 / 432 | reuse costs 4% |
| 0.87 | neither converges | operator is the problem |

Two things that settles. Reuse pays over almost the whole range, a pair whose
subspace has rotated by a third of a right angle on average still beats
starting cold, so a conservative threshold throws away most of the benefit.
And the downside is mild: keeping an obviously stale pair cost four percent,
not a factor. Hence the advisory value of 0.6, and hence the advice not to
agonize below it:

```python
sol = sx.gcrot(matvec, b, recycle=previous.recycle)
carry = None if sol.recycle_drift > sx.RECYCLE_DRIFT_ADVISORY else sol.recycle
```

This is one operator family. A problem whose spectrum *reorganizes* rather than
shifts can invalidate a pair at much lower drift, so confirm the number against
a cold solve on your own continuation before relying on it.

## Relationship to the literature

The implementation follows the recycling framework of Parks et al. and the
deflated-restart motivation of Morgan {cite}`parks2006,morgan2002`. The default
`"fifo"` strategy is not GCRO-DR: it retains one optimal cycle correction per
restart rather than selecting harmonic Ritz vectors, which keeps the update
shape-static and $O(nk)$ but may identify difficult invariant subspaces more
slowly. `recycle_strategy="harmonic"` is the harmonic-Ritz deflated restart of
Parks et al., section 3, over the augmented space.

## Choosing between Krylov methods

| Method | Matrix assumptions | Memory | Best use |
|---|---|---|---|
| PCG | Hermitian positive definite | short recurrences | SPD elliptic and energy systems |
| FGMRES | general square operator | restart-sized basis | isolated nonsymmetric/indefinite solve |
| GCROT | general sequence | basis plus recycle pair | continuation, time stepping, optimization |
| BiCGSTAB | general; not in SOLVAX | short recurrences | memory-limited nonsymmetric solves, but irregular residuals |
| direct structured | exact known structure | factors | repeated solves with exact band/block form |

## Preconditioning patterns

- `jacobi` for scaling problems;
- `block_jacobi` for strong within-cell coupling;
- exact banded or block-Thomas inverse of a coupling-dropped operator;
- `line_smoother` for anisotropy;
- `multigrid` / `p_multigrid` for scale-separated elliptic error, over a
  semicoarsened geometric hierarchy when the coupling is directional;
- mixed-precision or truncated inner solves, which flexibility permits.

See {doc}`../preconditioners` for formulas and examples.

## Failure and performance diagnostics

- `converged=False` means the true final residual missed the requested
  tolerance; increase work or improve the preconditioner.
- A small internal least-squares estimate is not used as the final truth;
  inspect `residual_norm`.
- Near linear dependence increases orthogonalization sensitivity. CGS2 reduces
  but does not eliminate finite-precision loss of orthogonality
  {cite}`giraud2005`.
- A stale recycle space remains algebraically refreshed for the current
  operator but can be ineffective. Drop it after discontinuous parameter
  changes.
- `restart`, `m`, `k`, and `max_restarts` are static compiled sizes.

## Complex systems and gradients

Complex systems use conjugate inner products. `gmres` can be supplied as the
primal and transposed solver to {func}`solvax.implicit.linear_solve`. For a
real objective of complex state, validate the adjoint convention with finite
differences; see `examples/18_complex_krylov_gradient.py`.

## API summary

- {func}`solvax.krylov.gmres`
- {func}`solvax.krylov.gcrot`
- {class}`solvax.krylov.KrylovSolution`
- {func}`solvax.krylov.krylov_status_name`

Runnable counterparts: `examples/02_advection_preconditioning.py`,
`examples/03_recycled_continuation.py`, and
`examples/18_complex_krylov_gradient.py`.
