# Changelog

## 0.37.1

- `generalized_eigenpairs`: the probe solve that checks each block-Thomas
  factorization now solves for `b = A p` with `p` fixed, and `fallback` is True
  when its backward error is above `max(tol, eps**0.75)`. With a fixed `b`, a
  shift near an eigenvalue of a trailing block hid the pivot growth behind a
  solution dominated by the near-null eigenvector, so the dense path never
  ran; on a 4 x 4 band with the shift 1e-10 below an eigenvalue the iteration
  stalled at a residual of 1.2e-6 with `dense_limit` set. It now takes the dense
  path and converges. `fallback` now depends on `tol`: the bound was
  `eps**0.75`, so a probe between that and `tol` no longer sets it, and with
  `tol` below a probe that 0.37.0 accepted it is now True. The returned
  residual is computed from the bands in every case.
- `generalized_eigenpairs` takes the real part of a complex `target` without a
  `ComplexWarning`: the eigenvalues are real, so those nearest `z` are those
  nearest `Re z`. The selection is unchanged.
- `pseudo_arclength_corrector` uses its `inner_product` in the arclength
  constraint as well as in GMRES; it used `vdot`, so with a weighted metric the
  corrected point lay on a hyperplane not orthogonal to the tangent in that
  metric. The default is unchanged.

## 0.37.0

- New: cubic splines in `solvax.splines` (not-a-knot, natural, clamped,
  periodic and monotone ends, given or Akima slopes; evaluation, exact
  integrals, interval coefficients; 2-D tensor-product splines) (#225, #226,
  #229, #230, #231). `solvax.special` with elliptic integrals, Bessel J0/J1 and
  the plasma dispersion function (#224). `certified_root` (#223) and a
  backtracking, implicitly differentiated `newton_krylov_root` (#228).
  `generalized_eigenpairs` takes a warm start and a traced `max_iter` (#219).
  `axis_inner_product` reduces over several mesh axes and takes weights (#206).
- `root_solve` no longer forms the dense Jacobian for its tangent above
  `dense_limit` unknowns (default 1024): the tangent and adjoint are restarted
  GMRES, optionally preconditioned with `tangent_precond`, and the derivative
  is NaN when GMRES does not converge. Complex vector roots and `has_aux` are
  supported (#222).
- `generalized_eigenpairs` has an explicit dense fallback with default
  `dense_limit = 0`, was 2048 (#216); it returns `converged=False` for non-Hermitian input, keeps
  float32 bands in float32 and no longer reports a fallback for a target close
  to an eigenvalue (#217, #218); it certifies the nearest excluded pair (#212).
- `block_thomas` factors with `normalized=True` (#207). The Eisenstat-Walker
  forcing floor follows the outer tolerance (#215). Sparse host callbacks are
  refused when `JAX_PLATFORMS` hides the CPU (#220). A warning is raised on
  JAX 0.5 to 0.8.1 (#221).

## 0.36.2

- `fast_diagonal`, `flux_form_operator` and `fast_diagonal_schur` take a
  `(lower, upper)` pair of `"dirichlet"` and `"neumann"` ends for an axis
  (#172, #200).
- `block_thomas_solve` runs both substitution sweeps as scans, so its program
  no longer grows with the number of blocks: cold compile of a 31 x 150 solve
  falls from about 9 s to about 1 s; warm solve time is unchanged.
- `generalized_eigenpairs` uses six shift-invert applications per sweep instead
  of three (#193).
- CI runs every job on GitHub-hosted runners (#198).

## 0.36.1

- `fgmres` (flat path) applies the accumulated Givens rotations to each new
  Hessenberg column as one matrix-vector product instead of a sequential loop.
- On CUDA, `tridiagonal_solve_checked` with the default Thomas method runs one
  fused Pallas kernel when at most 4096 systems are batched; CPU is unchanged.

## 0.36.0

- `generalized_eigenpairs` extracts pairs by Rayleigh-Ritz for the shift-invert
  operator, ranked by `|mu|`, over a block Krylov space of three applications
  per sweep. A target between an isolated and an accumulating eigenvalue no
  longer stalls on Ritz ghosts. `iterations` and `max_iter` now count sweeps.

## 0.35.3

- Reverts the right-side Schur coupling of 0.35.2, which made the factored and
  unfactored block-Thomas routes disagree by up to 1.6e-3 on ill-conditioned
  bands.
- `block_thomas` and `mixed_precision_block_thomas` differentiate implicitly
  through `jax.lax.custom_linear_solve`, reusing the factorization for tangents
  and adjoints: reverse mode is 3-9x faster with 2.6-5x less temporary memory,
  with unchanged values.

## 0.35.2

- `block_thomas_factor` and `block_thomas_factor_fn` form the Schur coupling
  with right-side triangular solves: 10-25% faster per Schur step on one CPU
  thread for dense blocks of 64 to 800.

## 0.35.1

- Broadcast coefficient bands in tridiagonal solves are handled correctly
  (#181). The checked real Thomas CUDA forward sweep with pivot diagnostics is
  shared (#180).

## 0.35.0

- Full-node helpers: `available_cpus`, `map_independent`,
  `shard_batch(check_vma=)` and `chunk_map(mesh=)`. The JAX floor is unchanged.

## 0.34.1

- `block_cyclic_reduction_factor(..., factor_dtype=...)` keeps the complex
  kind: complex bands with a real low-precision `factor_dtype` no longer drop
  their imaginary parts in the reduction levels (#175).

## 0.34.0

- `plan_exponential_action`, `exponential_action` and `plan_chebyshev_action`
  apply the exponential of an operator with a fixed, host-chosen plan, so value,
  JVP and VJP differentiate the same polynomial (#142).
- `fast_diagonal` (separable inverse of `shift - coefficient * laplacian`),
  `flux_form_operator`, `fast_diagonal_schur`, and `inverse_iteration` with a
  residual certificate and an eigenvalue-only derivative (#169, #170).
- `pcg_linear_solve` returns NaN for a nonfinite cotangent in the transposed
  solve (#169). Propagator eigenpair certification rejects zero and nonfinite
  vectors (#141).

## 0.33.0

- A real `factor_dtype` given complex bands selects the complex dtype of the
  same width; it previously discarded the imaginary part (#164).
- `block_thomas_factor(..., normalized=True)` keeps the normalized lower
  couplings, so primal and transposed solves apply each Schur LU once (#163).
- `block_cyclic_reduction_factor`: block cyclic reduction with a normalized
  Thomas leaf, accepted by `block_thomas_solve` (#165).

## 0.32.1

- `generalized_eigenpairs`: the eigenvector tangent of an exactly degenerate
  pair is the gauge-fixed subspace tangent instead of NaN, so reverse-mode
  cluster means no longer pick up NaN on some XLA builds (#166).

## 0.32.0

- `generalized_eigenpairs`: targeted eigenpairs of Hermitian block-tridiagonal
  pencils `F y = lam G y` by shift-invert subspace iteration, with residual,
  orthogonality, convergence and gap diagnostics, a dense fallback on a
  Schur-pivot breakdown, and implicit first-order derivatives (#160, #161).
- `block_thomas_solve(..., adjoint=True)` solves with the conjugate transpose.

## 0.31.0

- `SpluFactorization(backend="mumps")` runs on the `python-mumps` wheels
  (`pip install solvax[mumps-wheel]`) when PyMUMPS is absent, takes
  `out_of_core=True`, and under NumPy 2 can run MUMPS in a worker process
  (`SOLVAX_MUMPS_PYTHON`) (#156).

## 0.30.0

- `solvax.ode`: `erk_step` (embedded explicit Runge-Kutta step with a
  local-error estimate and an optional stage projection), the `RK4_2`, `BS3_2`
  and `DOPRI5_4` tableaux, `error_norm`, `PIController`/`step_factor`, and
  `erk_integrate`.

## 0.29.0

- `block_tridiagonal_from_products(apply, blocks)` recovers a block-tridiagonal
  operator from `3 ceil(m / batch)` batched products;
  `block_thomas_factor(..., shift=sigma)` factors `A - sigma I`.
- `block_thomas_solve` indexes the bands directly, so jit no longer copies them
  (removes a GPU out-of-memory failure on large banded factors).

## 0.28.5

- `gmres` and `gcrot` compile once per operator code and shape: the arrays and
  floats of a new closure enter a module-level jit as arguments (#151).

## 0.28.4

- `pcg` and `pcg_linear_solve` skip the initial matvec when `x0` is None
  (#130, #147).

## 0.28.3

- `block_thomas_factor` and `block_thomas_factor_fn` write the Schur factors
  straight from the scan: compiled temporaries for a 64-block, 779-wide float64
  system fall from 937 MB to 24 MB (#144).

## 0.28.2

- FGMRES: the Givens-rotation loop has a static, masked bound; results are
  bitwise identical, and on GPU one host round trip per rotation is removed
  (#139).

## 0.28.1

### Warm-started GCROT keeps O(n k) memory

The recycle drift diagnostic computed on every warm start (`gcrot(recycle=...)`)
ran an SVD of the n-by-k residual of the old recycle columns, which a backend
served with an n-by-n workspace: a 113 GB allocation on a 13 x 19, `Nxi = 48`
DKX deck. It now takes a thin QR of that residual and the SVD of the k-by-k
factor, which has the same singular values. A test walks the traced solve and
checks that every SVD operand is at most `2 (m + k)` on a side.

### Documentation

`fixed_precond=True` (0.28.0) forms `M^{-1}(V y)` once per cycle, which
amplifies roundoff by the preconditioner gain; the docstrings now advise keeping
the stored basis for nearly singular preconditioners.

## 0.28.0

### Single-basis Krylov for fixed preconditioners

`gmres` and `gcrot` take `fixed_precond=True` when the preconditioner is a fixed
linear map. The flexible cycle then stores only the Arnoldi basis `V`, not
`Z = M^{-1} V`, and forms the update as `M^{-1}(V y)` with one extra
preconditioner application per cycle; this halves the basis memory. Cycles
longer than 64 also orthogonalize only against the filled basis rows instead of
the whole zero-padded basis. Both changes keep the iteration counts: on a
90,000-unknown convection-diffusion solve at restart 1,000 (8 CPU cores) every
build took 663 iterations, and the wall time fell from 211 s to 70 s and peak
memory from 2.83 GiB to 1.32 GiB. At 250,000 unknowns the filled-rows build
took 773 s and 6.4 GiB, the single-basis build 459 s and 2.6 GiB (1,238 and
1,237 iterations); 0.27.0 did not finish within 30 minutes.

### Float32 factors as a float64 Krylov preconditioner

Float32 block-Thomas or sparse-LU factors used as the fixed preconditioner of
a float64 `gcrot` solve (GMRES-IR) reach a 1e-12 residual in 9-21 iterations
on block-tridiagonal systems where float32 iterative refinement stalls. See
the preconditioner guide for the measured CPU and GPU trade-off, including the
TF32 default matmul precision that degrades float32 factors on GPUs.

## 0.27.0

### Dependency floors

SOLVAX now declares `equinox>=0.13.3`, `jax>=0.4.38`, `jaxlib>=0.4.38` and
`numpy>=1.24`. Previously it declared bare `equinox` and `jax`, so installing
or upgrading SOLVAX into an environment that already held an older equinox kept
it; with jax >= 0.10 that equinox fails on import
(`jax.interpreters.batching.NotMapped`), and equinox 0.13.1-0.13.2 fail at
trace time under jax 0.11 (`jax.core.mapped_aval`). equinox 0.13.3 is the first
release that imports and traces under jax 0.9.2 through 0.11.2. The minimum CI
lane installs exactly these floors, and a test keeps the two in step.

### Also in this release

- Host-side iterative refinement for sparse-direct solves
  (`HostFactorOptions(refine_steps=k)`) and a traced `sparse_backward_error`.
- Fewer operator applications in flat-array `gmres` and `gcrot`.
- Complex operators stay complex in `matrix_from_products`, `verify_products`,
  `iterative_refinement` and `as_low_precision`.
- `column_groups` builds the column-intersection graph with one sparse product.
- The host factorization cache is keyed on the pattern's structure.

## 0.26.0

### Sparse-direct solves and eigenvalue derivatives inside traced JAX code

`solvax.sparse_direct` makes SOLVAX's SuperLU and MUMPS factorizations callable
from `jit`, `grad` and `vmap` (#121).

- `sparse_solve(pattern, values, b, options=...)` is a
  `jax.lax.custom_linear_solve` over a static `CsrPattern` and traced values.
  The forward, tangent and reverse (transposed) solves are host callbacks that
  reuse one cached factorization, so `value_and_grad` factors once. `vmap` over
  right-hand sides is a single multi-RHS solve. Gradients with respect to the
  values and `b` match dense `jnp.linalg.solve` autodiff.
- `sparse_eigenvalue(operator, params, pattern, values, shift, ...)` factors
  `A - shift I` once, runs shift-invert ARPACK for the eigenvalues nearest the
  shift, selects `max_real` or `nearest`, and computes the left eigenvector with
  conjugate-transposed solves on the same factor. Its derivative is the
  first-order eigenvalue perturbation, with no extra factorization.

Measured for GKX's linear gyrokinetic operator at 3,072 unknowns: the
growth-rate gradient matches a dense eigensolve to 3e-13 and takes 4-5.5 s
compiled, against 117-193 s for dense and matrix-free shift-invert routes.
Execution is host CPU; no GPU factorization is added in this release.

## 0.25.0

### MUMPS as an explicit, memory-admitted factorization

`SpluFactorization` accepts an optional MUMPS backend alongside the default
SuperLU (#118). Numerical factorization is refused after symbolic analysis if
the estimated memory (`INFOG(16)`, `INFOG(21)`) exceeds a required byte budget
with a configurable margin, and the internal workspace is capped through
`ICNTL(23)`. Real and complex `N`, `T` and `H` substitutions, and multiple
right-hand sides, reuse one factorization. Execution is single-rank CPU through
`MPI.COMM_SELF`; there is no distributed factorization, no automatic backend
selection and no JAX tracing. The workspace cap is not a process memory cap, so
callers still need their own headroom. PyMUMPS and compatible MUMPS/MPI
libraries are optional dependencies, and a missing binding raises an
actionable error. SuperLU remains the default.

### Reusable scalar tridiagonal factors

Public array-only factor and solve functions let callers whose coefficient
bands stay fixed skip repeated Thomas elimination (#117). The checked solve
keeps the existing pivot, backward-residual and fallback contract, and the
factor object retains the exact input bands so certification never relies on
reconstructing them. On a warmed CPU benchmark of shape `(257, 64)` over 200
checked solves, reuse takes a solve from 0.228 ms to 0.176 ms (1.30x) with
identical solutions and diagnostics; the unchecked path is 2.60x faster.

### Complex matrices keep their phase under equilibration

`equilibrate` cast its input to float64 before computing magnitudes, which
silently discarded the imaginary part of a complex matrix and returned the
scaling of a different operator (#116). It now keeps complex entries, with the
row and column scales still real. On `[[1e-6+1j, 2j], [0, 3000-4000j]]` the
previous release's diagonal-scaling identity was off by up to 1e6.

### Least-squares reports its inner solve

`gauss_newton_least_squares` exposes aggregate and per-step PCG convergence and
relative residuals (#119), which its documentation already told callers to
inspect. Accepting an inexact step on a good trust ratio remains the default;
`require_linear_convergence=True` opts into rejecting a step whose inner solve
missed its tolerance.

## 0.24.0

### Scaling a matrix before it is factored

`solvax.equilibration` applies Ruiz's algorithm: scale rows and columns
alternately by the square root of their largest entry, until every row and
column maximum is near one (#114).

- `equilibrate(matrix)` returns an `Equilibration` carrying the scaled matrix
  and both diagonals, with `scale_rhs` and `unscale_solution`, so `A x = b` is
  solved as `D_r A D_c y = D_r b` with `x = D_c y`.
- Convergence is linear, so the default runs up to thirty sweeps and stops early
  once the maxima are within a per cent of one. The sweeps are cheap next to the
  factorization they prepare.

A factorization chooses its pivots from the matrix it is handed, so rows
spanning many orders of magnitude make it choose badly. Solvers that pivot
completely scale internally; a static-pivoting one does not, and returns a
factorization of a different matrix, which refinement cannot repair.

Measured on a drift-kinetic operator of 66,004 unknowns whose rows carry
streaming, collision and constraint terms at once, factored with MKL PARDISO on
four cores: as assembled, 201 s and a relative residual of 9.4e-2 that an outer
defect correction drove to 117; equilibrated first, 103 s and 1.2e-10 after
refinement. For reference SuperLU takes 2,732 s at 19.1 GiB on the same matrix
and host, and MUMPS, which scales and matches by default, about 40 s.

## 0.23.0

### Recovering a sparse matrix from products with it

`solvax.compression` builds a sparse matrix from products with a matrix-free
operator, given its sparsity pattern (#111).

- `column_groups(pattern)` partitions the columns so that no two in a group
  share a row, by a greedy largest-first distance-2 colouring of the column
  intersection graph.
- `matrix_from_products(apply, pattern, groups=None)` then costs one product per
  group rather than one per column. A product with the sum of a group's unit
  vectors carries every entry of each of its columns, because each row receives
  a contribution from at most one of them (Curtis, Powell & Reid, 1974).
- `verify_products(matrix, apply)` compares the result against the operator on
  random vectors.

`sparse_operator_matrix` samples every column and so costs `n` products, which
confines it to small problems. The number of groups cannot fall below the count
of entries in the densest row, and on structured operators it lands near that
bound: a drift-kinetic operator with 633,600 unknowns and 198 entries per row is
recovered in 8,800 products, 1.4 per cent of one per column.

The pattern must be a superset of the operator's nonzeros. An entry outside it
is not merely missed: it lands in a row where another column of the same group
also contributes, and the two are summed, so entries that *are* in the pattern
come back wrong. The resulting matrix factors successfully and answers a
different question, which is why `verify_products` exists and why a caller
assembling an operator it did not write should use it.

A caller whose operator has a stencil knows its groups already and can pass
them, skipping the colouring; that cost is the pattern's nonzero count times its
row density.

### Continuous integration

- The optional-backend job installs JAX below 0.11.2 (#112). `adv-jax-math` 1.2
  imports `VJPHiPrimitive` from `jax.experimental.hijax`, which JAX 0.11.2 no
  longer provides, so the extra installed and then failed to import. The library
  keeps no upper bound on JAX, so the cap lives on that job alone.

## 0.22.0

### Block Thomas with operator couplings

`block_thomas_factor_ops` and `block_thomas_solve_ops` solve block-tridiagonal
systems whose off-diagonal blocks are linear operators rather than dense bands,
supplied as `couple(params, k, Z, *, which, transpose)` (#106). A shared sparse
stencil such as `a_k S + b_k diag(mu)` is the intended case.

- The factorization runs the Schur recurrence of `block_thomas_factor` but forms
  `U_k Delta_{k+1}^{-1} L_{k+1}` by applying `U_k` to a matrix. It materializes
  at most one `m x m` block per step and stores only the Schur factors, a third
  of the stored-band factors.
- The solve is two carry-threaded scans over block indices. It supports
  transposed solves, `jit`, `vmap`, `jax.linear_transpose` and reverse mode
  without copying the factors, and coupling coefficients travel in `params` as
  pytree data.
- `factor_dtype` puts the Schur factors in lower precision under
  working-precision substitution, and `store="inverse"` keeps `Delta_k^{-1}` so
  each solve step is a matrix product instead of two triangular solves (#107).
- `docs/solvers/block_tridiagonal.md` documents the contract and the storage
  options, and `benchmarks/benchmark_operator_couplings.py` compares the routes
  (#108).

On a kinetic-shaped stencil system with `m = 777`, 16 blocks and a batch of 2 in
float64, on four pinned cores of a shared Intel Xeon W-2295 with one BLAS
thread:

| Route | Apply per block | Stored factors | Solve temporaries |
|---|---:|---:|---:|
| `block_thomas_factor` | 5.47 ms | 464 MB | 445 MB |
| `block_thomas_factor_ops`, `store="lu"` | 5.60 ms | 155 MB | 10.0 MB |
| `block_thomas_factor_ops`, `store="inverse"` | 0.90 ms | 155 MB | 10.0 MB |

All three agree to $3 \times 10^{-15}$; the checked-in results under
`benchmarks/results/` record versions and the source commit. On DKX's NCSX
coarse-preconditioner blocks, explicit inverses matched the LU map to
$3 \times 10^{-13}$ and gave identical GCROT iteration counts down to a
thousandth of the deck's collisionality (uwplasma/DKX#230).

### Verification

Every change landed through a pull request with the hosted test and
documentation matrix passing on `main` at the release commit. No public API was
removed or renamed.

## 0.21.0

### One principal inverse per bordered preconditioner application

`schur_projected_precond` keeps the transformed border `A^{-1} B` from its
construction and applies `x = A^{-1} r_x - (A^{-1} B) y`, so each application
calls the principal inverse once instead of twice. The preconditioner is the
same linear map. Downstream, a Krylov iteration preconditioned this way does
one coarse solve instead of two; a DKX full-Fokker-Planck field sweep measured
16.4 s to 11.8 s on CPU with identical results (#101).

### Structured direct solves

- Generated selected-head full recovery starts from the actual top block,
  removing a redundant identity-system solve and its reverse-mode work (#100).
- Checkpointed full segments drop per-step guards (#103).
- Thomas and checked-pivot sweeps unroll two rows per loop on batches of at
  least four, reducing accelerator launch overhead without changing CPU or
  narrower sweeps (#102).

### Nonlinear solvers

Newton-Krylov and pseudo-transient continuation reject nonfinite residual norms
and stopping thresholds instead of reporting false convergence, and the
Newton-Krylov PDE example adds implicit forcing calibration with re-solved
Taylor checks (#104).

### Verification

Every change landed through a pull request with the hosted test and
documentation matrix passing on `main` at the release commit. No public API
was removed or renamed.

## 0.20.0

### Matrix-free rectangular least squares

This release adds a differentiable solver for overdetermined nonlinear
residuals. `gauss_newton_least_squares` uses JAX JVP and VJP actions instead of
forming a dense Jacobian, solves damped normal equations with PCG, and accepts
steps by their measured trust ratio. Applications can provide an admissibility
predicate and a normal-equation preconditioner without weakening the residual
or stationarity gates.

The result includes accepted and rejected steps, nonlinear and linear work,
the final damping, convergence flags, and fixed-shape histories. These fields
make cold-start and outer-optimization costs explicit without retaining the
nonlinear iteration tape.

### Exact implicit stationarity derivatives

`implicit_least_squares` differentiates

$$
J(x, p)^T r(x, p)=0.
$$

The derivative includes the residual-weighted Hessian term as well as
`J.T J`; it is therefore the derivative of the solved least-squares problem,
not a zero-residual approximation. The primitive supports matrix-free tangent
and adjoint solves and composes with application-level custom VJPs.

### Verification

The new module has complete statement and branch coverage in its focused test
set. Tests cover square and rectangular problems, nonzero-residual implicit
derivatives, JIT execution, PyTrees, preconditioning, admissibility,
globalization, and invalid controls. The complete hosted compatibility, type,
documentation, macOS, and coverage matrix passed on the feature commit before
this release candidate was cut.

## 0.19.0

### Exact selected spectral tails

`block_thomas_selected_tail_fn` complements the selected-head solver for
generated block-tridiagonal systems. For a right-hand side confined to its
supplied low-block prefix, it returns the exact highest requested blocks of the
full solution:

```python
import solvax as sx

x_tail = sx.block_thomas_selected_tail_fn(
    block_fn,
    n_blocks=N,
    rhs_low=rhs_low,
    keep_highest=2,
    solution_low=x_low,  # optional reuse of an exact selected head
)
```

A selected-head solve followed by a high-to-low transfer-map sweep visits every
block while retaining only the source prefix and requested maps. Dense primal
workspace is therefore
$O((\mathtt{source\_blocks}+\mathtt{keep\_highest})m^2)$ and independent of the
chain length. This orientation also supports a singular leading diagonal block
when the complete system and its high-to-low Schur complements are nonsingular.
The returned blocks preserve ascending spectral order and support one or
multiple right-hand sides, JIT compilation, and ordinary autodiff. Ordinary
reverse mode tapes the generated sweeps; this release makes no bounded-adjoint
claim for the selected-tail entry point.

The intended first downstream use is a stopped-gradient kinetic convergence
diagnostic: transport moments can continue to use the exact selected head,
while the opposite spectral boundary is measured without allocating a full
distribution.

### Reusable continuation and fixed-work loops

Pseudo-arclength correctors now accept the tangent and predictor as dynamic
arguments to one compiled bordered solve. A mutually exclusive parameterized
bordered preconditioner can see those dynamic values without creating a new
closure at every branch step.

GMRES and Newton--Krylov also gain opt-in fixed-length scan control. Converged
slots are masked, early exit remains the default, happy breakdown carries
finite zero cotangents, and nonfinite Krylov norms fail closed rather than
being mistaken for a zero residual.

### Verification

The release candidate passed 759 tests with 6 optional-backend skips locally,
including 101 focused structured-direct and public-API tests. Hosted evidence
passed two exhaustive current-stack shards, the Python 3.10 minimum stack,
the optional advanced backend, macOS, Ruff, MyPy, warning-clean documentation,
and combined branch coverage. Isolated 0.19.0 artifacts measured 155,209 bytes
for the wheel and 500,581 bytes for the sdist and passed `twine check`.

## 0.18.0

### Globalized matrix-free nonlinear solves

This release adds reusable nonlinear continuation primitives for applications
whose Jacobians are too large to assemble. `pseudo_transient_continuation`
solves

$$
(M/\Delta\tau + J)\,\delta=-F
$$

with JVP-based Krylov products, optional shifted right preconditioning,
safeguarded Eisenstat--Walker forcing, true-residual Armijo backtracking, and
hard finite/admissibility gates. Arrays and PyTrees are supported, and the
fixed-size histories remain compatible with `jax.jit`.

```python
import jax.numpy as jnp
import solvax as sx


def residual(x):
    return x**3 - 2.0


solution = sx.pseudo_transient_continuation(
    residual,
    jnp.asarray([0.25]),
    config=sx.PseudoTransientConfig(rtol=1.0e-7),
)
```

`adaptive_continuation` adds host-orchestrated residual continuation with a
complete accepted/rejected stage record. `pseudo_arclength_residual` and
`pseudo_arclength_corrector` provide square bordered helpers for applications
that must follow a branch through a fold. These are deterministic root-solving
tools, not minimizers; applications should differentiate a converged equation
implicitly rather than differentiating the iteration history.

### Adaptive Newton forcing

`newton_krylov(..., forcing="eisenstat_walker")` now shares the public
`eisenstat_walker_forcing` policy with pseudo-transient continuation. Constant
forcing remains the unchanged default. On the documented 32-variable
reaction-diffusion problem, adaptive forcing used 8 Arnoldi iterations instead
of 15 while retaining four Newton updates and a terminal true residual below
`6e-11`.

### Verification and CI

The release was accepted with 750 current-stack tests (6 optional-backend
skips), 371 minimum-stack compatibility tests, 100 optional-backend tests,
Ruff, MyPy, warning-clean documentation, isolated wheel/sdist builds, and a
98% hosted line/branch coverage report. The CI suite now runs two exhaustive
current-stack shards plus focused compatibility and backend lanes; the complete
hosted evidence cycle measured 9 minutes 21 seconds, down from jobs that had
exceeded 13 minutes, without dropping test-module ownership or the 95% branch
coverage gate.

## 0.17.0

### Implicit derivatives for affine multiphysics coupling

For an affine fixed-point map $G(x)=Lx+c$,
`affine_fixed_point_gmres` solves

$$
(I-L)\delta=G(x_0)-x_0,\qquad x^*=x_0+\delta,
$$

without assembling $L$. The same public function now registers this as a
linear solve, so reverse mode solves the transposed fixed-point equation rather
than recording FGMRES iterations:

```python
import jax
import jax.numpy as jnp
import solvax as sx


def response(source):
    damping = jnp.asarray([0.2, 0.6, 0.85])
    solution = sx.affine_fixed_point_gmres(
        lambda state: damping * state + source,
        jnp.zeros_like(source),
        restart=3,
        rtol=1.0e-10,
        transpose_rtol=1.0e-10,
    )
    return jnp.mean(solution.x**2)


value, gradient = jax.jit(jax.value_and_grad(response))(jnp.ones(3))
```

The primal and derivative retain matrix-free array/PyTree maps, custom inner
products, right preconditioning, convergence diagnostics, and the existing
`KrylovSolution` result. `transpose_precond`, `transpose_rtol`,
`transpose_atol`, and `transpose_max_restarts` control the adjoint solve
independently; primal settings remain their defaults.

The affine contract is essential. A genuinely nonlinear map should use a
nonlinear primal solver wrapped by `root_solve`, whose implicit derivative is
the nonlinear fixed-point analogue.

### Verification

Analytical gradients of a multimode affine map agree to $2\times10^{-9}$
relative tolerance. The compiled reverse program contains
`custom_linear_solve`, and its temporary memory is unchanged when the maximum
restart count grows from 2 to 20. The previous raw-GMRES path fails reverse
mode at its dynamic Krylov loop. On an 8,192-unknown float32 map, the new primal
warm median is within 1.3% of the previous implementation.

The complete test matrix covers Python 3.10 and 3.12, minimum and current JAX
stacks, the optional chunking backend, Linux and macOS, lint, typing, package
builds, solver benchmarks, and executable documentation. Combined line/branch
coverage is 97.28% locally and remains above the 95% hosted gate.

## 0.16.0

### Exact, memory-bounded recurrence derivatives

`checkpointed_fori_loop` evaluates the same static finite recurrence as
`jax.lax.fori_loop`, while its reverse pass stores segment boundaries and
replays one segment at a time:

```python
import jax
import jax.numpy as jnp
import solvax as sx


def final_energy(decay):
    def advance(step, state):
        return jnp.sin(decay * state + 1.0e-4 * step)

    initial = jnp.linspace(0.1, 0.9, 1024)
    final = sx.checkpointed_fori_loop(0, 256, advance, initial)
    return jnp.mean(final**2)


value, derivative = jax.jit(jax.value_and_grad(final_energy))(0.83)
```

For $N$ transitions and segment width $C$, retained recurrence state is
$O(N/C+C)$ rather than $O(N)$. The default $C=\lceil\sqrt{N}\rceil$ balances
the two terms; an explicit `checkpoint_size=` trades memory for recomputation.
The derivative is the exact JVP/VJP of the finite recurrence, not a continuous
adjoint. Converged steady equations should continue to use `linear_solve` or
`root_solve`, whose implicit derivative avoids recording solver iterations.

The verification suite compares primal values, forward tangents, and reverse
cotangents with a plain loop, exercises pytree state and input validation, and
requires compiled reverse temporary memory below half of a full recurrence
tape. On a 256-step, 4096-value float32 recurrence, the measured compiled
temporary memory fell from 4,227,160 to 575,272 bytes (7.35x), while the warm
value-and-gradient runtime changed from 2.78 to 4.14 ms on the audit machine.

### Traceable periodic geometry

`periodic_poisson_eigenvalues` now accepts traced scalar spacing values and
spacing tuples. This enables `jit(value_and_grad(...))` through periodic
geometry without changing the eager validation contract: nonpositive concrete
spacing raises `ValueError`, and invalid traced spacing produces a nonfinite
symbol that downstream numerical gates can reject.

### Verification

The complete test matrix covers Python 3.10 and 3.12, minimum and current JAX
stacks, the optional chunking backend, Linux and macOS, lint, typing, package
builds, solver benchmarks, and executable documentation. Combined line/branch
coverage remains above 95%.

## 0.15.0

### Fully periodic Poisson inversion

SOLVAX now solves

$$
-\nabla^2 u=f
$$

on an $N$-dimensional fully periodic grid with an explicit zero-mode contract:

```python
import jax.numpy as jnp
import solvax as sx

x = 2.0 * jnp.pi * jnp.arange(32) / 32
rhs = jnp.sin(x[:, None]) * jnp.sin(2.0 * x[None, :])
solution = sx.solve_periodic_poisson(rhs, spacing=(2.0 * jnp.pi / 32,) * 2)
```

`solve_periodic_poisson` transforms a physical right-hand side and returns the
physical solution. Time integrators that already own the FFT can build
`periodic_poisson_eigenvalues` once and call
`solve_periodic_poisson_spectral` at every stage. Both paths project the
right-hand-side mean, support a selectable solution mean, preserve real or
complex layouts, and compose with `jax.jit` and reverse-mode differentiation.

### Verification

Manufactured one-, two-, and three-dimensional modes verify the discrete
symbol and inversion. Additional gates cover nullspace projection, prescribed
means, shape and dtype contracts, reusable transforms, JIT, and gradients. The
complete suite remains above 95% combined line/branch coverage on the supported
minimum, current, optional-backend, Linux, and macOS matrix.

## 0.14.0

### Stationary fixed-point iteration

`fixed_point_iteration` runs the reusable algebra of a relaxed iteration while
the application supplies its map and, when needed, a physically scaled
residual norm:

```python
solution = sx.fixed_point_iteration(
    coupling_sweep,
    initial_state,
    residual_norm=physical_residual_norm,
    relaxation=0.8,
    rtol=0.0,
    atol=1e-8,
    max_steps=100,
)
```

The result uses the same `FixedPointSolution` fields as the Aitken loop:
`x`, `residual_norm`, `iterations`, `converged`, and `relaxation`. With the
default residual, the implementation evaluates the map once before the loop
and once per accepted update. With an application residual it avoids evaluating
the map until an update is required.

Tolerance-based stopping uses `jax.lax.while_loop`. Set `fixed_steps=True` only
when the finite algorithm itself must be differentiated; that path uses a
static `jax.lax.fori_loop` and always performs `max_steps` updates. For the
derivative of a converged equation, use `root_solve` around the primal solver
instead of differentiating through its iteration count.

Negative tolerances or step counts and nonpositive relaxation are rejected at
the API boundary. A finite step budget that does not meet tolerance returns
`converged=False` with the terminal residual and executed iteration count.

### Verification

Tests cover custom and default residuals, tolerance and fixed-step execution,
non-convergence, input validation, `jit`, and reverse-mode differentiation.
The release matrix covers Python 3.10 and 3.12, minimum/current/optional JAX
stacks, Linux and macOS, and reports 98.16% combined coverage.

## 0.13.0

### Reusable factors for chains whose bands do not fit

Reusable factors from `block_thomas_factor_fn` nominally hold three `(N, m, m)`
arrays: the Schur LU factors and the two off-diagonal bands the substitution
reads. Only the first cannot be recovered — the other two are exactly what the
block generator already returns.

`store_offdiagonals=False` therefore keeps the Schur LU alone, in a
`GeneratedBlockTridiagFactors` that carries its own `block_fn`, and has
`block_thomas_solve` rebuild `L_k` and `U_k` one block at a time during its two
substitution sweeps:

```python
factors = sx.block_thomas_factor_fn(
    row, n_blocks=N, store_offdiagonals=False, factor_dtype=jnp.float32
)
x = sx.block_thomas_solve(factors, rhs)                  # primal
y = sx.block_thomas_solve(factors, rhs, transpose=True)  # adjoint, same factors
```

Retained state falls to a third, and to a sixth against float64 bands when
`factor_dtype` puts the LU in single precision. The two options compose.
Measured at `N=48`, `m=24` as the summed byte count of the factor pytree's
leaves:

| policy | retained state | ratio |
|---|---:|---:|
| stored bands, float64 LU | 668160 B | 1.0000 |
| Schur LU only, float64 | 225792 B | 0.3379 |
| Schur LU only, float32 | 115200 B | 0.1724 |

The excess over exactly 1/3 and 1/6 is the pivot indices, which both policies
keep. On the scale where
this decides something rather than saves something: a family of chains whose
three float64 bands come to 53.3 GB retains 17.8 GB as Schur LU alone, and
8.9 GB with a float32 LU — the difference between fitting on a device and not.

### What it costs, and what it is not

The cost is generator evaluations, not arithmetic. `block_fn` runs once per
index to factor, and then **twice per index per solve**, once in the downward
sweep and once in the upward one. Triangular-solve and matrix-product counts
are unchanged.

The elimination still runs exactly once. That is the whole distinction from
`block_thomas_checkpointed_fn`, which re-eliminates on every application: here
an apply performs no factorization at all, only triangular solves against
factors that were built once. A one-shot solver cannot serve as a
preconditioner inside a Krylov method, because the method applies it tens of
times against the same operator; a factor-once/solve-many path can. This
release is what makes the low-storage route usable there.

`block_thomas_checkpointed_fn` is not superseded and is not deprecated. It
retains *no* band-sized state, where this route retains a third of one, so it
remains the answer where even the Schur LU does not fit.

### The constraint the sweeps are written to

Both sweeps thread the right-hand side through the scan **carry** and take only
the row index and that row's Schur factors as scan inputs. This is required,
not stylistic.

On every JAX release before 0.10.0 a `lax.scan` cannot be transposed if a value
linear in the differentiated input arrives as a scan *input*: the transpose
rule classifies every input of a plainly traced scan as a residual and then
asserts that no residual is an undefined primal, which a two-line cumulative-sum
scan is enough to trip. A linear carry has always been transposable. Reverse
mode is unaffected either way, because partial evaluation sets the
classification honestly there, so the symptom is confined to
`jax.linear_transpose` — which is exactly the call an implicit-differentiation
layer makes.

Each step is also written to touch only `Delta_k`, never row `k+1`'s Schur
factor. A shifted slice would materialize a second `(N, m, m)` array during the
solve and hand back most of the saving. XLA fuses the carry's per-step read and
write into an in-place slice update, so no sweep does work proportional to the
block count per step, and the solve holds one right-hand-side-shaped buffer
instead of three. `block_thomas_solve`'s unrolled sweeps exist for the same
underlying reason; the comment there now says so.

### Verification

The primal and the transposed solve are both exact under the new policy, and
gradients match the stored-band path in forward and reverse mode, with respect
to a scalar shift and to the bands themselves. Exactness is checked against the
materialized path and against dense reference solves, including a chain with
many short block rows and several right-hand sides.

Two of the tests are worth naming because they pin properties rather than
outputs. The adjoint property is stated directly as
`<A^-T u, v> == <u, A^-1 v>`, so it is held by arithmetic rather than by JAX's
transposition machinery. And on a deliberately near-singular pinned chain the
comparison is by **residual**, not by solution vector: a chain regularized by a
rank-one pin has a direction along which two exact factorizations legitimately
differ, so comparing solutions there would measure the conditioning instead of
the code.

There is also a structural assertion that no right-hand-side-shaped floating
input reappears in either scan — the property that keeps the saving real rather
than merely nominal.

### Upgrading

Nothing is removed, no signature changes incompatibly, and the default is
unchanged: `block_thomas_factor_fn` without `store_offdiagonals` returns the
same `BlockTridiagFactors` as before, bit for bit.

`GeneratedBlockTridiagFactors` carries its `block_fn` rather than taking it at
solve time, so factors and generator cannot be paired up wrongly — a mismatch
would be silently wrong rather than an error. As a pytree its two arrays are
the children and the generator is static, so the state crosses a `jit`
boundary; a generator that closes over arrays makes them compile-time constants
of the consuming trace, and a freshly created closure is a fresh static value.
Build the generator once if the factors are passed as an argument.

## 0.12.0

### A window you can prove, not just estimate

`certified_adjoint_window` returns the smallest adjoint window whose relative
gradient error is **provably** within a requested tolerance. Until now the
library was explicit that it could not do this: `localization_crossover_window`
accepts no tolerance and returns `certified=False`, because it reads only the
primal envelope and reports where the transfer norms cross one.

What makes a certificate available is a property of the exact-window rule
rather than new theory. Because the source cotangent and every retained row
cotangent are exact blocks of the full solve, the tail identity

$$
\nabla_p J - g_W = \sum_{j \ge W} DB_j(p)^*[\bar L_j, \bar D_j, \bar U_j]
$$

holds with *equality*. There is therefore exactly one thing to bound — the
omitted rows — and each of its factors has a computable envelope: the primal
and transposed transfer products, and the generator's own sensitivity
$\gamma_j = \|DB_j(p)\|_F$.

```python
cert = sx.certified_adjoint_window(
    block_fn, n_blocks=N, keep_lowest=K, params=params,
    rhs_low=rhs_low, cotangent=cotangent, rtol=1e-8,
)
cert.window                     # provably meets rtol
cert.certified_relative_error   # the proven bound
cert.tail_bound                 # absolute bound on ||grad - g_W||
```

The step that could have gone wrong is the *relative* statement. Dividing the
tail bound by the total bound looks natural and is invalid: the total
over-estimates the gradient, so a tolerance relative to it is weaker than one
relative to the gradient — the wrong direction for a certificate. Norms of the
summands cannot give a lower bound either, since they cannot see cancellation.
One windowed gradient can, through the reverse triangle inequality
$\|\nabla_p J\| \ge \|g_{W_0}\| - B(W_0)$, and that bound is valid whichever
window produced it, so searching over windows costs no further solves.

Verified against the full window, which the construction makes exact, on
block-dominant, weakly dominant, kinetic and complex chains:

| rtol | window | certified bound | realized error |
|---|---:|---:|---:|
| 1e-02 | 1 | 3.06e-04 | 9.35e-07 |
| 1e-04 | 2 | 1.12e-06 | 1.96e-10 |
| 1e-06 | 3 | 4.69e-09 | 6.31e-13 |
| 1e-10 | 4 | 3.50e-11 | 1.38e-15 |

Two things to expect. It is a norm bound, so it is conservative — between two
and a half and seven orders of magnitude across those families — and the
returned window is correspondingly wider than the minimum. The certificate buys
a guarantee, not the narrowest window; `check_localized_gradient` remains the
way to find out how much narrower you could have gone. And the certificate
depends on the *cotangent*, not the operator alone, because which window
suffices genuinely depends on what is being differentiated.

A chain that does not localize gets the full window with
`status="full-window"` and a zero tail bound — an over-estimate, never an
under-estimate.

### Batches whose chains localize differently

`adjoint_window` is static, so one `vmap` over a batch runs every chain at the
widest window any chain needs. On a collisionality scan that is expensive in
exactly the wrong place: the criterion gives up on the least collisional chain
and drags the whole batch to the full window, while most chains would localize
in a fraction of it.

Padding to the maximum does not fix that — it *is* the problem. A segmented
layout does. `plan_chain_windows` sorts the chains by window and cuts them into
at most `max_buckets` groups, choosing the cuts optimally by dynamic
programming over the distinct window values:

```python
plan = sx.plan_chain_windows(windows, keep_lowest=K, max_buckets=4)
for window, members in plan.buckets:
    grads = jax.vmap(lambda c: chain_gradient(c, adjoint_window=window))(members)
```

Measured on a 24-chain scan spanning $\nu = 10^{-3.5}$ to $10^{-0.5}$ at
$N=80$, $K=3$, `rtol=1e-6`, where the certified windows run from 5 to the full
77:

| buckets | retained rows | vs. uniform |
|---|---:|---:|
| 1 (uniform) | 1920 | — |
| 2 | 1170 | 39.1% |
| 3 | 1015 | 47.1% |
| 4 | 935 | 51.3% |
| 8 | 833 | 56.6% |
| per-chain ideal | 785 | 59.1% |

Four traced shapes instead of twenty-four recover most of the available saving,
and every chain's gradient still matches its exact one to 6.6e-14.

`block_thomas_truncated_fn` also gains `chain_window=`, a traced per-chain
window under the static bound. It changes which rows contribute to the
gradient, not the retained state, so it is the accuracy primitive while the
buckets are the memory one. With `chain_window` equal to the static window the
result is bit-identical to the uniform path.

### Differentiating an externally solved eigenpair

Some eigenproblems are best solved by something that is not JAX — a sparse
factorization, a native Arnoldi, an application's own solver. `eigenpair_reverse`
differentiates such a solve implicitly, given a caller-certified simple right and
left eigenpair, without putting the eigensolver's iterations on the reverse tape.

For a normalized simple eigenpair the eigenvalue derivative is
$d\lambda = \ell^H (dA) r$; eigenvector-dependent objectives cost one bordered
reduced-resolvent solve. The eigensolver is injected rather than prescribed, so
the primal can be whatever the application already trusts.

A condition gate guards the exceptional-point case, and it is worth being
precise about what it does and does not see. On a deliberately near-defective
pair at $\varepsilon = 10^{-18}$ the true condition number was $5 \times 10^8$
while the gate measured $4.5 \times 10^7$, and the derivative came out 0.955
against an analytic 0.5. The gate catches the obvious degeneracy; it is not a
certificate of well-conditioning, and a caller near a genuine exceptional point
should not read a passing gate as one.

Alongside it:

- `estimate_rk4_timestep`, `propagator_eigenpairs` and `exponential_eigenpairs`
  for RK4-filtered and exponential-action extraction, with every candidate
  re-evaluated against the original continuous operator rather than the
  filtered one.
- `adaptive_eigenpair` for residual stopping, growth-defect rejection and
  operator-work accounting around an application-supplied restart.
- `sparse_operator_matrix`, `sparse_eigenpairs` and `SpluFactorization`, a
  bounded sparse bridge that converts each JAX column block straight to CSR
  rather than materializing a dense $n \times n$ host matrix, and lets one
  shifted LU serve the right and conjugate-transpose Arnoldi so implicit
  reverse mode does not refactor the same operator.

The sparse bridge is eager and CPU-factorized: JAX supplies the operator actions
and parameter derivatives, and the native primal is treated as an external
certified solve. It is not traceable, and says so.

### Scale and precision fixes

**The Thomas pivot guard was a fixed `1e-12`**, neither scale- nor
dtype-invariant: enormous beside a float32 system of order one, negligible
beside a float64 system scaled to `1e12`. It is now `sqrt(eps)` of the working
dtype times the coefficient scale.

The first version of that fix reduced globally and broke the sharding test,
which was right to catch it: a global maximum over a batch sharded across
devices is an all-reduce, and the batched tridiagonal solve is meant to have no
collectives. Reducing along the solve axis only is local, and is the better
quantity anyway — each system is guarded against its own coefficients rather
than the largest anywhere in the batch.

**The Fourier–Helmholtz solver hard-cast its geometry to `float64`**, silently
upgrading an x64-disabled program, or meaning nothing at all with x64 off. It
now infers the working precision from the caller and rejects complex geometry
explicitly.

**The Nyström null-direction test compared against exact zero.** On a
rank-deficient operator those eigenvalues emerge from an SVD as rounding noise,
so the result depended on the linear-algebra backend: the same zero operator
gave the identity under JAX 0.11.0 and arbitrary order-one values under 0.4.38.
The test is now relative to the largest retained eigenvalue with a floor at
`nu` — eigenvalues are formed as `singular**2 - nu` and cannot resolve below
that shift, so without the floor a zero operator has no scale to be relative
*to*.

### Diagnostics that answer the question they raise

**`nystrom_preconditioner` reports `spectrum_span`**, the smallest retained
eigenvalue over the largest. The convergence bound is stated in terms of the
`mu`-effective dimension, which a caller does not usually know; the span says
whether the sketch reached the decaying tail or sat on a flat plateau.
`nystrom_preconditioner_adaptive` acts on it, doubling the rank until it clears
a target and returning the rank used. A geometrically decaying spectrum stops
at rank 16; a flat one grows to the cap and reports span 1.0, which is the
honest answer, since no rank preconditions a flat spectrum.

**`RECYCLE_DRIFT_ADVISORY`** gives the drift diagnostic a threshold, calibrated
on a continuation of a 200×200 operator:

| drift | warm / cold iterations | verdict |
|---|---|---|
| 3.5e-05 | 12 / 21 | reuse helps |
| 3.5e-02 | 18 / 21 | reuse helps |
| 0.33 | 28 / 30 | reuse helps |
| 0.58 | 69 / 70 | reuse helps |
| 0.73 | 449 / 432 | reuse costs 4% |
| 0.87 | neither converges | operator is the problem |

The number matters less than the shape of the curve: reuse pays far further
into the drift range than caution would suggest, and the penalty for keeping a
stale pair is a few percent rather than a factor. A conservative threshold
throws away most of the benefit.

**Forward mode through the windowed rule** now raises an error that names
`block_thomas_checkpointed_fn`. JAX's own message — "can't apply forward-mode
autodiff (jvp) to a custom\_vjp function" — is true and tells you nothing, and a
code taking reverse-mode gradients and forward-mode audits needs both paths.

### Scope coverage

New tests pin tridiagonal behaviour across eight decades of scaling, the
complex banded path to `n=512` at three bandwidths including the real-RHS
specialisation, dtype promotion at the public entry points, and the
forward-mode message.

### Upgrading

Nothing is removed and no signature changes incompatibly. Two behaviour changes
are worth knowing about:

- Tridiagonal solves on systems scaled far from unity now use a different pivot
  floor. Results change only where the old fixed constant was the wrong scale,
  which is the point.
- `build_fourier_helmholtz_operator` returns the caller's precision rather than
  `float64`. Code that relied on the silent upgrade should pass float64
  geometry explicitly.

## 0.11.2

**The library code is identical to 0.11.1.** No behaviour change, no bug fix, no
new feature. Every number produced under `0.11.1` is reproduced bit-for-bit
here. This release exists for one reason: `0.11.1` cannot be archived.

### What happened

The Zenodo integration created a record for `v0.11.1` and then failed to fetch
the source archive from GitHub:

```
Record '21656172' has no file 'uwplasma/SOLVAX-v0.11.1.zip'
```

The failure was transient — Zenodo was rate-limiting requests from this network
at the time, returning `403 Access to this resource has been restricted due to
unusual traffic` and then gateway timeouts. But the record was already created,
so every subsequent retry of the release webhook returns `409 Conflict` and the
version can never be archived under its own DOI.

### Why it is worth a version number

A release is what a citation resolves to. SOLVAX is referenced from a
manuscript whose availability statement names the release that produced its
measurements, and naming a version with no archive would be a claim that is not
true. Rather than cite a DOI that does not resolve, or a different version from
the one measured, `0.11.2` gives the same code an archivable release.

### Upgrading

Nothing to do. If you are on `0.11.1` the only difference you will observe is
that `solvax.__version__` reports `0.11.2` and that a DOI for it exists.

```bash
pip install --upgrade solvax
```

## 0.11.1

A provenance release. `0.11.0` was tagged and published, and then five commits
landed while `__version__` still read `0.11.0` -- so one version string named two
different trees: the one on the index, and the one measurements were run
against. Anyone reproducing a number would have had no way to tell which. This
release gives the current tree its own version.

### The one library change

`solvax.native` detects JAX tracers without naming `jax.core.Tracer`. That
attribute is the documented check, but `jax.core` has been shrinking toward
private status across JAX releases and already resolves into `jax._src`. The
guard now uses it when it exists and falls back to the tracer protocol when it
does not, so a JAX upgrade that moves it produces the intended clear error
rather than an `AttributeError` raised from inside the guard.

No solver path changes. No numerical result changes. Every record produced
under `0.11.0` reproduces bit-identically under `0.11.1`.

### Tests and CI

- The degenerate tridiagonal paths (`n = 1`, `n = 2`) are covered directly
  rather than only through the general case.
- The JAX behaviours the library leans on -- tracer identity, `custom_vjp`
  being reverse-only, `scan` carry structure -- are pinned by explicit tests, so
  an upgrade that changes one of them fails here instead of somewhere subtler.
- Three suites were listed as explicit CI steps while `pytest -n auto` already
  collected them, running each twice; the macOS job hit its 15-minute timeout as
  a result. The duplication is gone, and the example-execution suite runs on one
  operating system rather than two.

### Upgrading

Nothing to do. `pip install --upgrade solvax`.

## 0.11.0

One feature and one limitation, both found by putting the exact-window rule
into a production solver rather than by reading the code.

### The residual diagnostic survives the exact-window path

`block_thomas_truncated_fn_with_residual` returns the leading solution blocks
together with the RMS residual of the Schur system. Until now it could only
tape: a caller who wanted the residual *and* a bounded reverse pass had to run
the elimination twice, once through the exact-window rule for the solution and
once more for the residual.

That is the wrong trade, because the forward-only case — where the residual is
usually the only thing anyone wants — pays for it. Measured on a stellarator
drift-kinetic chain at `N_xi = 128`, `m = 81`, the two-sweep arrangement cost
**1.7×** on a forward solve.

The residual is a by-product of factors the elimination has already formed, so
it now comes back from the same sweep:

```python
solution, residual = sx.block_thomas_truncated_fn_with_residual(
    block_fn, n_blocks, rhs_low, keep_lowest=3,
    params=p, adjoint_window=advice,   # selects the exact-window reverse rule
    residual_rhs_index=0,
)
```

| | forward | gradient | reverse memory |
|---|---|---|---|
| taped (before) | 18.0 ms | 90.6 ms | 41.6 MiB |
| exact, full window | 18.5 ms | 50.6 ms | 33.2 MiB |
| exact, advised window (33) | — | 42.9 ms | 9.4 MiB |

At full window the solution and the residual are **bitwise identical** to the
taped path, so this is exact rather than an approximation, and there is no
forward-only regression.

The residual is returned through `stop_gradient`. It is a diagnostic; the
reverse rule computes cotangents from the solution alone and ignores the
residual's, which is sound *only* because that cotangent is structurally zero.
A test pins `d(residual)/dp == 0` — if the detachment were dropped, the rule
would silently return a wrong number instead.

### The exact-window rule is reverse-mode only

This is not new behaviour, but it was not written down, and it caught a real
integration.

The rule is registered as a `jax.custom_vjp`. JAX cannot push forward-mode
autodiff through one, so `jax.jacfwd` and `jax.jvp` through a windowed solve
**raise** rather than falling back to something slower:

```
TypeError: can't apply forward-mode autodiff (jvp) to a custom_vjp function.
```

The arrangement this breaks is a common and sensible one: a solver whose
design gradients are taken in reverse, but whose derivative audits are taken
forward as an independent check. Such a code must keep an unwindowed path
available. In practice that means **applying the window is a decision made per
call site, not a global switch**, and a library wrapping this rule should not
make it the default.

`params=None` continues to differentiate the elimination directly, where both
modes work. `adjoint_window >= n_blocks` retains every row and is exact, so the
exactness is available without giving up anything except forward mode.

### Compatibility

No behaviour changes for existing callers: the new arguments are keyword-only
and default to the previous behaviour.

## 0.10.0

Two changes matter to anyone differentiating a generated block-tridiagonal
solve at a finite window, and one of them changes numbers.

### `adjoint_window` now means the same thing everywhere

`block_thomas_truncated` takes stored bands and `block_thomas_truncated_fn`
generates its rows on demand. Until this release the two disagreed about what
`adjoint_window` meant. The generated path used the exact-window construction:
it visits the whole chain, retains only the head, and every retained row is a
row of the *full* problem. The stored-band path instead closed the window with a
leading principal subsystem — a smaller, self-contained problem whose solution
blocks are not blocks of the full solution. That closure puts an interface error
*inside* the retained window, on top of the tail it omits.

Both paths now route through the same generated construction, so they produce
bitwise-identical finite-window gradients. The superseded closure is retained
privately and exercised only as an ablation in the test suite.

**This changes numbers** for `block_thomas_truncated(..., adjoint_window=w)`
with `w` short of the full chain: the gradient gets more accurate, and it is a
different number than 0.9.x returned. Full window is unaffected — it was exact
before and is exact now.

### The window advisor says what it is

`suggest_adjoint_window` has been renamed `localization_crossover_window`. It
now returns a `LocalizationWindow` carrying the per-row transfer profile, the
crossover row, and a `certified` field that is `False`.

The rename is not cosmetic. The old name invited reading the return value as a
window that had been checked against a tolerance. It was never that. The value
is read off the chain's own transfer norms — the row at which
`‖T_k‖₂` drops below one — and it tells you where the chain *starts* to
localize, not how accurate a gradient computed there will be. Decay past the
crossover is typically far faster than geometric, so a few rows beyond it often
buy several orders of magnitude. The honest way to use it:

```python
advice = sx.localization_crossover_window(generator, n_blocks, keep_lowest=3)
advice.window           # a starting point
advice.certified        # False, always: this is a diagnostic
advice.crossover_row    # the row where the transfer norms drop below one
advice.primal_profile   # the per-row factors it was read from
advice.localized        # whether the profile fell below one at all
```

The record can be passed straight back to the solver as `adjoint_window`, or
unpacked with `.window`.

Then widen the window until the gradient stops moving. `check_localized_gradient`
automates exactly that step: it compares the gradient at the window under test
against the gradient at a *wider* window, `window + delta`, and reports the
relative movement. It is a convergence check, not a bound, and not a comparison
against the full window --- which would usually cost more than the calculation
being checked. What is guaranteed by construction is that the full window is
exact, so widening until the movement stops is the honest way to choose.

`suggest_adjoint_window` still works, returns the plain integer, and warns. It
will be removed in 0.12.0.

### Optional chunking backend

The `adv-jax-math` chunking backend is optional and chosen at runtime;
`available_backends()` reports what is installed. SOLVAX pins no JAX version and
no Python version on its account, and the default install does not pull the
extra in. CI runs a dedicated job with the extra installed which asserts the
backend is reachable before exercising it, so a silently-skipped job cannot pass
as coverage.

### A note on 0.9.1

0.9.1 went out without a changelog entry, so two code states could both report
`0.9.1` while differing in their exact-window semantics and public API. This
release restores the correspondence between version and behaviour. Anything
depending on the finite-window gradient should pin `>=0.10.0`.

## 0.9.0

### Exact-window localized adjoint

Differentiating a generated block-tridiagonal solve with respect to the
parameters that build its rows is now an **exact-window** construction. This is
a behaviour change behind an unchanged API: code written against 0.8.x gets a
strictly stronger guarantee without modification.

Writing `K` for the source and output support, `w` for `adjoint_window`,
`W = min(K + w, N)` for the retained rows and `M = min(W + 1, N)` for the primal
window, the following are **exact at every window**:

- the selected forward blocks, which are blocks of the full `N`-row solution and
  not of a leading principal submatrix;
- the source cotangent `bar b = P_K lambda`, including at `w = 0` — only
  invertibility is used, no decay or dominance assumption;
- every retained row cotangent `j < W`, including the halo row `W - 1`;
- the derivative of any parameter whose generator derivative vanishes above `W`;
- the whole gradient when `w >= n_blocks`.

**The only approximation is the omission of operator rows `j >= W`.**

The previous release reconstructed the retained states from the leading
principal submatrix. Those states are not blocks of the full solution, so the
gradient error contained an interface term inside the retained window on top of
the omitted tail. Measured against that closure the advantage grows with the
window — 2x at `w = 0`, 24x at `w = 4` — because the interface error decays more
slowly than the true tail.

Both sweeps still visit every row: the method is **memory-localized, not
work-localized**, and arithmetic remains `O(N m^3)`.

### Choosing the window before the solve

```python
import solvax as sx

w = sx.localization_crossover_window(block_fn, n_blocks, keep_lowest=3)
x_low = sx.block_thomas_truncated_fn(
    block_fn, n_blocks, rhs_low, keep_lowest=3, params=p, adjoint_window=w
)
```

`localization_profile_fn` returns the exact per-row factors
`rho_k = ||Delta_k^{-1} L_k||`, read off the Schur recursion the forward solve
already performs. A single uniform decay rate is the wrong model when the
coupling and the diagonal scale differently with the row index — for a
Legendre-mode kinetic chain the collisional diagonal grows like `nu k(k+1)`
while the streaming coupling does not, so the chain is not localized at low `k`
and localizes above a crossover. Fitting one rate to the leading rows reports
the non-localized head.

### Complex arithmetic

The transposed chain and the row cotangents follow JAX's cotangent convention,
which propagates through the plain transpose; the incoming cotangent of a real
objective already carries the conjugation. This is pinned by explicit complex
tests against ordinary reverse mode rather than inferred from the real case.

### Limitations

- Total memory is independent of `n_blocks` only when the blocks are generated
  from compact parameters; a coefficient array of length `n_blocks` is far
  smaller than dense bands but still scales with `n_blocks`, and is reported
  separately.
- At finite `W` the windowed gradient need not be the gradient of any scalar
  surrogate, so differentiating it again does not yield a valid Hessian.
- A spectral gap alone does not imply the localization the tail bound needs for
  a nonnormal operator.

## 0.8.8

### Checked tridiagonal preconditioning

- `tridiagonal_solve_checked` reports per-column modified-pivot and backward
  residual diagnostics.
- Unsafe coefficient columns can fall back to the identity preconditioner,
  emit non-finite values for an outer guard, or remain unchanged for
  diagnostics-only use.
- The existing `tridiagonal_solve` API and its default numerical behavior are
  unchanged.

## 0.8.7

SOLVAX 0.8.7 makes the structure-preserving adjoints complete in both storage
directions and finishes the measured evidence program:

- **Generated-block bounded adjoint**: `block_thomas_truncated_fn` accepts
  `params`/`adjoint_window`, with a custom VJP whose right-hand-side gradient
  is an exactly generated truncated solve of the transpose and whose `params`
  gradient pulls windowed band cotangents back through `block_fn`'s own
  derivative — no band arrays exist in either direction, and the reverse-mode
  footprint is measured flat from 32 to 4096 blocks (33.7 MiB at block size
  195 where the naive tape would exceed a 16 GB GPU).
- **Bounded adjoint for array bands** (`block_thomas_truncated`'s
  `adjoint_window`), the **amortized implicit adjoint** for
  `mixed_precision_block_thomas`, the **recycle-drift diagnostic** on
  warm-started `gcrot`, and the **randomized Nystrom preconditioner**.
- The benchmark program is part of the documentation (committed records, CPU
  and 2x RTX A4000 GPU columns, reproduce commands), with the sharding and
  communication test suite pinning collective-count invariants in CI, the
  research problem suite, baseline comparisons, and the one-command
  reproduction driver with timer validation.

## 0.8.6

SOLVAX 0.8.6 makes the tridiagonal solvers complex-capable without giving up
the fast real paths:

- `tridiagonal_solve` and `cyclic_tridiagonal_solve` accept complex operands.
  Real bands with a complex right-hand side solve the real and imaginary parts
  independently, keeping real band storage and the fused accelerator kernel;
  genuinely complex bands use the portable Thomas path, which is complex-safe
  on every supported JAX release. See {doc}`solvers/tridiagonal`.
- The fused `"lax"` backend is wrapped in an implicit linear solve, so it is
  now forward- and reverse-differentiable even on JAX versions whose primitive
  defines no differentiation rule. Gradients through `method="lax"` and
  `method="auto"` match the Thomas path.
- The cyclic Sherman--Morrison derivation is stated with the algebraic
  transpose, matching the implementation for complex corner couplings.

## 0.8.5

SOLVAX 0.8.5 expands reusable structured preconditioning:

- `additive_tridiagonal_line_preconditioner` builds a differentiable additive
  inverse from nonperiodic tridiagonal grid lines and an optional cyclic final
  axis. It is JIT-, gradient-, and variable-coefficient compatible. See
  {doc}`preconditioners`.
- `schur_projected_precond` accepts an optional border-border `d_block`, so the
  projected Schur construction covers general bordered systems
  `[[A, B], [C, D]]` as well as the saddle-point case. See {doc}`preconditioners`.

## 0.8.4

SOLVAX 0.8.4 extends the implicit-differentiation and fixed-point layers:

- `linear_solve` accepts an independent `transpose_solver` and optional
  `has_aux` diagnostics, so the primal and adjoint solves can use different
  methods (or the same method with different tolerances) while preserving the
  implicit JVP and VJP behavior. See {doc}`solvers/implicit`.
- `anderson_weights` exposes the safeguarded Anderson weight solve as a
  standalone primitive, so one history's weights can be reused across
  differently shaped coupled-state blocks. See {doc}`solvers/fixed_point`.

## 0.8.3

SOLVAX 0.8.3 adds `additive_preconditioner`, a positive weighted combination
$B=\sum_iw_iB_i$ of self-adjoint positive-definite inverse actions. Unlike
sequential (multiplicative) composition, the additive sum preserves symmetry,
so line, block, and Schwarz-style pieces can be combined for PCG on arrays or
arbitrary matching pytrees. See the symmetric additive composition section of
{doc}`preconditioners`.

## 0.8.2

SOLVAX 0.8.2 adds `galerkin_deflation`, a balanced symmetry-preserving Galerkin
coarse correction $S+(I-SA)PA_c^{-1}P^T(I-AS)$ for fixed SPD preconditioners
used with PCG. Given a symmetric smoother, a prolongation, and the Galerkin
coarse operator $A_c=P^TAP$, the two-level inverse stays symmetric positive
definite, so it is safe inside the strict PCG preconditioner contract. See the
Galerkin-deflation section of {doc}`preconditioners`.

## 0.8.1

SOLVAX 0.8.1 adds `solvax.elliptic`, a spectral Fourier--Helmholtz elliptic
solve for separable Helmholtz-type problems on a periodic axis and a bounded
axis (`build_fourier_helmholtz_operator`, `solve_fourier_helmholtz`,
`FourierHelmholtzOperator`). The periodic axis is Fourier-transformed and the
remaining per-mode tridiagonal system in the bounded axis is solved in one
batched call; the whole inversion is `jit`/`grad`/`vmap` transparent.

This is the $\nabla_\perp^2\phi=\rho$ inversion used by reduced drift-plane and
vorticity models: build the operator once per geometry, reuse it every
timestep. See {doc}`solvers/elliptic`.

## 0.8.0

SOLVAX 0.8.0 extends the matrix-free and nonlinear solver surface so that
structured kinetic, transport, and PDE codes can drive implicit solves over
their native state without flattening it.

### Structured and distributed FGMRES

`gmres` now accepts scalar, array, and arbitrary matching-pytree operands. The
pytree path builds the flexible Arnoldi basis leaf by leaf, so it never
concatenates heterogeneous state with `ravel_pytree` and preserves leaf-level
sharding for distributed applications. An optional `inner_product(left, right)`
callback replaces the Euclidean product throughout the Arnoldi projections,
residual norms, and convergence test, which is what a distributed solve needs
to define one global reduction with JAX collectives. Callers that omit both a
pytree operand and a custom product keep the original optimized flat-array path,
and GCROT is unchanged.

### Matrix-free Newton-Krylov

`newton_krylov` solves `F(x) = 0` without materializing a Jacobian. Each Newton
correction obtains Jacobian-vector products from `jax.linearize` and is solved
by SOLVAX FGMRES, so array and pytree states, right preconditioning, custom
inner products, and an independent nonlinear norm are all available. The
nonlinear stopping test uses the true residual recomputed after the final
accepted update, and the result exposes separate nonlinear and linear
convergence flags {cite}`knoll2004`.

### Affine fixed points and filtered Anderson

`affine_fixed_point_gmres` treats an affine coupling map `G(x) = L x + c` as the
matrix-free linear system `(I - L) x = c`, for weakly contractive couplings
where fixed-point relaxation and Anderson mixing stall. `anderson_mixing` gained
optional spectral condition filtering to drop the smallest, ill-conditioned
directions from a history.

### Cyclic tridiagonal solve

`cyclic_tridiagonal_solve` solves periodic tridiagonal lines through an exact
Sherman-Morrison rank-one correction, a single ordinary tridiagonal solve with
two stacked right-hand sides {cite}`press2007`. It keeps the reproducible-Thomas
/ fused-cuSPARSE backend selection and is fully differentiable.

### Fixes

- `lu_solve_banded` promotes a real right-hand side against complex factors
  rather than truncating its imaginary part.

## 0.7.3

SOLVAX 0.7.3 adds `block_thomas_truncated_fn_with_residual`. The API evaluates
the retained tail-eliminated Schur residual directly from pivoted LU factors as
`L(Ux)-P b`, without reconstructing another block or materializing diagonal
bands. Multi-RHS callers may select one residual channel to limit diagnostic
overhead.

This is the minimum SOLVAX version required by NTX's bounded-memory solver
migration. On the measured NTX prepared solve, it preserves coefficient parity
through `N_xi=140`, reduces CPU/GPU temporary memory, and improves warm CPU/GPU
runtime; cold compilation remains slower and is reported separately by NTX.

## 0.7.2

SOLVAX 0.7.2 adds `block_thomas_factor_fn`, the generated full-factor path for
repeated primal and transpose block-tridiagonal solves. Each callback block is
assembled exactly once. The factorization retains the required Schur LU and
off-diagonal state without also materializing a complete diagonal input band.

Tests cover one and multiple right-hand sides, one-block and multi-block
systems, exact transpose reuse, float32, float64, `jax.jit`, reverse-mode
differentiation, and runtime callback counts. This patch is the minimum SOLVAX
version required by NTX's generated-factor custom-VJP integration.

## 0.7.1

SOLVAX 0.7.1 adds the generated-block foundation needed by memory-bounded
kinetic solvers:

- generated truncated block elimination shares one LU solve between Schur and
  multiple right-hand-side updates;
- `block_tridiag_matvec` and `block_tridiag_relative_residual` provide an
  independent full block-row diagnostic;
- vector, multiple-RHS, `jit`, `vmap`, reverse-mode, float32, float64, low-order,
  factor-reuse, and transpose contracts are covered by tests;
- a generated kinetic example and versioned CPU/GPU benchmark artifacts are
  included;
- the unused Lineax dependency and the corresponding operator-interface
  overclaim are removed;
- repository tests explicitly import `src/solvax`, preventing an older global
  installation from satisfying CI.

On the checked-in production-shaped benchmark, CPU warm runtime changes by
`+0.36%`, within the no-regression gate. An RTX A4000 multi-RHS workload is
`5.53%` faster, while cold compilation increases from `0.53 s` to `0.65 s`.
These are hardware-specific measurements, not universal performance claims.
