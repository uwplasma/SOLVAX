<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/_static/solvax_logo_dark.png">
    <img src="docs/_static/solvax_logo.png" alt="SOLVAX" width="520">
  </picture>
</p>

# SOLVAX

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21651844.svg)](https://doi.org/10.5281/zenodo.21651844)

[![tests](https://github.com/uwplasma/SOLVAX/actions/workflows/tests.yml/badge.svg)](https://github.com/uwplasma/SOLVAX/actions/workflows/tests.yml)
[![codecov](https://codecov.io/gh/uwplasma/SOLVAX/branch/main/graph/badge.svg)](https://codecov.io/gh/uwplasma/SOLVAX)
[![PyPI](https://img.shields.io/pypi/v/solvax)](https://pypi.org/project/solvax/)
[![docs](https://readthedocs.org/projects/solvax/badge/?version=latest)](https://solvax.readthedocs.io)
[![license](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)


**Differentiable structured linear solvers, preconditioners and matrix-free methods in JAX.**

SOLVAX provides structured direct solves, Krylov methods, preconditioners and
multigrid, nonlinear and fixed-point solvers, eigenpairs, time integration,
splines, special functions and memory-bounded autodiff. Routines trace under
`jit`, `vmap` and `grad` on CPU and GPU; host-side routines (the native sparse
bridge, adaptive continuation and eigen restarts, RK4 timestep estimation) are
marked "Host" in the reference.
Derivative semantics (taped, implicit, exact-window or reverse-only) are stated
per routine in the [documentation](https://solvax.readthedocs.io).

## Native time integration

`solvax.orbit.solve_rk` takes a function `rhs(t, y, args)` and a real state
vector. The function receives the stage time, including on rejected trials.
The optional `error_norm(y0, y1, embedded_error)` returns a scalar normalized
error. A value at most one passes the error test. Without a callback the
solver uses componentwise relative and absolute tolerances.

```python
import jax.numpy as jnp
from solvax.orbit import solve_rk

def oscillator(t, y, frequency):
    return jnp.stack([y[1], -frequency**2 * y[0]])

result = solve_rk(oscillator, jnp.array([1., 0.]), 2., method="dopri8",
                  t1=1., dt0=.1, ts=jnp.linspace(0., 1., 11),
                  rtol=1.e-6, atol=1.e-6)
```

Choose `method="dopri5"` or `"dopri8"`. Dense saves do not change the RK grid.
Check `result.status` before using `result.ys`. The solver fills unreached saves
with infinity. `result.t` and `result.y` are the last accepted time and state.

`solvax.split.solve_split` advances the same RHS between applications of
`kick(t, y, h, dW, args)`. Return a `CollisionStep` with the updated state
and normalized drift and diffusion errors. The solver keeps the sampled
Wiener path through rejections and can fit several RK steps in one interval.
The optional `step_limit(t, y, args)` gives an interval ceiling.

For weak-moment control, use `collision_controller="moments"` and pass the
interval predictor built by `solvax.moments.moment_step_limit` as `step_limit`.
The budget callback receives the accepted time, state, parameters and normalized
observation time. It returns linear and quadratic coefficients for the mean
and covariance error. The controller solves for the interval before sampling
and keeps the usual drift and diffusion checks on the resulting kick.

```python
from solvax.moments import moment_step_limit
from solvax.split import solve_split

predict = moment_step_limit(budget, frequency=nu, tolerance=0.005,
                            reference_time=0.005, cap=dtmax * nu)
result = solve_split(rhs, kick, y0, args, t1=tmax, dt0=dt, dtmax=dtmax,
                     ts=times, key=key, noise_dim=noise_dim,
                     collision_controller="moments", step_limit=predict)
```

`solvax.moments.guiding_center_budget` and `particle_budget` implement the
speed, pitch and parallel-velocity observables for two and three velocity
noise directions. The caller supplies field derivatives and collision
coefficients. The same predictor can be compiled into the CUDA kernel.
At parallel and antiparallel pitch, instantaneous pitch diffusion vanishes.
The guiding-centre predictor uses the finite-time variance from frozen
pitch scattering as a lower bound on the spread used for normalization.
The local noise and the mean and covariance defects are unchanged.
During accepted-step differentiation the predictor's time grid stays fixed.

`solve_rate_limited` is a separate single-clock DOPRI5 procedure with a fresh
increment per accepted step. Its saves bound steps and can change the path.

For reverse mode on an accepted schedule use `adjoint="accepted"` with
`solve_rk` or `solve_split`. The reverse rule holds timestep choices, random
increments and event decisions fixed. Set checkpoint capacities to bound
storage. The optional `solvax.orbit_cuda` kernels accept factories that build
autonomous RHS, error, event and kick callbacks with Pallas-compatible
operations. These experimental kernels require CUDA and float64. No field
library is required. See `tests/test_native_integration.py` for examples.

## Install

```bash
pip install solvax            # JAX-native core
pip install "solvax[native]"  # adds the SciPy host-side sparse bridge
```

SOLVAX supports Python 3.10 and later with JAX 0.4.38 and later. See
[Getting started](https://solvax.readthedocs.io/en/latest/getting_started.html)
for a JAX 0.5.0 to 0.8.1 constant-folding defect that affects captured arrays.

## Quickstart

```python
import jax
import jax.numpy as jnp
import solvax as sx

# Block-tridiagonal system L_k x_{k-1} + D_k x_k + U_k x_{k+1} = b_k
x = sx.block_thomas(lower, diag, upper, rhs)
factors = sx.block_thomas_factor(lower, diag, upper)   # reuse across right-hand sides
x2 = sx.block_thomas_solve(factors, rhs2)

# Matrix-free PCG and GMRES on arrays or pytrees
solution = sx.pcg(matvec, rhs, precond=preconditioner, rtol=1e-10)
krylov = sx.gmres(matvec, rhs, precond=preconditioner)

# Gradients of the solution, not of the iterations
x = sx.linear_solve(matvec, b, solver=lambda mv, rhs: sx.gmres(mv, rhs).x)
grad = jax.grad(lambda b: jnp.sum(sx.pcg_linear_solve(matvec, b).x))(rhs)

# Nonlinear root by Newton-Krylov
solution = sx.newton_krylov(residual_fn, x0, precond=approx_inverse, rtol=1e-8)

# Periodic Poisson solve
grid = 2.0 * jnp.pi * jnp.arange(16) / 16
rho = jnp.sin(grid[:, None]) * jnp.sin(grid[None, :])
phi = sx.solve_periodic_poisson(rho, spacing=(grid[1], grid[1]))
```

Each routine returns either an array or a named result with convergence
fields; the reference below lists them.

## What it does

<p align="center">
  <img src="docs/_static/readme_recycling.webp" alt="Krylov iterations per parameter step, cold GMRES against recycled GCROT" width="32%">
  <img src="docs/_static/readme_bounded_adjoint.webp" alt="Backward memory against number of blocks, taped against bounded-window adjoint" width="32%">
  <img src="docs/_static/readme_mixed_precision.webp" alt="Relative gradient error with and without float64 refinement" width="32%">
</p>

- **Recycling (left).** On a 200-unknown operator that changes a little at each
  of 10 steps, recycled GCROT reuses its deflation space, so primal and adjoint
  solves drop from 32 to about 3 iterations. Cold GMRES stays at 32.
- **Bounded adjoint (middle).** With a 4-block window, the reverse-mode memory of
  a block-tridiagonal solve grows about 8 bytes per block, against about 780 for
  a taped elimination.
- **Mixed precision (right).** A float32 factorization with float64 iterative
  refinement gives gradients at float64 round-off (about 3e-16) instead of 1e-7,
  across diagonal dominance from 6 down to 1.2.

Records: `benchmarks/results/gpu/recycling.json`, `benchmarks/results/bounded_adjoint.json` (CPU) and
`benchmarks/results/gpu/mixed_precision_adjoint.json`. `python benchmarks/plot_readme_figures.py` redraws the figures.

## Differentiate a certified eigenmode without taping its solver

Applications often need a mode shape as well as its eigenvalue, but recording
hundreds of Krylov or timestepper iterations makes reverse-mode optimization
slow and memory hungry. `eigenpair_reverse` leaves mode finding to the
application and differentiates only the converged simple eigenpair:

```python
import jax
import jax.numpy as jnp
import solvax as sx

jax.config.update("jax_enable_x64", True)

initial_mode = jnp.ones(2, dtype=jnp.complex128)
parameters = jnp.asarray(0.0)

def build(parameters):
    matrix = jnp.asarray(
        [[0.5 + 0.3 * parameters + 0.2j, 0.0],
         [parameters, -1.0 + 3.0j]],
        dtype=jnp.complex128,
    )
    return lambda vector: matrix @ vector

def primal_solver(parameters, _apply, _start):
    # A real application injects its residual-certified matrix-free solver.
    eigenvalue = 0.5 + 0.3 * parameters + 0.2j
    eigenvector = jnp.asarray(
        [1.0, parameters / (eigenvalue + 1.0 - 3.0j)],
        dtype=jnp.complex128,
    )
    return eigenvalue, eigenvector

def left_solver(_parameters, _apply, _start, _eigenvalue):
    return jnp.asarray([1.0, 0.0], dtype=jnp.complex128)

def objective(parameters):
    eigenvalue, eigenvector = sx.eigenpair_reverse(
        parameters,
        build,
        initial_mode,
        primal_solver=primal_solver,
        left_solver=left_solver,
    )
    normalized = eigenvector / jnp.linalg.norm(eigenvector)
    return jnp.real(eigenvalue) + 0.1 * jnp.real(normalized[1])

gradient = jax.grad(objective)(parameters)
```

For `leftᴴ right = 1`, the eigenvalue rule is
`dλ = leftᴴ (dA) right`; eigenvector observables use one bordered
reduced-resolvent solve. This is independent of state layout and primal
algorithm, avoids differentiating the eigensolver iteration, and rejects
nearly defective eigenpairs through an explicit condition-number gate
(`condition_limit`, default `1e8`). That
gate reads the pair you supply, so it is bounded by your own solver's accuracy:
near an exceptional point the solver degrades first, and the vectors it returns
can make the condition number look acceptable when it is not. Treat a value
within an order of magnitude of the limit as unconfirmed.

## What's in the box

| Module | Contents |
|---|---|
| `solvax.operators` | Matrix-free, sum, Kronecker, block-tridiagonal and bordered operators, plus dense-border and fully matrix-free Schur preconditioners |
| `solvax.precond` | Jacobi/block-Jacobi, coarse-operator LU, Galerkin-deflation coarse correction, symmetric additive and alternating-direction line composition, V-/W-/F-cycle multigrid over explicit or semicoarsened rediscretized hierarchies, nearest-Kronecker, mixed-precision wrappers |
| `solvax.transfer` | Separable per-axis restriction/prolongation (full weighting, linear, injection) with periodic, dirichlet and reflective closures, exact variational adjointness, and semicoarsening plans |
| `solvax.smoothers` | Point/block Jacobi, batched tridiagonal line and exact banded plane relaxation, upwind-ordered sweeps for streaming operators, and a measured smoothing factor |
| `solvax.direct` | Block-tridiagonal Schur elimination (block Thomas): full, factor/solve split, selected-head (truncated-storage) mode, exact-window localized adjoint, per-row localization profile and window advisor |
| `solvax.banded` | Non-pivoted banded LU with row equilibration + static pivoting; periodic variant via the Woodbury capacitance trick |
| `solvax.tridiagonal` | Batched scalar tridiagonal solve (reproducible Thomas / fused cuSPARSE backend) and periodic (cyclic) systems via a Sherman--Morrison correction |
| `solvax.elliptic` | N-D fully periodic Poisson inversion and periodic-by-bounded Fourier--Helmholtz solves, with reusable spectral symbols for timestep loops |
| `solvax.krylov` | Flexible restarted GMRES (CGS2 + Givens) over arrays, scalars and arbitrary pytrees with optional custom inner products, and GCROT Krylov subspace recycling with FIFO or harmonic-Ritz (GCRO-DR) deflated restarting |
| `solvax.propagator` | Residual-certified RK4 and nested exponential-Arnoldi eigenmode extraction without materializing the operator |
| `solvax.eigen` | `generalized_eigenpairs`: targeted shift-invert eigenpairs of Hermitian block-tridiagonal pencils `F y = λ G y` with first-order implicit derivatives; and solver-independent implicit reverse derivatives for externally certified eigenpairs, including eigenvector observables and exceptional-point guards |
| `solvax.pcg` | Matrix-free pytree PCG with preconditioning, fixed-shape residual history, and explicit convergence/breakdown status |
| `solvax.fixed_point` | Plain and Aitken fixed-point loops, bounded-memory (condition-filtered) Anderson, and matrix-free affine fixed-point FGMRES |
| `solvax.implicit` | Matrix-free `newton_krylov` (JFNK) plus implicit-function-theorem `linear_solve` and `root_solve`; gradients cost one extra (transposed) solve |
| `solvax.nonlinear` | Pseudo-transient JFNK with Eisenstat--Walker forcing and hard admissibility backtracking, adaptive branch continuation, and pseudo-arclength bordered correction |
| `solvax.autodiff` | Exact checkpointed recurrences plus bounded-memory chunked forward/reverse Jacobians with automatic sizing |
| `solvax.refine` | Mixed-precision iterative refinement (float32 factor, float64 residuals) |
| `solvax.native` / `native_eigen` | Host-side SuperLU and sparse shift-invert eigenpairs; eager primals compose with implicit eigenpair AD |
| `solvax.sparse_direct` / `equilibration` / `compression` | Host SuperLU/MUMPS factors behind `jax.pure_callback`, sparse equilibration before factoring, and sparse-matrix recovery from products with a known pattern |
| `solvax.separable` | Fast-diagonalization inverses and the variable-coefficient flux-form operator |
| `solvax.randomized` | Randomized Nyström preconditioning for SPD systems |
| `solvax.least_squares` | Matrix-free nonlinear least squares with implicit stationarity derivatives |
| `solvax.ode` | Embedded explicit Runge-Kutta steps and a PI step-size controller |
| `solvax.splines` | Cubic interpolating splines in Hermite form |
| `solvax.special` | Carlson elliptic integrals, Bessel J0 and J1, the plasma dispersion function |
| `solvax.fields` | Magnetic field of a volume current density by batched Biot-Savart sums |
| `solvax.parallel` | Device placement for independent batches and coupled slab solves |

Complex-valued GMRES/GCROT, tridiagonal solves, and fixed-point acceleration
use Hermitian inner products and real-valued safeguards. GCROT takes one array
of any rank; GMRES also takes multi-leaf pytrees.

```python
# Preconditioned, recycled Krylov across a parameter scan:
sol = sx.gcrot(matvec, b, precond=coarse_inverse, m=50, k=10)
sol2 = sx.gcrot(matvec2, b2, precond=coarse_inverse, recycle=sol.recycle)

# Matrix-free Newton-Krylov (JFNK): Jacobian-vector products via jax.linearize,
# each correction solved by FGMRES over an array or structured pytree state.
root = sx.newton_krylov(residual_fn, x0, precond=approx_inverse, rtol=1e-8)

# Globalized root continuation with a pseudo-time metric and hard bounds.
root = sx.pseudo_transient_continuation(
    residual_fn, x0, mass=lambda state, value: value,
    admissible=lambda x: jnp.all(jnp.isfinite(x)),
)

# Weakly contractive affine coupling map G(x) = L x + c, solved as (I - L) x = c:
fixed = sx.affine_fixed_point_gmres(coupling_map, x0, restart=20)

# Periodic (cyclic) scalar tridiagonal line, corners in sub[0] and sup[-1]:
x_line = sx.cyclic_tridiagonal_solve(sub, dia, sup, line_rhs)

# Differentiable solve wrapping any solver:
x = sx.linear_solve(matvec, b, solver=lambda mv, rhs: sx.gmres(mv, rhs).x)
```

## Function reference

Every public name of `solvax`, grouped by area. Each heading links to its API
page, which gives the arguments, return values and result fields.

### [Block-tridiagonal direct solves](https://solvax.readthedocs.io/en/latest/api/direct.html)

| Name | Description |
|---|---|
| `block_thomas` | Solve a block-tridiagonal system by Schur-complement elimination. |
| `block_thomas_factor` | Factor a block-tridiagonal system once for reuse across right-hand sides. |
| `block_thomas_solve` | Solve with factors from `block_thomas_factor` or `block_thomas_factor_fn`, primal or transposed. |
| `BlockTridiagFactors` | Factors from `block_thomas_factor`. |
| `NormalizedBlockTridiagFactors` | Factors that also keep the normalized lower couplings. |
| `block_thomas_factor_fn` | Factor block rows produced by a generator function. |
| `GeneratedBlockTridiagFactors` | Factors that keep only the Schur LU and regenerate couplings. |
| `block_thomas_factor_ops` | Factor a block-tridiagonal system whose couplings are operators. |
| `block_thomas_solve_ops` | Solve with operator-coupling factors, primal or transposed. |
| `OperatorBlockTridiagFactors` | Factors from `block_thomas_factor_ops`. |
| `block_thomas_checkpointed_fn` | Solve generated block rows with checkpointed factor storage and exact derivatives. |
| `block_cyclic_reduction_factor` | Factor by block cyclic reduction down to a cutoff, then Thomas. |
| `CyclicReductionFactors` | Cyclic-reduction tree: reduction levels and a Thomas leaf. |
| `CyclicReductionLevel` | One odd-row elimination level of cyclic reduction. |
| `block_tridiag_matvec` | Apply a block-tridiagonal matrix stored as three block bands. |
| `block_tridiag_relative_residual` | Relative residual of a block-tridiagonal solve per right-hand side. |
| `mixed_precision_block_thomas` | Block-tridiagonal solve with a low-precision factorization and refinement. |
| `block_thomas_truncated` | Solve and return only the lowest solution blocks, with storage independent of the block count. |
| `block_thomas_truncated_fn` | Truncated solve with blocks generated on the fly and a windowed adjoint. |
| `block_thomas_truncated_fn_with_residual` | Truncated generated solve and its Schur-system residual. |
| `block_thomas_selected_tail_fn` | Exact highest blocks of a generated block-tridiagonal solve. |
| `localization_profile_fn` | Per-row localization factors of a block chain. |
| `LocalizationWindow` | Result of the localization diagnostic. |
| `localization_crossover_window` | Heuristic starting adjoint window from the chain's transfer norms. |
| `suggest_adjoint_window` | Deprecated alias of `localization_crossover_window`. |
| `certified_adjoint_window` | Smallest adjoint window whose gradient error is bounded by a tolerance. |
| `check_localized_gradient` | Compare a windowed gradient against a wider window. |
| `plan_chain_windows` | Group chains with different windows into a few static buckets. |
| `ChainWindowPlan` | Bucketed windows from `plan_chain_windows`. |

### [Banded and tridiagonal solves](https://solvax.readthedocs.io/en/latest/api/direct.html)

| Name | Description |
|---|---|
| `banded_matvec` | Matrix-vector product with a matrix in banded storage. |
| `lu_factor_banded` | Non-pivoted banded LU with equilibration and static pivoting. |
| `lu_solve_banded` | Solve with banded LU factors. |
| `BandedLUFactors` | Factors from `lu_factor_banded`. |
| `lu_factor_banded_periodic` | Factor a periodic banded matrix with the Woodbury capacitance method. |
| `lu_solve_banded_periodic` | Solve a periodic banded system with its Woodbury factors. |
| `PeriodicBandedLUFactors` | Factors from `lu_factor_banded_periodic`. |
| `tridiagonal_solve` | Solve batched scalar tridiagonal systems along the leading axis. |
| `tridiagonal_solve_checked` | Tridiagonal solve with pivot and residual diagnostics and a fallback. |
| `tridiagonal_factor` | Factor batched tridiagonal systems for repeated solves. |
| `tridiagonal_solve_factored` | Solve with factors from `tridiagonal_factor`. |
| `tridiagonal_solve_factored_checked` | Factored solve with diagnostics against the original system. |
| `TridiagonalFactors` | Factors from `tridiagonal_factor`. |
| `TridiagonalSolveResult` | Solution and diagnostics of a checked tridiagonal solve. |
| `TridiagonalSolveDiagnostics` | Per-column pivot and residual diagnostics. |
| `cyclic_tridiagonal_solve` | Solve periodic tridiagonal systems by a Sherman-Morrison correction. |

### [Elliptic and separable solves](https://solvax.readthedocs.io/en/latest/api/elliptic.html)

| Name | Description |
|---|---|
| `solve_periodic_poisson` | Solve the Poisson equation on an N-dimensional periodic grid. |
| `solve_periodic_poisson_spectral` | Periodic Poisson solve from Fourier coefficients. |
| `periodic_poisson_eigenvalues` | Fourier eigenvalues of the negative periodic Laplacian. |
| `build_fourier_helmholtz_operator` | Per-mode tridiagonal factors for a periodic-by-bounded Helmholtz problem. |
| `solve_fourier_helmholtz` | Solve with a `FourierHelmholtzOperator`. |
| `FourierHelmholtzOperator` | Per-mode complex tridiagonal factors. |

### [Separable operators](https://solvax.readthedocs.io/en/latest/api/separable.html)

| Name | Description |
|---|---|
| `fast_diagonal` | Factor a separable shifted Laplacian by fast diagonalization. |
| `FastDiagonal` | Fast-diagonalization solver of a separable shifted Laplacian. |
| `fast_diagonal_schur` | Fast-diagonalization multiplier of a constraint-stage Schur complement. |
| `FastDiagonalSchur` | Schur-complement multiplier from `fast_diagonal_schur`. |
| `flux_form_operator` | Build a diffusion operator with optional face conductances for a single matrix action. |
| `FluxFormOperator` | Flux-form operator with its separable preconditioner. |
| `SpdSolveInfo` | Status of a symmetric positive-definite solve. |

### [Splines](https://solvax.readthedocs.io/en/latest/api/splines.html)

| Name | Description |
|---|---|
| `cubic_spline` | Fit a cubic spline through data points. |
| `CubicSpline` | Cubic Hermite interpolant: knots, values and knot slopes. |
| `cubic_spline_evaluate` | Value, first or second derivative of a spline. |
| `cubic_spline_integrate` | Integral of a spline between two points. |
| `cubic_spline_antiderivative` | Integral of a spline from the first knot to each point. |
| `cubic_spline_coefficients` | Power coefficients of each interval, in SciPy `PPoly` layout. |
| `piecewise_cubic_evaluate` | Evaluate stored interval coefficients. |
| `tensor_spline_coefficients` | Coefficients of a tensor-product bicubic spline. |
| `piecewise_bicubic_evaluate` | Evaluate a bicubic spline or a mixed partial derivative. |

### [Krylov](https://solvax.readthedocs.io/en/latest/api/krylov.html)

| Name | Description |
|---|---|
| `gmres` | Restarted flexible GMRES with right preconditioning over arrays and pytrees. |
| `gcrot` | GCROT(m, k) with Krylov subspace recycling across solves. |
| `KrylovSolution` | Result of `gmres` and `gcrot`. |
| `RECYCLE_DRIFT_ADVISORY` | Recycle-drift level above which a recycle space should be checked against a cold solve. |

### [PCG](https://solvax.readthedocs.io/en/latest/api/pcg.html)

| Name | Description |
|---|---|
| `pcg` | Matrix-free preconditioned conjugate gradients for symmetric positive-definite systems. |
| `pcg_linear_solve` | PCG with implicit derivatives and forward diagnostics. |
| `PCGSolution` | Result of `pcg`. |
| `PCGDiagnostics` | Diagnostics carried through `pcg_linear_solve`. |
| `status_name` | Host: name of a concrete PCG status code. |

### [Preconditioners](https://solvax.readthedocs.io/en/latest/api/preconditioners.html)

| Name | Description |
|---|---|
| `jacobi` | Point-Jacobi preconditioner. |
| `block_jacobi` | Block-Jacobi preconditioner from dense diagonal blocks. |
| `block_jacobi_from_operator` | Probe and factor local diagonal blocks from a matrix-free operator. |
| `block_jacobi_bytes` | Estimate storage and temporary bytes per device for block Jacobi. |
| `additive_preconditioner` | Sum of symmetric positive inverse actions. |
| `additive_tridiagonal_line_preconditioner` | Additive inverse from batched tridiagonal grid-line solves. |
| `alfven_block` | Exact per-mode inverse of the implicit Alfven wave block. |
| `coarse_operator` | Precondition with an exact solve of a simplified operator. |
| `dense_coarse_solve` | Exact solve of a small matrix-free operator by probing and dense LU. |
| `galerkin_deflation` | Symmetric Galerkin deflation preconditioner. |
| `line_smoother` | Alternating-direction line smoother. |
| `low_rank_corrected` | Extend a preconditioner for `A` to `A + U V^T`. |
| `mixed_precision` | Run a preconditioner in low precision. |
| `kronecker_nkp` | Apply the inverse of a Kronecker product from LU factors of its factors. |
| `nearest_kronecker` | Nearest-Kronecker-product factors of a dense matrix. |
| `nystrom_preconditioner` | Randomized Nystrom preconditioner for a shifted operator. |
| `nystrom_preconditioner_adaptive` | Nystrom preconditioner with an adaptively grown sketch. |

### [Multigrid, grid transfers and smoothers](https://solvax.readthedocs.io/en/latest/api/preconditioners.html)

| Name | Description |
|---|---|
| `multigrid` | Multigrid cycle preconditioner over an explicit hierarchy. |
| `p_multigrid` | Multigrid cycle preconditioner from per-level sequences. |
| `semicoarsening_hierarchy` | Build semicoarsened levels by rediscretization. |
| `MultigridLevel` | One level of a multigrid hierarchy. |
| `MultigridHierarchy` | Levels and shapes from `semicoarsening_hierarchy`. |
| `coarsening_plan` | Plan a semicoarsening hierarchy. |
| `CoarseningPlan` | Shapes and axis masks of a coarsening hierarchy. |
| `coarse_axis_size` | Length of one coarsened axis. |
| `coarse_grid_shape` | Grid shape after one coarsening. |
| `coarsenable` | Whether an axis can be coarsened again. |
| `grid_transfer` | Restriction and prolongation pair for one coarsening step. |
| `restriction_matrix` | One-dimensional restriction matrix. |
| `prolongation_matrix` | One-dimensional prolongation matrix. |
| `relaxation` | Damped relaxation sweep from an approximate inverse. |
| `jacobi_smoother` | Damped point-Jacobi smoother. |
| `chebyshev_smoother` | Chebyshev polynomial smoother of degree k: k matvecs, no ordering of unknowns. |
| `lambda_max_estimate` | Power-iteration estimate of the largest eigenvalue of M^{-1} A, for `chebyshev_smoother`. |
| `block_jacobi_smoother` | Damped block-Jacobi smoother. |
| `tridiagonal_smoother` | Line smoother along one grid axis. |
| `upwind_smoother` | Line smoother ordered along an advection field. |
| `plane_smoother` | Exact two-dimensional plane smoother. |
| `alternating_smoother` | Apply smoothers in sequence. |
| `high_frequency_mask` | Fourier modes a coarsening cannot represent. |
| `smoothing_factor` | Measured high-frequency reduction rate of a smoother. |

### [Refinement](https://solvax.readthedocs.io/en/latest/api/autodiff.html)

| Name | Description |
|---|---|
| `iterative_refinement` | Refine an approximate solve by defect correction. |
| `as_low_precision` | Run a solve callable in lower precision. |

### [Fixed point](https://solvax.readthedocs.io/en/latest/api/fixed_point.html)

| Name | Description |
|---|---|
| `fixed_point_iteration` | Relaxed fixed-point iteration with an optional norm. |
| `aitken_fixed_point` | Fixed-point iteration with vector Aitken acceleration. |
| `aitken_relaxation` | One vector Aitken relaxation update. |
| `anderson_mixing` | Anderson update from a bounded history. |
| `anderson_weights` | Anderson mixing weights from a residual history. |
| `affine_fixed_point_gmres` | Solve an affine fixed-point map by FGMRES with implicit derivatives. |
| `FixedPointSolution` | Result of a fixed-point solve. |

### [Nonlinear solves and implicit differentiation](https://solvax.readthedocs.io/en/latest/api/implicit.html)

| Name | Description |
|---|---|
| `linear_solve` | Linear solve with implicit derivatives around a user solver. |
| `recycled_linear_solve` | Implicit linear solve that recycles the forward Krylov space. |
| `root_solve` | Root find with implicit derivatives around a user root finder. |
| `newton_krylov` | Matrix-free Newton-GMRES. |
| `newton_krylov_root` | `newton_krylov` with implicit derivatives of the root. |
| `NewtonKrylovSolution` | Result of `newton_krylov`. |
| `certified_root` | Root with residual certificate and status; derivative is NaN unless converged. |
| `RootResult` | Result of `certified_root` and `newton_krylov_root`. |
| `ROOT_CONVERGED` | Status code: the residual reached the tolerance. |
| `ROOT_MAX_ITER` | Status code: iteration limit reached. |
| `ROOT_STAGNATED` | Status code: no step lowers the residual. |

### [Continuation and least squares](https://solvax.readthedocs.io/en/latest/api/nonlinear.html)

| Name | Description |
|---|---|
| `pseudo_transient_continuation` | Globalized pseudo-transient Newton-Krylov root solve. |
| `PseudoTransientConfig` | Controls of `pseudo_transient_continuation`. |
| `PseudoTransientSolution` | Result of `pseudo_transient_continuation`. |
| `PseudoTransientHistory` | Per-iteration record of `pseudo_transient_continuation`. |
| `eisenstat_walker_forcing` | Eisenstat-Walker forcing term for inexact Newton. |
| `adaptive_continuation` | Host: follow a root branch in a parameter with adaptive steps. |
| `ContinuationConfig` | Controls of `adaptive_continuation`. |
| `ContinuationSolution` | Final state and trajectory of `adaptive_continuation`. |
| `ContinuationStep` | One attempted continuation step. |
| `pseudo_arclength_corrector` | Correct a predictor on a pseudo-arclength branch. |
| `pseudo_arclength_residual` | Bordered residual of a pseudo-arclength corrector. |
| `gauss_newton_least_squares` | Matrix-free damped Gauss-Newton for rectangular residuals. |
| `implicit_least_squares` | Least-squares solve with implicit derivatives. |
| `least_squares_stationarity` | Gradient `J^T r` of a least-squares cost without forming `J`. |
| `LeastSquaresConfig` | Controls of `gauss_newton_least_squares`. |
| `LeastSquaresSolution` | Result of `gauss_newton_least_squares`. |
| `LeastSquaresHistory` | Per-step record of `gauss_newton_least_squares`. |

### [Eigenpairs](https://solvax.readthedocs.io/en/latest/api/eigen.html)

| Name | Description |
|---|---|
| `generalized_eigenpairs` | Eigenpairs of a Hermitian block-tridiagonal pencil nearest a target, with derivatives. |
| `EigenpairResult` | Result of `generalized_eigenpairs`. |
| `inverse_iteration` | Smallest eigenpair of a symmetric-definite pencil from a solve. |
| `InverseIterationInfo` | Convergence certificate of `inverse_iteration`. |
| `eigenpair_reverse` | Host dispatch: reverse-mode derivative of an eigenpair found by a user solver. |

### [Time integration](https://solvax.readthedocs.io/en/latest/api/ode.html)

| Name | Description |
|---|---|
| `erk_step` | One embedded explicit Runge-Kutta step with error estimate. |
| `erk_dense` | Fifth-order dense output inside a `DOPRI8_7` step, from its stages. |
| `erk_integrate` | Adaptive explicit Runge-Kutta integration with PI step control. |
| `erk_terminal` | Differentiate a terminal state by replaying the accepted time grid. |
| `error_norm` | Weighted RMS error norm over pytrees. |
| `step_factor` | Step-size multiplier from current and previous error norms. |
| `ERKPair` | Explicit Runge-Kutta tableau with embedded estimator. |
| `ERKSolution` | Result of `erk_integrate`. |
| `PIController` | Proportional-integral step-size controller. |
| `RK4_2` | Classical RK4 with an embedded midpoint estimate. |
| `BS3_2` | Bogacki-Shampine 3(2) pair. |
| `DOPRI5_4` | Dormand-Prince 5(4) pair. |
| `DOPRI8_7` | Prince-Dormand 8(7) pair. |
| `PAIRS` | Shipped tableaux by name. |

### [Propagators and matrix exponentials](https://solvax.readthedocs.io/en/latest/api/propagator.html)

| Name | Description |
|---|---|
| `estimate_rk4_timestep` | Host: stable RK4 step for a matrix-free operator from an Arnoldi sketch. |
| `RK4Timestep` | Result of `estimate_rk4_timestep`. |
| `propagator_eigenpairs` | Leading-growth eigenpairs from one RK4 subspace. |
| `PropagatorEigenSolution` | Result of `propagator_eigenpairs`. |
| `adaptive_eigenpair` | Host: restart a propagator eigen-solve until its residual passes. |
| `AdaptiveEigenSolution` | Result of `adaptive_eigenpair`. |
| `exponential_eigenpairs` | Leading eigenpairs from Arnoldi actions of a matrix exponential. |
| `plan_exponential_action` | Plan a Taylor schedule for the action of `exp(t A)`. |
| `ExponentialActionPlan` | Taylor schedule from `plan_exponential_action`. |
| `plan_chebyshev_action` | Plan a Chebyshev recurrence for an oscillatory operator. |
| `ChebyshevActionPlan` | Chebyshev schedule from `plan_chebyshev_action`. |
| `exponential_action` | Apply a Taylor or Chebyshev plan to a vector. |
| `ExponentialActionSolution` | Action, truncation bound and validity flag. |

### [Special functions](https://solvax.readthedocs.io/en/latest/api/special.html)

| Name | Description |
|---|---|
| `bessel_j0` | Bessel function J0 of real argument. |
| `bessel_j1` | Bessel function J1 of real argument. |
| `carlson_rf` | Carlson symmetric elliptic integral R_F. |
| `carlson_rd` | Carlson elliptic integral R_D. |
| `ellipk` | Complete elliptic integral of the first kind K(m). |
| `ellipe` | Complete elliptic integral of the second kind E(m). |
| `faddeeva` | Faddeeva function w(z). |
| `plasma_dispersion` | Plasma dispersion function Z(zeta). |

### [Fields](https://solvax.readthedocs.io/en/latest/api/fields.html)

| Name | Description |
|---|---|
| `volume_biot_savart` | Batched Biot-Savart field of a cell-centred volume current density. |

### [Autodiff](https://solvax.readthedocs.io/en/latest/api/autodiff.html)

| Name | Description |
|---|---|
| `checkpointed_fori_loop` | Static recurrence with a memory-bounded exact reverse pass. |
| `chunk_map` | Map a function over the leading axis in fixed-size chunks; `checkpoint=True` bounds reverse-mode memory. |
| `auto_chunk_size` | Chunk width for a Jacobian. |
| `chunked_jacfwd` | Forward-mode Jacobian assembled in column chunks. |
| `chunked_jacrev` | Reverse-mode Jacobian assembled in row chunks. |
| `chunked_jacobian` | Chunked Jacobian with automatic mode choice. |

### [Parallel](https://solvax.readthedocs.io/en/latest/api/parallel.html)

Several GPUs or nodes: the [multi-GPU guide](https://solvax.readthedocs.io/en/latest/sharding.html)
shards `chunk_map` over a mesh and gives the `srun` line for multi-node runs.

| Name | Description |
|---|---|
| `available_cpus` | Number of CPUs this process may use. |
| `available_memory` | Free bytes on a device or the host, the budget for `auto_chunk_size`. |
| `map_independent` | Host: run independent Python tasks in parallel, keeping order. |
| `map_slab_lines` | Transform complete lines across first-axis slabs and return each slab to its owner. |
| `shard_batch` | Run independent batch shards across devices. |
| `slab_mesh` | Build a one-axis device mesh for equal slabs. |
| `place` | Split compatible array leaves over a mesh and replicate the others. |
| `place_by_spec` | Specify a partition per array and reject incompatible shapes. |
| `axis_inner_product` | Inner product for Krylov solves inside `shard_map`. |
| `count_collectives` | Count cross-device collectives in a compiled function, for tests that bound communication. |

### [Operators](https://solvax.readthedocs.io/en/latest/api/operators.html)

| Name | Description |
|---|---|
| `MatrixFreeOperator` | Linear operator defined by its action. |
| `SumOperator` | Sum of linear operators. |
| `KroneckerOperator` | Kronecker product applied without forming it. |
| `BlockTridiagonalOperator` | Block-tridiagonal operator over dense block bands. |
| `BorderedOperator` | Bordered operator `[[A, B], [C, 0]]`. |
| `schur_complement_precond` | Schur block-factorization preconditioner. |
| `schur_projected_precond` | Bordered-system preconditioner from an approximate inverse of `A`. |

### [Native and sparse](https://solvax.readthedocs.io/en/latest/api/native.html)

Host-side SciPy/MUMPS routines. `csr_matvec` and `csr_data_from_products` are
JAX code; `sparse_solve` and `sparse_eigenvalue` reach the host through
`jax.pure_callback` and trace and differentiate like JAX functions.

| Name | Description |
|---|---|
| `splu_solve` | One-shot host sparse direct solve. |
| `SpluFactorization` | Reusable host sparse LU factorization. |
| `CsrPattern` | Fixed CSR sparsity pattern. |
| `csr_matvec` | Product of a CSR matrix with traced values and a vector. |
| `csr_data_from_products` | CSR values from compressed operator products. |
| `sparse_solve` | Traceable, differentiable solve on a host factorization. |
| `sparse_eigenvalue` | Eigenvalue of a parameterized sparse matrix from one shifted factorization. |
| `SparseEigenvalue` | Eigenvalue with left and right eigenvectors and residuals. |
| `sparse_backward_error` | Componentwise and normwise backward error. |
| `HostFactorOptions` | Backend and memory options of host factorizations. |
| `factor_cache_info` | Size limit, entries, hits and misses of the factorization cache. |
| `set_factor_cache_size` | Set the factorization cache size. |
| `clear_factor_cache` | Empty the factorization cache. |
| `sparse_eigenpairs` | Host ARPACK eigenpairs (largest real part, or nearest a shift by shift-invert). |
| `SparseEigenSolution` | Result of `sparse_eigenpairs`. |
| `sparse_operator_matrix` | Sample a JAX operator into a CSR matrix. |
| `column_groups` | Group columns that share no row. |
| `matrix_from_products` | Recover a sparse matrix from grouped products. |
| `block_tridiagonal_from_products` | Recover a block-tridiagonal operator from grouped products. |
| `verify_products` | Largest relative difference between a matrix and an operator. |
| `equilibrate` | Scale rows and columns of a sparse matrix toward unit magnitude. |
| `Equilibration` | Row and column scaling from `equilibrate`. |

### Package

| Name | Description |
|---|---|
| `__version__` | Installed version string. |

## License

MIT. Developed by the [UW Plasma group](https://github.com/uwplasma).
