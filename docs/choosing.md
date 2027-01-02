# Choosing a method

Choose from mathematical structure first, then hardware and differentiation
requirements. No solver is uniformly best.

## Decision table

| Problem structure | First choice | Useful alternative | Main caveat |
|---|---|---|---|
| Scalar tridiagonal, many columns | `tridiagonal_solve` | banded LU | no pivoting; requires a stable tridiagonal system |
| Scalar periodic (cyclic) tridiagonal | `cyclic_tridiagonal_solve` | periodic banded LU | corner coupling limited to one sub- and superdiagonal |
| Separable Helmholtz on periodic x bounded grid | `solve_fourier_helmholtz` | FGMRES + line preconditioner | coefficients must be independent of the periodic axis |
| Variable-coefficient conduction `V(s x - c div(G grad x))` on a rectilinear grid | `flux_form_operator` | PCG with your own preconditioner | contrast raises the iteration count with mesh refinement; Dirichlet, Neumann, periodic axes |
| Smallest eigenpair of a symmetric-definite pencil given `K^-1` inside `jit` | `inverse_iteration` | `generalized_eigenpairs` | eigenvalue first derivative only; eigenvector derivative unsupported |
| Dense block-tridiagonal | block Thomas | GMRES + block-Thomas preconditioner | block elimination assumes nonsingular Schur complements |
| Narrow nonperiodic band | banded LU | GMRES + banded preconditioner | static rather than dynamic pivoting |
| Narrow periodic band | periodic banded LU | GMRES with core inverse | low-rank corner model must match the operator |
| General Hermitian positive definite | PCG | FGMRES | PCG fails explicitly on nonpositive curvature |
| General nonsymmetric or indefinite | FGMRES | native SuperLU on CPU | memory grows with restart size |
| Difficult nonlinear root with hard physical bounds | pseudo-transient continuation | undamped Newton--Krylov | metric and admissibility predicate must represent the physics |
| Root family ending near a fold | adaptive continuation, then pseudo-arclength | independent cold roots | branch tangent and bordered preconditioner need validation |
| Slowly varying sequence | GCROT | warm-started FGMRES | recycle storage and startup QR cost |
| A few eigenpairs of a Hermitian block-tridiagonal pencil `F y = λ G y` near a target, with derivatives | `generalized_eigenpairs` | dense `eigh` for small problems | first-order derivatives only; block Thomas with a dense fallback |
| A few eigenvalues far from the bulk | GCROT with harmonic deflation | FGMRES with a spectral preconditioner | small dense eigensolve per cycle, CPU-lowered |
| Structured grid, directional coupling | semicoarsened `multigrid` with a matching smoother | FGMRES + line preconditioner | smoother and coarsening must be complementary; measure the smoothing factor |
| Contractive nonlinear partitioned map | `fixed_point_iteration` | Aitken or Anderson mixing | none makes a noncontractive map globally convergent |
| Affine (linearized) fixed-point map | `affine_fixed_point_gmres` | Anderson mixing | mapping must be affine; derivatives use one tangent/transposed FGMRES solve |
| Large nonlinear implicit system | `newton_krylov` | Anderson mixing | Jacobian-free, but needs a good Jacobian preconditioner for mesh independence |
| General sparse CPU solve outside JAX | native SuperLU | FGMRES | no `jit`, `vmap`, or `grad` |
| General sparse CPU solve inside `jit`/`grad`, or an eigenvalue gradient | `sparse_solve` / `sparse_eigenvalue` (host factor) | FGMRES / `eigenpair_reverse` | host CPU only, so a GPU host needs `JAX_PLATFORMS=cuda,cpu` (or unset); values and right-hand sides cross to the host per call |

## Direct versus iterative

A direct structured method is attractive when the structure is exact and the
factors fit in memory. It has predictable work, handles several right-hand
sides efficiently, and can reuse a factorization. An iterative method is
attractive when only an operator action is available, fill-in would be large,
or a good approximate inverse is substantially cheaper than an exact solve.

For $N$ blocks of size $m$, block Thomas costs approximately $O(Nm^3)$ to
factor and $O(Nm^2 n_{rhs})$ to solve. Dense LU on the assembled $Nm$ system
costs $O(N^3m^3)$ and discards the radial or spectral structure. FGMRES avoids
factorization, but stores $O(nm_r)$ basis data for restart size $m_r$ and pays
one operator and preconditioner application per Arnoldi step.
Without a preconditioner GMRES and GCROT keep one basis, $V$. Flexible GMRES
keeps two, $V$ and $Z = M^{-1}V$; when the preconditioner
is a fixed linear map, pass `fixed_precond=True` to keep only $V$ and halve that
storage at the price of one extra preconditioner application per cycle.

## PCG versus GMRES

Use PCG only when $A$ is Hermitian positive definite and the preconditioner is
positive definite. Under those assumptions it uses short recurrences and much
less memory than GMRES {cite}`hestenes1952,saad2003`. If the assumptions are
uncertain, FGMRES is safer: it accepts nonsymmetry, indefiniteness, and changing
preconditioners, at the price of orthogonalization and restart storage.

MINRES is often preferable to CG for Hermitian indefinite problems, but SOLVAX
does not currently implement MINRES {cite}`paige1975`. BiCGSTAB uses short
recurrences for nonsymmetric systems, but its convergence can be irregular;
SOLVAX instead provides the more memory-intensive, residual-minimizing FGMRES
family {cite}`vorst1992,saad2003`.

## FGMRES versus GCROT

Use FGMRES for unrelated systems. Use GCROT when solving
$A(\mu_i)x_i=b_i$ across continuation steps, optimization iterations, time
steps, or repeated right-hand sides. Recycling pays when difficult spectral
directions persist between systems. It can hurt when the operator changes
abruptly or when the system is already cheap.

By default SOLVAX retains one normalized cycle correction per restart in a FIFO
recycle space. This is simpler than harmonic-Ritz GCRO-DR and should not be
described as an identical implementation of that algorithm. Pass
`recycle_strategy="harmonic"` for the deflated restart itself: it selects the
harmonic Ritz pairs of smallest magnitude over the space augmented by the
current recycle pair {cite}`parks2006,morgan2002`. Prefer it when a few
outlying eigenvalues, rather than the bulk spectrum, set the iteration count;
prefer the default when the operator changes between solves and the space is
carried mainly as a warm start.

## Aitken versus Anderson

Aitken acceleration stores one previous residual and chooses a safeguarded
scalar relaxation. It is inexpensive and suitable when a single relaxation
parameter captures most of the coupling stiffness. Anderson mixing uses a
history of residuals and solves a small regularized least-squares problem; it
can capture several slow coupling directions at higher storage and dense
history cost {cite}`anderson1965,walker2011`.

## Differentiation strategy

There are two distinct derivatives:

1. **Algorithmic derivative:** differentiate every executed iteration. This is
   useful when the finite iteration is itself the model.
2. **Implicit derivative:** differentiate the converged equation. This is the
   usual choice for equilibrium, steady-state, and linear-response models.

Use {func}`solvax.implicit.linear_solve`,
{func}`solvax.implicit.root_solve`, or
{func}`solvax.pcg.pcg_linear_solve` for the second interpretation. The backward
solve must be at least as accurate as the gradient application requires.

`root_solve` returns the root only, so a solver that stops short still yields a
root and a finite gradient. {func}`solvax.implicit.certified_root` returns a
`RootResult` with the residual `max |f|`, the iterations, `converged` and a
`status` (`ROOT_CONVERGED`, `ROOT_MAX_ITER`, `ROOT_STAGNATED`), and the
derivative of an unconverged root is NaN. Without `solver=` it runs a scalar
Newton iteration under `jit` and `vmap`: inside `bracket=(a, b)` a step that
leaves the sign change is replaced by bisection, otherwise the step is halved
until `|f|` decreases. Inside a bracket bisection also replaces a Newton step
that is not at most half the previous one, so it takes no more steps than
bisection. An explicit `tol` bounds `|f(root)|` and may be traced; it is
required with `solver=`. The built-in default certifies the Newton correction
at the returned root, `|f| <= 100 eps max(1, |x|) |f'|` (a zero or non-finite
`f'` converges only when `f(x) == 0`). Certification is by residual, so a
function with no root can pass where `|f|` underflows (`exp(z)`); a double
root converges to about the square root of the tolerance with an unbounded
slope. The derivative of a complex scalar root is solved as a real 2 x 2
system, so it is right also for a non-holomorphic `f`; the built-in Newton
iteration itself assumes a holomorphic one. `residual` is differentiable.
Arrays only; under `vmap` the batch runs until its slowest member stops.

## Precision and hardware

- `tridiagonal_solve(method="auto")` uses the reproducible Thomas path on CPU
  and the fused JAX/XLA path on accelerators.
- Mixed-precision refinement is valuable only when low-precision factorization
  is materially faster and $\kappa(A)u_{low}<1$.
- Native SuperLU is a host-only escape hatch, not an accelerator solver.
- Larger Krylov restart spaces often reduce iteration counts but increase
  memory, compilation size, and orthogonalization work.
