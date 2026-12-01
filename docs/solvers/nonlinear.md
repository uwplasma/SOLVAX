# Globalized nonlinear solves and continuation

`pseudo_transient_continuation` is the nonlinear path for a square residual
$F(x)=0$ when an undamped Newton step is not globally safe. It retains the
matrix-free JVP and FGMRES structure of `newton_krylov`, but solves

$$
\left(\frac{M}{\Delta\tau_k}+J_k\right)\delta_k=-F_k
$$

and adapts the pseudo-time step. For small $\Delta\tau$, the positive metric
$M$ regularizes a difficult or poorly initialized problem. As the true
residual falls, switched evolution relaxation grows $\Delta\tau$ and the
method becomes inexact Newton {cite}`kelley1998`.

## A bounded solve

```python
import jax.numpy as jnp
import solvax as sx

def residual(x):
    return diffusion(x) + x**3 - forcing

config = sx.PseudoTransientConfig(
    initial_dt=1e-2,
    max_dt=1e10,
    rtol=1e-9,
)

solution = sx.pseudo_transient_continuation(
    residual,
    initial,
    mass=lambda x, vector: mass_action(x, vector),
    precond=lambda x, rhs, dt: shifted_preconditioner(x, rhs, dt),
    admissible=lambda x: jnp.all(jnp.isfinite(x)) & (minimum_jacobian(x) > 0),
    config=config,
)
```

`admissible` is a hard predicate. A candidate that violates bounds,
nestedness, a Jacobian floor, or another application invariant is backtracked
and never becomes the iterate. A valid step must also decrease the **true**
nonlinear residual by the configured Armijo fraction. No condition is turned
into a penalty weight.

The result reports accepted and rejected steps, linear failures, nonlinear
residual evaluations, total Krylov work, the final pseudo-time and forcing
term, and fixed-size histories of residual, pseudo-time, forcing, step length,
acceptance, and Krylov iterations. Inspect `converged` and `linear_converged`;
neither is inferred from a stale model residual.

Both the mass action and right preconditioner receive the current nonlinear
state. They may therefore update a matrix-free metric or low-order shifted
factor without global mutable state. The pseudo-time step is also passed to the
preconditioner so its shift matches the Krylov operator.

## Inexact Newton forcing

Each correction uses a safeguarded Eisenstat--Walker tolerance
{cite}`eisenstat1996`:

$$
\eta_{k+1}=\operatorname{clip}\left(
\widehat\eta_{k+1},\eta_{\min},\eta_{\max}\right),\qquad
\widehat\eta_{k+1}=\gamma
\left(\frac{\|F_{k+1}\|}{\|F_k\|}\right)^p,
$$

with the Eisenstat--Walker choice-2 safeguard
$\widehat\eta_{k+1}\leftarrow\max(\widehat\eta_{k+1},\gamma\eta_k^p)$
when $\gamma\eta_k^p>0.1$.
The term is then kept above $\tfrac12\tau/\|F_{k+1}\|$, where $\tau$ is the
outer residual tolerance (Kelley's rule, as in `nsolgm.m` and
SIAMFANLEquations.jl), so the last inner solve asks for no more than the outer
stop needs. `eta_min` defaults to zero; a positive value adds a fixed floor,
which makes the tail linear near the root.

Early linear systems are not solved to the final nonlinear tolerance. The
history records the forcing term and Krylov iterations, while
`residual_evaluations` makes the nonlinear work explicit. On the pinned
32-variable nonsymmetric test, adaptive forcing reaches the same root with
1170 Krylov iterations versus 1352 for a fixed `1e-6` inner tolerance.

## Adaptive residual homotopy

`adaptive_continuation` follows roots of `residual(x, alpha)` with host-side
stage orchestration and JIT-able pseudo-transient stages:

```python
branch = sx.adaptive_continuation(
    lambda x, alpha: low_residual(x)
    + alpha * (strong_residual(x) - low_residual(x)),
    low_order_root,
    continuation_config=sx.ContinuationConfig(initial_step=0.1),
    accept_stage=validation_gate,
)
```

Fast stages grow the parameter step; nonlinear failure or a validation-gate
rejection leaves `(x, alpha)` unchanged and shrinks it. Every attempt is a
`ContinuationStep` containing the old/new parameter, acceptance, nonlinear and
linear work, residual evaluations, final residual, and minimum pseudo-time. If the step crosses
`min_step`, the driver returns an unconverged result rather than changing
solver families or silently accepting a branch jump.

`target` may lie on either side of `alpha0`; step-size controls are positive
magnitudes, while each recorded `ContinuationStep.step_size` carries the
signed direction of travel.

This orchestration is deliberately host-side because `accept_stage` may read a
separate de-aliased certificate or other application diagnostics. The stage
solve itself remains compatible with `jax.jit`. SOLVAX keeps the continuation
parameter dynamic inside one compiled stage executable, so changing `alpha`
does not force one compilation per attempt. Applications whose approximate
inverse changes along the branch can supply `parameterized_precond(state,
rhs, dtau, alpha)`; it is mutually exclusive with the parameter-independent
`precond` argument.

## Folds and pseudo-arclength

Near a fold, parameter continuation can become singular. The bordered helper
augments the physical residual with

$$
\langle t_x,x-x_{\mathrm{pred}}\rangle
+t_\alpha(\alpha-\alpha_{\mathrm{pred}})=0.
$$

`pseudo_arclength_residual` exposes this square residual for any nonlinear
solver. `pseudo_arclength_corrector` applies the pseudo-transient solver when
the chosen tangent orientation gives a stable pseudo-time evolution. Tangent
sign is mathematically arbitrary but matters to that evolution; reverse it if
the bordered Jacobian has negative-real modes. Applications may pass bordered
`mass`, `precond`, `inner_product`, and `norm` callables directly; these act on
the complete `(x, alpha)` state, so a Schur or block elimination can reuse the
application's physical preconditioner. The corrector's constraint is
$\operatorname{Re}\langle(t_x,t_\alpha),(x-x_{\mathrm{pred}},\alpha-\alpha_{\mathrm{pred}})\rangle=0$
in that `inner_product`, the metric of the bordered GMRES solve. Repeated correctors compile the bordered
solve once and pass the tangent and predictor dynamically. If a bordered
preconditioner depends on that branch data, use
`parameterized_precond(state, rhs, dtau, tangent, predictor)` instead of
capturing it in a newly created `precond` closure; the two preconditioner forms
are mutually exclusive.

## Selection boundary

| Situation | Use |
|---|---|
| good initial guess, safe full steps | `newton_krylov` |
| difficult initial guess, hard physical bounds | `pseudo_transient_continuation` |
| known family of roots | `adaptive_continuation` |
| fold or branch singularity | pseudo-arclength bordered corrector |
| derivatives of the converged selected root | `root_solve` with a tangent solver |

Pseudo-transient iteration is a primal globalization method. Differentiate the
converged equation implicitly; do not reverse-differentiate the accept/reject
history.

## Rectangular nonlinear least squares

Use `gauss_newton_least_squares` when the residual has more equations than
unknowns and the target is a stationary point of

$$
\frac{1}{2}\lVert r(x)\rVert^2, \qquad J(x)^T r(x)=0.
$$

```python
config = sx.LeastSquaresConfig(max_steps=20, rtol=1e-8)
solution = sx.gauss_newton_least_squares(
    residual,
    initial,
    config=config,
    admissible=physical_gate,
    precond=normal_preconditioner,
)
```

The solver forms neither `J` nor `J.T J`. JVP and VJP actions define the normal
operator used by PCG; Levenberg damping and trust-ratio acceptance globalize
the step. By default, an inexact PCG direction may still be accepted when its
measured trust ratio is good. Inspect both `converged` and `linear_converged`,
the final `linear_relative_residual_norm`, and the corresponding fixed-shape
history. These are PCG-reported values from its recursively updated residual,
not a fresh application of the normal operator. Set
`require_linear_convergence=True` when every accepted nonlinear step must meet
the configured `linear_rtol`/`linear_atol` test; an incomplete inner solve is
then rejected and increases the Levenberg damping through the usual
trust-region policy. `linear_converged=True` is vacuous when the initial point
is already stationary; in that case `linear_relative_residual_norm=0` and no
per-step history entry is populated.

`implicit_least_squares` differentiates the converged stationarity equation,
not the iteration history. Its linearization includes the residual-weighted
second-derivative term, so it remains exact when the optimum has nonzero
residual. Use it for outer optimization and verify the resulting tangent or
adjoint against an independently reconverged finite difference.
