# Embedded explicit Runge-Kutta API

`erk_step` advances one explicit Runge-Kutta step of any `ERKPair` and returns
the embedded local-error estimate with the new state. Four tableaux ship:
`RK4_2` (classical RK4 with the explicit-midpoint rule as the embedded
solution, so the estimate costs no extra right-hand-side evaluation),
`BS3_2` (Bogacki-Shampine 3(2), first-same-as-last), `DOPRI5_4`
(Dormand-Prince 5(4), first-same-as-last) and `DOPRI8_7` (Prince-Dormand
8(7), first-same-as-last). `erk_step(..., stages=True)` returns the stage values.
`erk_dense` uses them to evaluate the fifth-order `DOPRI8_7` continuous extension
without extra right-hand-side evaluations. From an exact starting state the local
error at an interior fraction of the step is `O(h^6)`. At the end of the step the
extension reproduces the order-eight Runge-Kutta update to rounding accuracy.

`error_norm` is a weighted RMS norm for pytrees. `step_factor` maps the
current and previous error norms to a step multiplier with a `PIController`
(`k_p = 0` gives an I controller). `erk_integrate` combines them into an
accept/reject loop under `jax.lax.while_loop`. All functions are pure and
trace under `jit` and `scan`, so a caller with its own scan, projection or
diagnostics can use `erk_step` and `step_factor` directly.

For either adaptive loop, a weak initial scalar such as `1.0` takes its
precision from explicit state and first-slope dtypes. For example,
`lambda t, y: -rate * y` with a float32 rate keeps that scalar in
float32. If all state and slope values are weak, the JAX default applies.
Mixed leaves share the real step precision while retaining real or
complex values. Use explicit state and rate dtypes for reproducible runs.

For a terminal loss, use `erk_terminal` with the differentiable parameters
passed explicitly. It replays accepted steps with a fixed time grid in both
forward and reverse mode. The default adaptive loop in `erk_integrate` supports
forward differentiation only.

For reverse derivatives through the step controller, use
`erk_integrate(..., scan=True, max_steps=128)` with a static budget sized
for your problem. The scan differentiates continuous step-size updates
along the selected accept/reject path, including rejected attempts.
At a change of path the result may have a kink. Compare to finite
differences on the same branch. Check that `sol.t` reached the requested
end time before using `sol.y` in a terminal loss. Exhaustion returns the
partial solution. The scan runs its full budget, with inactive steps
after completion. Reverse storage grows with that budget and state size,
even with step checkpointing.

```python
import jax
import jax.numpy as jnp
from solvax import erk_terminal


def loss(rate):
    y = erk_terminal(lambda t, u, p: -p * u + jnp.sin(t), jnp.array([1., 2.]), rate, 0., 1.)
    return y.sum()


sensitivity = jax.grad(loss)(0.7)
```

Use a float32 or float64 state array. Choose `max_steps` to cover both
accepted and rejected attempts. Exhaustion produces NaNs in the state and
derivatives. Larger limits increase replay work even for short trajectories.

```{eval-rst}
.. automodule:: solvax.ode
   :members:
   :member-order: bysource
   :exclude-members: RK4_2, BS3_2, DOPRI5_4, DOPRI8_7, PAIRS
```

## Tableaux

```{eval-rst}
.. autodata:: solvax.ode.RK4_2
.. autodata:: solvax.ode.BS3_2
.. autodata:: solvax.ode.DOPRI5_4
.. autodata:: solvax.ode.DOPRI8_7
.. autodata:: solvax.ode.PAIRS
```
