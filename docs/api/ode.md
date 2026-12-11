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
