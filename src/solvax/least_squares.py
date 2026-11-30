"""Matrix-free nonlinear least squares with implicit stationarity derivatives."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax

from solvax.implicit import root_solve
from solvax.pcg import pcg

Array = jax.Array
Residual = Callable[[Array], Array]
Admissible = Callable[[Array], Array]
NormalPreconditioner = Callable[[Array, Array, Array], Array]


@dataclass(frozen=True)
class LeastSquaresConfig:
    """Static controls for :func:`gauss_newton_least_squares`.

    ``linear_rtol`` and ``linear_atol`` define the PCG convergence test.
    Inexact Gauss--Newton steps remain eligible for trust-ratio acceptance by
    default. Set ``require_linear_convergence`` to reject a trial when PCG
    does not meet that test; the existing rejection path then increases the
    Levenberg damping before the next attempt.

    Attributes:
        rtol: relative stationarity tolerance; converged when ``||J.T r|| <=
            max(atol, rtol * max(||J.T r(x0)||, 1))``.
        atol: absolute stationarity tolerance.
        max_steps: maximum number of trial steps (accepted or rejected); fixes the
            history length.
        initial_damping: Levenberg damping of the first step.
        minimum_damping: lower clip of the damping.
        maximum_damping: upper clip of the damping.
        damping_decrease: factor in ``(0, 1)`` applied after an accepted step with
            ``ratio >= good_ratio``.
        damping_increase: factor ``> 1`` applied after a rejected step or one with
            ``ratio < poor_ratio``.
        acceptance_ratio: smallest actual/predicted reduction ratio that accepts a
            trial; in ``[0, poor_ratio)``.
        good_ratio: ratio at or above which the damping decreases.
        poor_ratio: ratio below which the damping increases.
        linear_rtol: PCG relative tolerance of each normal-equation solve.
        linear_atol: PCG absolute tolerance.
        linear_max_steps: PCG iteration limit (at least 1).
        require_linear_convergence: reject trials whose PCG solve did not converge.
    """

    rtol: float = 1.0e-6
    atol: float = 0.0
    max_steps: int = 40
    initial_damping: float = 1.0e-3
    minimum_damping: float = 1.0e-12
    maximum_damping: float = 1.0e12
    damping_decrease: float = 0.25
    damping_increase: float = 4.0
    acceptance_ratio: float = 1.0e-4
    good_ratio: float = 0.75
    poor_ratio: float = 0.25
    linear_rtol: float = 1.0e-3
    linear_atol: float = 0.0
    linear_max_steps: int = 200
    require_linear_convergence: bool = False

    def __post_init__(self) -> None:
        finite = (
            self.rtol,
            self.atol,
            self.initial_damping,
            self.minimum_damping,
            self.maximum_damping,
            self.damping_decrease,
            self.damping_increase,
            self.acceptance_ratio,
            self.good_ratio,
            self.poor_ratio,
            self.linear_rtol,
            self.linear_atol,
        )
        if not all(math.isfinite(value) for value in finite):
            raise ValueError("least-squares controls must be finite")
        if self.rtol < 0.0 or self.atol < 0.0:
            raise ValueError("least-squares tolerances must be nonnegative")
        if self.max_steps < 0 or self.linear_max_steps < 1:
            raise ValueError("least-squares iteration limits are invalid")
        if not (
            0.0
            < self.minimum_damping
            <= self.initial_damping
            <= self.maximum_damping
        ):
            raise ValueError(
                "require 0 < minimum_damping <= initial_damping <= maximum_damping"
            )
        if not 0.0 < self.damping_decrease < 1.0:
            raise ValueError("damping_decrease must lie in (0, 1)")
        if self.damping_increase <= 1.0:
            raise ValueError("damping_increase must be greater than 1")
        if not 0.0 <= self.acceptance_ratio < self.poor_ratio:
            raise ValueError("acceptance_ratio must lie in [0, poor_ratio)")
        if not self.poor_ratio < self.good_ratio < 1.0:
            raise ValueError("require poor_ratio < good_ratio < 1")
        if self.linear_rtol < 0.0 or self.linear_atol < 0.0:
            raise ValueError("linear tolerances must be nonnegative")


class LeastSquaresHistory(NamedTuple):
    """Fixed-shape accepted/rejected trust-region history.

    Arrays of length ``max_steps + 1`` hold the initial value at index 0 and the
    value after step ``k`` at ``k + 1``; arrays of length ``max_steps`` hold the
    attempted step ``k`` at index ``k``. Unattempted entries keep their initial
    fill (the initial value, ``NaN``, ``False`` or ``0``).

    Attributes:
        cost: ``0.5 * ||residual||^2`` at the current iterate, ``(max_steps + 1,)``.
        gradient_norm: ``||J.T residual||`` at the current iterate,
            ``(max_steps + 1,)``.
        damping: Levenberg damping after each step, ``(max_steps + 1,)``.
        ratio: actual over predicted cost reduction of each trial,
            ``(max_steps,)``.
        accepted: whether each trial was accepted, ``(max_steps,)``.
        linear_iterations: PCG iterations of each trial, ``(max_steps,)``.
        linear_converged: whether each PCG solve converged, ``(max_steps,)``.
        linear_relative_residual_norm: PCG relative residual of each trial,
            ``(max_steps,)``.
    """

    cost: Array
    gradient_norm: Array
    damping: Array
    ratio: Array
    accepted: Array
    linear_iterations: Array
    linear_converged: Array
    linear_relative_residual_norm: Array


class LeastSquaresSolution(NamedTuple):
    """Result and diagnostics of a matrix-free least-squares solve.

    ``linear_converged`` is true when every attempted inner solve met its
    configured tolerance. ``linear_relative_residual_norm`` is the value from
    the final attempted inner solve, as reported by PCG from its recursively
    updated residual. Per-step values are retained in ``history``.

    Attributes:
        x: final coordinates.
        residual_norm: ``||r(x)||``.
        cost: ``0.5 * ||r(x)||^2``.
        gradient_norm: ``||J(x).T r(x)||``.
        steps: number of trial steps attempted (``int32``).
        accepted_steps: number of accepted trials.
        rejected_steps: number of rejected trials.
        linear_iterations: total PCG iterations.
        linear_converged: ``True`` if every attempted PCG solve converged.
        linear_relative_residual_norm: PCG relative residual of the last trial
            (``0`` if no step was attempted).
        converged: stationarity test met with finite cost and gradient.
        damping: final Levenberg damping.
        history: per-step :class:`LeastSquaresHistory`.
    """

    x: Array
    residual_norm: Array
    cost: Array
    gradient_norm: Array
    steps: Array
    accepted_steps: Array
    rejected_steps: Array
    linear_iterations: Array
    linear_converged: Array
    linear_relative_residual_norm: Array
    converged: Array
    damping: Array
    history: LeastSquaresHistory


def _dot(left: Array, right: Array) -> Array:
    return jnp.real(jnp.vdot(left, right))


def least_squares_stationarity(residual: Residual, x: Array) -> Array:
    """Return ``J(x).T @ residual(x)`` without materializing ``J``.

    Args:
        residual: residual function ``x -> r(x)``.
        x: point at which to evaluate the gradient.

    Returns:
        The gradient of ``0.5 * ||r(x)||^2`` (one ``vjp``), shaped like ``x``.
    """

    value, pullback = jax.vjp(residual, x)
    return pullback(value)[0]


def gauss_newton_least_squares(
    residual: Residual,
    x0: Array,
    *,
    config: LeastSquaresConfig | None = None,
    precond: NormalPreconditioner | None = None,
    admissible: Admissible | None = None,
) -> LeastSquaresSolution:
    """Minimize a rectangular residual with matrix-free damped Gauss--Newton.

    Every linear step applies ``J`` and ``J.T`` through JAX transforms and
    solves ``(J.T J + damping I) step = -J.T residual`` with PCG. A trust ratio
    accepts or rejects the trial state and adapts the Levenberg damping. The
    routine is compatible with :func:`jax.jit`; its fixed-size history avoids
    host callbacks or dynamic allocation. An inexact PCG direction may be a
    valid Gauss--Newton step and is eligible for acceptance by default. Set
    ``config.require_linear_convergence`` when accepted steps must meet the
    configured inner tolerance.

    This is a primal solver. Use :func:`implicit_least_squares` when derivatives
    of the converged stationary point are required.

    Args:
        residual: residual function mapping one-dimensional ``x`` to a
            one-dimensional residual (any length).
        x0: initial one-dimensional coordinates.
        config: static :class:`LeastSquaresConfig`; defaults to its defaults.
        precond: optional preconditioner ``precond(x, rhs, damping)`` approximating
            ``(J.T J + damping I)^{-1} rhs`` at the current ``x``.
        admissible: optional predicate on a trial ``x``; a ``False`` result rejects
            the trial. Defaults to all entries finite.

    Returns:
        :class:`LeastSquaresSolution` with fixed-shape history.

    Raises:
        ValueError: if ``x0`` or ``residual(x0)`` is not one-dimensional.
    """

    config = LeastSquaresConfig() if config is None else config
    x0 = jnp.asarray(x0)
    if x0.ndim != 1:
        raise ValueError("least-squares coordinates must be a one-dimensional array")
    admissible = (
        (lambda value: jnp.all(jnp.isfinite(value)))
        if admissible is None
        else admissible
    )

    residual0 = jnp.asarray(residual(x0))
    if residual0.ndim != 1:
        raise ValueError("least-squares residual must be a one-dimensional array")
    gradient0 = least_squares_stationarity(residual, x0)
    gradient_norm0 = jnp.linalg.norm(gradient0)
    cost0 = 0.5 * _dot(residual0, residual0)
    scalar_dtype = jnp.real(jnp.zeros((), dtype=x0.dtype)).dtype
    threshold = jnp.maximum(
        jnp.asarray(config.atol, dtype=scalar_dtype),
        jnp.asarray(config.rtol, dtype=scalar_dtype)
        * jnp.maximum(gradient_norm0, jnp.asarray(1.0, dtype=scalar_dtype)),
    )
    converged0 = (
        jnp.isfinite(cost0)
        & jnp.isfinite(gradient_norm0)
        & (gradient_norm0 <= threshold)
    )
    history = LeastSquaresHistory(
        cost=jnp.full((config.max_steps + 1,), cost0),
        gradient_norm=jnp.full((config.max_steps + 1,), gradient_norm0),
        damping=jnp.full(
            (config.max_steps + 1,),
            jnp.asarray(config.initial_damping, dtype=scalar_dtype),
        ),
        ratio=jnp.full((config.max_steps,), jnp.nan, dtype=scalar_dtype),
        accepted=jnp.zeros((config.max_steps,), dtype=bool),
        linear_iterations=jnp.zeros((config.max_steps,), dtype=jnp.int32),
        linear_converged=jnp.zeros((config.max_steps,), dtype=bool),
        linear_relative_residual_norm=jnp.full(
            (config.max_steps,), jnp.nan, dtype=scalar_dtype
        ),
    )
    initial = (
        jnp.int32(0),
        x0,
        residual0,
        cost0,
        gradient_norm0,
        jnp.asarray(config.initial_damping, dtype=scalar_dtype),
        jnp.int32(0),
        jnp.int32(0),
        jnp.int32(0),
        jnp.asarray(True),
        jnp.asarray(0.0, dtype=scalar_dtype),
        converged0,
        history,
    )

    def cond_fun(state):
        step, _, _, _, _, _, _, _, _, _, _, converged, _ = state
        return (step < config.max_steps) & ~converged

    def body_fun(state):
        (
            step,
            x,
            value,
            cost,
            _,
            damping,
            accepted_steps,
            rejected_steps,
            linear_iterations,
            all_linear_converged,
            _,
            _,
            history,
        ) = state
        value, jvp = jax.linearize(residual, x)
        transpose = jax.linear_transpose(jvp, x)
        gradient = transpose(value)[0]

        def normal_matvec(direction):
            return transpose(jvp(direction))[0] + damping * direction

        normal_precond = (
            None
            if precond is None
            else lambda rhs: precond(x, rhs, damping)
        )
        linear = pcg(
            normal_matvec,
            -gradient,
            precond=normal_precond,
            rtol=config.linear_rtol,
            atol=config.linear_atol,
            max_steps=config.linear_max_steps,
        )
        direction = linear.x
        applied = jvp(direction)
        predicted = -_dot(gradient, direction) - 0.5 * _dot(applied, applied)
        trial = x + direction
        trial_value = residual(trial)
        trial_cost = 0.5 * _dot(trial_value, trial_value)
        actual = cost - trial_cost
        safe_predicted = jnp.where(predicted > 0.0, predicted, 1.0)
        ratio = actual / safe_predicted
        finite = (
            jnp.all(jnp.isfinite(direction))
            & jnp.isfinite(trial_cost)
            & jnp.isfinite(ratio)
        )
        accept = (
            finite
            & (predicted > 0.0)
            & (ratio >= config.acceptance_ratio)
            & admissible(trial)
            & (
                linear.converged
                if config.require_linear_convergence
                else jnp.asarray(True)
            )
        )
        x_next = jnp.where(accept, trial, x)
        value_next = jnp.where(accept, trial_value, value)
        cost_next = jnp.where(accept, trial_cost, cost)
        gradient_next = least_squares_stationarity(residual, x_next)
        gradient_norm = jnp.linalg.norm(gradient_next)
        converged = (
            jnp.isfinite(cost_next)
            & jnp.isfinite(gradient_norm)
            & (gradient_norm <= threshold)
        )
        damping_next = jnp.where(
            accept & (ratio >= config.good_ratio),
            damping * config.damping_decrease,
            jnp.where(
                ~accept | (ratio < config.poor_ratio),
                damping * config.damping_increase,
                damping,
            ),
        )
        damping_next = jnp.clip(
            damping_next,
            config.minimum_damping,
            config.maximum_damping,
        )
        next_step = step + 1
        history = LeastSquaresHistory(
            cost=history.cost.at[next_step].set(cost_next),
            gradient_norm=history.gradient_norm.at[next_step].set(gradient_norm),
            damping=history.damping.at[next_step].set(damping_next),
            ratio=history.ratio.at[step].set(ratio),
            accepted=history.accepted.at[step].set(accept),
            linear_iterations=history.linear_iterations.at[step].set(
                linear.iterations
            ),
            linear_converged=history.linear_converged.at[step].set(
                linear.converged
            ),
            linear_relative_residual_norm=(
                history.linear_relative_residual_norm.at[step].set(
                    linear.relative_residual_norm
                )
            ),
        )
        return (
            next_step,
            x_next,
            value_next,
            cost_next,
            gradient_norm,
            damping_next,
            accepted_steps + accept.astype(jnp.int32),
            rejected_steps + (~accept).astype(jnp.int32),
            linear_iterations + linear.iterations,
            all_linear_converged & linear.converged,
            linear.relative_residual_norm,
            converged,
            history,
        )

    (
        steps,
        x,
        value,
        cost,
        gradient_norm,
        damping,
        accepted_steps,
        rejected_steps,
        linear_iterations,
        linear_converged,
        linear_relative_residual_norm,
        converged,
        history,
    ) = lax.while_loop(cond_fun, body_fun, initial)
    return LeastSquaresSolution(
        x=x,
        residual_norm=jnp.linalg.norm(value),
        cost=cost,
        gradient_norm=gradient_norm,
        steps=steps,
        accepted_steps=accepted_steps,
        rejected_steps=rejected_steps,
        linear_iterations=linear_iterations,
        linear_converged=linear_converged,
        linear_relative_residual_norm=linear_relative_residual_norm,
        converged=converged,
        damping=damping,
        history=history,
    )


def implicit_least_squares(
    residual: Residual,
    x0: Array,
    *,
    config: LeastSquaresConfig | None = None,
    precond: NormalPreconditioner | None = None,
    admissible: Admissible | None = None,
    tangent_solve: Callable | None = None,
) -> Array:
    """Solve least-squares stationarity with implicit tangent/adjoint rules.

    Args:
        residual: one-dimensional residual function of one-dimensional ``x``.
        x0: initial coordinates.
        config: controls of the primal :func:`gauss_newton_least_squares` solve;
            defaults to :class:`LeastSquaresConfig()`.
        precond: optional normal-equation preconditioner, as in
            :func:`gauss_newton_least_squares`.
        admissible: optional trial-state predicate, as in
            :func:`gauss_newton_least_squares`.
        tangent_solve: optional linear solver for the stationarity tangent,
            passed to :func:`root_solve`; defaults to its default tangent.

    Returns:
        The stationary point ``x`` (root of ``J.T r``), differentiable with
        respect to parameters closed over by ``residual``. No convergence flag
        is returned; derivatives are computed at whatever point the primal
        solve returns.
    """

    config = LeastSquaresConfig() if config is None else config
    def stationarity(value):
        return least_squares_stationarity(residual, value)

    def solver(_, initial):
        return gauss_newton_least_squares(
            residual,
            initial,
            config=config,
            precond=precond,
            admissible=admissible,
        ).x

    return root_solve(
        stationarity,
        jnp.asarray(x0),
        solver,
        tangent_solve=tangent_solve,
    )


__all__ = [
    "LeastSquaresConfig",
    "LeastSquaresHistory",
    "LeastSquaresSolution",
    "gauss_newton_least_squares",
    "implicit_least_squares",
    "least_squares_stationarity",
]
