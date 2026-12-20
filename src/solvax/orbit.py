# Native integrators by eduardolneto, adapted from uwplasma/ESSOS #187, #189 and #191 (MIT).
"""Adaptive and fixed-step Dormand-Prince integration of independent array states.

The embedded estimators, dense saves, event roots and frozen-schedule reverse
pass follow the original ESSOS native solver. No field implementation is needed.
"""

from enum import IntEnum
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax, tree_util

# Some JAX versions omit this helper from the public partial_eval facade.
from jax._src.interpreters import partial_eval
from jax.extend.core import Literal

from .ode import DOPRI5_4, DOPRI8_7

# Runge-Kutta stages and portable driver


class RKStatus(IntEnum):
    SUCCESS = 0
    EVENT = 1
    MAX_STEPS = 2
    MIN_STEP = 3
    NONFINITE = 4
    INVALID_INPUT = 5


class RKStep(NamedTuple):
    y: jax.Array
    error: jax.Array
    stages: jax.Array


class _RKTrial(NamedTuple):
    """Forward-driver stages k=h*f, with the unscaled FSAL value separate."""

    y: jax.Array
    error: jax.Array
    increments: jax.Array
    f1: jax.Array


class RKStats(NamedTuple):
    steps: jax.Array
    accepted: jax.Array
    rejected: jax.Array


class RKSolution(NamedTuple):
    ts: jax.Array
    ys: jax.Array
    t: jax.Array
    y: jax.Array
    status: jax.Array
    event_mask: object
    stats: RKStats
    step_ts: jax.Array
    next_dt: object = None


_C, _A = DOPRI5_4.c[1:], DOPRI5_4.a
# Shampine's estimator as in the original native solver. DOPRI5_4.e
# uses a different embedded solution and changes the accepted schedule.
_ERROR = (
    35 / 384 - 1951 / 21600,
    0.0,
    500 / 1113 - 22642 / 50085,
    125 / 192 - 451 / 720,
    -2187 / 6784 + 12231 / 42400,
    11 / 84 - 649 / 6300,
    -1 / 60,
)
_MID = (
    6025192743 / 30085553152 / 2,
    0.0,
    51252292925 / 65400821598 / 2,
    -2691868925 / 45128329728 / 2,
    187940372067 / 1594534317056 / 2,
    -1776094331 / 19743644256 / 2,
    11237099 / 235043384 / 2,
)

_C8, _A8, _ERROR8, _DENSE8 = DOPRI8_7.c[1:], DOPRI8_7.a, DOPRI8_7.e, DOPRI8_7.dense


def _rk_step(rhs, t, y, h, args, f0, nodes, rows, error_weights):
    # Keep the differentiable numerical map independent of retries/controller
    # state. Zero tableau entries create no dependencies in the accepted map.
    stages = [rhs(t, y, args) if f0 is None else f0]
    for c, weights in zip(nodes, rows, strict=False):
        trial = y + h * sum(a * k for a, k in zip(weights, stages, strict=False) if a != 0)
        stages.append(rhs(t + c * h, trial, args))
    # For both FSAL tableaus the final stage is evaluated at the solution.
    error = h * sum(a * k for a, k in zip(error_weights, stages, strict=False) if a != 0)
    return RKStep(trial, error, jnp.stack(stages))


def rk45_step(rhs, t, y, h, args=None, *, f0=None):
    """One DP5(4) trial step. ``stages`` contains derivatives, not h*f.

    Pass the last derivative of the previous *accepted* step as ``f0`` for
    FSAL reuse. Rejected trials must leave that cached derivative unchanged.
    """
    return _rk_step(rhs, t, y, h, args, f0, _C, _A, _ERROR)


def dopri8_step(rhs, t, y, h, args=None, *, f0=None):
    """One DP8(7) trial step, with the same FSAL contract as rk45_step."""
    return _rk_step(rhs, t, y, h, args, f0, _C8, _A8, _ERROR8)


def _trial_step(rhs, t, y, h, args, f0, nodes, rows, error_weights):
    """The same explicit RK formula, storing increments for the forward driver.

    A static stage loop supports ordinary JAX forward/reverse derivatives.
    Only k is carried; the final FSAL evaluation is outside the loop and is
    kept unscaled, so cache reuse and h=0 derivatives need no division by h.
    Both particle models use this map without a physics-specific branch.
    """
    f0 = rhs(t, y, args) if f0 is None else f0
    n = len(error_weights)
    coefficients = np.zeros((n - 2, n - 1))
    for i, row in enumerate(rows[:-1]):
        coefficients[i, : len(row)] = row
    coefficients = jnp.asarray(coefficients, dtype=y.dtype)
    times = jnp.asarray(nodes[:-1], dtype=y.dtype)
    endpoint_weights = jnp.asarray(rows[-1], dtype=y.dtype)
    bank = jnp.concatenate([(h * f0)[None], jnp.zeros((n - 2,) + y.shape, y.dtype)])

    def stage(i, bank):
        point = y + jnp.tensordot(coefficients[i - 1], bank, axes=1)
        increment = h * rhs(t + times[i - 1] * h, point, args)
        return lax.dynamic_update_index_in_dim(bank, increment, i, axis=0)

    bank = lax.fori_loop(1, n - 1, stage, bank)
    endpoint = y + jnp.tensordot(endpoint_weights, bank, axes=1)
    final = rhs(t + h, endpoint, args)
    error = jnp.tensordot(jnp.asarray(error_weights[:-1], dtype=y.dtype), bank, axes=1)
    if error_weights[-1] != 0:
        error = error + error_weights[-1] * (h * final)
    increments = jnp.concatenate([bank, (h * final)[None]])
    return _RKTrial(endpoint, error, increments, final)


def _trial_unrolled(rhs, t, y, h, args, f0, nodes, rows, weights):
    """Explicit component arithmetic exposes independent operations to XLA."""
    increments = [tuple(h * value for value in f0)]
    for node, row in zip(nodes, rows, strict=False):
        point = tuple(
            value + sum(a * k[i] for a, k in zip(row, increments, strict=False) if a)
            for i, value in enumerate(y)
        )
        final = tuple(rhs(t + node * h, jnp.stack(point), args))
        increments.append(tuple(h * value for value in final))
    error = tuple(
        sum(a * k[i] for a, k in zip(weights, increments, strict=False) if a) for i in range(len(y))
    )
    return _RKTrial(
        jnp.stack(point),
        jnp.stack(error),
        jnp.stack(tuple(jnp.stack(k) for k in increments)),
        jnp.stack(final),
    )


def rk45_interpolate(y0, h, step, fraction):
    """Quartic dense output on an accepted step, for 0 <= fraction <= 1."""
    return _rk45_dense(y0, step.y, h * step.stages, fraction)


def _rk45_dense(y0, y1, k, fraction):
    delta = y1 - y0
    midpoint = jnp.tensordot(jnp.asarray(_MID, dtype=y0.dtype), k, axes=1)
    # Interpolate the endpoints, endpoint derivatives, and Shampine midpoint.
    a = 2 * (k[-1] - k[0]) - 8 * delta + 16 * midpoint
    b = 5 * k[0] - 3 * k[-1] + 14 * delta - 32 * midpoint
    c = k[-1] - 4 * k[0] - 5 * delta + 16 * midpoint
    s = fraction
    value = y0 + s * (k[0] + s * (c + s * (b + s * a)))
    return jnp.where(s == 0, y0, jnp.where(s == 1, y1, value))


def dopri8_interpolate(y0, h, step, fraction):
    """Dopri8 continuous extension on a trial step, for 0 <= fraction <= 1."""
    return _dopri8_dense(y0, step.y, h * step.stages, fraction)


def _dopri8_dense(y0, y1, k, fraction):
    coefficients = jnp.asarray(_DENSE8, dtype=y0.dtype)
    weights = jax.vmap(jnp.polyval, in_axes=(0, None))(coefficients, fraction) * fraction
    value = y0 + jnp.tensordot(weights, k, axes=1)
    return jnp.where(fraction == 0, y0, jnp.where(fraction == 1, y1, value))


def _concrete_check(value, predicate, message):
    if not isinstance(value, jax.core.Tracer) and not predicate(np.asarray(value)):
        raise ValueError(message)


def _prepare_rhs(rhs, t0, y0, args):
    """Separate solve-invariant work from the time/state-dependent RHS.

    Time and the whole state are unknown to this JAX partial evaluation.
    Parameter-only expressions are evaluated once per solve and passed to
    every stage. They remain JAX values with ordinary parameter derivatives;
    nothing is stopped, converted to NumPy, or stored on the field object.
    Both orbit models use the same preparation and the original RHS.

    Keep this use of JAX's partial-evaluation interface isolated here. The
    resulting setup/stage graphs execute ordinary JAX primitives, including
    when enclosed by jit, vmap, JVP or VJP.
    """
    graph = jax.make_jaxpr(lambda t, y: rhs(t, y, args))(t0, y0)
    setup, stage, _, _ = partial_eval.partial_eval_jaxpr_nounits(
        graph, [True, True], instantiate=True
    )
    residuals = jax.core.eval_jaxpr(setup.jaxpr, setup.consts)

    def evaluate(t, y, unused_args):
        return jax.core.eval_jaxpr(stage.jaxpr, stage.consts, *residuals, t, y)[0]

    return evaluate


def _first_hit(hits):
    """Report one event, using leaf order to break simultaneous-event ties."""
    previous = jnp.asarray(False)
    result = []
    for hit in hits:
        result.append(hit & ~previous)
        previous = previous | hit
    return tuple(result)


def solve_rk(
    rhs,
    y0,
    args=None,
    *,
    t0=0.0,
    t1,
    dt0,
    ts=(),
    adaptive=True,
    rtol=1e-9,
    atol=1e-9,
    event=None,
    root_find=True,
    max_steps=1_000_000,
    dtmin=0.0,
    dtmax=np.inf,
    record_steps=False,
    method="dopri5",
    error_norm=None,
    controller="i",
    pcoeff=0.4,
    icoeff=0.3,
    stage_execution="unrolled",
    adjoint="none",
    adjoint_checkpoint_steps=16,
    adjoint_max_accepted_steps=None,
    adjoint_parameter_accumulation="segment",
    reverse_prepare=None,
    _recorder=None,
):
    """Integrate an array state forward in time with bounded adaptive retries.

    ``ts`` is an ordered save grid, independent of the integration steps.
    Unreached saves are filled with infinity. ``t``/``y`` give the last accepted
    state, including a refined event crossing. Level-set events fire on a sign
    change (or an initial zero); boolean events fire when true. Event callables
    have signature ``event(t, y, args)`` and may form a PyTree.
    The earliest event is reported; ties use PyTree leaf order.
    An initial event leaves all sampled saves empty, while returning t0/y0 as
    the terminal state, matching Diffrax's event/save convention.

    By default a scaled RMS embedded error controls adaptive acceptance. Pass
    ``error_norm(y0, y1, embedded_error) -> scalar`` to supply an already scaled
    error (acceptance <= 1).
    It affects acceptance and step selection only; it does not alter RK stages.
    ``controller="i"`` keeps the original integral controller. ``"pi"`` uses
    ``factor = .9 * error**(-(icoeff+pcoeff)/q) * previous_error**(pcoeff/q)``,
    where q is the embedded error order and history changes only on acceptance.
    PI defaults to p=.4, i=.3, with accepted growth bounded to [1, 10] and
    rejected growth to [.2, .9], for comparison with ESSOS's Diffrax PI settings.
    Fixed stepping
    uses ``dt0`` (bounded by dtmax and t1), and still supplies dense output/events.
    ``max_steps`` counts accepted and rejected trials. Failures return a status;
    no inaccurate step is forced through a minimum step-size limit.

    By default memory holds only the save grid and current step. Opt into an
    infinity-padded accepted-time history with ``record_steps=True``; its first
    ``stats.accepted + 1`` entries are valid. This is diagnostic data for future
    accepted-step inspection. ``adjoint="accepted"`` separately enables the
    checkpointed reverse rule in ``solvax.native_ad``. Its accepted times, event
    fractions and controller decisions are frozen; stages and dense output
    retain their physical derivatives.

    Concrete invalid inputs raise ValueError. Invalid dynamic values under JIT
    return INVALID_INPUT. Non-finite states, derivatives or event values are
    rejected, with NONFINITE returned when no smaller trial can proceed.

    ``method`` selects ``"dopri5"`` or ``"dopri8"``. The convenience entry points
    ``solve_rk45`` and ``solve_dopri8`` fix this choice.
    """
    if adjoint not in ("none", "accepted"):
        raise ValueError("adjoint must be 'none' or 'accepted'")
    if adjoint == "accepted":
        options = locals().copy()
        from .native_ad import solve_accepted

        for name in ("rhs", "y0", "args", "adjoint", "_recorder"):
            options.pop(name)
        return solve_accepted(rhs, y0, args, **options)
    if stage_execution not in ("loop", "unrolled"):
        raise ValueError("stage_execution must be 'loop' or 'unrolled'")
    trial_step = _trial_step if stage_execution == "loop" else _trial_unrolled
    if method == "dopri5":
        nodes, rows, weights, dense, error_order = _C, _A, _ERROR, _rk45_dense, 5
    elif method == "dopri8":
        nodes, rows, weights, dense, error_order = _C8, _A8, _ERROR8, _dopri8_dense, 8
    else:
        raise ValueError("method must be 'dopri5' or 'dopri8'")
    if controller not in ("i", "pi"):
        raise ValueError("controller must be 'i' or 'pi'")
    if controller == "pi":
        for value, name, positive in ((pcoeff, "pcoeff", False), (icoeff, "icoeff", True)):
            if jnp.asarray(value).ndim != 0:
                raise ValueError(f"{name} must be scalar")
            _concrete_check(
                value,
                lambda x, positive=positive: np.isfinite(x) & ((x > 0) if positive else (x >= 0)),
                f"{name} must be finite and {'positive' if positive else 'nonnegative'}",
            )

    def interpolate(y, h, trial, fraction):
        return dense(y, trial.y, trial.increments, fraction)

    if (
        isinstance(max_steps, (bool, np.bool_))
        or not isinstance(max_steps, (int, np.integer))
        or max_steps <= 0
    ):
        raise ValueError("max_steps must be a positive integer")
    y0 = jnp.asarray(y0)
    y0 = y0.astype(jnp.result_type(y0, float))
    if y0.ndim != 1 or not y0.size:
        raise ValueError("y0 must be a nonempty one-dimensional array")
    if not jnp.issubdtype(y0.dtype, jnp.floating):
        raise ValueError("y0 must contain real values")
    ts = jnp.asarray(ts, dtype=y0.dtype)
    if ts.ndim != 1:
        raise ValueError("ts must be one-dimensional")
    for value, name in ((t0, "t0"), (t1, "t1"), (dt0, "dt0"), (dtmin, "dtmin"), (dtmax, "dtmax")):
        if jnp.asarray(value).ndim != 0:
            raise ValueError(f"{name} must be scalar")
    for value, name in ((dt0, "dt0"), (dtmax, "dtmax")):
        _concrete_check(value, lambda x: np.all(x > 0), f"{name} must be positive")
    _concrete_check(dt0, np.isfinite, "dt0 must be finite")
    _concrete_check(t0, np.isfinite, "t0 must be finite")
    _concrete_check(t1, np.isfinite, "t1 must be finite")
    _concrete_check(
        dtmin, lambda x: np.isfinite(x) & (x >= 0), "dtmin must be finite and nonnegative"
    )
    _concrete_check(
        rtol, lambda x: np.all(np.isfinite(x) & (x >= 0)), "rtol must be finite and nonnegative"
    )
    _concrete_check(
        atol, lambda x: np.all(np.isfinite(x) & (x > 0)), "atol must be finite and positive"
    )
    _concrete_check(
        jnp.asarray(t1) - t0, lambda x: np.isfinite(x) & (x >= 0), "t1 must be finite and >= t0"
    )
    _concrete_check(
        ts,
        lambda x: np.all(np.isfinite(x)) and np.all(np.diff(x) >= 0),
        "ts must be finite and ordered",
    )
    _concrete_check(jnp.asarray(dtmax) - dtmin, lambda x: x >= 0, "dtmax must be >= dtmin")
    _concrete_check(jnp.asarray(dt0) - dtmin, lambda x: x >= 0, "dt0 must be >= dtmin")
    _concrete_check((ts >= t0) & (ts <= t1), np.all, "ts must lie in [t0, t1]")
    t0, t1, h0 = (jnp.asarray(v, dtype=y0.dtype) for v in (t0, t1, dt0))
    # Comparisons made above may be tracers, so retain runtime validation too.
    # For ordinary Tracing calls these constants are folded out by XLA.
    valid_input = (
        jnp.isfinite(t0)
        & jnp.isfinite(t1)
        & (t1 >= t0)
        & jnp.isfinite(h0)
        & (h0 > 0)
        & jnp.isfinite(dtmin)
        & (dtmin >= 0)
        & (dtmax > 0)
        & (dtmax >= dtmin)
        & (h0 >= dtmin)
        & jnp.all(jnp.isfinite(jnp.asarray(rtol)) & (jnp.asarray(rtol) >= 0))
        & jnp.all(jnp.isfinite(jnp.asarray(atol)) & (jnp.asarray(atol) > 0))
        & jnp.all(jnp.isfinite(ts) & (ts >= t0) & (ts <= t1))
        & jnp.all(jnp.diff(ts) >= 0)
    )
    if controller == "pi":
        valid_input = (
            valid_input & jnp.isfinite(pcoeff) & (pcoeff >= 0) & jnp.isfinite(icoeff) & (icoeff > 0)
        )
    functions, structure = tree_util.tree_flatten(event)

    def events(t, y):
        values = tuple(jnp.asarray(f(t, y, args)) for f in functions)
        if any(
            v.shape != () or (v.dtype != jnp.bool_ and not jnp.issubdtype(v.dtype, jnp.floating))
            for v in values
        ):
            raise ValueError("events must return scalar booleans or floating-point level sets")
        return values

    def finite_events(values):
        return jnp.all(jnp.asarray(tuple(jnp.isfinite(v) for v in values), dtype=bool))

    values0 = events(t0, y0)
    initial_hits = _first_hit(tuple(v if v.dtype == jnp.bool_ else v == 0 for v in values0))
    hit0 = jnp.any(jnp.asarray(initial_hits, dtype=bool))
    status0 = jnp.where(
        valid_input,
        jnp.where(
            jnp.isfinite(y0).all() & finite_events(values0),
            jnp.where(hit0, RKStatus.EVENT, RKStatus.SUCCESS),
            RKStatus.NONFINITE,
        ),
        RKStatus.INVALID_INPUT,
    )
    rhs = _prepare_rhs(rhs, t0, y0, args)
    state = dict(
        t=t0,
        y=y0,
        h=jnp.minimum(h0, dtmax),
        f=rhs(t0, y0, args),
        values=values0,
        hits=initial_hits,
        status=status0,
        ys=jnp.full((len(ts),) + y0.shape, jnp.inf, dtype=y0.dtype),
        saved_ts=jnp.full(ts.shape, jnp.inf, dtype=ts.dtype),
        index=jnp.array(0),
        steps=jnp.array(0),
        accepted=jnp.array(0),
        rejected=jnp.array(0),
        history=jnp.full((max_steps + 1 if record_steps else 0,), jnp.inf, dtype=y0.dtype),
    )
    if adaptive and controller == "pi":
        state["previous_error"] = jnp.ones((), dtype=y0.dtype)
    if record_steps:
        state["history"] = state["history"].at[0].set(t0)

    def save_initial(s):
        if not len(ts):
            return s

        def body(s):
            i = s["index"]
            return dict(
                s, ys=s["ys"].at[i].set(y0), saved_ts=s["saved_ts"].at[i].set(t0), index=i + 1
            )

        return lax.while_loop(
            lambda s: (
                ~hit0 & (s["index"] < len(ts)) & (ts[jnp.minimum(s["index"], len(ts) - 1)] == t0)
            ),
            body,
            s,
        )

    state = save_initial(state)
    initial_saves = state["index"]
    if _recorder is not None:
        state = _recorder.initialize(state)

    def advance(s):
        t, y = s["t"], s["y"]
        remaining = t1 - t
        if adaptive:
            h = jnp.minimum(s["h"], remaining)
            # Snap a roundoff-sized remainder instead of taking a tiny extra step.
            h = jnp.where(
                remaining - h <= 8 * jnp.finfo(y.dtype).eps * jnp.maximum(jnp.abs(t1), jnp.abs(t)),
                remaining,
                h,
            )
            end_t = jnp.where(h == remaining, t1, t + h)
        else:
            # Derive fixed times from the step index: repeatedly adding h0 can
            # leave a tiny remainder even when the interval is exactly N*h0.
            end_t = jnp.minimum(t0 + (s["accepted"] + 1) * jnp.minimum(h0, dtmax), t1)
            h = end_t - t
        trial = trial_step(rhs, t, y, h, args, s["f"], nodes, rows, weights)
        finite = (
            jnp.isfinite(trial.y).all()
            & jnp.isfinite(trial.increments).all()
            & jnp.isfinite(trial.f1).all()
            & jnp.isfinite(trial.error).all()
        )
        if adaptive:
            if error_norm is None:
                scale = jnp.asarray(atol) + jnp.asarray(rtol) * jnp.maximum(
                    jnp.abs(y), jnp.abs(trial.y)
                )
                error = jnp.sqrt(jnp.mean(jnp.square(trial.error / scale)))
            else:
                error = jnp.asarray(error_norm(y, trial.y, trial.error))
                if error.ndim != 0:
                    raise ValueError("error_norm must return a scalar")
            finite = finite & jnp.isfinite(error) & (error >= 0)
        else:
            error = jnp.zeros((), dtype=y.dtype)
        new_values = events(end_t, trial.y)
        finite = finite & finite_events(new_values)
        accept = finite & ((error <= 1) | (not adaptive)) & (end_t > t)
        triggered = tuple(
            (new if old.dtype == jnp.bool_ else ((old > 0) != (new > 0)) | (new == 0)) & accept
            for old, new in zip(s["values"], new_values, strict=False)
        )
        fractions = []
        valid_roots = []
        for f, old, _new, hit in zip(functions, s["values"], new_values, triggered, strict=False):
            if root_find and old.dtype != jnp.bool_:

                def bisect(c, f=f, old=old):
                    lo, hi, iteration, valid = c
                    mid = (lo + hi) / 2
                    value = f(t + mid * h, interpolate(y, h, trial, mid), args)
                    same = (value > 0) == (old > 0)
                    return (
                        jnp.where(same, mid, lo),
                        jnp.where(same, hi, mid),
                        iteration + 1,
                        valid & jnp.isfinite(value),
                    )

                # A while-loop avoids root work on ordinary steps under vmap.
                lo, hi, _, valid_root = lax.while_loop(
                    lambda c, hit=hit: hit & c[3] & (c[2] < 52),
                    bisect,
                    (jnp.zeros_like(t), jnp.ones_like(t), jnp.array(0), jnp.asarray(True)),
                )
                fraction = (lo + hi) / 2
            else:
                fraction = jnp.ones_like(t)
                valid_root = jnp.asarray(True)
            fractions.append(jnp.where(hit, fraction, jnp.inf))
            valid_roots.append(valid_root)
        finite = finite & jnp.all(jnp.asarray(valid_roots, dtype=bool))
        accept = accept & finite
        first = (
            jnp.min(jnp.asarray(fractions)) if fractions else jnp.asarray(jnp.inf, dtype=t.dtype)
        )
        has_event = jnp.isfinite(first) & accept
        fraction = jnp.minimum(first, 1.0)
        stop_t = jnp.where(has_event, t + fraction * h, end_t)
        stop_y = interpolate(y, h, trial, fraction)
        hits = _first_hit(
            tuple(
                hit & accept & (fraction_i == first)
                for hit, fraction_i in zip(triggered, fractions, strict=False)
            )
        )
        if adaptive and controller == "pi":
            # Work in log space so zero errors and clipped factors stay finite.
            safe_error = jnp.maximum(jnp.where(finite, error, 1.0), jnp.finfo(y.dtype).tiny)
            log_factor = (
                jnp.log(0.9)
                - (icoeff + pcoeff) / error_order * jnp.log(safe_error)
                + pcoeff / error_order * jnp.log(s["previous_error"])
            )
            factor = jnp.exp(
                jnp.clip(
                    log_factor,
                    jnp.log(jnp.where(accept, 1.0, 0.2)),
                    jnp.log(jnp.where(accept, 10.0, 0.9)),
                )
            )
            proposed = h * jnp.where(finite, factor, 0.2)
        else:
            # Preserve the original I-controller, including its growth limits.
            factor = jnp.where(
                finite,
                jnp.clip(0.9 * jnp.maximum(error, 1e-16) ** (-1 / error_order), 0.2, 5.0),
                0.2,
            )
            proposed = h * jnp.where(accept, factor, jnp.minimum(factor, 0.9)) if adaptive else h0
        next_h = jnp.clip(proposed, dtmin, dtmax)
        stuck = (end_t <= t) | (~accept & ((h <= dtmin) | (t + next_h <= t)))
        if not adaptive:
            stuck = stuck | ~finite
        status = jnp.where(
            has_event,
            RKStatus.EVENT,
            jnp.where(
                stuck, jnp.where(finite, RKStatus.MIN_STEP, RKStatus.NONFINITE), RKStatus.SUCCESS
            ),
        )
        updated = dict(
            s,
            t=jnp.where(accept, stop_t, t),
            y=jnp.where(accept, stop_y, y),
            h=next_h,
            f=jnp.where(accept, trial.f1, s["f"]),
            values=tuple(
                jnp.where(accept, new, old)
                for old, new in zip(s["values"], new_values, strict=False)
            ),
            hits=hits,
            status=status,
            steps=s["steps"] + 1,
            accepted=s["accepted"] + accept.astype(int),
            rejected=s["rejected"] + (~accept).astype(int),
        )
        if adaptive and controller == "pi":
            # Zero errors use neutral history; rejected trials retain the last
            # accepted error, including after a non-finite trial.
            history_error = jnp.where(error >= jnp.finfo(y.dtype).tiny, safe_error, 1.0)
            updated["previous_error"] = jnp.where(accept, history_error, s["previous_error"])
        if record_steps:
            updated["history"] = lax.cond(
                accept,
                lambda history: history.at[updated["accepted"]].set(stop_t),
                lambda history: history,
                s["history"],
            )
        if len(ts):

            def save(s):
                i = s["index"]
                value = interpolate(y, h, trial, (ts[i] - t) / h)
                return dict(
                    s,
                    ys=s["ys"].at[i].set(value),
                    saved_ts=s["saved_ts"].at[i].set(ts[i]),
                    index=i + 1,
                )

            updated = lax.while_loop(
                lambda s: (
                    accept
                    & (s["index"] < len(ts))
                    & (ts[jnp.minimum(s["index"], len(ts) - 1)] <= stop_t)
                ),
                save,
                updated,
            )
        if _recorder is not None:
            updated = _recorder.record(s, updated, t, y, h, fraction, accept)
        return updated

    state = lax.while_loop(
        lambda s: (s["t"] < t1) & (s["status"] == RKStatus.SUCCESS) & (s["steps"] < max_steps),
        advance,
        state,
    )
    status = jnp.where(
        (state["t"] < t1) & (state["status"] == RKStatus.SUCCESS),
        RKStatus.MAX_STEPS,
        state["status"],
    )
    solution = RKSolution(
        state["saved_ts"],
        state["ys"],
        state["t"],
        state["y"],
        status,
        tree_util.tree_unflatten(structure, state["hits"]),
        RKStats(state["steps"], state["accepted"], state["rejected"]),
        state["history"],
        state["h"],
    )
    return solution if _recorder is None else _recorder.finish(state, solution, initial_saves)


def solve_rk45(rhs, y0, args=None, **kwargs):
    """Dormand--Prince 5(4); see solve_rk for integration options and results."""
    return solve_rk(rhs, y0, args, method="dopri5", **kwargs)


def solve_dopri8(rhs, y0, args=None, **kwargs):
    """Dormand--Prince 8(7); see solve_rk for integration options and results."""
    return solve_rk(rhs, y0, args, method="dopri8", **kwargs)


# GPU field access and JAX compatibility


def _bind_primitive(primitive, values, parameters):
    """Bind an equation using either supported JAX get_bind_params ABI.

    Older JAX returns (subfunctions, keyword_parameters); newer JAX returns
    only keyword_parameters. Keep legacy subfunctions for opaque AD/call
    primitives rather than discarding them while adapting ordinary equations.
    This Python dispatch runs during graph preparation, not each RK stage.
    """
    binding = primitive.get_bind_params(parameters)
    if isinstance(binding, tuple):
        subfunctions, binding = binding
        return primitive.bind(*subfunctions, *values, **binding)
    return primitive.bind(*values, **binding)


def _evaluate_inline(graph, constants, *arguments):
    """Expose jit boundaries without entering custom AD/control-flow calls."""
    environment = dict(zip(graph.constvars, constants, strict=False))
    environment.update(zip(graph.invars, arguments, strict=False))

    def read(var):
        return var.val if isinstance(var, Literal) else environment[var]

    for equation in graph.eqns:
        values = [read(var) for var in equation.invars]
        if equation.primitive.name in ("jit", "pjit"):
            nested = equation.params["jaxpr"]
            result = _evaluate_inline(nested.jaxpr, nested.consts, *values)
        else:
            result = _bind_primitive(equation.primitive, values, equation.params)
            if not equation.primitive.multiple_results:
                result = [result]
        environment.update(zip(equation.outvars, result, strict=False))
    return [read(var) for var in graph.outvars]


# Private Biot-Savart GPU view
