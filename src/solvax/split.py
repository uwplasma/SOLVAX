# Native integrators by eduardolneto, adapted from uwplasma/ESSOS #187, #189 and #191 (MIT).
"""Adaptive two-clock splitting for array states.

An independently controlled native RK orbit solve precedes each Milstein
collision map. Brownian rejection memory preserves every sampled interval.
Use ``adjoint="accepted"`` for checkpointed replay in ``solvax.native_ad``.
"""

from enum import IntEnum
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax, tree_util

from .moments import CollisionJet as CollisionJet
from .moments import MomentDefect as MomentDefect
from .moments import interval_from_budget as interval_from_budget
from .moments import moment_defect as moment_defect
from .moments import moment_step_limit as moment_step_limit
from .orbit import RKStatus, _concrete_check, _prepare_rhs, solve_rk

# Collision error


class CollisionErrorModel(NamedTuple):
    abs_drift: jax.Array
    parallel: jax.Array
    drift: jax.Array  # .5 |Q Q'| (GC), or .5 |K K'| (particle)
    diffusion: jax.Array  # (D_parallel')**2
    pitch_drift: jax.Array  # .5 |xi| nu**2; zero for particle control
    pitch_diffusion: jax.Array  # .5 sqrt((1-xi**2) nu) nu; zero for particle
    tolerance: jax.Array
    speed_noise_index: jax.Array  # -2 for GC (including spatial noise), 2 for particle


def _ratio(numerator, denominator):
    safe = jnp.where(denominator > 0, denominator, 1.0)
    return jnp.where(denominator > 0, numerator / safe, jnp.where(numerator == 0, 0.0, jnp.inf))


def collision_error_estimates(model, h, dw):
    """Evaluate both normalized estimates without another coefficient/RHS call."""
    eps_v = model.tolerance * (
        model.abs_drift * h + jnp.sqrt(jnp.maximum(2 * model.parallel * h, 0.0))
    )
    drift = jnp.maximum(
        _ratio(model.drift * h * h, eps_v), model.pitch_drift * h * h / model.tolerance
    )
    diffusion = jnp.maximum(
        _ratio(
            model.diffusion * jnp.abs(dw[model.speed_noise_index]) ** 3,
            6 * eps_v * jnp.sqrt(jnp.maximum(model.parallel, 0.0)),
        ),
        model.pitch_diffusion * h * (jnp.abs(dw[-1]) + jnp.sqrt(h / 3)) / model.tolerance,
    )
    return drift, diffusion


def collision_error_passes(model, h, dw, *, target=1.0):
    """Check the same four bounds without forming normalized error ratios.

    Coefficients and tolerance are finite/nonnegative, with positive tolerance,
    as supplied by the physical collision maps. Zero numerators and zero speed
    diffusion retain the estimator's 0/0 -> 0 convention. The actual trial still
    computes its normalized errors and independently checks finiteness.
    """
    tolerance = target * model.tolerance
    speed_scale = tolerance * (
        model.abs_drift * h + jnp.sqrt(jnp.maximum(2 * model.parallel * h, 0.0))
    )
    return (
        (model.drift * h * h <= speed_scale)
        & (
            model.diffusion * jnp.abs(dw[model.speed_noise_index]) ** 3
            <= 6 * speed_scale * jnp.sqrt(jnp.maximum(model.parallel, 0.0))
        )
        & (model.pitch_drift * h * h <= tolerance)
        & (model.pitch_diffusion * h * (jnp.abs(dw[-1]) + jnp.sqrt(h / 3)) <= tolerance)
    )


class CollisionStep(NamedTuple):
    y: jax.Array
    drift_error: jax.Array  # dimensionless, acceptable if <= 1
    diffusion_error: jax.Array
    error_model: CollisionErrorModel | None = None


class BrownianMemory(NamedTuple):
    """Stack of unconsumed intervals: the next interval is at size-1."""

    ends: jax.Array
    increments: jax.Array
    size: jax.Array
    key: jax.Array
    peak: jax.Array
    t: jax.Array


def brownian_memory(key, noise_dim, *, capacity=64, dtype=jnp.float64, t0=0.0):
    if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity < 1:
        raise ValueError("Brownian capacity must be a positive integer")
    if isinstance(noise_dim, bool) or not isinstance(noise_dim, int) or noise_dim < 1:
        raise ValueError("noise_dim must be a positive integer")
    return BrownianMemory(
        jnp.zeros(capacity, dtype),
        jnp.zeros((capacity, noise_dim), dtype),
        jnp.array(0),
        key,
        jnp.array(0),
        jnp.asarray(t0, dtype),
    )


def brownian_propose(memory, h, *, t_end=None):
    """Return (memory, h, dW, overflow) without consuming the proposed interval.

    A retry keeps its parent increment. A shorter request replaces it by
    conditional left/right increments (paper Eqs. 83--84). Growth stops at the
    next stored endpoint, so no sampled future value is discarded or skipped.
    Only ``brownian_accept`` consumes an interval. Capacity overflow is reported
    without replacing or discarding any stored increment. Absolute endpoints
    keep roundoff in repeated duration subtraction from stranding an increment.
    ``t_end`` optionally supplies the exact requested endpoint (e.g. a save).
    """
    requested_end = memory.t + h if t_end is None else t_end
    # Creating a parent and splitting a retained parent are exclusive. Share
    # their original-key draw so vmap need not evaluate two normal generators.
    key, draw = jax.random.split(memory.key)
    normal = jax.random.normal(draw, memory.increments.shape[1:], dtype=memory.increments.dtype)

    def new(m):
        dw = jnp.sqrt(requested_end - m.t) * normal
        return BrownianMemory(
            m.ends.at[0].set(requested_end),
            m.increments.at[0].set(dw),
            jnp.array(1),
            key,
            jnp.maximum(m.peak, 1),
            m.t,
        )

    m = lax.cond(memory.size == 0, new, lambda m: m, memory)
    top = m.size - 1
    parent_end, parent = m.ends[top], m.increments[top]
    duration = parent_end - m.t
    end = jnp.minimum(requested_end, parent_end)
    h = end - m.t
    split = end < parent_end
    overflow = split & (m.size == len(m.ends))

    def bridge(m):
        alpha = h / duration
        left = alpha * parent + jnp.sqrt(h * (1 - alpha)) * normal
        # Parent = left + right, including across repeated nested rejections.
        return BrownianMemory(
            m.ends.at[top + 1].set(end),
            m.increments.at[top].set(parent - left).at[top + 1].set(left),
            m.size + 1,
            key,
            jnp.maximum(m.peak, m.size + 1),
            m.t,
        )

    m = lax.cond(split & ~overflow, bridge, lambda m: m, m)
    return m, h, m.increments[m.size - 1], overflow


def brownian_accept(memory):
    return memory._replace(size=memory.size - 1, t=memory.ends[memory.size - 1])


def brownian_sample(memory, end, *, normal=None):
    """Sample W(end)-W(memory.t), retaining every sampled future point.

    Unlike ``brownian_propose``, this can span several stored intervals. New
    points inside a stored interval use the conditional law in Eqs. 83--84;
    points beyond the last sample extend it by an independent increment.
    The descending endpoint/interval representation is shared with the stack
    driver. Overflow leaves the memory and random key unchanged.
    An explicit standard ``normal`` can be supplied by a caller that owns the
    random-key advancement; otherwise a new key is split only for insertion.
    """
    if normal is not None:
        normal = jnp.asarray(normal, dtype=memory.increments.dtype)
        if normal.shape != memory.increments.shape[1:]:
            raise ValueError("normal must match the Wiener increment shape")
    m = memory
    indices = jnp.arange(len(m.ends))
    active = indices < m.size
    matches = active & (m.ends == end)
    known = jnp.any(matches) | (end == m.t)
    overflow = ~known & (m.size == len(m.ends))

    def insert(m):
        # k=-1 extends the furthest endpoint; otherwise split interval k.
        k = jnp.sum(active & (m.ends > end)) - 1
        extending = k < 0
        start = jnp.where(
            extending,
            jnp.where(m.size > 0, m.ends[0], m.t),
            jnp.where(k + 1 < m.size, m.ends[jnp.minimum(k + 1, len(m.ends) - 1)], m.t),
        )
        stop = m.ends[jnp.maximum(k, 0)]
        duration = jnp.where(extending, end - start, stop - start)
        fraction = jnp.where(extending, 1.0, (end - start) / jnp.where(duration > 0, duration, 1.0))
        if normal is None:
            key, draw = jax.random.split(m.key)
            z = jax.random.normal(draw, m.increments.shape[1:], dtype=m.increments.dtype)
        else:
            key, z = m.key, normal
        parent = m.increments[jnp.maximum(k, 0)]
        left = jnp.where(
            extending,
            jnp.sqrt(jnp.maximum(end - start, 0.0)) * z,
            fraction * parent + jnp.sqrt(jnp.maximum((end - start) * (1 - fraction), 0.0)) * z,
        )
        at = k + 1
        old_indices = jnp.clip(indices - (indices > at), 0, len(m.ends) - 1)
        ends, increments = m.ends[old_indices], m.increments[old_indices]
        ends = ends.at[at].set(end)
        increments = increments.at[at].set(left)
        increments = lax.cond(
            extending, lambda a: a, lambda a: a.at[k].set(parent - left), increments
        )
        return BrownianMemory(
            ends, increments, m.size + 1, key, jnp.maximum(m.peak, m.size + 1), m.t
        )

    m = lax.cond(~known & ~overflow, insert, lambda m: m, m)
    value = jnp.sum(
        jnp.where(((indices < m.size) & (m.ends <= end))[:, None], m.increments, 0.0), axis=0
    )
    return m, value, overflow


def brownian_consume(memory, end):
    """Consume through an endpoint previously inserted by brownian_sample."""
    keep = (jnp.arange(len(memory.ends)) < memory.size) & (memory.ends > end)
    return memory._replace(size=jnp.sum(keep), t=end)


def paper_collision_step_size(
    memory,
    h,
    dw,
    drift_error,
    diffusion_error,
    accepted,
    *,
    dtmin,
    dtmax,
    barrier,
    wiener_norm=None,
):
    """Paper section 5.3, Eqs. 78--82, with retained Wiener look-ahead.

    Probe cumulative Wiener values at successive thirds, stopping at the
    first threshold crossing. ``wiener_norm`` projects onto the noise components
    present in the error estimate; its default is the Euclidean vector norm.
    For the particle estimate (Eq. 62), only the parallel increment is relevant.
    All probes, including the first failing one, remain in Brownian memory.
    The first third is retried if no candidate passes; actual error estimates
    still decide acceptance. dtmax and the next output/final time cap probes.
    """
    drift_dominated = drift_error >= diffusion_error
    base = jnp.where(
        drift_dominated, jnp.minimum(1.5, 0.9 * jnp.maximum(drift_error, 1e-30) ** (-0.5)) * h, h
    )
    limit = jnp.minimum(dtmax, barrier - memory.t)
    unit = jnp.minimum(jnp.maximum(base / 3, dtmin), limit)
    norm = jnp.linalg.norm if wiener_norm is None else wiener_norm
    amplitude = norm(dw)
    optimum = 0.9 * jnp.maximum(diffusion_error, 1e-30) ** (-1 / 3) * amplitude
    lmax = jnp.where(
        drift_dominated, 3, jnp.where(~accepted, 2, jnp.where(amplitude < 2 * jnp.sqrt(h), 4, 6))
    )

    def probe(carry):
        m, n, chosen, running, overflow = carry
        length = jnp.minimum(n * unit, limit)
        end = jnp.minimum(m.t + length, barrier)
        m, candidate, full = brownian_sample(m, end)
        passes = norm(candidate) < optimum
        chosen = jnp.where((n == 1) | passes, end - m.t, chosen)
        return m, n + 1, chosen, passes & ~full & (length < limit), overflow | full

    def stochastic(_):
        m, _, chosen, _, overflow = lax.while_loop(
            lambda c: (c[1] <= lmax) & c[3],
            probe,
            (memory, jnp.array(1), unit, jnp.array(True), jnp.array(False)),
        )
        return m, chosen, overflow

    # A zero realized diffusion estimate leaves Eq. (80)'s threshold undefined
    # when the controlled increment is also zero. Use the drift proposal as a
    # fallback; zero realized error does not imply zero diffusion coefficients.
    # The next actual trial must still satisfy both error limits.
    return lax.cond(
        diffusion_error > 0,
        stochastic,
        lambda _: (memory, jnp.minimum(jnp.maximum(base, dtmin), limit), jnp.array(False)),
        None,
    )


# Collision controller


def _fit_error_step(model, bound, minimum, normal_magnitude, target):
    """Largest bracketed step for frozen coefficients and fixed |dW|/sqrt(h).

    Eight bisections avoid assuming a common error power for speed and pitch.
    This is a cheap prediction: the next actual Brownian sample is checked
    separately. A sub-grid positive fallback still goes through real acceptance.
    """
    # At fixed |dW|/sqrt(h), cancel the common sqrt(h) in the speed
    # numerators/denominator and compare cross-products. These are exactly the
    # same four error inequalities, including 0/0 -> 0 in vacuum, without
    # repeated divisions, noise indexing, or coefficient square roots.
    parallel = jnp.sqrt(jnp.maximum(model.parallel, 0.0))
    thermal_noise = jnp.sqrt(jnp.maximum(2 * model.parallel, 0.0))
    speed_noise = model.diffusion * jnp.abs(normal_magnitude[model.speed_noise_index]) ** 3
    pitch_noise = model.pitch_diffusion * (jnp.abs(normal_magnitude[-1]) + 1 / jnp.sqrt(3.0))
    tolerance = target * model.tolerance

    def passes(h):
        root_h = jnp.sqrt(h)
        scale = tolerance * (model.abs_drift * root_h + thermal_noise)
        return (
            (model.drift * h * root_h <= scale)
            & (speed_noise * h <= 6 * parallel * scale)
            & (model.pitch_drift * h * h <= tolerance)
            & (pitch_noise * h * root_h <= tolerance)
        )

    def bisect(_):
        def one(_, bracket):
            lo, hi = bracket
            middle = (lo + hi) / 2
            passed = passes(middle)
            return jnp.where(passed, middle, lo), jnp.where(passed, hi, middle)

        lo, hi = lax.fori_loop(0, 8, one, (minimum, bound))
        return jnp.where(lo > 0, lo, hi / 2)

    return lax.cond(passes(bound), lambda _: bound, bisect, None)


def candidate_collision_step_size(
    memory, h, error_model, accepted, *, dtmin, dtmax, barrier, target=0.9
):
    """Predict, probe and backtrack using both frozen normalized error estimates.

    Accepted trials can grow by at most two; rejected trials shrink by at least
    20%, subject to dtmin and save/final boundaries. The initial predictor uses
    unit Gaussian magnitudes. A failed probe refits using its realized Gaussian
    magnitudes and a smaller upper bound. At most four Wiener points are probed.
    If the budget is exhausted, the last sampled step is returned for the real
    acceptance test; no inaccurate step is forced through.
    """
    limit = jnp.minimum(dtmax, barrier - memory.t)
    bound = jnp.minimum(jnp.maximum(jnp.where(accepted, 2.0, 0.8) * h, dtmin), limit)
    minimum = jnp.minimum(dtmin, bound)
    unit_noise = jnp.ones(memory.increments.shape[1:], dtype=memory.increments.dtype)
    proposal = _fit_error_step(error_model, bound, minimum, unit_noise, target)

    def stochastic(_):
        def probe(carry):
            m, wanted, last, count, running, overflow = carry
            end = jnp.minimum(m.t + wanted, barrier)
            length = end - m.t
            m, dw, full = brownian_sample(m, end)
            passed = collision_error_passes(error_model, length, dw, target=target)
            retry = ~passed & ~full & (length > minimum) & (count < 3)

            def refit(_):
                smaller = jnp.maximum(0.8 * length, minimum)
                normal = jnp.abs(dw) / jnp.sqrt(length)
                return _fit_error_step(error_model, smaller, minimum, normal, target)

            next_h = lax.cond(retry, refit, lambda _: length, None)
            return m, next_h, length, count + 1, retry, overflow | full

        m, _, last, _, _, overflow = lax.while_loop(
            lambda c: c[4],
            probe,
            (memory, proposal, proposal, jnp.array(0), jnp.array(True), jnp.array(False)),
        )
        return m, last, overflow

    has_noise_error = (error_model.diffusion > 0) | (error_model.pitch_diffusion > 0)
    return lax.cond(
        has_noise_error, stochastic, lambda _: (memory, proposal, jnp.array(False)), None
    )


class SplitStatus(IntEnum):
    SUCCESS = 0
    EVENT = 1
    MAX_STEPS = 2
    MIN_STEP = 3
    NONFINITE = 4
    INVALID_INPUT = 5
    BROWNIAN_CAPACITY = 6


class SplitStats(NamedTuple):
    steps: jax.Array
    accepted: jax.Array
    rejected: jax.Array
    orbit_steps: jax.Array
    orbit_rejected: jax.Array
    peak_pending: jax.Array
    max_accepted_error: jax.Array
    combined_rejected: jax.Array = 0
    max_accepted_combined_error: jax.Array = 0.0
    collision_updates: jax.Array = 0
    accepted_orbit_steps: jax.Array | None = None
    max_orbit_steps_per_collision: jax.Array | None = None


class SplitSolution(NamedTuple):
    ts: jax.Array
    ys: jax.Array
    t: jax.Array
    y: jax.Array
    status: jax.Array
    stats: SplitStats
    step_ts: jax.Array


def solve_split(
    rhs,
    collision,
    y0,
    args=None,
    *,
    t0=0.0,
    t1,
    dt0,
    ts,
    key,
    noise_dim,
    adaptive=True,
    dtmin=0.0,
    dtmax=jnp.inf,
    method="dopri8",
    orbit_dt0=None,
    orbit_adaptive=True,
    orbit_stage_execution="loop",
    reuse_orbit_step=True,
    collision_controller="conservative",
    collision_wiener_norm=None,
    rtol=1e-09,
    atol=1e-09,
    error_norm=None,
    controller="i",
    pcoeff=0.4,
    icoeff=0.3,
    event=None,
    max_steps=100000,
    max_orbit_steps=10000,
    max_pending=64,
    record_steps=False,
    step_limit=None,
    align_orbit=False,
    event_dtmax=None,
    combined_error_norm=None,
    shared_clock=False,
    reuse_combined_orbit=True,
    combined_controller="rms",
    _orbit_rhs_prepared=False,
    adjoint="none",
    adjoint_checkpoint_steps=16,
    adjoint_orbit_checkpoint_steps=16,
    adjoint_max_accepted_steps=None,
    adjoint_max_orbit_steps=None,
    _record_ad=False,
    _collision_state_indices=None,
    reverse_prepare=None,
    _recorder=None,
):
    """Orbit advancement followed by an endpoint collision kick.

    ``collision(t, y, h, dW, args)`` returns ``CollisionStep`` with normalized
    drift/diffusion estimates. Rejected trials repeat from the last accepted
    state and retain all Brownian samples. The conservative controller uses
    factors 0.9*min(E_drift**(-1/2), E_diff**(-2/3)), capped at 1.5.
    ``collision_controller="moments"`` requires a predictor in ``step_limit``,
    for example one built with ``moment_step_limit``. It bounds proposals
    before sampling, aligns nearby RK endpoints when reusing adaptive steps,
    and retains the realized drift and diffusion acceptance checks.
    ``collision_controller="paper"`` selects section 5.3's Wiener look-ahead
    (Eqs. 78--82), retaining every sampled candidate including failed probes.
    ``collision_controller="candidate"`` predicts both errors using frozen
    local coefficients, then probes/backtracks on retained Wiener candidates.
    It requires ``CollisionStep.error_model`` and still checks actual errors
    for acceptance. The native collision kernels supply this metadata without
    extra runtime coefficient evaluations.
    ``collision_wiener_norm`` selects the Wiener components that enter the
    collision error estimate; by default it is the Euclidean norm of all noise.

    ``dt0``/``dtmax`` control collision/splitting intervals; ``orbit_dt0`` and
    rtol/atol control the independent RK solve within each interval. Collision
    estimates do not bound operator-splitting error: refine dtmax to check it.
    Saves are exact split boundaries, so changing ts can change the trajectory.
    No ODE dense interpolation is applied to a stochastic trajectory.
    ``reuse_orbit_step`` carries the next adaptive RK step-size guess across
    kicks and retries. Every solve recomputes its initial derivative; no FSAL
    derivative or PI error history is carried across a collision.
    ``orbit_stage_execution`` selects the RK loop or unrolled execution layout;
    it does not change the orbit formula or the collision sampling.

    ``combined_error_norm(coarse, fine)`` optionally compares one full split step
    with two Brownian-coupled half steps and accepts the fine result only when
    this scalar estimate and all three collision estimates are <=1. Midpoints
    remain in Brownian memory on rejection; growth cannot skip stored endpoints.
    This experimental mode requires conservative adaptive collisions and no
    events/step limits. Its H**(3/2) step-size predictor is a heuristic, not an
    ensemble-error bound. ``accepted`` counts outer intervals; ``collision_updates``
    counts the two accepted half kicks. Recorded step_ts includes both half ends.
    Work counters include the full comparison trajectory and rejected trials.
    ``reuse_combined_orbit`` shares the initial half-orbit between the coarse and
    fine paths. The coarse orbit then continues without the midpoint kick; the
    fine path continues after it. The coarse collision still spans the full
    interval. RK tolerances and retained Brownian samples are unchanged. False
    retains the original independent full-orbit comparison for verification.
    ``combined_controller="rms"`` predicts the next interval from an exponential
    average of squared defects divided by (h/dt0)**3, including rejected trials.
    The averaging weight is 1/4 and the normalized RMS target is .55. Save times
    and retained endpoints can truncate h without shrinking the intended proposal.
    Every actual trial still requires the same realized defect and collision
    estimates <=1; this predictor is not a certified conditional RMS error bound.
    ``combined_controller="i"`` retains the original single-defect I proposal.

    ``shared_clock=True`` is an experimental policy comparison: one accepted RK
    step per collision update, with both error estimates constraining the common
    interval. Rejected orbit trials retain their Wiener endpoints. It requires
    adaptive conservative collisions/orbits, reused RK proposals and no events,
    step limits or combined control. This uses native formulas, not ASCOT's solver.

    Events are scalar booleans or positive-inside level sets (or their PyTrees).
    Orbit crossings are root-found before a kick. A kick crossing stops at its
    endpoint; Brownian crossings are not root-found by ODE interpolation.
    Optional ``step_limit(t, y, args)`` supplies a positive interval ceiling
    from the current accepted state. Optional ``event_dtmax`` retries a detected
    kick crossing until its interval is this small, retaining Brownian samples.
    The two controls support boundary-resolution diagnostics; they do not detect
    every crossing followed by a return, or certify an exact first-passage time.
    Neither is enabled by default. Step limits also subdivide fixed grids while
    retaining their original grid anchors. They must not depend on fresh noise.
    Stopped/failed outputs hold the last finite state; always inspect status.
    Work and Brownian memory are bounded. No inaccurate step is forced through
    dtmin or a memory limit."""
    if adjoint not in ("none", "accepted"):
        raise ValueError("adjoint must be 'none' or 'accepted'")
    if adjoint == "accepted" or _record_ad:
        options = locals().copy()
        from .native_ad import _SplitRecorder, solve_accepted_split

        for name in ("rhs", "collision", "y0", "args", "adjoint", "_record_ad", "_recorder"):
            options.pop(name)
        if adjoint == "accepted":
            return solve_accepted_split(rhs, collision, y0, args, **options)
        _recorder = _SplitRecorder.from_options(jnp.asarray(y0), options)
    if _recorder is not None and combined_error_norm is not None:
        raise ValueError(
            "accepted AD records the production moment controller; "
            "experimental step doubling is unsupported"
        )
    combined = combined_error_norm is not None
    if combined_controller not in ("i", "rms"):
        raise ValueError("combined_controller must be 'i' or 'rms'")
    rms = combined and combined_controller == "rms"
    if collision_controller == "moments":
        if not adaptive or not callable(step_limit):
            raise ValueError("moments requires adaptive steps and a callable step_limit predictor")
        align_orbit = orbit_adaptive and reuse_orbit_step
    if align_orbit and (
        not adaptive or not orbit_adaptive or not reuse_orbit_step or shared_clock or combined
    ):
        raise ValueError(
            "orbit endpoint alignment requires separate adaptive clocks and orbit-step reuse"
        )
    if shared_clock and (
        combined
        or not adaptive
        or not orbit_adaptive
        or not reuse_orbit_step
        or collision_controller != "conservative"
        or tree_util.tree_leaves(event)
        or step_limit is not None
        or event_dtmax is not None
    ):
        raise ValueError(
            "shared_clock requires adaptive conservative collisions/orbits "
            "with reused steps, without combined control, events or step limits"
        )
    if combined and (
        not adaptive
        or collision_controller != "conservative"
        or tree_util.tree_leaves(event)
        or step_limit is not None
        or event_dtmax is not None
    ):
        raise ValueError(
            "combined control requires adaptive conservative collisions "
            "without events or step limits"
        )
    if combined and not callable(combined_error_norm):
        raise ValueError("combined_error_norm must be callable")
    for name, value in (("max_steps", max_steps), ("max_orbit_steps", max_orbit_steps)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if orbit_stage_execution not in ("loop", "unrolled"):
        raise ValueError("orbit_stage_execution must be 'loop' or 'unrolled'")
    if collision_controller not in ("moments", "conservative", "paper", "candidate"):
        raise ValueError(
            "collision_controller must be 'moments', 'conservative', 'paper' or 'candidate'"
        )
    candidate = adaptive and collision_controller == "candidate"
    lookahead = adaptive and collision_controller in ("paper", "candidate")
    y0 = jnp.asarray(y0, dtype=jnp.result_type(y0, float))
    ts = jnp.asarray(ts, dtype=y0.dtype)
    if y0.ndim != 1 or y0.size == 0 or (not jnp.issubdtype(y0.dtype, jnp.floating)):
        raise ValueError("y0 must be a nonempty real vector")
    if ts.ndim != 1:
        raise ValueError("ts must be one-dimensional")
    orbit_dt0 = dt0 if orbit_dt0 is None else orbit_dt0
    for name, value in (
        ("t0", t0),
        ("t1", t1),
        ("dt0", dt0),
        ("dtmin", dtmin),
        ("dtmax", dtmax),
        ("orbit_dt0", orbit_dt0),
    ):
        if jnp.ndim(value) != 0:
            raise ValueError(f"{name} must be scalar")
    t0, t1, dt0, dtmin, dtmax, orbit_dt0 = (
        jnp.asarray(x, dtype=y0.dtype) for x in (t0, t1, dt0, dtmin, dtmax, orbit_dt0)
    )
    orbit_rhs = rhs if _orbit_rhs_prepared else _prepare_rhs(rhs, t0, y0, args)
    if event_dtmax is not None:
        if event is None or jnp.ndim(event_dtmax) != 0:
            raise ValueError("event_dtmax requires an event and a scalar interval")
        event_dtmax = jnp.asarray(event_dtmax, dtype=y0.dtype)
    valid = (
        jnp.isfinite(t0)
        & jnp.isfinite(t1)
        & (t1 >= t0)
        & jnp.isfinite(dt0)
        & (dt0 > 0)
        & jnp.isfinite(dtmin)
        & (dtmin >= 0)
        & (dt0 >= dtmin)
        & (dtmax > 0)
        & (dtmax >= dtmin)
        & jnp.isfinite(orbit_dt0)
        & (orbit_dt0 > 0)
        & jnp.all(jnp.isfinite(ts) & (ts >= t0) & (ts <= t1))
        & jnp.all(jnp.diff(ts) >= 0)
    )
    if event_dtmax is not None:
        valid &= jnp.isfinite(event_dtmax) & (event_dtmax > 0) & (event_dtmax >= dtmin)
    _concrete_check(valid, np.all, "invalid split times or step limits")
    empty_model = None
    if candidate:
        schema = jax.eval_shape(collision, t0, y0, dt0, jnp.zeros((noise_dim,), y0.dtype), args)
        if not isinstance(schema.error_model, CollisionErrorModel):
            raise ValueError("candidate controller requires CollisionStep.error_model")
        if any(x.shape != () for x in tree_util.tree_leaves(schema.error_model)):
            raise ValueError("collision error model coefficients must be scalars")
        empty_model = tree_util.tree_map(lambda x: jnp.zeros(x.shape, x.dtype), schema.error_model)
        empty_model = empty_model._replace(tolerance=jnp.ones_like(empty_model.tolerance))
    functions = tree_util.tree_leaves(event)

    def values(t, y):
        out = tuple(jnp.asarray(f(t, y, args)) for f in functions)
        if any(
            x.shape != () or (x.dtype != jnp.bool_ and (not jnp.issubdtype(x.dtype, jnp.floating)))
            for x in out
        ):
            raise ValueError("events must return scalar booleans or floating level sets")
        return out

    def stopped(v):
        return jnp.any(jnp.asarray([x if x.dtype == jnp.bool_ else x <= 0 for x in v], dtype=bool))

    def finite_values(v):
        return jnp.all(jnp.asarray([jnp.isfinite(x) for x in v], dtype=bool))

    v0 = values(t0, y0)
    initial_status = jnp.where(
        ~valid,
        SplitStatus.INVALID_INPUT,
        jnp.where(
            ~jnp.isfinite(y0).all() | ~finite_values(v0),
            SplitStatus.NONFINITE,
            jnp.where(stopped(v0), SplitStatus.EVENT, SplitStatus.SUCCESS),
        ),
    )
    memory = brownian_memory(key, noise_dim, capacity=max_pending, dtype=y0.dtype, t0=t0)
    s = dict(
        t=t0,
        y=y0,
        h=jnp.minimum(dt0, dtmax),
        orbit_h=orbit_dt0,
        status=initial_status,
        memory=memory,
        index=jnp.array(0),
        ys=jnp.broadcast_to(y0, (len(ts), y0.size)),
        steps=jnp.array(0),
        accepted=jnp.array(0),
        rejected=jnp.array(0),
        orbit_steps=jnp.array(0),
        orbit_rejected=jnp.array(0),
        max_error=jnp.zeros((), y0.dtype),
        history=jnp.full(
            ((2 if combined else 1) * max_steps + 1 if record_steps else 0,),
            jnp.inf,
            dtype=y0.dtype,
        ),
    )
    if combined:
        s.update(
            combined_rejected=jnp.array(0),
            combined_error=jnp.zeros((), y0.dtype),
            accepted_orbit_steps=jnp.array(0),
            max_orbit_steps_per_collision=jnp.array(0),
        )
    else:
        s.update(accepted_orbit_steps=jnp.array(0), max_orbit_steps_per_collision=jnp.array(0))
    if rms:
        s.update(combined_rate=jnp.zeros((), y0.dtype), combined_rate_ready=jnp.array(False))
    if record_steps:
        s["history"] = s["history"].at[0].set(t0)
    if not adaptive:
        s["grid_index"] = jnp.array(0)
    if event_dtmax is not None:
        s["event_h"] = jnp.asarray(jnp.inf, dtype=y0.dtype)

    def save(s):
        if not len(ts):
            return s

        def one(s):
            return dict(s, ys=s["ys"].at[s["index"]].set(s["y"]), index=s["index"] + 1)

        return lax.while_loop(
            lambda s: (s["index"] < len(ts)) & (ts[jnp.minimum(s["index"], len(ts) - 1)] <= s["t"]),
            one,
            s,
        )

    s = save(s)
    initial_saves = s["index"]
    if _recorder is not None:
        s = _recorder.initialize(s)

    def integrate(t, y, end, guess):
        if _recorder is not None:
            from .native_ad import _OrbitRecorder
        result = solve_rk(
            orbit_rhs,
            y,
            args,
            t0=t,
            t1=end,
            dt0=jnp.minimum(guess, end - t),
            ts=jnp.empty((0,), y0.dtype),
            method=method,
            adaptive=orbit_adaptive,
            rtol=rtol,
            atol=atol,
            stage_execution=orbit_stage_execution,
            error_norm=error_norm,
            controller=controller,
            pcoeff=pcoeff,
            icoeff=icoeff,
            event=event,
            root_find=True,
            max_steps=1 if shared_clock else max_orbit_steps,
            _recorder=None
            if _recorder is None
            else _OrbitRecorder(max_orbit_steps, adjoint_orbit_checkpoint_steps, schedule=True),
        )
        return result

    def kick(t, y, h, dw):
        result = collision(t, y, h, dw, args)
        if result.y.shape != y0.shape:
            raise ValueError("collision must preserve the state shape")
        if jnp.ndim(result.drift_error) or jnp.ndim(result.diffusion_error):
            raise ValueError("collision errors must be scalars")
        return result if candidate else result._replace(error_model=None)

    def valid_trial(trial):
        errors = jnp.asarray([trial.drift_error, trial.diffusion_error])
        return jnp.isfinite(trial.y).all() & jnp.isfinite(errors).all() & jnp.all(errors >= 0)

    def advance_with_limit(s, limit):
        physical_barrier = (
            t1
            if not len(ts)
            else jnp.where(s["index"] < len(ts), ts[jnp.minimum(s["index"], len(ts) - 1)], t1)
        )
        barrier = physical_barrier
        if step_limit is not None:
            barrier = jnp.minimum(barrier, s["t"] + limit)
        if event_dtmax is not None:
            barrier = jnp.minimum(barrier, s["t"] + s["event_h"])
        if adaptive:
            proposal = (
                jnp.minimum(s["h"], jnp.maximum(s["orbit_h"], dtmin)) if shared_clock else s["h"]
            )
            wanted_end = jnp.minimum(s["t"] + proposal, barrier)
        else:
            grid_end = t0 + (s["grid_index"] + 1) * jnp.minimum(dt0, dtmax)
            close = jnp.abs(grid_end - barrier) <= 8 * jnp.finfo(y0.dtype).eps * jnp.maximum(
                jnp.abs(grid_end), jnp.abs(barrier)
            )
            grid_end = jnp.where(close, barrier, grid_end)
            wanted_end = jnp.minimum(grid_end, barrier)
        if align_orbit:
            length = wanted_end - s["t"]
            guess = s["orbit_h"]
            near = (
                jnp.isfinite(guess)
                & (guess > 0)
                & (wanted_end < physical_barrier)
                & (guess >= 0.9 * length)
                & (guess < length * (1 - 1e-12))
            )
            wanted_end = jnp.where(near, s["t"] + guess, wanted_end)
        if combined or shared_clock:
            # Do not create a roundoff-sized remainder before a known endpoint.
            # Snapping occurs before sampling; no Wiener point is discarded.
            rounding = 8 * jnp.finfo(y0.dtype).eps * jnp.maximum(jnp.abs(barrier), jnp.abs(s["t"]))
            wanted_end = jnp.where(
                (wanted_end > s["t"]) & (barrier - wanted_end <= rounding), barrier, wanted_end
            )
            parent = s["memory"].ends[jnp.maximum(s["memory"].size - 1, 0)]
            wanted_end = jnp.where(
                (s["memory"].size > 0)
                & (parent >= wanted_end)
                & (parent <= barrier)
                & (parent - wanted_end <= rounding),
                parent,
                wanted_end,
            )
        if lookahead:
            m, dw, overflow = brownian_sample(s["memory"], wanted_end)
            end, h = (wanted_end, wanted_end - s["t"])
        else:
            m, h, dw, overflow = brownian_propose(
                s["memory"], wanted_end - s["t"], t_end=wanted_end
            )
            end = m.ends[m.size - 1]
        usable = ~overflow & (h > 0) & (end > s["t"])

        def attempt(_):
            guess = (
                h
                if shared_clock
                else s["orbit_h"]
                if reuse_orbit_step and orbit_adaptive
                else orbit_dt0
            )
            if combined and reuse_combined_orbit:
                half_end = s["t"] + h / 2
                shared_first = integrate(s["t"], s["y"], half_end, guess)
                tail = lax.cond(
                    shared_first.status == RKStatus.SUCCESS,
                    lambda _: integrate(
                        half_end,
                        shared_first.y,
                        end,
                        shared_first.next_dt if reuse_orbit_step and orbit_adaptive else orbit_dt0,
                    ),
                    lambda _: shared_first._replace(
                        stats=type(shared_first.stats)(
                            *(jnp.zeros_like(v) for v in shared_first.stats)
                        )
                    ),
                    None,
                )
                orbit = tail._replace(
                    stats=type(tail.stats)(
                        *(a + b for a, b in zip(shared_first.stats, tail.stats, strict=False))
                    )
                )
            else:
                result = integrate(s["t"], s["y"], end, guess)
                orbit, schedule = result if _recorder is not None else (result, None)
            trial = lax.cond(
                orbit.status == RKStatus.SUCCESS,
                lambda _: kick(end, orbit.y, h, dw),
                lambda _: CollisionStep(
                    orbit.y, jnp.zeros((), y0.dtype), jnp.zeros((), y0.dtype), empty_model
                ),
                None,
            )
            memory, combined_error = m, jnp.zeros((), y0.dtype)
            if combined:
                middle = s["t"] + h / 2
                splittable = (middle > s["t"]) & (middle < end)
                memory, _, left, full = lax.cond(
                    splittable,
                    lambda m: brownian_propose(m, middle - s["t"], t_end=middle),
                    lambda m: (m, jnp.zeros_like(h), jnp.zeros_like(dw), jnp.array(False)),
                    m,
                )

                def refine(_):
                    first = (
                        shared_first
                        if reuse_combined_orbit
                        else integrate(s["t"], s["y"], middle, guess)
                    )
                    a = kick(middle, first.y, middle - s["t"], left)
                    second = integrate(
                        middle,
                        a.y,
                        end,
                        first.next_dt if reuse_orbit_step and orbit_adaptive else orbit_dt0,
                    )
                    b = kick(end, second.y, end - middle, dw - left)
                    estimate = jnp.asarray(combined_error_norm(trial.y, b.y), dtype=y0.dtype)
                    if estimate.ndim != 0:
                        raise ValueError("combined error norm must return a scalar")
                    status = jnp.where(
                        first.status != RKStatus.SUCCESS,
                        first.status,
                        jnp.where(~jnp.isfinite(a.y).all(), RKStatus.NONFINITE, second.status),
                    )
                    stats = type(orbit.stats)(
                        *(
                            x + z if reuse_combined_orbit else x + y + z
                            for x, y, z in zip(orbit.stats, first.stats, second.stats, strict=False)
                        )
                    )
                    refined = b._replace(
                        y=jnp.where(
                            valid_trial(a) & valid_trial(b), b.y, jnp.full_like(b.y, jnp.nan)
                        ),
                        drift_error=jnp.maximum(
                            trial.drift_error, jnp.maximum(a.drift_error, b.drift_error)
                        ),
                        diffusion_error=jnp.maximum(
                            trial.diffusion_error, jnp.maximum(a.diffusion_error, b.diffusion_error)
                        ),
                    )
                    return (
                        second._replace(status=status, stats=stats),
                        refined,
                        estimate,
                        (first.stats.accepted + second.stats.accepted).astype(s["accepted"].dtype),
                        jnp.maximum(first.stats.accepted, second.stats.accepted).astype(
                            s["accepted"].dtype
                        ),
                    )

                orbit, trial, combined_error, path_steps, path_max = lax.cond(
                    splittable & ~full & (orbit.status == RKStatus.SUCCESS) & valid_trial(trial),
                    refine,
                    lambda _: (
                        orbit,
                        trial,
                        combined_error,
                        jnp.zeros_like(s["accepted"]),
                        jnp.zeros_like(s["accepted"]),
                    ),
                    None,
                )
            v = values(end, trial.y)
            finite = valid_trial(trial) & finite_values(v)
            finite &= jnp.isfinite(combined_error) & (combined_error >= 0)
            error = jnp.maximum(trial.drift_error, trial.diffusion_error)
            accepted = (
                (orbit.status == RKStatus.SUCCESS)
                & finite
                & ((jnp.maximum(error, combined_error) <= 1) | (not adaptive))
            )
            if combined:
                accepted &= splittable & ~full
            refine_event = jnp.array(False)
            if event_dtmax is not None:
                refine_event = (
                    accepted & stopped(v) & (h > event_dtmax * (1 + 8 * jnp.finfo(y0.dtype).eps))
                )
                accepted &= ~refine_event
            orbit_retry = (
                (orbit.status == RKStatus.MAX_STEPS)
                & (orbit.stats.accepted == 0)
                & (orbit.stats.rejected == 1)
                if shared_clock
                else jnp.array(False)
            )
            orbit_status = jnp.where(orbit_retry, RKStatus.SUCCESS, orbit.status)
            rejected = (orbit_status == RKStatus.SUCCESS) & finite & ~accepted
            orbit_event = orbit.status == RKStatus.EVENT
            status = jnp.where(
                orbit_status != RKStatus.SUCCESS,
                orbit_status,
                jnp.where(
                    ~finite,
                    SplitStatus.NONFINITE,
                    jnp.where(
                        accepted & stopped(v),
                        SplitStatus.EVENT,
                        jnp.where(
                            rejected & (h <= dtmin), SplitStatus.MIN_STEP, SplitStatus.SUCCESS
                        ),
                    ),
                ),
            )
            if combined:
                status = jnp.where(
                    full,
                    SplitStatus.BROWNIAN_CAPACITY,
                    jnp.where(~splittable, SplitStatus.MIN_STEP, status),
                )
            if rms:
                observe = (h > dt0 * 1e-6) & (combined_error > 1e-8) & jnp.isfinite(combined_error)
                observation = combined_error**2 / jnp.maximum((h / dt0) ** 3, 1e-30)
                rate = jnp.where(
                    observe,
                    jnp.where(
                        s["combined_rate_ready"],
                        0.75 * s["combined_rate"] + 0.25 * observation,
                        observation,
                    ),
                    s["combined_rate"],
                )
                ready = s["combined_rate_ready"] | observe
                proposal = dt0 * (0.55**2 / jnp.maximum(rate, 1e-30)) ** (1 / 3)
                collision = (
                    0.9
                    * h
                    * jnp.minimum(
                        jnp.maximum(trial.drift_error, 1e-30) ** (-0.5),
                        jnp.maximum(trial.diffusion_error, 1e-30) ** (-2 / 3),
                    )
                )
                proposal = jnp.minimum(proposal, collision)
                ceiling = jnp.where(
                    accepted & (h < s["h"]), 1.5 * s["h"], jnp.where(accepted, 1.5, 0.9) * h
                )
                next_h = jnp.clip(
                    proposal, jnp.maximum(dtmin, 0.1 * h), jnp.minimum(dtmax, ceiling)
                )
            elif adaptive and (not lookahead):
                factor = 0.9 * jnp.minimum(
                    jnp.maximum(trial.drift_error, 1e-30) ** (-0.5),
                    jnp.maximum(trial.diffusion_error, 1e-30) ** (-2 / 3),
                )
                if combined:
                    factor = jnp.minimum(
                        factor, 0.9 * jnp.maximum(combined_error, 1e-30) ** (-2 / 3)
                    )
                factor = jnp.clip(factor, 0.1, jnp.where(accepted, 1.5, 0.9))
                next_h = jnp.clip(h * factor, dtmin, dtmax)
            else:
                next_h = jnp.minimum(dt0, dtmax)
            if shared_clock:
                next_h = jnp.clip(jnp.minimum(next_h, orbit.next_dt), dtmin, dtmax)
            state = dict(
                s,
                t=jnp.where(orbit_event, orbit.t, jnp.where(accepted, end, s["t"])),
                y=jnp.where(orbit_event, orbit.y, jnp.where(accepted, trial.y, s["y"])),
                h=next_h,
                status=status,
                steps=s["steps"] + 1,
                accepted=s["accepted"] + accepted.astype(s["accepted"].dtype),
                rejected=s["rejected"] + rejected.astype(s["rejected"].dtype),
                orbit_steps=s["orbit_steps"] + orbit.stats.steps,
                orbit_rejected=s["orbit_rejected"] + orbit.stats.rejected,
                memory=lax.cond(
                    accepted,
                    (lambda m: brownian_consume(m, end))
                    if lookahead or combined
                    else brownian_accept,
                    lambda m: m,
                    memory,
                ),
                max_error=jnp.maximum(s["max_error"], jnp.where(accepted, error, 0.0)),
            )
            if rms:
                state.update(combined_rate=rate, combined_rate_ready=ready)
            if combined:
                state.update(
                    combined_rejected=s["combined_rejected"]
                    + (rejected & (combined_error > 1)).astype(s["rejected"].dtype),
                    combined_error=jnp.maximum(
                        s["combined_error"], jnp.where(accepted, combined_error, 0.0)
                    ),
                    accepted_orbit_steps=s["accepted_orbit_steps"]
                    + jnp.where(accepted, path_steps, 0),
                    max_orbit_steps_per_collision=jnp.maximum(
                        s["max_orbit_steps_per_collision"], jnp.where(accepted, path_max, 0)
                    ),
                )
            else:
                path_steps = jnp.where(accepted, orbit.stats.accepted, 0).astype(
                    s["accepted"].dtype
                )
                state.update(
                    accepted_orbit_steps=s["accepted_orbit_steps"] + path_steps,
                    max_orbit_steps_per_collision=jnp.maximum(
                        s["max_orbit_steps_per_collision"], path_steps
                    ),
                )
            if event_dtmax is not None:
                state["event_h"] = jnp.where(refine_event, jnp.maximum(dtmin, 0.5 * h), jnp.inf)
                state["h"] = jnp.where(refine_event, state["event_h"], state["h"])
            if reuse_orbit_step and orbit_adaptive:
                state["orbit_h"] = orbit.next_dt
            if not adaptive:
                state["grid_index"] = s["grid_index"] + (accepted & (end == grid_end)).astype(
                    s["grid_index"].dtype
                )
            if record_steps:
                if combined:
                    state["history"] = lax.cond(
                        accepted,
                        lambda a: (
                            a.at[2 * state["accepted"] - 1]
                            .set(middle)
                            .at[2 * state["accepted"]]
                            .set(end)
                        ),
                        lambda a: a,
                        state["history"],
                    )
                else:
                    state["history"] = lax.cond(
                        accepted,
                        lambda history: history.at[state["accepted"]].set(end),
                        lambda history: history,
                        state["history"],
                    )
            state = save(state)
            if _recorder is not None:
                state = _recorder.record(s, state, accepted, orbit_event, orbit, schedule, dw)
            if lookahead:

                def choose(state):
                    barrier = (
                        t1
                        if not len(ts)
                        else jnp.where(
                            state["index"] < len(ts),
                            ts[jnp.minimum(state["index"], len(ts) - 1)],
                            t1,
                        )
                    )
                    if candidate:
                        memory, next_h, overflow = candidate_collision_step_size(
                            state["memory"],
                            h,
                            trial.error_model,
                            accepted,
                            dtmin=dtmin,
                            dtmax=dtmax,
                            barrier=barrier,
                        )
                    else:
                        memory, next_h, overflow = paper_collision_step_size(
                            state["memory"],
                            h,
                            dw,
                            trial.drift_error,
                            trial.diffusion_error,
                            accepted,
                            dtmin=dtmin,
                            dtmax=dtmax,
                            barrier=barrier,
                            wiener_norm=collision_wiener_norm,
                        )
                    return dict(
                        state,
                        memory=memory,
                        h=next_h,
                        status=jnp.where(overflow, SplitStatus.BROWNIAN_CAPACITY, state["status"]),
                    )

                state = lax.cond(
                    (state["status"] == SplitStatus.SUCCESS) & (state["t"] < t1) & ~refine_event,
                    choose,
                    lambda state: state,
                    state,
                )
            return state

        return lax.cond(
            usable,
            attempt,
            lambda _: dict(
                s,
                memory=m,
                status=jnp.where(overflow, SplitStatus.BROWNIAN_CAPACITY, SplitStatus.MIN_STEP),
            ),
            None,
        )

    def advance(s):
        if step_limit is None:
            return advance_with_limit(s, None)
        limit = jnp.asarray(step_limit(s["t"], s["y"], args), dtype=y0.dtype)
        if limit.ndim != 0:
            raise ValueError("step_limit must return a scalar interval")
        return lax.cond(
            (limit > 0) & ~jnp.isnan(limit),
            lambda _: advance_with_limit(s, limit),
            lambda _: dict(s, status=jnp.asarray(SplitStatus.INVALID_INPUT)),
            None,
        )

    s = lax.while_loop(
        lambda s: (s["status"] == SplitStatus.SUCCESS) & (s["t"] < t1) & (s["steps"] < max_steps),
        advance,
        s,
    )
    status = jnp.where(
        (s["status"] == SplitStatus.SUCCESS) & (s["t"] < t1), SplitStatus.MAX_STEPS, s["status"]
    )
    ys = jnp.where((jnp.arange(len(ts)) >= s["index"])[:, None], s["y"], s["ys"])
    solution = SplitSolution(
        ts,
        ys,
        s["t"],
        s["y"],
        status,
        SplitStats(
            s["steps"],
            s["accepted"],
            s["rejected"],
            s["orbit_steps"],
            s["orbit_rejected"],
            s["memory"].peak,
            s["max_error"],
            s.get("combined_rejected", 0),
            s.get("combined_error", 0.0),
            (2 if combined else 1) * s["accepted"],
            s.get("accepted_orbit_steps"),
            s.get("max_orbit_steps_per_collision"),
        ),
        s["history"],
    )
    return solution if _recorder is None else _recorder.finish(s, solution, initial_saves)


def solve_rate_limited(
    rhs, increment, initial, key, times, *, dtmin, step_limit, rtol, atol, max_steps, noise_dim
):
    """Single-clock DOPRI5 and a random increment after acceptance (ESSOS #426).

    Each requested save bounds a step. The stochastic path uses the accepted
    index and changes with the grid. For retained increments use solve_split.
    Returns saved states, terminal time, terminal state and a failure flag.
    """
    from . import ode

    def interval(start, stop):
        def running(state):
            t, _, _, attempts, _, failed = state
            return (t < stop) & (attempts < max_steps) & ~failed

        def trial(state):
            t, y, proposed, attempts, accepted, _ = state
            h = jnp.minimum(jnp.minimum(proposed, step_limit(y)), stop - t)
            end = jnp.where(h == stop - t, stop, t + h)
            orbit, err, _ = ode.erk_step(rhs, t, y, h, ode.DOPRI5_4, unroll=False)
            error = ode.error_norm(err, y, orbit, rtol, atol)
            take = (error <= 1) | (h <= dtmin)
            next_h = jnp.maximum(
                dtmin, h * ode.step_factor(ode.PIController(k_i=1.0, k_p=0.0), error, 1.0, 4)
            )

            def collide():
                noise = jax.random.normal(
                    jax.random.fold_in(key, accepted), (noise_dim,), dtype=y.dtype
                )
                return orbit + increment(end, orbit, h, jnp.sqrt(h) * noise)

            new = lax.cond(take, collide, lambda: y)
            bad = (
                ~jnp.isfinite(error) | ~jnp.isfinite(next_h) | ~jnp.isfinite(new).all() | ~(end > t)
            )
            return jnp.where(take, end, t), new, next_h, attempts + 1, accepted + take, bad

        state = lax.while_loop(running, trial, start)
        return state, jnp.where((state[0] == stop) & ~state[-1], state[1], jnp.nan)

    start = (
        times[0],
        initial,
        jnp.asarray(dtmin, dtype=times.dtype),
        0,
        0,
        ~jnp.isfinite(initial).all(),
    )
    (t, y, _, _, _, failed), saves = lax.scan(interval, start, times[1:])
    return jnp.vstack([initial, saves]), t, y, failed | (t < times[-1])
