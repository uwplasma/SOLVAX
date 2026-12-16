"""Embedded explicit Runge-Kutta steps and a PI step-size controller.

All functions are pure and traceable, so they compose with ``jax.lax.scan`` and
``jax.lax.while_loop``. States are JAX arrays or pytrees of arrays.

An ``ERKPair`` stores the Butcher tableau of a propagated solution of order
``order`` and the weights ``e = b - b_hat`` of an embedded solution of order
``embedded_order``; ``h * sum_i e_i k_i`` estimates the local error of the
embedded solution. References: Hairer, Norsett, Wanner, *Solving ODEs I*, II.4;
Soderlind, *Digital filters in adaptive time-stepping*, ACM TOMS 29 (2003).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp


class ERKPair(NamedTuple):
    """Explicit Runge-Kutta tableau with an embedded error estimator.

    Attributes:
        a: Strictly lower-triangular Butcher coefficients, rows for stages 2..s; row ``i``
            holds the weights of stages ``1..i``.
        b: Weights of the propagated solution, one per stage.
        e: Error weights ``b - b_hat``; ``h * sum_i e_i k_i`` is the local-error estimate.
        c: Stage nodes (fractions of the step), one per stage, ``c[0] = 0``.
        order: Order of the propagated solution.
        embedded_order: Order of the embedded solution; sets the controller exponent.
        fsal: True when the last stage is ``f(t + h, y_new)`` and is reused as the next
            step's first stage.
        dense: Dense-output polynomials for ``erk_dense``, or None: one row per stage of
            coefficients, highest power first, of ``p_i(s)`` with ``s`` the fraction of the step.
    """

    a: tuple[tuple[float, ...], ...]  # strictly lower triangular rows 1..s-1
    b: tuple[float, ...]
    e: tuple[float, ...]  # b - b_hat
    c: tuple[float, ...]
    order: int
    embedded_order: int
    fsal: bool  # last stage equals f(y_new): it is the next step's first stage
    dense: tuple[tuple[float, ...], ...] | None = None


#: Classical RK4; the embedded solution is the explicit midpoint rule (stage 2),
#: so the estimate costs no extra right-hand-side evaluation.
RK4_2 = ERKPair(
    a=((1 / 2,), (0.0, 1 / 2), (0.0, 0.0, 1.0)),
    b=(1 / 6, 1 / 3, 1 / 3, 1 / 6),
    e=(1 / 6, 1 / 3 - 1.0, 1 / 3, 1 / 6),
    c=(0.0, 1 / 2, 1 / 2, 1.0),
    order=4,
    embedded_order=2,
    fsal=False,
)

#: Bogacki-Shampine 3(2), FSAL: three evaluations per accepted step.
BS3_2 = ERKPair(
    a=((1 / 2,), (0.0, 3 / 4), (2 / 9, 1 / 3, 4 / 9)),
    b=(2 / 9, 1 / 3, 4 / 9, 0.0),
    e=(2 / 9 - 7 / 24, 1 / 3 - 1 / 4, 4 / 9 - 1 / 3, -1 / 8),
    c=(0.0, 1 / 2, 3 / 4, 1.0),
    order=3,
    embedded_order=2,
    fsal=True,
)

#: Dormand-Prince 5(4), FSAL: six evaluations per accepted step.
DOPRI5_4 = ERKPair(
    a=(
        (1 / 5,),
        (3 / 40, 9 / 40),
        (44 / 45, -56 / 15, 32 / 9),
        (19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729),
        (9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656),
        (35 / 384, 0.0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84),
    ),
    b=(35 / 384, 0.0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84, 0.0),
    e=(
        35 / 384 - 5179 / 57600,
        0.0,
        500 / 1113 - 7571 / 16695,
        125 / 192 - 393 / 640,
        -2187 / 6784 + 92097 / 339200,
        11 / 84 - 187 / 2100,
        -1 / 40,
    ),
    c=(0.0, 1 / 5, 3 / 10, 4 / 5, 8 / 9, 1.0, 1.0),
    order=5,
    embedded_order=4,
    fsal=True,
)

_DOPRI8_B = (
    14005451 / 335480064, 0.0, 0.0, 0.0, 0.0, -59238493 / 1068277825, 181606767 / 758867731,
    561292985 / 797845732, -1041891430 / 1371343529, 760417239 / 1151165299,
    118820643 / 751138087, -528747749 / 2220607170, 1 / 4,
)
_DOPRI8_B_HAT = (
    13451932 / 455176623, 0.0, 0.0, 0.0, 0.0, -808719846 / 976000145, 1757004468 / 5645159321,
    656045339 / 265891186, -3867574721 / 1518517206, 465885868 / 322736535,
    53011238 / 667516719, 2 / 45, 0.0,
)

#: Prince-Dormand RK8(7)13M: thirteen evaluations per accepted step. The rational
#: coefficients of Prince and Dormand, *J. Comput. Appl. Math.* 7 (1981) 67, as in GSL's
#: ``rk8pd`` and diffrax's ``Dopri8``. A fourteenth stage with zero weight evaluates the new
#: state for reuse (FSAL). Not Hairer's DOP853, which is a different 8(5,3) method.
DOPRI8_7 = ERKPair(
    a=(
        (1 / 18,),
        (1 / 48, 1 / 16),
        (1 / 32, 0.0, 3 / 32),
        (5 / 16, 0.0, -75 / 64, 75 / 64),
        (3 / 80, 0.0, 0.0, 3 / 16, 3 / 20),
        (29443841 / 614563906, 0.0, 0.0, 77736538 / 692538347, -28693883 / 1125000000,
         23124283 / 1800000000),
        (16016141 / 946692911, 0.0, 0.0, 61564180 / 158732637, 22789713 / 633445777,
         545815736 / 2771057229, -180193667 / 1043307555),
        (39632708 / 573591083, 0.0, 0.0, -433636366 / 683701615, -421739975 / 2616292301,
         100302831 / 723423059, 790204164 / 839813087, 800635310 / 3783071287),
        (246121993 / 1340847787, 0.0, 0.0, -37695042795 / 15268766246, -309121744 / 1061227803,
         -12992083 / 490766935, 6005943493 / 2108947869, 393006217 / 1396673457,
         123872331 / 1001029789),
        (-1028468189 / 846180014, 0.0, 0.0, 8478235783 / 508512852, 1311729495 / 1432422823,
         -10304129995 / 1701304382, -48777925059 / 3047939560, 15336726248 / 1032824649,
         -45442868181 / 3398467696, 3065993473 / 597172653),
        (185892177 / 718116043, 0.0, 0.0, -3185094517 / 667107341, -477755414 / 1098053517,
         -703635378 / 230739211, 5731566787 / 1027545527, 5232866602 / 850066563,
         -4093664535 / 808688257, 3962137247 / 1805957418, 65686358 / 487910083),
        (403863854 / 491063109, 0.0, 0.0, -5068492393 / 434740067, -411421997 / 543043805,
         652783627 / 914296604, 11173962825 / 925320556, -13158990841 / 6184727034,
         3936647629 / 1978049680, -160528059 / 685178525, 248638103 / 1413531060, 0.0),
        _DOPRI8_B,
    ),
    b=_DOPRI8_B + (0.0,),
    e=tuple(b - bh for b, bh in zip(_DOPRI8_B, _DOPRI8_B_HAT, strict=True)) + (0.0,),
    c=(0.0, 1 / 18, 1 / 12, 1 / 8, 5 / 16, 3 / 8, 59 / 400, 93 / 200, 5490023248 / 9719169821,
       13 / 20, 1201146811 / 1299019798, 1.0, 1.0, 1.0),
    order=8,
    embedded_order=7,
    fsal=True,
    # Bogacki and Shampine, Comput. Math. Appl. 20 (1990) 15, as in diffrax's ``Dopri8``.
    dense=(
        (
            -6.34483493928604, 22.139650499809406, -30.061056828966645,
            19.999006933368396, -6.6910181737837595, 1.0,
        ),
        (
            0.0, 0.0, 0.0,
            0.0, 0.0, 0.0,
        ),
        (
            0.0, 0.0, 0.0,
            0.0, 0.0, 0.0,
        ),
        (
            0.0, 0.0, 0.0,
            0.0, 0.0, 0.0,
        ),
        (
            0.0, 0.0, 0.0,
            0.0, 0.0, 0.0,
        ),
        (
            -39.61079198522025, 116.44221495503422, -121.49996277313346,
            52.227353279294555, -7.6142658045872675, 0.0,
        ),
        (
            20.376121380879145, -67.14513188259572, 83.17210046398478,
            -46.89191641810936, 10.728139263042886, 0.0,
        ),
        (
            7.334709882679536, -16.56722435274965, 9.572450755599366,
            -0.18908932250105956, 0.5526637063753649, 0.0,
        ),
        (
            32.88017743524592, -89.9916014847245, 87.84060576772056,
            -35.70759759462221, 4.218656262566515, 0.0,
        ),
        (
            -10.158899052642676, 22.623748964853284, -17.415210777076297,
            6.273644808324035, -0.6627209125361597, 0.0,
        ),
        (
            -12.540126809878256, 32.23623401673554, -28.590328951479098,
            10.316088127245076, -1.2636789001135462, 0.0,
        ),
        (
            29.555300148451604, -82.10203154883598, 81.66309505843414,
            -34.76507698666118, 5.410603789859042, 0.0,
        ),
        (
            -41.79234864243906, 116.26621857911195, -114.93752913770093,
            47.745797107822554, -7.032137906794574, 0.0,
        ),
        (
            20.300692582210083, -53.90207774663854, 50.255836422617605,
            -19.008209934160803, 2.3537586759714983, 0.0,
        ),
    ),
)

#: Shipped tableaux by name: ``"rk4_2"``, ``"bs3_2"``, ``"dopri5_4"`` and ``"dopri8_7"``.
PAIRS: dict[str, ERKPair] = {
    "rk4_2": RK4_2, "bs3_2": BS3_2, "dopri5_4": DOPRI5_4, "dopri8_7": DOPRI8_7,
}


def _combine(y: Any, h: Any, weights: tuple[float, ...], ks: list[Any]) -> Any:
    """``y + h * sum_i weights_i k_i`` skipping zero weights.

    The increment is summed before it is added, so ``y`` is rounded once rather than once
    per stage (Hairer, Lubich and Wanner, *Geometric Numerical Integration*, VIII.5).
    """

    def leaf(y_leaf: Any, *k_leaves: Any) -> Any:
        terms = [w * k for w, k in zip(weights, k_leaves, strict=False) if w != 0.0]
        return y_leaf + h * sum(terms[1:], terms[0]) if terms else y_leaf

    return jax.tree.map(leaf, y, *ks)


def _store_on_cpu(k: Any) -> Any:
    """``k`` behind an optimization barrier when compiled for CPU.

    XLA:CPU fuses a stage value into every later stage state and the update that
    read it and computes it again in each, so DOPRI8 on a 2^18-point stencil took
    12-20x the time of the stored stages. GPU fusion does not repeat the work, so
    there the barrier is left out. Older JAX cannot differentiate the barrier, and
    eager arrays are not fused.
    """
    if jax.__version_info__ < (0, 6) or not any(
        isinstance(x, jax.core.Tracer) for x in jax.tree.leaves(k)
    ):
        return k
    return jax.lax.platform_dependent(
        k, cpu=jax.lax.optimization_barrier, default=lambda v: v
    )


def _rolled_stages(f, t, y, h, pair, k1, proj, separate_endpoint):
    """The stage values stacked along a new first axis, from a loop over the stages."""
    n = len(pair.b)
    # the last row of an FSAL pair is b, so its stage is f at the new state
    rows = jnp.asarray([row + (0.0,) * (n - len(row)) for row in pair.a])
    nodes = jnp.asarray(pair.c, dtype=jnp.result_type(h, 0.0))
    first = f(t, y) if k1 is None else k1

    def store_first(state, k):
        # The step size can widen subsequent stage states and their derivatives.
        dtype = jnp.result_type(state, k, h, 0.0)
        return jnp.zeros((n, *jnp.shape(k)), dtype).at[0].set(k)

    ks = jax.tree.map(store_first, y, first)

    def stage(i, ks):
        def state(y0, k):
            return y0 + h * jnp.tensordot(rows[i - 1].astype(k.dtype), k, axes=1)

        yi = jax.tree.map(state, y, ks)
        return jax.tree.map(lambda k, v: k.at[i].set(v), ks, f(t + nodes[i] * h, proj(yi)))

    return jax.lax.fori_loop(1, n - int(separate_endpoint), stage, ks)


def erk_step(
    f: Callable[[Any, Any], Any],
    t: Any,
    y: Any,
    h: Any,
    pair: ERKPair,
    k1: Any | None = None,
    project: Callable[[Any], Any] | None = None,
    stages: bool = False,
    unroll: bool = True,
) -> tuple[Any, Any, Any]:
    """One embedded explicit RK step.

    Returns ``(y_new, err, k_last)``, or with ``stages`` ``(y_new, err, ks)`` where ``ks``
    stacks every stage (the input of ``erk_dense``) and ``ks[-1]`` is ``k_last``.
    ``err`` is the embedded local-error estimate with the structure of ``y``. ``k_last`` is
    ``f(t + h, y_new)`` for an FSAL pair (pass it back as ``k1``) and the last stage otherwise.
    ``project`` is applied to intermediate stage states. The first stage and
    the FSAL derivative at ``y_new`` use unprojected states.

    Args:
        f: Right-hand side ``f(t, y)`` returning a pytree with the structure of ``y``.
        t: Time at the start of the step (scalar).
        y: State at ``t``, an array or pytree of arrays.
        h: Step size (scalar).
        pair: Butcher tableau with embedded estimator.
        k1: Precomputed first stage ``f(t, y)``; when None it is evaluated.
        project: Optional map applied to each intermediate stage state before ``f`` is
            evaluated there; None means identity.
        stages: Return all the stage values instead of the last one.
        unroll: Write the stages one after another (the default). Otherwise trace the stage
            loop body once. The first stage when ``k1`` is absent and the FSAL endpoint when
            ``project`` is provided are traced separately. The stage values agree to rounding.
            With x64 enabled, pass explicit float32 time and step scalars for a time-dependent
            float32 solve. Use the unrolled path if ``f`` or ``project`` widens the derivative
            dtype between stages beyond the promotion from ``y``, ``k1`` and ``h``.

    Returns:
        Tuple ``(y_new, err, k_last)``: the state at ``t + h``, the local-error estimate,
        both with the structure of ``y``, and the last stage value.
    """

    proj = project if project is not None else (lambda x: x)
    if not unroll:
        separate_endpoint = pair.fsal and project is not None
        ks = _rolled_stages(f, t, y, h, pair, k1, proj, separate_endpoint)

        def weigh(w):
            return jax.tree.map(lambda k: h * jnp.tensordot(jnp.asarray(w, k.dtype), k, axes=1), ks)

        y_new = jax.tree.map(lambda y0, d: y0 + d, y, weigh(pair.b))
        if separate_endpoint:
            ks = jax.tree.map(lambda k, last: k.at[-1].set(last), ks, f(t + h, y_new))
        err = weigh(pair.e)
        return y_new, err, ks if stages else jax.tree.map(lambda k: k[-1], ks)
    rows = pair.a[:-1] if pair.fsal else pair.a
    ks = [_store_on_cpu(f(t, y) if k1 is None else k1)]
    for row, ci in zip(rows, pair.c[1:], strict=False):
        ks.append(_store_on_cpu(f(t + ci * h, proj(_combine(y, h, row, ks)))))
    y_new = _combine(y, h, pair.b, ks)
    if pair.fsal:  # the last stage is the new state itself
        ks.append(f(t + h, y_new))
    err = jax.tree.map(
        lambda *k: h * sum(w * kk for w, kk in zip(pair.e, k, strict=False) if w != 0.0),
        *ks,
    )
    return y_new, err, jax.tree.map(lambda *k: jnp.stack(k), *ks) if stages else ks[-1]


def erk_dense(pair: ERKPair, y: Any, h: Any, ks: Any, s: Any) -> Any:
    """The continuous extension of a step at the fraction ``s`` of it: ``y + h s sum_i p_i(s) k_i``.

    Args:
        pair: Tableau with ``dense`` coefficients (``DOPRI8_7``).
        y: State at the start of the step.
        h: Step size.
        ks: Stage values of the step, as returned by ``erk_step(..., stages=True)``.
        s: Scalar in ``[0, 1]``; 1 gives ``y_new``.

    Returns:
        The state at ``t + s h``, using the existing stages. The fifth-order
        ``DOPRI8_7`` extension has local error ``O(h^6)`` at interior fractions
        from an exact starting state. At ``s=1`` it reproduces the order-eight
        Runge-Kutta step to rounding accuracy. Each leaf uses the floating or
        complex precision promoted from its state, stages, and the step scalars.
    """
    if pair.dense is None:
        raise ValueError("this ERKPair has no dense output")

    def evaluate(state, stages):
        dtype = jnp.result_type(state, stages, h, s, 0.0)
        coeffs = jnp.asarray(pair.dense, dtype=dtype)
        p = coeffs[:, 0]
        for column in coeffs[:, 1:].T:  # Horner
            p = p * s + column
        return state + h * s * jnp.tensordot(p, stages, axes=1)

    return jax.tree.map(evaluate, y, ks)


def error_norm(err: Any, y: Any, y_new: Any, rtol: float, atol: float) -> jax.Array:
    """Weighted RMS norm of ``err`` with weights ``atol + rtol max(|y|, |y_new|)``.

    Args:
        err: Local-error estimate, pytree with the structure of ``y``.
        y: State at the start of the step.
        y_new: State at the end of the step.
        rtol: Relative tolerance.
        atol: Absolute tolerance.

    Returns:
        Scalar RMS over every element of every leaf; a value ``<= 1`` accepts the step.
    """

    def leaf(e: Any, a: Any, b: Any) -> tuple[jax.Array, int]:
        scale = atol + rtol * jnp.maximum(jnp.abs(a), jnp.abs(b))
        return jnp.sum(jnp.abs(e / scale) ** 2), e.size

    # A tuple can be part of the state as well as a (sum, count) result.
    parts = jax.tree.structure(err).flatten_up_to(jax.tree.map(leaf, err, y, y_new))
    total = sum(p[0] for p in parts)
    count = sum(p[1] for p in parts)
    # The PI controller floors the norm. Avoid an infinite sqrt derivative
    # at exact zero even when its incoming cotangent is zero.
    mean = total / count
    zero = mean == 0
    return jnp.where(zero, 0.0, jnp.sqrt(jnp.where(zero, 1.0, mean)))


class PIController(NamedTuple):
    """Proportional-integral step-size controller.

    ``factor = safety * err**(-k_i/p) * err_prev**(k_p/p)`` with ``p`` the
    order of the embedded solution plus one, clipped to ``[fac_min, fac_max]``.
    The defaults ``k_i = 0.6``, ``k_p = 0.2`` are the Gustafsson-Lundh-Soderlind PI gains.

    Attributes:
        k_i: Integral gain, exponent on the current error norm.
        k_p: Proportional gain, exponent on the previous error norm.
        safety: Safety factor multiplying the raw step factor.
        fac_min: Lower clip of the step factor.
        fac_max: Upper clip of the step factor.
    """

    k_i: float = 0.6
    k_p: float = 0.2
    safety: float = 0.9
    fac_min: float = 0.2
    fac_max: float = 5.0


def step_factor(ctrl: PIController, err: Any, err_prev: Any, embedded_order: int) -> jax.Array:
    """Next-step multiplier from the current and previous error norms (normalized to 1).

    Args:
        ctrl: Controller gains, safety factor and clip bounds.
        err: Current error norm; floored at 1e-10.
        err_prev: Previous accepted error norm; floored at 1e-10.
        embedded_order: Order of the embedded solution; the exponent base is this plus one.

    Returns:
        Scalar factor in ``[ctrl.fac_min, ctrl.fac_max]`` that multiplies the step size.
    """

    p = embedded_order + 1.0
    tiny = jnp.asarray(1e-10, jnp.result_type(err, jnp.float32))
    e = jnp.maximum(err, tiny)
    ep = jnp.maximum(err_prev, tiny)
    fac = ctrl.safety * e ** (-ctrl.k_i / p) * ep ** (ctrl.k_p / p)
    return jnp.clip(fac, ctrl.fac_min, ctrl.fac_max)


class ERKSolution(NamedTuple):
    """Result of :func:`erk_integrate`.

    Attributes:
        y: State at the final time, with the structure of ``y0``.
        t: Final time reached; equals ``t1`` unless ``max_steps`` was exhausted.
        steps: Number of accepted steps (int32).
        rejected: Number of rejected steps (int32).
        evals: Right-hand-side evaluations, counted from the tableau: stages per step
            (``s - 1`` for first-same-as-last pairs) times attempted steps, plus one
            for the initial stage.
    """

    y: Any
    t: jax.Array
    steps: jax.Array
    rejected: jax.Array
    evals: jax.Array


def erk_integrate(
    f: Callable[[Any, Any], Any],
    y0: Any,
    t0: float,
    t1: float,
    *,
    pair: ERKPair = DOPRI5_4,
    rtol: float = 1e-6,
    atol: float = 1e-9,
    h0: float | None = None,
    max_steps: int = 100_000,
    controller: PIController | None = None,
    scan: bool = False,
) -> ERKSolution:
    """Integrate ``dy/dt = f(t, y)`` from ``t0`` to ``t1`` with PI step control.

    The default while loop supports forward differentiation only. For
    reverse-mode gradients of a terminal array use :func:`erk_terminal`.

    Args:
        f: Right-hand side ``f(t, y)`` returning a pytree with the structure of ``y``.
        y0: Initial state, an array or pytree of arrays. With weak scalar
            inputs, the state and first slope set a common step precision
            (at least float32) from their explicit dtypes, or the JAX default
            if all are weak. Complex leaves stay complex.
        t0: Start time.
        t1: End time; integration runs forward, so ``t1 > t0`` is expected.
        pair: Butcher tableau with embedded estimator.
        rtol: Relative tolerance of the error norm.
        atol: Absolute tolerance of the error norm.
        h0: Initial step size; None uses ``1e-2 * (t1 - t0)``.
        max_steps: Cap on accepted plus rejected steps; the loop stops early when reached.
        controller: Step-size controller; None uses ``PIController()``.
        scan: Use a bounded scan for reverse mode through the PI controller
            along the chosen accept/reject path. Set a small static max_steps
            since the scan runs its full length. Check the returned time.

    Returns:
        :class:`ERKSolution` with the final state, time reached and step counters.
    """

    return _integrate(f, y0, t0, t1, pair, rtol, atol, h0, max_steps, controller, False, scan)[0]


def _integrate(f, y0, t0, t1, pair, rtol, atol, h0, max_steps, controller, record, scan=False):
    # A strong time argument would impose its precision on time-dependent slopes.
    leaves = [jnp.asarray(y) for y in jax.tree.leaves(y0)]
    if any(y.weak_type for y in leaves):
        slope = jax.eval_shape(f, 0.0, y0)
        # result_type treats abstract weak scalars as strong. Only explicit
        # dtypes set the common step precision, otherwise use JAX's default.
        strong = [x.dtype for x in leaves + jax.tree.leaves(slope) if not x.weak_type]
        base = jnp.result_type(*strong, jnp.float32) if strong else jnp.asarray(0.0).dtype
        real_step = jnp.finfo(base).dtype

        def resolve(y, dy):
            # The same h multiplies every slope. Preserve real leaves even
            # when another component requires complex arithmetic.
            complex_leaf = jnp.iscomplexobj(y) or jnp.issubdtype(dy.dtype, jnp.complexfloating)
            return jnp.asarray(y, dtype=jnp.result_type(real_step, 1j if complex_leaf else 0.0))

        y0 = jax.tree.map(resolve, y0, slope)
    controller = PIController() if controller is None else controller

    dtype = jnp.result_type(*jax.tree.leaves(y0), jnp.float32)
    real = jnp.finfo(dtype).dtype
    t0a, t1a = jnp.asarray(t0, real), jnp.asarray(t1, real)
    h_init = jnp.asarray(h0 if h0 is not None else 1e-2 * (t1 - t0), real)
    n_stage = len(pair.b)
    cost = n_stage - 1 if pair.fsal else n_stage

    def cond(s: tuple[Any, ...]) -> jax.Array:
        return (s[1] < t1a) & (s[4] + s[5] < max_steps)

    def body(s: tuple[Any, ...]) -> tuple[Any, ...]:
        y, t, h, err_prev, nacc, nrej, k1, tape = s
        last = h >= t1a - t
        h = jnp.where(last, t1a - t, h)
        y_new, err, k_last = erk_step(f, t, y, h, pair, k1=k1 if pair.fsal else None)
        en = error_norm(err, y, y_new, rtol, atol)
        ok = en <= 1.0
        if record:
            # Reject a trial that changes the state without advancing time.
            ok = ok & (last | (t + h > t))
        fac = step_factor(controller, en, jnp.where(ok, err_prev, 1.0), pair.embedded_order)

        def pick(new: Any, old: Any) -> Any:
            return jax.tree.map(lambda a, b: jnp.where(ok, a, b), new, old)

        return (
            pick(y_new, y),
            jnp.where(ok, jnp.where(last, t1a, t + h), t),
            h * fac,
            jnp.where(ok, jnp.maximum(en, 1e-10), err_prev),
            nacc + ok,
            nrej + (~ok),
            pick(k_last, k1),
            tape.at[nacc].set(jnp.stack((t, h))) if record else None,
        )

    k_init = f(t0a, y0)
    state = (y0, t0a, h_init, jnp.asarray(1.0, real), jnp.int32(0), jnp.int32(0), k_init)
    tape = jnp.zeros((max_steps, 2), real) if record else None
    initial = (*state, tape)
    if scan:

        def advance(carry, _):
            return jax.lax.cond(cond(carry), body, lambda s: s, carry), None

        final, _ = jax.lax.scan(jax.checkpoint(advance), initial, None, length=max_steps)
    else:
        final = jax.lax.while_loop(cond, body, initial)
    y, t, _h, _e, nacc, nrej, _k, tape = final
    return ERKSolution(y, t, nacc, nrej, (nacc + nrej) * cost + 1), tape


def erk_terminal(
    rhs: Callable,
    y0: jax.Array,
    params: Any,
    t0: float,
    t1: float,
    *,
    pair: ERKPair = DOPRI5_4,
    rtol: float = 1e-6,
    atol: float = 1e-9,
    h0: float | None = None,
    max_steps: int = 512,
    segment: int = 16,
) -> jax.Array:
    """Differentiate a terminal state on the accepted adaptive grid.

    Pass all differentiable parameters explicitly in ``rhs(t, y, params)``.
    The time interval and solver settings are static. Forward and reverse
    derivatives hold the accepted times and step sizes fixed. Only first
    derivatives are supported. Replay recomputes stages in checkpointed
    segments of the padded grid. Its cost depends on max_steps. Segments
    are capped at max_steps. No events or interpolation.

    Args:
        rhs: Right-hand side with arguments time, state and parameters.
        y0: Initial float32 or float64 state array.
        params: Differentiable parameters passed to the right-hand side.
        t0: Initial time.
        t1: Final time, strictly greater than the initial time.
        pair: Embedded Runge-Kutta tableau.
        rtol: Relative error tolerance.
        atol: Absolute error tolerance.
        h0: Initial step, or None for one percent of the interval.
        max_steps: Budget for accepted and rejected attempts together.
        segment: Maximum number of steps per checkpointed segment.

    Returns:
        Terminal state, or NaNs on exhaustion or a nonfinite final state.
    """
    if not (
        max_steps > 0
        and segment > 0
        and t1 > t0
        and rtol >= 0
        and atol > 0
        and (h0 is None or h0 > 0)
        and all(map(math.isfinite, (t0, t1, rtol, atol, h0 or 0)))
    ):
        raise ValueError("invalid interval, step limit, segment or tolerances")
    if y0.dtype not in (jnp.float32, jnp.float64):
        raise TypeError("expected a float32 or float64 state array")

    # The solver stores time in the state precision, even for Python inputs.
    cast = y0.dtype.type
    step = h0 if h0 is not None else 1e-2 * (t1 - t0)
    if max(abs(t0), abs(t1), step) > jnp.finfo(y0.dtype).max or not (
        cast(t1) > cast(t0)
        and cast(step) > 0
        and (step >= t1 - t0 or cast(t0) + cast(step) > cast(t0))
    ):
        raise ValueError("interval or initial step is not representable in state precision")
    segment = min(segment, max_steps)

    def record(y, p):
        sol, tape = _integrate(
            lambda t, v: rhs(t, v, p), y, t0, t1, pair, rtol, atol, h0, max_steps, None, True
        )
        valid = (
            (sol.steps > 0) & (sol.t == jnp.asarray(t1, sol.t.dtype)) & jnp.all(jnp.isfinite(sol.y))
        )
        return jnp.where(valid, sol.y, jnp.nan), tape, sol.steps, valid

    def replay(y, p, tape, count):
        def step(v, row):
            t, h = row
            t = jnp.where(h > 0, t, jnp.asarray(t1, t.dtype))

            def advance(x):
                return erk_step(lambda s, z: rhs(s, z, p), t, x, h, pair)[0]

            return jnp.where(h > 0, advance(v), v), None

        @jax.checkpoint
        def chunk(v, rows):
            return jax.lax.scan(step, v, rows)

        # Rejected steps overwrite the next free slot. Ignore any trailing trial.
        rows = jnp.where(jnp.arange(max_steps)[:, None] < count, tape, 0)
        rows = jnp.pad(rows, ((0, -max_steps % segment), (0, 0)))
        return jax.lax.scan(chunk, y, rows.reshape(-1, segment, 2))[0]

    @jax.custom_jvp
    def solve(y, p):
        return record(y, p)[0]

    @solve.defjvp
    def tangent(primals, tangents):
        value, tape, count, valid = record(*primals)
        _, dy = jax.jvp(
            lambda y, p: replay(y, p, jax.lax.stop_gradient(tape), count), primals, tangents
        )
        # A rejected first step leaves replay independent of params. Explicitly
        # invalidate those cotangents too, including parameters unused by rhs.
        # Select the coefficient before multiplying. Under vmap both
        # branches of a conditional may run, including its transpose.
        invalid = sum(
            jnp.sum(jnp.real(d) * jnp.where(valid, 0.0, jnp.nan)).astype(value.dtype)
            for d in jax.tree.leaves(tangents)
            if getattr(d, "dtype", None) != jax.dtypes.float0
        )
        return value, dy + invalid

    return solve(y0, params)


__all__ = [
    "BS3_2",
    "DOPRI5_4",
    "DOPRI8_7",
    "ERKPair",
    "ERKSolution",
    "PAIRS",
    "PIController",
    "RK4_2",
    "erk_integrate",
    "erk_dense",
    "erk_step",
    "erk_terminal",
    "error_norm",
    "step_factor",
]
