# Native integrators by eduardolneto, adapted from uwplasma/ESSOS #189 and #191 (MIT).
"""Weak-moment step prediction for operator splitting.

The application supplies local derivatives and the normalization of its
observables. The predictor transports mean and covariance defects and
limits the next interval before any new Wiener increment is drawn.
The same pure JAX functions can be traced into the independent CUDA loop.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from .orbit import _concrete_check


class CollisionJet(NamedTuple):
    drift: object
    noise: object
    drift_jacobian: object
    drift_hessian: object
    variance_gradient: object
    variance_hessian: object
    spatial_drift: object
    spatial_variance: object


class MomentDefect(NamedTuple):
    mean: object
    covariance: object
    cubic_covariance: object
    noise: object
    orbit_jacobian: object


def moment_defect(f, vel, jet, *, collision_remainder=True, orbit_jet=None):
    """E[split-exact] = mean*h^2/2, delta Cov = covariance*h^2/2.

    Splitting terms are [L_orbit,L_collision] on linear/quadratic tests.
    The optional collision remainder matches the implemented diagonal
    Milstein map, not an exact collision semigroup. The cubic spatial block
    is the missing integrated velocity noise, exact for free Brownian flight.
    Higher-order terms for a general nonlinear field are not included.
    """
    a, g, aj, ah, qj, qh, xa, xq = jet
    q = g * g
    if orbit_jet is None:
        f0 = f(vel)
        fj = jax.jacfwd(f)(vel)
        trace = jnp.einsum("ijj,j->i", jax.jacfwd(jax.jacfwd(f))(vel), q)
    else:
        f0, fj, diagonal = orbit_jet
        trace = diagonal @ q
    n = f0.size
    J = jnp.zeros((n, n)).at[:, -2:].set(fj)
    G = jnp.zeros((n, 2)).at[-2:, :].set(jnp.diag(g))
    Q = G @ G.T
    mean = -fj @ a - 0.5 * trace
    mean = mean.at[-2:].add(aj @ f0[-2:] + xa)
    cov = jnp.zeros((n, n)).at[-2:, -2:].set(jnp.diag(qj @ f0[-2:] + xq))
    cov = cov - J @ Q - Q @ J.T
    if collision_remainder:
        la = aj @ a + 0.5 * jnp.einsum("ijj,j->i", ah, q)
        lq = qj @ a + 0.5 * jnp.einsum("ijj,j->i", qh, q)
        mean = mean.at[-2:].add(-la)
        correction = jnp.diag(0.25 * jnp.diag(qj) ** 2 - lq) - aj @ jnp.diag(q) - jnp.diag(q) @ aj.T
        cov = cov.at[-2:, -2:].add(correction)
    B = (J @ G).at[-2:, :].set(0.0)
    return MomentDefect(mean, cov, -B @ B.T / 3, G, J)


def interval_from_budget(linear, quadratic, tolerance, cap=0.0025):
    """Largest h satisfying linear*h+quadratic*h*h <= .8*tolerance."""
    target = 0.8 * tolerance
    denominator = linear + jnp.sqrt(linear * linear + 4 * quadratic * target)
    h = 2 * target / jnp.maximum(denominator, 1e-300)
    return jnp.minimum(cap, h)


def moment_step_limit(budget, *, frequency=1.0, tolerance=0.005, reference_time=0.005, cap=jnp.inf):
    """Build a deterministic interval predictor for ``solve_split``.

    ``budget(t, y, args, tau)`` returns the nonnegative linear and quadratic
    error coefficients at the current accepted state. The observation time
    ``tau = max(reference_time, frequency * t)`` and the interval cap are in
    normalized time. The callback returned here gives a step in solver time.
    The reference time sets the earliest spread estimate, not a step cap.
    This local budget alone does not bound global statistical error.
    """
    if not callable(budget):
        raise ValueError("budget must be callable")
    for name, value in (
        ("frequency", frequency),
        ("tolerance", tolerance),
        ("reference_time", reference_time),
    ):
        _concrete_check(
            value,
            lambda x: x.ndim == 0 and np.isfinite(x) and x > 0,
            name + " must be positive and finite",
        )
    _concrete_check(cap, lambda x: x.ndim == 0 and x > 0, "cap must be positive")

    def limit(t, y, args):
        tau = jnp.maximum(reference_time, t * frequency)
        linear, quadratic = budget(t, y, args, tau)
        return interval_from_budget(linear, quadratic, tolerance, cap=cap) / frequency

    return limit


def collision_jet(radial, r, xi, point, direction):
    """Analytic pitch derivatives of drift/variance; two radial derivatives.

    Differentiate Q=g*g directly: Q is smooth at pitch endpoints even though
    derivatives of sqrt(1-xi*xi) are singular. Profile convection is retained.
    """
    values, spatial = jax.jvp(lambda x: radial(r, x), (point,), (direction,))
    first = jax.jacfwd(radial)(r, point)
    second = jax.jacfwd(jax.jacfwd(radial))(r, point)
    a, b, d = values
    da, db, dd = first
    dda, ddb, ddd = second
    drift = jnp.array([a, -xi * d * d])
    noise = jnp.array([b, _diffusion_root(1 - xi * xi) * d])
    aj = jnp.array([[da, 0.0], [-2 * xi * d * dd, -d * d]])
    ah = jnp.array(
        [
            [[dda, 0.0], [0.0, 0.0]],
            [[-2 * xi * (dd * dd + d * ddd), -2 * d * dd], [-2 * d * dd, 0.0]],
        ]
    )
    qj = jnp.array([[2 * b * db, 0.0], [2 * (1 - xi * xi) * d * dd, -2 * xi * d * d]])
    qh = jnp.array(
        [
            [[2 * (db * db + b * ddb), 0.0], [0.0, 0.0]],
            [
                [2 * (1 - xi * xi) * (dd * dd + d * ddd), -4 * xi * d * dd],
                [-4 * xi * d * dd, -2 * d * d],
            ],
        ]
    )
    return CollisionJet(
        drift,
        noise,
        aj,
        ah,
        qj,
        qh,
        jnp.array([spatial[0], -2 * xi * d * spatial[2]]),
        jnp.array([2 * b * spatial[1], 2 * (1 - xi * xi) * d * spatial[2]]),
    )


def _pitch_scale(amplitude, pitch_rate, tau):
    """Noise amplitude for normalization at a pitch pole.

    For frozen scattering rate nu, the first two Legendre moments starting
    at either pole decay as exp(-nu*t) and exp(-3*nu*t). The resulting
    variance (1-u)^2 (1+2u)/3, u=exp(-nu*t), is the minimum over initial
    pitches. Use it as a lower bound on the spread over the observation
    interval. The kick and its weak defects keep the actual local noise.
    """
    x = pitch_rate * tau
    lost = -jnp.expm1(-x)
    pole = lost * jnp.sqrt((3 - 2 * lost) / (3 * tau))
    return jnp.maximum(amplitude, pole)


def budget_components(defect, vel, tau, *, pitch_rate=None):
    """Mean/covariance error rates over tau using linear orbit transport.

    Averaging I+sJ over 0<=s<=tau propagates local mixed defects into
    later position variance. This captures the leading global Brownian-
    flight variance bias which a diagonal local RMS error omits.
    """
    b, C, D, G, J = defect
    b = b + 0.5 * tau * (J @ b)

    def transport(A):
        return A + 0.5 * tau * (J @ A + A @ J.T) + (tau * tau / 3) * (J @ A @ J.T)

    C, D = transport(C), transport(D)
    if pitch_rate is not None:
        G = G.at[-1, 1].set(_pitch_scale(G[-1, 1], pitch_rate, tau))
    B = J @ G
    # PSD Gramian diagonal: integral_0^tau |G+s JG|^2 ds.
    # Add physical parallel velocity p=r*xi as an observable, retaining its
    # Ito mean correction from the mixed covariance defect.
    n = b.size
    P = jnp.concatenate((jnp.eye(n), jnp.zeros((1, n)).at[0, -2:].set(vel[::-1])), axis=0)
    bp = P @ b
    bp = bp.at[-1].add(C[-2, -1])
    Cp, Dp = P @ C @ P.T, P @ D @ P.T
    Gp, Bp = P @ G, P @ B
    spreadp = tau * jnp.sum((Gp + 0.5 * tau * Bp) ** 2, axis=1) + tau**3 / 12 * jnp.sum(
        Bp * Bp, axis=1
    )
    scale = jnp.sqrt(jnp.maximum(spreadp, 1e-28))
    return (
        0.5 * tau * jnp.abs(bp) / scale,
        0.5 * tau * jnp.abs(Cp) / (scale[:, None] * scale[None, :]),
        tau * jnp.abs(Dp) / (scale[:, None] * scale[None, :]),
    )


def transported_budget(defect, vel, tau, *, pitch_rate=None):
    """Reduce the individual mean/covariance limits without extra evaluations."""
    means, covariance, quadratic = budget_components(defect, vel, tau, pitch_rate=pitch_rate)
    return jnp.maximum(jnp.max(means), jnp.max(covariance)), jnp.max(quadratic)


def expanded_moment_budget(velocity, jet, vel, tau, *, pitch_rate=None):
    """Same weak-moment budget, expanding the two diagonal noise directions.

    This removes small batched matrix products. Radial and field derivatives
    remain unchanged; no term of the existing estimator is dropped.
    """
    f, F, H = velocity
    a, g, aj, ah, qj, qh, xa, xq = jet
    q = g * g

    def multiply(A, v):
        return A[:, 0] * v[0] + A[:, 1] * v[1]

    def contraction(A):
        return A[:, 0, 0] * q[0] + A[:, 1, 1] * q[1]

    mean = -multiply(F, a) - 0.5 * multiply(H, q)
    mean = mean.at[-2:].add(multiply(aj, f[-2:]) + xa - multiply(aj, a) - 0.5 * contraction(ah))
    aq = aj * q[None, :]
    correction = (
        jnp.diag(0.25 * jnp.diag(qj) ** 2 - multiply(qj, a) - 0.5 * contraction(qh)) - aq - aq.T
    )
    cov = jnp.zeros((5, 5)).at[-2:, -2:].set(jnp.diag(multiply(qj, f[-2:]) + xq) + correction)
    fq = F * q[None, :]
    cov = cov.at[:, -2:].add(-fq).at[-2:, :].add(-fq.T)
    B = F * g[None, :]
    noise = B.at[-2:, :].set(0.0)
    mean = mean + 0.5 * tau * multiply(F, mean[-2:])

    def transport(A):
        left = F[:, 0, None] * A[None, -2, :] + F[:, 1, None] * A[None, -1, :]
        right = A[:, -2, None] * F[None, :, 0] + A[:, -1, None] * F[None, :, 1]
        inner = F[:, 0, None] * (A[-2, -2] * F[None, :, 0] + A[-2, -1] * F[None, :, 1]) + F[
            :, 1, None
        ] * (A[-1, -2] * F[None, :, 0] + A[-1, -1] * F[None, :, 1])
        return A + 0.5 * tau * (left + right) + tau * tau / 3 * inner

    cov = transport(cov)
    xi, r = vel[::-1]

    def vector(A):
        return jnp.concatenate((A, (xi * A[-2] + r * A[-1])[None]), axis=0)

    def matrix(A):
        right = xi * A[:, -2] + r * A[:, -1]
        bottom = xi * A[-2, :] + r * A[-1, :]
        return jnp.concatenate(
            (
                jnp.concatenate((A, right[:, None]), axis=1),
                jnp.r_[bottom, xi * right[-2] + r * right[-1]][None, :],
            ),
            axis=0,
        )

    bp = vector(mean).at[-1].add(cov[-2, -1])
    Cp = matrix(cov)
    if pitch_rate is not None:
        g = g.at[1].set(_pitch_scale(g[1], pitch_rate, tau))
    Gp = vector(jnp.zeros((5, 2)).at[-2:, :].set(jnp.diag(g)))
    Bp = vector(F * g[None, :])
    spread = tau * jnp.sum((Gp + 0.5 * tau * Bp) ** 2, axis=1) + tau**3 / 12 * jnp.sum(
        Bp * Bp, axis=1
    )
    inverse = 1 / jnp.sqrt(jnp.maximum(spread, 1e-28))
    # Covariance symmetry lets scalar lowering omit duplicated lower entries.
    pairs = jnp.stack(
        [
            0.5 * tau * jnp.abs(Cp[i, j]) * (inverse[i] * inverse[j])
            for i in range(6)
            for j in range(i, 6)
        ]
    )
    linear = jnp.maximum(jnp.max(0.5 * tau * jnp.abs(bp) * inverse), jnp.max(pairs))
    # J*noise=0: cubic transport/projection leaves only its spatial block.
    # The normalized absolute maximum of its noise Gram block is diagonal.
    diagonal = (noise[:3, 0] ** 2 + noise[:3, 1] ** 2) / 3
    quadratic = jnp.max(tau * diagonal * (inverse[:3] * inverse[:3]))
    return linear, quadratic


def velocity_jet(flow, vel):
    """Return the flow, velocity Jacobian and two diagonal second derivatives."""
    value = flow(vel)
    jacobian = jax.jacfwd(flow)(vel)
    hessian = jax.jacfwd(jax.jacfwd(flow))(vel)
    return value, jacobian, jnp.stack((hessian[:, 0, 0], hessian[:, 1, 1]), axis=1)


def guiding_center_budget(
    velocity, vel, radial, point, direction, tau, *, projection=None, expanded=True
):
    """Predict weak error in position, speed, pitch and parallel velocity.

    The orbit jet may be analytic or supplied by ``velocity_jet``. Evaluate
    profile convection in the original chart before projecting the position
    derivatives. The dense form provides a reference for the scalar expansion.
    """
    jet = collision_jet(radial, vel[0], vel[1], point, direction)
    if projection is not None:
        jacobian = jax.jacfwd(projection)(point)
        velocity = tuple(
            jnp.concatenate((jacobian @ value[:3], value[3:]), axis=0) for value in velocity
        )
    # d(-nu * xi)/d xi = -nu, including at |xi| = 1 where local noise vanishes.
    pitch_rate = -jet.drift_jacobian[1, 1]
    if expanded:
        return expanded_moment_budget(velocity, jet, vel, tau, pitch_rate=pitch_rate)
    defect = moment_defect(None, vel, jet, orbit_jet=velocity)
    return transported_budget(defect, vel, tau, pitch_rate=pitch_rate)


def _diffusion_root(value):
    """sqrt(max(value, 0)) with a zero AD tangent at zero diffusion.

    The safe inner argument prevents 0*inf from contaminating vacuum-state
    sensitivities. Positive-coefficient values/derivatives and invalid NaN
    values are preserved. Turning on noise exactly at zero is not a regular
    pathwise derivative; zero is the chosen boundary convention there.
    """
    positive = value > 0
    return jnp.where(
        positive,
        jnp.sqrt(jnp.where(positive, value, 1.0)),
        jnp.where(jnp.isnan(value), value, 0.0),
    )


def velocity_basis(velocity):
    """Orthonormal columns (perp1, perp2, parallel), evaluated at this step."""
    norm = jnp.linalg.norm(velocity)
    direction = velocity / jnp.where(norm > 0, norm, 1.0)
    direction = jnp.where(norm > 0, direction, jnp.array([0.0, 0.0, 1.0]))
    reference = jnp.eye(3, dtype=velocity.dtype)[jnp.argmin(jnp.abs(direction))]
    first = jnp.cross(direction, reference)
    first = first / jnp.linalg.norm(first)
    return jnp.stack([first, jnp.cross(direction, first), direction], axis=1)


def _particle_ito(velocity, unit_b, rates):
    K, P, T = rates
    r = jnp.linalg.norm(velocity)
    u = velocity / r
    xi = unit_b @ u
    rows = jnp.stack((u, (unit_b - xi * u) / r, unit_b))
    projected = rows @ u
    cross = 2 * T * rows + 2 * (P - T) * projected[:, None] * u[None, :]
    low = 2 * T * (rows @ rows.T) + 2 * (P - T) * projected[:, None] * projected[None, :]
    vv = 2 * T * jnp.eye(3) + 2 * (P - T) * u[:, None] * u[None, :]
    covariance = jnp.concatenate(
        (jnp.concatenate((vv, cross.T), axis=1), jnp.concatenate((cross, low), axis=1)),
        axis=0,
    )
    return jnp.r_[K * u, K + 2 * T / r, -2 * T * xi / r**2, K * xi], covariance


def _particle_local_moments(velocity, unit_b, coefficients):
    """Exact weak-two moments of the existing frozen Lorentz collision map.

    Coordinates are (v_x,v_y,v_z,speed,pitch,v_parallel), normalized before
    this call. Return drift, diffusion covariance, h^2 mean and h^2 covariance.
    P/T are parallel/perpendicular diffusion; K is the Cartesian Ito drift
    magnitude and Pprime is its parallel-diffusion speed derivative. No
    collision update, derivative approximation or sampled calibration occurs.
    """
    K, P, T, Pprime = coefficients
    r = jnp.linalg.norm(velocity)
    u = velocity / r
    xi = unit_b @ u
    tangent = unit_b - xi * u
    drift, diffusion = _particle_ito(velocity, unit_b, jnp.array([K, P, T]))
    second_mean = jnp.zeros(6).at[3].set(-2 * K * T / r**2 + 4 * T * (P - T) / r**3)
    second_mean = second_mean.at[4].set(xi * (4 * K * T / r**3 + 12 * T * (T - P) / r**4))
    parallel = 0.5 * Pprime**2
    vr = u * (parallel - 4 * P * T / r**2)
    vx = u * xi * 8 * P * T / r**3 + tangent * (-2 * K * T / r**2 + (4 * P * T - 8 * T * T) / r**3)
    second = jnp.zeros((5, 5)).at[:3, :3].set(parallel * u[:, None] * u[None, :])
    second = second.at[:3, 3].set(vr).at[3, :3].set(vr).at[:3, 4].set(vx).at[4, :3].set(vx)
    second = second.at[3, 3].set(parallel + (4 * T * T - 8 * P * T) / r**2)
    cross = 4 * xi * T * (2 * P - T) / r**3
    second = second.at[3, 4].set(cross).at[4, 3].set(cross)
    second = second.at[4, 4].set(
        -4 * K * T * (1 - xi * xi) / r**3
        + ((20 * xi * xi - 16) * T * T + 12 * P * T * (1 - xi * xi)) / r**4
    )
    parallel_projection = jnp.concatenate((jnp.eye(5), jnp.r_[unit_b, 0.0, 0.0][None, :]))
    return (
        drift,
        diffusion,
        second_mean,
        parallel_projection @ second @ parallel_projection.T,
    )


def _particle_collision_generator(velocity, unit_b, rates, first, second):
    """Exact Coulomb generator on the six drift/covariance observables.

    In polar velocity coordinates L=A*d_r+P*d_rr+(T/r^2)*Delta_sphere.
    The observables contain spherical harmonics of degree at most two, so
    these contractions need no materialized third/fourth-order tensors.
    """
    r = jnp.linalg.norm(velocity)
    u = velocity / r
    xi = unit_b @ u
    K, P, T = rates
    A = K + 2 * T / r
    RK, RP, RT = A * first + P * second

    def radial_power(n):
        return (
            2
            / r**n
            * (
                A * (first[2] - n * T / r)
                + P * (second[2] - 2 * n * first[2] / r + n * (n + 1) * T / r**2)
            )
        )

    h1, h2 = 2 * T / r, 2 * T / r**2
    R1, R2 = radial_power(1), radial_power(2)
    vector = (RK - 2 * T * K / r**2) * u
    mean = jnp.r_[vector, RK + R1, (-R2 + 2 * T * h2 / r**2) * xi, unit_b @ vector]
    outer = u[:, None] * u[None, :]
    vv = (2 * RT + 4 * T * (P - T) / r**2) * jnp.eye(3) + (
        2 * (RP - RT) - 12 * T * (P - T) / r**2
    ) * outer
    vr = (2 * RP - 4 * T * P / r**2) * u
    vx = (R1 - 2 * T * h1 / r**2) * unit_b + (-R1 + 6 * T * h1 / r**2) * xi * u
    covariance = jnp.zeros((6, 6)).at[:3, :3].set(vv)
    covariance = covariance.at[:3, 3].set(vr).at[3, :3].set(vr).at[:3, 4].set(vx).at[4, :3].set(vx)
    covariance = (
        covariance.at[3, 3]
        .set(2 * RP)
        .at[4, 4]
        .set(R2 * (1 - xi * xi) + T * h2 / r**2 * (-2 + 6 * xi * xi))
    )
    projected = covariance[:5, :3] @ unit_b
    covariance = (
        covariance.at[:5, 5]
        .set(projected)
        .at[5, :5]
        .set(projected)
        .at[5, 5]
        .set(unit_b @ vv @ unit_b)
    )
    return mean, covariance


def _particle_flow_generator(v, b, gradient, rotation, electric, rates, orbit):
    """Same exact generator on position, Lorentz force, speed and pitch flow."""
    r = jnp.linalg.norm(v)
    u = v / r
    xi = b @ u
    K, P, T = rates
    A = K + 2 * T / r
    quad = u @ gradient @ u
    trace = jnp.trace(gradient)
    e = u @ electric
    parallel = b @ electric
    speed = -2 * T / r**2 * e
    pitch = (
        (A - 6 * T / r) * quad
        + 2 * T / r * trace
        + (-A / r**2 + 2 * P / r**3) * (parallel - xi * e)
        + T / r**3 * (-2 * parallel + 6 * xi * e)
    )
    par = (2 * r * A + 2 * P - 6 * T) * quad + 2 * T * trace
    return jnp.r_[K * u if orbit else jnp.zeros(3), rotation @ (K * u), speed, pitch, par]


def _particle_velocity_jacobians(v, b, gradient, rotation, electric, rates, first, *, orbit=True):
    """Exact velocity Jacobians of the existing collision drift and orbit flow."""
    r = jnp.linalg.norm(v)
    u = v / r
    xi = b @ u
    K, _, T = rates
    dK, _, dT = first
    pitch_gradient = (b - xi * u) / r
    drift = K / r * jnp.eye(3) + (dK - K / r) * u[:, None] * u[None, :]
    speed = (dK + 2 * dT / r - 2 * T / r**2) * u
    pitch = -2 * dT * xi / r**2 * u - 2 * T / r**2 * pitch_gradient + 4 * T * xi / r**3 * u
    parallel = dK * xi * u + K * pitch_gradient
    A1 = jnp.concatenate((drift, speed[None, :], pitch[None, :], parallel[None, :]))
    e = u @ electric
    de = (electric - e * u) / r
    p = (gradient @ v) @ v + b @ electric
    dp = (gradient + gradient.T) @ v
    pitch_rate = (p - xi * e) / r
    df = (dp - e * pitch_gradient - xi * de - pitch_rate * u) / r
    F = jnp.concatenate(
        (
            jnp.eye(3) if orbit else jnp.zeros((3, 3)),
            rotation,
            de[None, :],
            df[None, :],
            dp[None, :],
        )
    )
    return A1, F


def particle_budget(
    velocity,
    unit_b,
    unit_gradient,
    rotation,
    electric,
    rates,
    rate_first,
    rate_second,
    profile_rate,
    tau,
    *,
    details=False,
    orbit=True,
):
    """Same weak-moment budget for Lorentz motion, including speed and pitch.

    Field/profile derivatives are current exact derivatives. The local radial
    polynomial supplies their exact value/first/second velocity jets at this
    state; it is not a cached coefficient model or a trajectory approximation.
    Accepted tracing still calls the original orbit and collision maps.
    """
    r = jnp.linalg.norm(velocity)
    u = velocity / r
    xi = unit_b @ u
    _, P, T = rates
    diffusion = 2 * T * jnp.eye(3) + 2 * (P - T) * u[:, None] * u[None, :]
    A1, F = _particle_velocity_jacobians(
        velocity,
        unit_b,
        unit_gradient,
        rotation,
        electric,
        rates,
        rate_first,
        orbit=orbit,
    )
    la, lq = _particle_collision_generator(velocity, unit_b, rates, rate_first, rate_second)
    force = rotation @ velocity + electric
    values, convected = jax.jvp(
        _particle_ito,
        (velocity, unit_b, rates),
        (force, unit_gradient @ velocity, profile_rate + rate_first * (u @ electric)),
    )
    a, q = values
    oa, oq = convected
    _, _, mean2, cov2 = _particle_local_moments(velocity, unit_b, jnp.r_[rates, rate_first[1]])

    def extend(x):
        return jnp.concatenate((jnp.zeros((3,) + x.shape[1:]), x), axis=0)

    G = jnp.concatenate(
        (
            jnp.zeros((3, 3)),
            jnp.eye(3),
            u[None, :],
            (unit_b - xi * u)[None, :] / r,
            unit_b[None, :],
        )
    )
    mean = extend(oa - la + 2 * mean2) - _particle_flow_generator(
        velocity, unit_b, unit_gradient, rotation, electric, rates, orbit
    )
    covariance = jnp.pad(oq - lq + 2 * cov2, ((3, 0), (3, 0)))
    cross = (F + extend(A1)) @ diffusion @ G.T
    covariance = covariance - cross - cross.T
    mean = mean + 0.5 * tau * (F @ mean[3:6])
    covariance = (
        covariance
        + 0.5 * tau * (F @ covariance[3:6, :] + covariance[:, 3:6] @ F.T)
        + tau * tau / 3 * (F @ covariance[3:6, 3:6] @ F.T)
    )
    noise = (
        velocity_basis(velocity)
        * jnp.array([_diffusion_root(2 * T), _diffusion_root(2 * T), _diffusion_root(2 * P)])[
            None, :
        ]
    )
    gp, bp = G @ noise, F @ noise
    spread = tau * jnp.sum((gp + 0.5 * tau * bp) ** 2, axis=1) + tau**3 / 12 * jnp.sum(
        bp * bp, axis=1
    )
    scale = jnp.sqrt(jnp.maximum(spread, 1e-28))
    pairs = jnp.stack(
        [
            0.5 * tau * jnp.abs(covariance[i, j]) / (scale[i] * scale[j])
            for i in range(9)
            for j in range(i, 9)
        ]
    )
    linear = jnp.maximum(jnp.max(0.5 * tau * jnp.abs(mean) / scale), jnp.max(pairs))
    spatial_response = F[:3] @ noise
    quadratic = jnp.max(
        tau * jnp.sum(spatial_response * spatial_response, axis=1) / (3 * scale[:3] * scale[:3])
    )
    return (linear, quadratic, mean, covariance) if details else (linear, quadratic)
