"""Small accepted-path oracles; no long tracing or Monte Carlo runs in CI."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from solvax import orbit as rk
from solvax import split as s
from solvax.native_ad import _OrbitRecorder, replay_accepted, replay_accepted_split
from solvax.orbit import solve_rk
from solvax.orbit_cuda import prepare_orbit_kernel, prepare_split_kernel, scalar
from solvax.split import CollisionStep, solve_split


def kernels():
    def rhs(t, y, p):
        return p[0] * jnp.sin(y + 12 * t)

    def kick(t, y, h, dw, p):
        return CollisionStep(
            y - p[2] * h * y + p[1] * (0.7 + 0.1 * y) * dw,
            (h / (0.04 * jnp.exp(p[3]))) ** 2,
            jnp.array(0.0),
        )

    return rhs, kick


def settings(method="dopri8", segment=3):
    return dict(
        t1=0.4,
        dt0=0.3,
        ts=jnp.array([0.0, 0.0, 0.13, 0.4]),
        key=jax.random.key(71),
        noise_dim=1,
        method=method,
        rtol=1e-8,
        atol=1e-8,
        max_steps=64,
        max_orbit_steps=32,
        adjoint_checkpoint_steps=segment,
        adjoint_orbit_checkpoint_steps=segment,
        adjoint_max_accepted_steps=32,
        adjoint_max_orbit_steps=128,
    )


def cost(out):
    return jnp.sum(out.ys**2) + 0.3 * jnp.sum(out.y**2)


@pytest.mark.parametrize("method", ["dopri5", "dopri8"])
def test_split_reverse_matches_frozen_jvp_with_rejections(method):
    rhs, kick = kernels()
    p = jnp.array([0.8, 0.1, 0.2, 0.0])
    y = jnp.array([0.7])
    o = settings(method)
    out, tape = jax.jit(lambda p: solve_split(rhs, kick, y, p, _record_ad=True, **o))(p)
    assert out.status == 0 and out.stats.rejected > 0 and out.stats.orbit_rejected > 0

    def frozen(p):
        saved, terminal = replay_accepted_split(rhs, kick, y, p, tape, o["ts"], method=method)
        return jnp.sum(saved**2) + 0.3 * jnp.sum(terminal**2)

    value, gradient = jax.jit(
        jax.value_and_grad(lambda p: cost(solve_split(rhs, kick, y, p, adjoint="accepted", **o)))
    )(p)
    direction = jnp.array([0.2, -0.3, 0.4, 0.5])
    expected, tangent = jax.jit(lambda p, d: jax.jvp(frozen, (p,), (d,)))(p, direction)
    np.testing.assert_allclose(value, expected, rtol=3e-12)
    np.testing.assert_allclose(jnp.dot(gradient, direction), tangent, rtol=3e-10, atol=1e-11)
    assert gradient[3] == 0  # acceptance-only parameter is frozen


@pytest.mark.parametrize("method", ["dopri5", "dopri8"])
def test_orbit_dense_output_and_checkpoint_sizes(method):
    def rhs(t, y, p):
        return p * jnp.sin(y + t)

    y = jnp.array([0.7])
    p = jnp.array(0.3)
    o = dict(t1=0.4, dt0=0.12, ts=jnp.array([0.0, 0.031, 0.17, 0.4]), method=method, max_steps=32)
    out, tape = jax.jit(lambda p: solve_rk(rhs, y, p, _recorder=_OrbitRecorder(32, 3), **o))(p)

    def frozen(p):
        saved, terminal = replay_accepted(rhs, y, p, tape, o["ts"], method=method)
        return jnp.sum(saved**2) + 0.3 * jnp.sum(terminal**2)

    expected, tangent = jax.jvp(frozen, (p,), (jnp.ones_like(p),))
    for segment in (1, 3, 8):
        value, gradient = jax.jit(
            jax.value_and_grad(
                lambda p, segment=segment: cost(
                    solve_rk(rhs, y, p, adjoint="accepted", adjoint_checkpoint_steps=segment, **o)
                )
            )
        )(p)
        np.testing.assert_allclose(value, cost(out), rtol=3e-13)
        np.testing.assert_allclose(value, expected, rtol=3e-13)
        np.testing.assert_allclose(gradient, tangent, rtol=2e-10)


jax.config.update("jax_enable_x64", True)


def oscillator(t, y, args):
    return jnp.array([y[1], -y[0]])


def zero(t, y, args):
    return jnp.zeros_like(y)


def test_min_step_cannot_become_an_event():
    # Force repeated rejections at positive time. With no event function
    # the only possible early exit here is a step too small to advance t.
    def factory(refs, initial, invariant):
        def rhs(y):
            return jnp.ones_like(y)

        def error(y, embedded, scale):
            return jnp.where(jnp.max(y) > 0.5, scale, scale * 0)

        return rhs, error, None

    cuda = (
        jax.default_backend() == "gpu"
        and "cuda" in jax.devices()[0].client.platform_version.lower()
    )
    solve = prepare_orbit_kernel(
        (), factory, 1.0, [0.0, 1.0], 0.25, 1e-9, 1e-9, 512, state_size=2, interpret=not cuda
    )
    out = jax.jit(solve)(jnp.zeros(2), jnp.asarray(0.0))
    assert out.status == rk.RKStatus.MIN_STEP and not out.event_mask
    assert out.stats.rejected > 0 and 0.0 < out.t < 1.0
    assert np.isinf(out.ys[-1]).all()


def test_rate_limited_increment_and_budget():
    times = jnp.array([0.0, 0.25, 0.5])

    def run(max_steps):
        return s.solve_rate_limited(
            lambda t, y: jnp.ones_like(y),
            lambda t, y, h, dw: dw,
            jnp.zeros(1),
            jax.random.key(4),
            times,
            dtmin=0.125,
            step_limit=lambda y: 0.125,
            rtol=1.0e-6,
            atol=1.0e-6,
            max_steps=max_steps,
            noise_dim=1,
        )

    saved, t, y, bad = run(4)
    w = sum(jax.random.normal(jax.random.fold_in(jax.random.key(4), i), (1,)) for i in range(4))
    assert not bad and t == 0.5
    np.testing.assert_allclose(y, 0.5 + jnp.sqrt(0.125) * w, atol=1e-12)
    np.testing.assert_array_equal(saved[-1], y)
    saved, t, y, bad = run(3)
    assert bad and t < 0.5 and np.isnan(saved[-1]).all()


@pytest.mark.parametrize("method", ["dopri5", "dopri8"])
def test_adaptive_control_rejects_and_is_independent_of_saves(method):
    for controller in ("i", "pi"):
        opts = dict(
            t1=2.0,
            dt0=2.0,
            rtol=1e-10,
            atol=1e-10,
            method=method,
            controller=controller,
            max_steps=128,
            record_steps=True,
        )
        run = jax.jit(
            lambda saves, opts=opts: rk.solve_rk(
                oscillator, jnp.array([1.0, 0.0]), ts=saves, **opts
            )
        )
        a, b = run(jnp.array([0.0, 2.0])), run(jnp.linspace(0, 2, 9))
        assert a.status == b.status == rk.RKStatus.SUCCESS and a.stats.rejected > 0
        np.testing.assert_array_equal(a.stats, b.stats)
        np.testing.assert_array_equal(a.step_ts, b.step_ts)
        np.testing.assert_allclose(
            b.ys, jnp.stack((jnp.cos(b.ts), -jnp.sin(b.ts)), axis=1), atol=3e-8
        )
        loop = jax.jit(
            lambda opts=opts: rk.solve_rk(
                oscillator,
                jnp.array([1.0, 0.0]),
                ts=jnp.array([0.0, 2.0]),
                stage_execution="loop",
                **opts,
            )
        )()
        np.testing.assert_allclose(a.y, loop.y, atol=2e-12)


def test_fixed_clock_empty_duplicate_saves_and_zero_span():
    for solve in (rk.solve_rk45, rk.solve_dopri8):
        a = jax.jit(
            lambda solve=solve: solve(
                lambda t, y, a: jnp.ones_like(y),
                jnp.zeros(1),
                t0=0.2,
                t1=1.2,
                dt0=0.1,
                adaptive=False,
                ts=jnp.array([0.2, 0.2, 0.65, 1.2]),
                max_steps=10,
            )
        )()
        assert a.stats.accepted == 10 and a.status == 0
        np.testing.assert_allclose(a.ys[:, 0], a.ts - 0.2, atol=2e-15)
        z = solve(oscillator, jnp.array([1.0, 0.0]), t1=0.0, dt0=0.1, ts=[0.0, 0.0])
        assert z.stats.steps == 0
        np.testing.assert_array_equal(z.ys, [[1.0, 0.0], [1.0, 0.0]])
        assert solve(oscillator, jnp.array([1.0, 0.0]), t1=0.1, dt0=0.1).ys.shape == (0, 2)


def test_levelset_boolean_initial_and_simultaneous_events():
    def rhs(t, y, a):
        return jnp.ones_like(y)

    for event, root, expected in (
        ({"later": lambda t, y, a: 0.7 - y[0], "first": lambda t, y, a: 0.3 - y[0]}, True, 0.3),
        (lambda t, y, a: y[0] > 0.2, True, 0.4),
        (lambda t, y, a: 0.3 - y[0], False, 0.4),
        (lambda t, y, a: y[0], True, 0.0),
    ):
        out = rk.solve_rk(
            rhs,
            jnp.zeros(1),
            t1=1.0,
            dt0=0.4,
            adaptive=False,
            ts=[0.0, 0.1, 0.5, 1.0],
            event=event,
            root_find=root,
        )
        assert out.status == rk.RKStatus.EVENT
        np.testing.assert_allclose(out.t, expected, atol=2e-15)
        assert sum(map(bool, jax.tree_util.tree_leaves(out.event_mask))) == 1
        if expected == 0:
            assert np.isinf(out.ys).all()
    both = (lambda t, y, a: 0.3 - y[0],) * 2
    np.testing.assert_array_equal(
        rk.solve_rk(rhs, jnp.zeros(1), t1=1.0, dt0=0.4, event=both).event_mask, [True, False]
    )


def test_vmapped_particles_stop_independently():
    def one(v):
        return rk.solve_rk(
            lambda t, y, a: jnp.ones_like(y) * v,
            jnp.zeros(1),
            t1=1.0,
            dt0=0.1,
            event=lambda t, y, a: 0.3 - y[0],
            max_steps=32,
        )

    out = jax.jit(jax.vmap(one))(jnp.array([1.0, 0.1]))
    np.testing.assert_array_equal(out.status, [1, 0])
    np.testing.assert_allclose(out.t, [0.3, 1.0], atol=2e-15)


def test_work_limits_nonfinite_and_recovery():
    for adaptive in (False, True):
        out = rk.solve_rk(
            lambda t, y, a: jnp.full_like(y, jnp.nan),
            jnp.ones(1),
            t1=1.0,
            dt0=0.1,
            adaptive=adaptive,
            dtmin=0.1,
            max_steps=4,
        )
        assert out.status == rk.RKStatus.NONFINITE and out.t == 0
    assert (
        rk.solve_rk(oscillator, jnp.array([1.0, 0.0]), t1=10.0, dt0=0.1, max_steps=1).status
        == rk.RKStatus.MAX_STEPS
    )
    assert (
        rk.solve_rk(
            oscillator, jnp.array([1.0, 0.0]), t1=10.0, dt0=1.0, dtmin=1.0, atol=1e-15, rtol=0.0
        ).status
        == rk.RKStatus.MIN_STEP
    )

    def rhs(t, y, a):
        return jnp.where(t > 0.3, jnp.nan, jnp.ones_like(y))

    out = rk.solve_rk(rhs, jnp.zeros(1), t1=0.2, dt0=0.2, max_steps=128)
    assert out.status == 0
    bad = rk.solve_rk(
        oscillator, jnp.array([1.0, 0.0]), t1=1.0, dt0=0.1, event=lambda t, y, a: jnp.nan
    )
    assert bad.status == rk.RKStatus.NONFINITE


def test_static_input_and_event_contracts():
    base = dict(t1=1.0, dt0=0.1)
    invalid = [
        dict(method="rk4"),
        dict(controller="pid"),
        dict(stage_execution="x"),
        dict(max_steps=0),
        dict(max_steps=True),
        dict(dt0=0),
        dict(dt0=np.inf),
        dict(t0=np.nan),
        dict(t1=-1),
        dict(dtmin=-1),
        dict(dtmax=-1),
        dict(dtmin=0.2),
        dict(dtmin=0.1, dtmax=0.01),
        dict(atol=0),
        dict(rtol=-1),
        dict(ts=[0.7, 0.2]),
        dict(ts=[2.0]),
        dict(ts=[[0.0]]),
        dict(t0=[0.0]),
        dict(controller="pi", pcoeff=-1),
        dict(controller="pi", icoeff=0),
        dict(controller="pi", pcoeff=[0.4]),
        dict(event=lambda t, y, a: jnp.ones(2)),
        dict(event=lambda t, y, a: jnp.asarray(1)),
        dict(error_norm=lambda *a: jnp.ones(2)),
    ]
    for change in invalid:
        with pytest.raises(ValueError):
            rk.solve_rk(oscillator, jnp.array([1.0, 0.0]), **(base | change))
    for y in ([], [[1.0]], jnp.array([1j])):
        with pytest.raises(ValueError):
            rk.solve_rk(oscillator, y, **base)


def test_split_kernel_reports_stalled_clock_separately_from_events():
    def factory(refs, y0):
        z = scalar(y0, 7)
        marker = scalar(y0, 0)

        def limit(t, y):
            return jnp.where(t == 0, 0.5, marker)

        return (
            lambda y: jnp.zeros_like(y),
            lambda y, h, dw: (y, z, z),
            lambda y, err, v, b: z,
            lambda y: marker + 1.0,
            limit,
        )

    cuda = (
        jax.default_backend() == "gpu"
        and "cuda" in jax.devices()[0].client.platform_version.lower()
    )
    solve = prepare_split_kernel(
        (),
        factory,
        [0.0, 0.5, 1.0],
        adaptive=True,
        dt0=0.5,
        dtmax=0.5,
        speed=1.0,
        max_steps=4,
        max_orbit_steps=4,
        max_pending=2,
        interpret=not cuda,
    )
    initial = jnp.zeros((4, 8)).at[:, 0].set(jnp.array([1e-24, 0.0, -1.0, 0.5]))
    keys = jax.random.split(jax.random.PRNGKey(42), 4)
    _, _, end, stats, status = jax.jit(jax.vmap(solve))(initial, keys)
    np.testing.assert_array_equal(
        status,
        [
            s.SplitStatus.MIN_STEP,
            s.SplitStatus.INVALID_INPUT,
            s.SplitStatus.EVENT,
            s.SplitStatus.SUCCESS,
        ],
    )
    np.testing.assert_array_equal(end, [0.5, 0.5, 0.0, 1.0])
    np.testing.assert_array_equal(stats[:, 1], [1, 1, 0, 2])


def test_frozen_pitch_variance_normalizes_poles_without_changing_the_defect():
    from solvax.moments import collision_jet, guiding_center_budget, moment_defect

    rate = 2.0
    point = jnp.zeros(3)
    orbit = (jnp.zeros(5), jnp.zeros((5, 2)), jnp.zeros((5, 2)))

    def radial(r, x):
        return jnp.array([0.0, 0.0, jnp.sqrt(rate)])

    def budget(xi, tau, expanded):
        vel = jnp.array([1.0, xi])
        return jnp.stack(
            guiding_center_budget(orbit, vel, radial, point, point, tau, expanded=expanded)
        )

    tau = jnp.array([1e-5, 0.1, 4.0])
    # At either pole the true pitch variance is O(tau^2), even though
    # the instantaneous noise is zero. The defect is still -rate^2.
    u = np.exp(-rate * np.asarray(tau))
    variance = np.expm1(-rate * np.asarray(tau)) ** 2 * (1 + 2 * u) / 3
    for xi in (-1.0, 1.0):
        jet = collision_jet(radial, 1.0, xi, point, point)
        defect = moment_defect(None, jnp.array([1.0, xi]), jet, orbit_jet=orbit)
        assert jet.noise[1] == 0
        assert defect.covariance[-1, -1] == pytest.approx(-(rate**2))
        for expanded in (False, True):
            actual = jax.vmap(budget, in_axes=(None, 0, None))(xi, tau, expanded)
            np.testing.assert_allclose(actual[:, 0], 0.5 * tau * rate**2 / variance, rtol=1e-12)
            np.testing.assert_array_equal(actual[:, 1], 0.0)
            assert np.isfinite(jax.jacfwd(budget)(xi, 0.1, expanded)).all()


def test_moment_predictor_transports_brownian_flight_and_converts_units():
    from solvax.moments import guiding_center_budget, velocity_jet

    def radial(speed, point):
        return jnp.array([0.0, 2.0, 0.0])

    def flight(vel):
        return jnp.array([vel[0], 0.0, 0.0, 0.0, 0.0])

    def budget(t, y, args, tau):
        orbit = velocity_jet(flight, y)
        return guiding_center_budget(orbit, y, radial, jnp.zeros(3), jnp.zeros(3), tau)

    vel = jnp.array([2.0, 0.5])
    predict = s.moment_step_limit(budget, frequency=2.0, tolerance=0.01, reference_time=0.005)
    for t in (0.0, 0.02):
        tau = max(0.005, 2 * t)
        # The missing integrated velocity noise gives these two analytic coefficients.
        expected = np.array([1.5 / tau, 1 / tau**2])
        np.testing.assert_allclose(budget(t, vel, None, tau), expected, rtol=2e-14)
        h = 2 * jax.jit(predict)(t, vel, None)
        assert expected[0] * h + expected[1] * h**2 == pytest.approx(0.008)
    capped = s.moment_step_limit(lambda *args: (0.0, 0.0), frequency=2.0, cap=0.25)
    assert capped(0.0, vel, None) == 0.125
    for name in ("frequency", "reference_time", "tolerance", "cap"):
        with pytest.raises(ValueError, match=name):
            s.moment_step_limit(budget, **{name: 0.0})


def test_moment_controller_limits_kicks_and_preserves_accepted_gradient():
    def rhs(t, y, p):
        return jnp.zeros_like(y)

    def kick(t, y, h, dw, p):
        return CollisionStep(y + h * p[0], 0.0, 0.0)

    def solve(p, **kw):
        return solve_split(
            rhs,
            kick,
            jnp.zeros(1),
            p,
            t1=0.25,
            dt0=0.25,
            ts=jnp.array([0.0, 0.25]),
            key=jax.random.key(7),
            noise_dim=1,
            collision_controller="moments",
            max_steps=16,
            max_orbit_steps=8,
            adjoint_max_accepted_steps=16,
            adjoint_max_orbit_steps=32,
            **kw,
        )

    p = jnp.array([2.0, 1.0])
    with pytest.raises(ValueError, match="step_limit"):
        solve(p)
    # 0.8 * 0.15625 / 2 = 1/16 in solver time. Only the predictor reads p[1].
    predict = s.moment_step_limit(
        lambda t, y, p, tau: (p[1], 0.0), frequency=2.0, tolerance=0.15625
    )
    out = jax.jit(lambda x: solve(x, step_limit=predict))(p)
    assert out.status == 0 and out.stats.accepted == 4 and out.stats.rejected == 0
    value, grad = jax.jit(
        jax.value_and_grad(lambda x: solve(x, step_limit=predict, adjoint="accepted").y[0])
    )(p)
    np.testing.assert_allclose(value, 0.5, atol=1e-13)
    np.testing.assert_allclose(grad, [0.25, 0.0], atol=1e-13)


def test_adaptive_rejection_keeps_the_original_wiener_path():
    model = s.CollisionErrorModel(0.0, 0.5, 0.5, 0.3, 0.0, 0.0, 0.2, jnp.array(0))
    for controller in ("conservative", "paper", "candidate"):

        def one(key, controller=controller):
            def kick(t, y, h, dw, a):
                ed, es = s.collision_error_estimates(model, h, dw)
                return s.CollisionStep(y + dw, ed, es, model)

            out = s.solve_split(
                zero,
                kick,
                jnp.zeros(1),
                t1=1.0,
                dt0=1.0,
                dtmax=1.0,
                ts=jnp.array([1.0]),
                key=key,
                noise_dim=1,
                method="dopri5",
                collision_controller=controller,
                max_steps=256,
            )
            _, draw = jax.random.split(key)
            return out, jax.random.normal(draw, (1,), dtype=jnp.float64)

        out, parent = jax.jit(jax.vmap(one))(jax.random.split(jax.random.PRNGKey(25), 8))
        assert np.all(out.status == 0) and np.all(out.stats.rejected > 0)
        assert np.max(out.stats.max_accepted_error) <= 1
        np.testing.assert_allclose(out.y, parent, atol=1e-12, rtol=0)

    def refined(key):
        def kick(t, y, h, w, a):
            return s.CollisionStep(y + w, (h / 0.15) ** 2, 0.0)

        return s.solve_split(
            zero,
            kick,
            jnp.zeros(1),
            t1=1.0,
            dt0=1.0,
            ts=jnp.array([1.0]),
            key=key,
            noise_dim=1,
            combined_error_norm=lambda a, b: jnp.max(jnp.abs(a - b)),
            method="dopri5",
        )

    keys = jax.random.split(jax.random.PRNGKey(15), 4)
    out = jax.jit(jax.vmap(refined))(keys)
    draws = jax.vmap(lambda k: jax.random.normal(jax.random.split(k)[1], (1,), dtype=jnp.float64))(
        keys
    )
    assert (
        np.all(out.status == 0)
        and np.all(out.stats.rejected > 0)
        and np.all(out.stats.peak_pending >= 2)
    )
    np.testing.assert_allclose(out.y, draws, atol=2e-14, rtol=0)
