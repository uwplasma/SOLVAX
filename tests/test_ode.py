import math
from fractions import Fraction

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import solvax.ode as ode
from solvax import (
    BS3_2,
    DOPRI5_4,
    PAIRS,
    RK4_2,
    PIController,
    erk_dense,
    erk_integrate,
    erk_step,
    erk_terminal,
    error_norm,
    step_factor,
)

jax.config.update("jax_enable_x64", True)


def oscillator(t, y):
    return jnp.stack([y[1], -y[0]])


def exact(t):
    return jnp.array([np.cos(t), -np.sin(t)])


Y0 = jnp.array([1.0, 0.0])


def advance(pair, n, t_end=2.0):
    h = t_end / n
    y = Y0
    for i in range(n):
        y, _, _ = erk_step(oscillator, i * h, y, h, pair)
    return float(jnp.abs(y - exact(t_end)).max())


@pytest.mark.parametrize("pair", list(PAIRS.values()), ids=list(PAIRS))
def test_observed_order_matches_tableau(pair):
    if pair.order >= 8:
        # 40 steps reach rounding here; on a longer horizon the linear oscillator shows about
        # 8.8, as the z^9 coefficient of DOPRI8's stability polynomial is 0.9987/9!.
        e1, e2 = advance(pair, 60, 30.0), advance(pair, 120, 30.0)
        assert pair.order - 0.15 <= np.log2(e1 / e2) <= pair.order + 1
        return
    e1, e2 = advance(pair, 40), advance(pair, 80)
    assert np.log2(e1 / e2) == pytest.approx(pair.order, abs=0.15)


def graft(tree):
    """Every tree with one leaf more than ``tree``, a sorted tuple of its subtrees."""
    yield tuple(sorted((*tree, ())))
    for i, sub in enumerate(tree):
        for grown in graft(sub):
            yield tuple(sorted((*tree[:i], grown, *tree[i + 1 :])))


def size(tree):
    return 1 + sum(map(size, tree))


def density(tree):
    return size(tree) * math.prod(map(density, tree))


def stage_weights(a, tree):
    return math.prod((a @ stage_weights(a, sub) for sub in tree), start=np.ones(len(a)))


@pytest.mark.parametrize("pair", list(PAIRS.values()), ids=list(PAIRS))
def test_order_conditions_hold_on_every_rooted_tree(pair):
    # Order p needs sum_i b_i Phi_i(t) = 1/gamma(t) for each rooted tree t of up to p vertices
    # (Butcher 1963). Both weight rows meet their order and miss a condition of the next one.
    trees = [{()}]
    while len(trees) < 9:
        trees.append({grown for tree in trees[-1] for grown in graft(tree)})
    assert [len(level) for level in trees] == [1, 1, 2, 4, 9, 20, 48, 115, 286]  # OEIS A000081
    a = np.zeros((len(pair.b), len(pair.b)))
    for i, row in enumerate(pair.a, 1):
        a[i, : len(row)] = row
    np.testing.assert_allclose(a.sum(1), pair.c, rtol=0, atol=1e-14)
    b = np.array(pair.b)
    for weights, order in ((b, pair.order), (b - np.array(pair.e), pair.embedded_order)):
        defects = [
            max(abs(weights @ stage_weights(a, tree) - 1 / density(tree)) for tree in level)
            for level in trees[: order + 1]
        ]
        assert max(defects[:-1]) < 1e-14 and defects[-1] > 1e-8


@pytest.mark.parametrize("pair", list(PAIRS.values()), ids=list(PAIRS))
def test_embedded_estimate_tracks_embedded_error(pair):
    # The estimate is the difference of two solutions, so it scales as h^(q+1).
    h1, h2 = 0.2, 0.1
    err = [float(jnp.abs(erk_step(oscillator, 0.0, Y0, h, pair)[1]).max()) for h in (h1, h2)]
    assert np.log2(err[0] / err[1]) == pytest.approx(pair.embedded_order + 1, abs=0.4)


@pytest.mark.parametrize("pair", list(PAIRS.values()), ids=list(PAIRS))
def test_stability_polynomial_on_the_linear_test_equation(pair):
    # On y' = lam y one step multiplies y by a polynomial R(z), z = h lam, whose coefficients
    # b^T A^(j-1) 1 equal 1/j! up to j = order (Hairer, Norsett and Wanner, Solving ODEs I,
    # II.2); the same holds for the embedded solution up to its order. For DOPRI5,
    # R(z) = 1 + z + ... + z^5/120 + z^6/600 (Hairer and Wanner, Solving ODEs II, IV.2).
    z = jnp.exp(2j * np.pi * jnp.arange(16) / 16)  # coefficients by a discrete Fourier transform
    y_new, err, _ = erk_step(lambda t, y: z * y, 0.0, jnp.ones(16, complex), 1.0, pair)
    taylor = 1.0 / np.cumprod([1.0, *range(1, 16)])
    rk, embedded = (np.real(np.fft.fft(np.asarray(r))) / 16 for r in (y_new, y_new - err))
    p, q = pair.order, pair.embedded_order
    np.testing.assert_allclose(rk[: p + 1], taylor[: p + 1], rtol=0, atol=1e-14)
    np.testing.assert_allclose(embedded[: q + 1], taylor[: q + 1], rtol=0, atol=1e-14)
    assert abs(rk[p + 1] - taylor[p + 1]) > 1e-3 * taylor[p + 1]  # the order is not higher
    if pair is DOPRI5_4:
        np.testing.assert_allclose(rk[6:], [1 / 600, *[0.0] * 9], rtol=0, atol=1e-14)


@pytest.mark.parametrize("pair", list(PAIRS.values()), ids=list(PAIRS))
def test_update_rounds_y_once(pair):
    # y + h sum_i b_i k_i with the increment summed first is within about half an ulp of y
    # of the exact value; adding the terms to y one at a time reached 2.9 ulp.
    rng = np.random.default_rng(0)
    y, k = rng.uniform(1.0, 2.0, 256), rng.uniform(-1.0, 1.0, 256)
    h = 2.0**-6  # t = c_i h is exact, so the stage values k (1 + t) are reproduced bitwise
    y_new = np.asarray(erk_step(lambda t, _: k * (1.0 + t), 0.0, jnp.asarray(y), h, pair)[0])
    stages = [k * (1.0 + c * h) for c in pair.c]
    for j in range(y.size):
        increment = sum(Fraction(b) * Fraction(s[j]) for b, s in zip(pair.b, stages, strict=True))
        exact = Fraction(y[j]) + Fraction(h) * increment
        assert abs(Fraction(y_new[j]) - exact) <= 0.55 * Fraction(np.spacing(y_new[j]))


@pytest.mark.parametrize("pair", [BS3_2, DOPRI5_4])
def test_fsal_stage_is_the_next_first_stage(pair):
    y_new, _, k_last = erk_step(oscillator, 0.0, Y0, 0.1, pair)
    np.testing.assert_allclose(k_last, oscillator(0.1, y_new), atol=1e-14)
    y2, _, _ = erk_step(oscillator, 0.1, y_new, 0.1, pair, k1=k_last)
    y2_ref, _, _ = erk_step(oscillator, 0.1, y_new, 0.1, pair)
    np.testing.assert_allclose(y2, y2_ref, atol=1e-14)


def test_project_applies_to_stages_only():
    calls = []

    def project(x):
        calls.append(1)
        return x

    erk_step(oscillator, 0.0, Y0, 0.1, RK4_2, project=project)
    assert len(calls) == 3


@pytest.mark.gpu
@pytest.mark.parametrize("pair", list(PAIRS.values()), ids=list(PAIRS))
def test_integrate_meets_tolerance_and_counts_work(pair):
    sol = erk_integrate(oscillator, Y0, 0.0, 10.0, pair=pair, rtol=1e-8, atol=1e-10)
    assert float(sol.t) == 10.0
    assert float(jnp.abs(sol.y - exact(10.0)).max()) < 1e-5
    assert int(sol.steps) > 0 and int(sol.evals) > int(sol.steps)


def test_integrate_rejects_and_recovers_from_a_large_first_step():
    sol = erk_integrate(oscillator, Y0, 0.0, 5.0, pair=DOPRI5_4, rtol=1e-9, atol=1e-12, h0=2.0)
    assert int(sol.rejected) > 0
    assert float(jnp.abs(sol.y - exact(5.0)).max()) < 1e-6


def test_error_norm_weights_pytree():
    y = {"a": jnp.ones(3), "b": jnp.ones(1)}
    err = {"a": jnp.full(3, 2e-3), "b": jnp.full(1, 2e-3)}
    assert float(error_norm(err, y, y, 1e-3, 0.0)) == pytest.approx(2.0)


def test_step_factor_shrinks_above_tolerance_and_clips():
    ctrl = PIController()
    assert float(step_factor(ctrl, jnp.asarray(4.0), jnp.asarray(1.0), 2)) < 1.0
    assert float(step_factor(ctrl, jnp.asarray(0.5), jnp.asarray(1.0), 2)) > 1.0
    assert float(step_factor(ctrl, jnp.asarray(0.0), jnp.asarray(1.0), 2)) == pytest.approx(
        ctrl.fac_max
    )
    assert float(step_factor(ctrl, jnp.asarray(1e30), jnp.asarray(1.0), 2)) == pytest.approx(
        ctrl.fac_min
    )


def test_scan_compatible():
    def run(y):
        def body(carry, _):
            return erk_step(oscillator, 0.0, carry, 0.01, RK4_2)[0], None

        return jax.lax.scan(body, y, None, length=5)[0]

    assert np.isfinite(np.asarray(jax.jit(run)(Y0))).all()


@pytest.mark.skipif(jax.__version_info__ < (0, 6), reason="no barrier before JAX 0.6")
def test_stage_values_are_stored_on_cpu_only(monkeypatch):
    # One barrier per stage when lowered for CPU, none for GPU, and the same values.
    def run(y):
        return erk_step(lambda t, u: jnp.roll(u, 1) - u * t, 0.0, y, 0.1, DOPRI5_4)[0]

    y = jnp.linspace(0.0, 1.0, 64)
    for platform, barriers in (("cpu", 6), ("cuda", 0)):
        text = jax.jit(run).trace(y).lower(lowering_platforms=(platform,)).as_text()
        assert text.count("optimization_barrier") == barriers
    stored = jax.jit(run)(y)
    monkeypatch.setattr(ode, "_store_on_cpu", lambda k: k)
    np.testing.assert_array_equal(stored, jax.jit(run)(y))


def test_dopri8_dense_local_error_scales_as_h6_and_matches_step_endpoints():
    errors = []
    for h in (0.5, 0.25):
        y_new, _, ks = erk_step(oscillator, 0.0, Y0, h, ode.DOPRI8_7, stages=True)
        np.testing.assert_allclose(erk_dense(ode.DOPRI8_7, Y0, h, ks, 1.0), y_new, atol=1e-14)
        np.testing.assert_allclose(erk_dense(ode.DOPRI8_7, Y0, h, ks, 0.0), Y0, atol=0)
        mid = erk_dense(ode.DOPRI8_7, Y0, h, ks, 0.4)
        errors.append(float(jnp.abs(mid - exact(0.4 * h)).max()))
    assert np.log2(errors[0] / errors[1]) == pytest.approx(6, abs=0.3)
    assert errors[1] < 1e-9


def test_dopri8_dense_interior_is_exact_through_degree_five_in_the_solution():
    pair = ode.DOPRI8_7
    powers = jnp.arange(6)
    initial = jnp.zeros(6)
    fraction = 0.4
    errors = []
    for h in (1.0, 0.5):
        _, _, stages = erk_step(
            lambda t, y: t**powers, 0.0, initial, h, pair, stages=True, unroll=False
        )
        want = (fraction * h) ** (powers + 1) / (powers + 1)
        error = np.abs(erk_dense(pair, initial, h, stages, fraction) - want)
        np.testing.assert_allclose(error[:5], 0.0, rtol=0.0, atol=1e-14)
        errors.append(error[5])
    assert errors[0] > 1e-6
    assert errors[0] / errors[1] == pytest.approx(2**6, rel=1e-10)


def test_dopri8_dense_preserves_leaf_precision_with_x64_enabled():
    pair = ode.DOPRI8_7
    h = 0.125
    fraction = 0.4
    initial = (Y0.astype(jnp.float32), Y0.astype(jnp.float64))

    def rhs(t, state):
        return jax.tree.map(lambda leaf: oscillator(t, leaf), state)

    @jax.jit
    def sample(state):
        _, _, stages = erk_step(rhs, 0.0, state, h, pair, stages=True, unroll=False)
        return erk_dense(pair, state, h, stages, fraction)

    single, double = sample(initial)
    assert single.dtype == jnp.float32
    assert double.dtype == jnp.float64
    np.testing.assert_allclose(single, exact(h * fraction), rtol=0.0, atol=1e-6)
    np.testing.assert_allclose(double, exact(h * fraction), rtol=0.0, atol=3e-11)


def test_dense_output_needs_a_tableau_that_has_it():
    _, _, ks = erk_step(oscillator, 0.0, Y0, 0.1, RK4_2, stages=True)
    assert ks.shape == (4, 2)
    with pytest.raises(ValueError, match="no dense output"):
        erk_dense(RK4_2, Y0, 0.1, ks, 0.5)


@pytest.mark.parametrize("pair", list(PAIRS.values()), ids=list(PAIRS))
def test_rolled_stage_loop_matches_the_unrolled_stages(pair):
    def f(t, y):
        return jnp.stack([y[1], -y[0] * (1 + t)])

    y = jnp.array([1.0, 0.3])
    for got, want in zip(
        erk_step(f, 0.1, y, 0.3, pair, stages=True, unroll=False),
        erk_step(f, 0.1, y, 0.3, pair, stages=True),
        strict=True,
    ):
        np.testing.assert_allclose(got, want, atol=1e-15)
    k1 = f(0.1, y)
    np.testing.assert_allclose(
        erk_step(f, 0.1, y, 0.3, pair, k1=k1, unroll=False)[2],
        erk_step(f, 0.1, y, 0.3, pair, k1=k1)[2],
        atol=1e-15,
    )
    options = {"project": lambda x: x * 0.5, "stages": True}
    for got, want in zip(
        erk_step(f, 0.1, y, 0.3, pair, unroll=False, **options),
        erk_step(f, 0.1, y, 0.3, pair, **options),
        strict=True,
    ):
        np.testing.assert_allclose(got, want, atol=1e-15)


@pytest.mark.filterwarnings("error:scatter inputs have incompatible types:FutureWarning")
@pytest.mark.parametrize("project", [None, lambda y: y * 0.5], ids=["plain", "projected"])
def test_rolled_stage_loop_promotes_float32_state_with_float64_step(project):
    y = Y0.astype(jnp.float32)
    h = jnp.asarray(0.2, dtype=jnp.float64)
    kwargs = {"project": project, "stages": True}
    reference = erk_step(oscillator, 0.0, y, h, ode.DOPRI8_7, **kwargs)
    rolled = jax.jit(
        lambda state: erk_step(oscillator, 0.0, state, h, ode.DOPRI8_7, unroll=False, **kwargs)
    )(y)
    for got, want in zip(rolled, reference, strict=True):
        assert got.dtype == want.dtype == jnp.float64
        np.testing.assert_allclose(got, want, rtol=0.0, atol=1e-8)


@pytest.mark.filterwarnings("error:scatter inputs have incompatible types:FutureWarning")
def test_rolled_stage_loop_keeps_explicit_float32_stage_times():
    t = jnp.asarray(0.0, dtype=jnp.float32)
    h = jnp.asarray(0.2, dtype=jnp.float32)
    y = Y0.astype(jnp.float32)

    def rhs(time, state):
        return (1.0 + time) * oscillator(time, state)

    reference = erk_step(rhs, t, y, h, ode.DOPRI8_7, stages=True)
    rolled = erk_step(rhs, t, y, h, ode.DOPRI8_7, stages=True, unroll=False)
    for got, want in zip(rolled, reference, strict=True):
        assert got.dtype == want.dtype == jnp.float32
        np.testing.assert_allclose(got, want, rtol=0.0, atol=5e-7)


def test_dopri8_rolled_fsal_reuses_unprojected_endpoint_derivative():
    pair = ode.DOPRI8_7
    h = 0.2

    def project(y):
        return y * 0.5

    y_new, _, stages = erk_step(
        oscillator, 0.0, Y0, h, pair, project=project, stages=True, unroll=False
    )
    np.testing.assert_allclose(stages[-1], oscillator(h, y_new), rtol=0.0, atol=1e-15)
    y_cached, _, _ = erk_step(
        oscillator, h, y_new, h, pair, k1=stages[-1], project=project, unroll=False
    )
    y_fresh, _, _ = erk_step(oscillator, h, y_new, h, pair, project=project, unroll=False)
    np.testing.assert_allclose(y_cached, y_fresh, rtol=0.0, atol=1e-15)
    _, _, reference_stages = erk_step(oscillator, 0.0, Y0, h, pair, project=project, stages=True)
    np.testing.assert_allclose(
        erk_dense(pair, Y0, h, stages, 0.4),
        erk_dense(pair, Y0, h, reference_stages, 0.4),
        rtol=0.0,
        atol=1e-15,
    )


@pytest.mark.parametrize("pair", [DOPRI5_4, ode.DOPRI8_7])
def test_terminal_replay(pair):
    def rhs(t, y, rate):
        return -rate * y

    def solve(x, limit=127):
        return ode.erk_terminal(
            rhs,
            x[:1],
            x[1],
            0.0,
            2.0,
            h0=2.0,
            pair=pair,
            rtol=1e-9,
            atol=1e-9,
            max_steps=limit,
            segment=7,
        )[0]

    x = jnp.array([1.5, 1.2], dtype=jnp.float64)
    ref = erk_integrate(
        lambda t, y: rhs(t, y, x[1]), x[:1], 0.0, 2.0, pair=pair, h0=2.0, rtol=1e-9, atol=1e-9
    )
    assert ref.rejected > 0
    y, g = jax.jit(jax.value_and_grad(solve))(x)
    np.testing.assert_allclose(y, ref.y[0], atol=1e-13)
    expected = np.exp(-2.4) * np.array([1.0, -3.0])
    np.testing.assert_allclose(g, expected, atol=2e-8)
    np.testing.assert_allclose(jax.jacfwd(solve)(x), expected, atol=2e-8)
    bad, grad = jax.value_and_grad(lambda z: solve(z, 1))(x)
    assert jnp.isnan(bad) and jnp.all(jnp.isnan(grad))

    batch = jnp.stack([x, x])
    grad_batch = jax.grad(lambda points: jax.vmap(solve)(points).sum())(batch)
    np.testing.assert_allclose(grad_batch, np.stack([expected, expected]), atol=2e-8)


def test_terminal_mixed_parameter_dtype_and_batch_failure():
    def terminal(rate):
        return ode.erk_terminal(
            lambda t, y, p: -p.astype(y.dtype) * y,
            jnp.float32(1),
            rate,
            0.0,
            np.float64(0.1),
            h0=0.1,
            max_steps=1,
        )

    values, gradients = jax.vmap(jax.value_and_grad(terminal))(jnp.array([0.0, 100.0], jnp.float64))
    assert values[0] == 1
    np.testing.assert_allclose(gradients[0], -0.1, atol=1e-6)
    assert jnp.isnan(values[1]) and jnp.isnan(gradients[1])
    with pytest.raises(TypeError, match="float32 or float64"):
        ode.erk_terminal(lambda t, y, p: y, jnp.float16(1), (), 0.0, 1.0)


@pytest.mark.parametrize("t0,t1,h0", [(1e8, 1e8 + 1, None), (0.0, 1.0, 1e-60)])
def test_terminal_rejects_collapsed_float32_grid(t0, t1, h0):
    with pytest.raises(ValueError, match="interval"):
        ode.erk_terminal(lambda t, y, p: y, jnp.float32(1), (), t0, t1, h0=h0)


def test_forced_terminal_state_and_parameter_gradient():
    def rhs(t, y, p):
        return -p * y + jnp.sin(t)

    def loss(x):
        return erk_terminal(rhs, x[:2], x[2], 0.0, 1.0, rtol=1e-10, atol=1e-12).sum()

    def adaptive(x):
        return erk_integrate(
            lambda t, y: rhs(t, y, x[2]), x[:2], 0.0, 1.0, rtol=1e-10, atol=1e-12
        ).y.sum()

    x = jnp.array([1.0, 2.0, 0.7], dtype=jnp.float64)
    value, grad = jax.jit(jax.value_and_grad(loss))(x)
    np.testing.assert_allclose(value, adaptive(x), rtol=1e-13)
    for h in (1e-4, 1e-5):
        fd = jax.vmap(lambda d, h=h: (adaptive(x + h * d) - adaptive(x - h * d)) / (2 * h))(
            jnp.eye(3)
        )
        np.testing.assert_allclose(grad, fd, rtol=1e-8)


def test_terminal_python_scalar_tangent():
    def solve(a):
        return erk_terminal(
            lambda t, y, p: -p * y,
            jnp.array([1.2]),
            a,
            0.0,
            1.0,
            rtol=1e-9,
            atol=1e-10,
            max_steps=64,
        )[0]

    a = jnp.array(1.3, dtype=jnp.float64)
    value, tangent = jax.jvp(solve, (a,), (1.0,))
    fd = (solve(a + 1e-4) - solve(a - 1e-4)) / 2e-4
    np.testing.assert_allclose(tangent, [-value, fd, jax.grad(solve)(a)], rtol=1e-7)


def test_terminal_rejects_stalled_initial_time():
    with pytest.raises(ValueError, match="interval"):
        erk_terminal(lambda t, y, p: y, jnp.float32(1), (), 1e6, 1e6 + 0.25)


def test_tuple_state_error_norm():
    errors = (jnp.array([1.0, 2.0]), (jnp.array(3j),))
    value = ode.error_norm(errors, errors, errors, 0.0, 1.0)
    np.testing.assert_allclose(value, np.sqrt(14 / 3))


@pytest.mark.parametrize("pair", [DOPRI5_4, BS3_2, RK4_2, ode.DOPRI8_7])
def test_adaptive_scan_gradient(pair):
    def solve(x, scan):
        def rhs(t, y):
            return {"q": y["v"], "v": -x[0] * y["q"] + jnp.sin(t)}

        return erk_integrate(
            rhs,
            {"q": x[1], "v": x[2]},
            0.0,
            2.0,
            pair=pair,
            h0=2.0,
            rtol=1e-4,
            atol=1e-6,
            max_steps=128,
            scan=scan,
        )

    def loss(x, scan):
        sol = solve(x, scan)
        return sol.y["q"] + 0.3 * sol.y["v"], (sol.steps, sol.rejected)

    x = jnp.array([1.3, 1.1, 0.2])
    original, current = solve(x, False), solve(x, True)
    assert current.rejected > 0 and current.t == 2.0
    for a, b in zip(jax.tree.leaves(original), jax.tree.leaves(current), strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-11)
    g = jax.jit(jax.grad(lambda z: loss(z, True)[0]))(x)
    forward = jax.jacfwd(lambda z: loss(z, False)[0])(x)
    np.testing.assert_allclose(g, forward, rtol=1e-9, atol=1e-11)
    evaluate = jax.jit(lambda z: loss(z, False))
    for h in (1e-4, 1e-5):
        fd = []
        for d in np.eye(3):
            a, ca = evaluate(x + h * d)
            b, cb = evaluate(x - h * d)
            assert ca == cb == (original.steps, original.rejected)
            fd.append((a - b) / (2 * h))
        np.testing.assert_allclose(g, fd, rtol=2e-6, atol=1e-8)


def test_adaptive_scan_zero_error():
    def end(p):
        return erk_integrate(
            lambda t, y: p * y, jnp.array(2.0), 0.0, 1.0, max_steps=16, scan=True
        ).y

    np.testing.assert_allclose(jax.jit(jax.grad(end))(0.0), 2.0, rtol=1e-12)


def test_adaptive_scan_exhaustion():
    def solve(p):
        return erk_integrate(
            lambda t, y: p * y,
            jnp.array([1.0]),
            0.0,
            1.0,
            h0=1.0,
            max_steps=1,
            rtol=1e-10,
            scan=True,
        )

    result = solve(5.0)
    assert result.t == 0 and result.steps == 0 and result.rejected == 1
    np.testing.assert_array_equal(result.y, [1.0])
    assert jax.grad(lambda p: solve(p).y[0])(5.0) == 0.0


@pytest.mark.parametrize("budget", [8, 128])
def test_mixed_scan_matches_individual_weak_scalar_solves(budget):
    rates = jnp.array([0.0, 0.05, 0.7, 4.0, 20.0])

    def solve(p, scan):
        sol = erk_integrate(
            lambda t, y: -p * y,
            jnp.array(1.0),
            0.0,
            1.0,
            h0=1.0,
            max_steps=budget,
            scan=scan,
        )
        return sol.y, (sol.t, sol.steps, sol.rejected)

    def batch(x):
        y, aux = jax.vmap(lambda p: solve(p, True))(x)
        return y.sum(), (y, *aux)

    (_, (y, t, a, r)), g = jax.jit(jax.value_and_grad(batch, has_aux=True))(rates)
    assert t[0] == 1 and r[0] == 0 and r[-1] > 0
    assert bool(t[-1] == 1) == (budget == 128)
    single = jax.jit(lambda p: solve(p, False))
    for i, p in enumerate(rates):
        v, aux = single(p)
        np.testing.assert_allclose([y[i], t[i], a[i], r[i]], [v, *aux], atol=1e-12)
        h = 1e-4
        hi, chi = single(p + h)
        lo, clo = single(p - h)
        assert chi[1:] == clo[1:] == aux[1:]
        np.testing.assert_allclose(g[i], (hi - lo) / (2 * h), atol=5e-9)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("scan", [False, True])
def test_weak_initial_state_follows_typed_rate(dtype, scan):
    def solve(rate):
        return ode.erk_integrate(
            lambda t, y: -rate * y, 1.0, 0.0, 1.0, h0=1.0, max_steps=128, scan=scan
        )

    p = jnp.asarray(0.7, dtype)
    sol = jax.jit(solve)(p)
    assert sol.y.dtype == sol.t.dtype == dtype
    assert sol.t == 1
    np.testing.assert_allclose(sol.y, np.exp(-0.7), rtol=2e-6)
    if scan:
        g = jax.jit(jax.grad(lambda rate: solve(rate).y))(p)
        np.testing.assert_allclose(g, -np.exp(-0.7), rtol=1e-5)


def test_weak_real_initial_value_stays_real_beside_complex_state():
    sol = ode.erk_integrate(
        lambda t, y: (-y[0], 1j * y[1]),
        (1.0, jnp.asarray(1j, jnp.complex128)),
        0.0,
        1.0,
        max_steps=128,
        scan=True,
    )
    assert sol.y[0].dtype == jnp.float64
    assert sol.y[1].dtype == jnp.complex128
    np.testing.assert_allclose(sol.y, [np.exp(-1), 1j * np.exp(1j)], rtol=2e-6)


@pytest.mark.parametrize("scan", [False, True])
def test_adaptive_weak_time_precision(scan):
    for initial, dtype in [(1.0, jnp.float64), (1j, jnp.complex128)]:
        sol = erk_integrate(lambda t, y: t * y, initial, 0.0, 1.0, max_steps=64, scan=scan)
        assert sol.y.dtype == dtype and sol.t.dtype == jnp.float64
        np.testing.assert_allclose(sol.y, initial * np.exp(0.5), rtol=2e-6)


@pytest.mark.parametrize("scan", [False, True])
def test_adaptive_mixed_precision_carry(scan):
    def end(rate):
        sol = erk_integrate(
            lambda t, y: (-y[0], -rate * y[1]),
            (jnp.float32(1.0), 1.0),
            0.0,
            1.0,
            max_steps=64,
            scan=scan,
        )
        assert sol.t.dtype == sol.y[0].dtype == sol.y[1].dtype == jnp.float64
        return sol.y[0] + sol.y[1]

    p = jnp.float64(0.5)
    np.testing.assert_allclose(end(p), np.exp(-1) + np.exp(-0.5), rtol=2e-6)
    if scan:
        h = 1e-4
        fd = (end(p + h) - end(p - h)) / (2 * h)
        np.testing.assert_allclose(jax.jit(jax.grad(end))(p), fd, rtol=1e-6)
