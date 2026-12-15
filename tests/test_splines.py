"""Cubic splines against closed-form results and SciPy.

Anchors: a not-a-knot spline reproduces any cubic exactly (de Boor 2001,
chapter IV); the error of a C2 cubic interpolant of a smooth function is
O(h^4) in value, O(h^3) in slope and O(h^2) in curvature (Hall & Meyer,
J. Approx. Theory 16 (1976) 105); a periodic spline is C2 across its seam;
Fritsch-Carlson slopes keep monotone data monotone (Fritsch & Carlson, SIAM
J. Numer. Anal. 17 (1980) 238). SciPy's ``CubicSpline`` and
``PchipInterpolator`` implement the same systems and slopes.
"""

from __future__ import annotations

from fractions import Fraction

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from solvax import (
    CubicSpline,
    cubic_spline,
    cubic_spline_antiderivative,
    cubic_spline_coefficients,
    cubic_spline_evaluate,
    cubic_spline_integrate,
    piecewise_bicubic_evaluate,
    piecewise_cubic_evaluate,
    tensor_spline_coefficients,
)

jax.config.update("jax_enable_x64", True)
interpolate = pytest.importorskip("scipy.interpolate")

RNG = np.random.default_rng(7)
X = np.sort(np.r_[0.0, RNG.uniform(0.0, 2.0, 9), 2.0])  # 11 non-uniform knots
P = np.linspace(-0.3, 2.3, 57)  # inside, at and beyond the ends


def _eval_all(spline, p):
    return [np.asarray(cubic_spline_evaluate(spline, p, derivative=k)) for k in range(3)]


def test_not_a_knot_reproduces_a_cubic_beyond_the_knots():
    c = np.array([0.3, -1.2, 0.7, 2.0])
    f = np.polynomial.Polynomial(c)
    values = _eval_all(cubic_spline(X, f(X)), P)
    hmin = np.diff(X).min()  # rounding of a k-th derivative grows as eps / hmin**k
    for k, v in enumerate(values):
        np.testing.assert_allclose(v, f.deriv(k)(P), rtol=0, atol=1e-12 / hmin**k)


@pytest.mark.gpu
@pytest.mark.parametrize("bc", ["not-a-knot", "natural", "clamped", "periodic"])
def test_matches_scipy_with_batch_axes(bc):
    p = np.linspace(0.0, 2.0, 41)[:-1] if bc == "periodic" else P
    y = RNG.normal(size=(X.size, 2, 3))
    if bc == "periodic":
        y[-1] = y[0]
    ref = interpolate.CubicSpline(X, y, bc_type=bc, axis=0)
    spline = cubic_spline(X, y, bc=bc)
    for k, v in enumerate(_eval_all(spline, p)):
        assert v.shape == (p.size, 2, 3)
        np.testing.assert_allclose(v, ref(p, k), rtol=0, atol=1e-12 * (1 + np.abs(ref(p, k)).max()))


def test_clamped_takes_end_slopes():
    spline = cubic_spline(X, np.sin(X), bc="clamped", end_slopes=(1.0, np.cos(2.0)))
    ref = interpolate.CubicSpline(X, np.sin(X), bc_type=((1, 1.0), (1, np.cos(2.0))))
    np.testing.assert_allclose(cubic_spline_evaluate(spline, P), ref(P), atol=1e-13)


@pytest.mark.parametrize("bc", ["not-a-knot", "periodic"])
def test_convergence_orders(bc):
    """Errors in value, slope and curvature fall as h^4, h^3, h^2."""
    f = [np.sin, np.cos, lambda t: -np.sin(t)]
    errors = []
    for n in (128, 256, 512):
        t = np.linspace(0.0, 2 * np.pi, n + 1)
        t[1:-1] += 0.3 * (t[1] - t[0]) * np.sin(3 * t[1:-1])  # smooth non-uniform grid
        y = np.sin(t)
        y[-1] = y[0] if bc == "periodic" else y[-1]
        spline = cubic_spline(t, y, bc=bc)
        q = np.linspace(0.0, 2 * np.pi, 2001)
        errors.append([np.abs(v - f[k](q)).max() for k, v in enumerate(_eval_all(spline, q))])
    orders = np.log2(np.asarray(errors[:-1]) / np.asarray(errors[1:]))
    for k, expected in enumerate((4, 3, 2)):
        assert np.all(np.abs(orders[:, k] - expected) < 0.35), (k, orders[:, k])


def test_periodic_is_c2_across_the_seam_and_repeats():
    t = np.sort(np.r_[0.0, RNG.uniform(0, 2 * np.pi, 12), 2 * np.pi])
    y = np.stack([np.sin(t), np.cos(t)], axis=-1)
    y[-1] = y[0]
    spline = cubic_spline(t, y, bc="periodic")
    eps = 1e-9
    for k in range(3):
        left = cubic_spline_evaluate(spline, 2 * np.pi - eps, derivative=k)
        right = cubic_spline_evaluate(spline, eps, derivative=k)
        np.testing.assert_allclose(left, right, atol=1e-6)
        shifted = cubic_spline_evaluate(spline, P + 4 * np.pi, derivative=k)
        np.testing.assert_allclose(
            shifted, cubic_spline_evaluate(spline, P, derivative=k), atol=1e-12
        )


def test_monotone_matches_pchip_and_does_not_overshoot():
    x = np.array([0.0, 0.5, 1.0, 1.2, 2.0, 3.0, 3.1, 4.0])
    y = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 2.0])
    spline = cubic_spline(x, y, monotone=True)
    ref = interpolate.PchipInterpolator(x, y)
    q = np.linspace(-0.2, 4.2, 801)
    for k in range(3):
        np.testing.assert_allclose(
            cubic_spline_evaluate(spline, q, derivative=k), ref(q, k), atol=1e-12
        )
    # At a knot the curvature jumps; the right interval is taken, as in SciPy,
    # and the derivative in the point follows the same interval.
    right = ref.derivative(2)(x[1:-1] + 1e-12)
    np.testing.assert_allclose(cubic_spline_evaluate(spline, x, derivative=2), ref(x, 2), atol=1e-9)
    np.testing.assert_allclose(ref(x[1:-1], 2), right, atol=1e-9)
    slope_of = jax.vmap(jax.grad(lambda p: cubic_spline_evaluate(spline, p, derivative=1)))
    np.testing.assert_allclose(slope_of(x[1:-1]), right, atol=1e-9)
    inside = np.asarray(cubic_spline_evaluate(spline, q[(q >= 0) & (q <= 4)]))
    assert np.all(np.diff(inside) >= -1e-15) and inside.min() >= 0 and inside.max() <= 2
    wavy = RNG.normal(size=(x.size, 3))
    np.testing.assert_allclose(
        cubic_spline_evaluate(cubic_spline(x, wavy, monotone=True), q),
        interpolate.PchipInterpolator(x, wavy, axis=0)(q),
        atol=1e-12,
    )


def test_values_at_knots_and_small_knot_counts():
    y = RNG.normal(size=X.size)
    for bc in ("not-a-knot", "natural", "clamped"):
        np.testing.assert_allclose(
            cubic_spline_evaluate(cubic_spline(X, y, bc=bc), X), y, atol=1e-13
        )
    for n in (2, 3, 4):
        x, y = X[:n], np.cos(X[:n])
        for bc in ("not-a-knot", "natural", "clamped"):
            ref = interpolate.CubicSpline(x, y, bc_type=bc)
            np.testing.assert_allclose(
                cubic_spline_evaluate(cubic_spline(x, y, bc=bc), P), ref(P), atol=1e-11
            )
        if n > 2:
            np.testing.assert_allclose(
                cubic_spline_evaluate(cubic_spline(x, y, monotone=True), P),
                interpolate.PchipInterpolator(x, y)(P),
                atol=1e-12,
            )
    with pytest.raises(ValueError, match="at least 4"):
        cubic_spline(X[:3], np.zeros(3), bc="periodic")
    with pytest.raises(ValueError, match="at least 2"):
        cubic_spline(X[:1], np.zeros(1))
    with pytest.raises(ValueError, match="unknown bc"):
        cubic_spline(X, np.zeros(X.size), bc="cyclic")
    with pytest.raises(ValueError, match="no boundary"):
        cubic_spline(X, np.zeros(X.size), bc="natural", monotone=True)
    with pytest.raises(ValueError, match="len"):
        cubic_spline(X, np.zeros(3))
    with pytest.raises(ValueError, match="derivative"):
        cubic_spline_evaluate(cubic_spline(X, np.zeros(X.size)), P, derivative=3)


@pytest.mark.parametrize(
    ("bc", "monotone"),
    [
        ("not-a-knot", False),
        ("periodic", False),
        ("not-a-knot", True),
        (("clamped", "parabolic-runout"), False),
        (("parabolic-runout", "natural"), False),
    ],
)
def test_derivatives_against_finite_differences(bc, monotone):
    y = np.sin(X) + 0.1 * RNG.normal(size=X.size)
    if bc == "periodic":
        y[-1] = y[0]
    p = np.linspace(0.05, 1.95, 7)

    def f(x, y, p):
        return cubic_spline_evaluate(cubic_spline(x, y, bc=bc, monotone=monotone), p)

    f = jax.jit(f)
    loss = lambda x, y, p: jnp.sum(jnp.sin(f(x, y, p)))  # noqa: E731
    gx, gy, gp = jax.grad(loss, argnums=(0, 1, 2))(X, y, p)
    for arg, g in enumerate((gx, gy, gp)):
        args = [X, y, p]
        v = RNG.normal(size=np.shape(args[arg]))
        if arg == 0:
            v[[0, -1]] = 0.0 if bc == "periodic" else v[[0, -1]]
        if arg == 1 and bc == "periodic":
            v[-1] = v[0]
        eps = 1e-6
        plus, minus = list(args), list(args)
        plus[arg], minus[arg] = args[arg] + eps * v, args[arg] - eps * v
        fd = (loss(*plus) - loss(*minus)) / (2 * eps)
        np.testing.assert_allclose(np.vdot(g, v), fd, rtol=1e-7, atol=1e-9)
    spline = cubic_spline(X, y, bc=bc, monotone=monotone)
    for k in (0, 1):
        _, tangent = jax.jvp(
            lambda q, k=k: cubic_spline_evaluate(spline, q, derivative=k), (p,), (np.ones_like(p),)
        )
        np.testing.assert_allclose(
            tangent, cubic_spline_evaluate(spline, p, derivative=k + 1), atol=1e-12
        )


@pytest.mark.gpu
def test_vmap_and_float32():
    ys = RNG.normal(size=(4, X.size))
    batched = jax.vmap(lambda y: cubic_spline_evaluate(cubic_spline(X, y), P))(ys)
    together = cubic_spline_evaluate(cubic_spline(X, ys.T), P)
    np.testing.assert_allclose(batched, together.T, atol=1e-13)
    s32 = cubic_spline(X.astype(np.float32), ys[0].astype(np.float32), bc="natural")
    v32 = cubic_spline_evaluate(s32, P.astype(np.float32))
    assert v32.dtype == jnp.float32
    ref = interpolate.CubicSpline(X, ys[0], bc_type="natural")(P)
    np.testing.assert_allclose(v32, ref, atol=1e-4 * (1 + np.abs(ref).max()))


def test_complex_data_on_real_knots_matches_scipy_parts():
    y = np.exp(1j * X) + RNG.normal(size=X.size)
    spline = cubic_spline(X, y, bc="natural")
    assert spline.x.dtype == np.float64
    for k in range(3):
        v = np.asarray(cubic_spline_evaluate(spline, P, derivative=k))
        for part in (np.real, np.imag):
            ref = interpolate.CubicSpline(X, part(y), bc_type="natural")(P, k)
            np.testing.assert_allclose(part(v), ref, atol=1e-12)
    with pytest.raises(ValueError, match="real data"):
        cubic_spline(X, y, monotone=True)
    with pytest.raises(ValueError, match="real"):
        cubic_spline(X + 0j, np.real(y))


def test_periodic_ignores_last_value_and_knots_are_checked():
    # Fixed knots and a generator of its own: the seam check below must not
    # depend on which tests drew from the shared generator first.
    t = np.array([0.0, 0.07, 0.2, 0.33, 0.5, 0.61, 0.78, 0.9, 1.0])
    y = np.random.default_rng(11).normal(size=t.size)
    y[-1] = y[0] + 5.0  # ignored
    spline = cubic_spline(t, y, bc="periodic")
    y[-1] = y[0]
    ref = interpolate.CubicSpline(t, y, bc_type="periodic")
    for k in range(3):
        # 1e-12 from the seam: the jump allowed is 1e-12 times the next derivative.
        left = cubic_spline_evaluate(spline, 1 - 1e-12, derivative=k)
        np.testing.assert_allclose(
            left, cubic_spline_evaluate(spline, 0.0, derivative=k), atol=1e-6
        )
        np.testing.assert_allclose(
            cubic_spline_evaluate(spline, P, derivative=k), ref(P % 1, k), atol=1e-12
        )
    for bad in (X[::-1], np.r_[X[:3], X[2:]]):
        for bc in ("not-a-knot", "natural", "clamped", "periodic"):
            with pytest.raises(ValueError, match="increasing"):
                cubic_spline(bad, np.zeros(bad.size), bc=bc)
    traced = jax.jit(lambda x, y: cubic_spline_evaluate(cubic_spline(x, y), P))(X, np.sin(X))
    np.testing.assert_allclose(traced, interpolate.CubicSpline(X, np.sin(X))(P), atol=1e-12)


@pytest.mark.parametrize("bc", ["not-a-knot", "natural", "clamped", "periodic"])
def test_integral_matches_scipy_and_its_derivative_is_the_value(bc):
    y = RNG.normal(size=(X.size, 2))
    if bc == "periodic":
        y[-1] = y[0]
    spline = cubic_spline(X, y, bc=bc)
    ref = interpolate.CubicSpline(X, y, bc_type=bc)
    a, b = np.array([-0.2, 0.3, 1.9]), np.array([2.4, 1.1, 0.4])  # last pair reversed
    if bc == "periodic":
        b = b + np.array([4.0, 0.0, -6.0])  # several periods both ways
    expected = np.stack([ref.integrate(lo, hi) for lo, hi in zip(a, b, strict=True)])
    integral = jax.jit(cubic_spline_integrate)
    np.testing.assert_allclose(integral(spline, a, b), expected, atol=1e-12)
    np.testing.assert_allclose(jax.vmap(integral, (None, 0, 0))(spline, a, b), expected, atol=1e-12)
    grid = cubic_spline_integrate(spline, a[:, None], b)  # limits broadcast to (3, 3)
    assert grid.shape == (3, 3, 2) and cubic_spline_integrate(spline, 0.1, b).shape == (3, 2)
    np.testing.assert_allclose(grid[[0, 1, 2], [0, 1, 2]], expected, atol=1e-12)
    grad_b = jax.grad(lambda b: cubic_spline_integrate(spline, 0.1, b)[0])(1.3)
    np.testing.assert_allclose(grad_b, cubic_spline_evaluate(spline, 1.3)[0], atol=1e-13)
    grad_a = jax.grad(lambda a: cubic_spline_integrate(spline, a, 1.3)[1])(0.1)
    np.testing.assert_allclose(grad_a, -cubic_spline_evaluate(spline, 0.1)[1], atol=1e-13)


def test_integral_of_a_cubic_is_exact_and_differentiates_in_the_data():
    f = np.polynomial.Polynomial([0.3, -1.2, 0.7, 2.0])
    F = f.integ()
    spline = cubic_spline(X, f(X))
    np.testing.assert_allclose(cubic_spline_integrate(spline, -0.5, P), F(P) - F(-0.5), atol=1e-11)
    y = np.sin(X) + 1j * np.cos(X)
    complex_integral = cubic_spline_integrate(cubic_spline(X, y), 0.2, 1.7)
    for part in (np.real, np.imag):
        ref = interpolate.CubicSpline(X, part(y)).integrate(0.2, 1.7)
        np.testing.assert_allclose(part(complex_integral), ref, atol=1e-13)
    loss = lambda y: cubic_spline_integrate(cubic_spline(X, y, bc="natural"), 0.1, 1.9) ** 2  # noqa: E731
    # The loss is quadratic in y, so the central difference is exact up to rounding.
    y, v, eps = np.cos(X), RNG.normal(size=X.size), 1e-3
    fd = (loss(y + eps * v) - loss(y - eps * v)) / (2 * eps)
    np.testing.assert_allclose(np.vdot(jax.grad(loss)(y), v), fd, rtol=1e-8)


def test_cumulative_integral_equals_the_clamped_profile_formula():
    """VMEX's profile spline: second derivatives m of a clamped spline, and the
    integral of interval i from x_i to x_i + u written in m (Press et al.,
    Numerical Recipes, 3rd ed., eq. 3.3.3 integrated)."""
    x = np.array([0.0, 0.1, 0.25, 0.5, 0.7, 0.85, 1.0])
    y, slopes = np.cos(3 * x) + x, (0.4, -1.1)
    spline = cubic_spline(x, y, bc="clamped", end_slopes=slopes)
    m = np.asarray(cubic_spline_evaluate(spline, x, derivative=2))
    h = np.diff(x)

    def piece(i, u):
        a, b = y[i] - m[i] * h[i] ** 2 / 6, y[i + 1] - m[i + 1] * h[i] ** 2 / 6
        return (
            m[i] * (h[i] ** 4 - (h[i] - u) ** 4) / (24 * h[i])
            + m[i + 1] * u**4 / (24 * h[i])
            + a * (u - u**2 / (2 * h[i]))
            + b * u**2 / (2 * h[i])
        )

    q = np.linspace(0.0, 1.0, 23)
    i = np.clip(np.searchsorted(x, q, side="right") - 1, 0, x.size - 2)
    prefix = np.r_[0.0, np.cumsum([piece(k, h[k]) for k in range(h.size)])]
    reference = prefix[i] + piece(i, q - x[i])
    np.testing.assert_allclose(cubic_spline_integrate(spline, 0.0, q), reference, atol=1e-15)


@pytest.mark.parametrize("bc", ["not-a-knot", "natural", "clamped", "periodic"])
def test_antiderivative_is_the_integral_from_the_first_knot(bc):
    y = RNG.normal(size=(X.size, 2))
    if bc == "periodic":
        y[-1] = y[0]
    spline = cubic_spline(X, y, bc=bc)
    q = np.r_[P, P + 5.0, P - 7.0] if bc == "periodic" else P  # outside the knots
    F = jax.jit(cubic_spline_antiderivative)
    np.testing.assert_allclose(F(spline, q), cubic_spline_integrate(spline, X[0], q), atol=1e-13)
    np.testing.assert_allclose(F(spline, X[0]), 0.0, atol=0)
    scalar = jax.vmap(lambda p: cubic_spline_antiderivative(spline, p)[0])
    np.testing.assert_allclose(scalar(q), F(spline, q)[:, 0], atol=1e-14)
    slope = jax.vmap(jax.grad(lambda p: cubic_spline_antiderivative(spline, p)[1]))(q)
    np.testing.assert_allclose(slope, cubic_spline_evaluate(spline, q)[:, 1], atol=1e-13)


def _exact_natural(x, y):
    """Natural-spline power coefficients in exact rational arithmetic (moment form)."""
    n = len(x)
    h = [x[i + 1] - x[i] for i in range(n - 1)]
    d = [(y[i + 1] - y[i]) / h[i] for i in range(n - 1)]
    lower, diag, upper = [Fraction(0)] * n, [Fraction(1)] * n, [Fraction(0)] * n
    rhs = [Fraction(0)] * n
    for i in range(1, n - 1):
        lower[i], diag[i], upper[i] = h[i - 1], 2 * (h[i - 1] + h[i]), h[i]
        rhs[i] = 6 * (d[i] - d[i - 1])
    for i in range(1, n):
        w = lower[i] / diag[i - 1]
        diag[i] -= w * upper[i - 1]
        rhs[i] -= w * rhs[i - 1]
    m = [Fraction(0)] * n
    m[-1] = rhs[-1] / diag[-1]
    for i in range(n - 2, -1, -1):
        m[i] = (rhs[i] - upper[i] * m[i + 1]) / diag[i]
    return [
        [(m[i + 1] - m[i]) / (6 * h[i]) for i in range(n - 1)],
        [m[i] / 2 for i in range(n - 1)],
        [d[i] - h[i] * (2 * m[i] + m[i + 1]) / 6 for i in range(n - 1)],
        [y[i] for i in range(n - 1)],
    ]


def _block_errors(c, exact):
    exact = np.array([[float(v) for v in row] for row in exact])
    return np.abs(np.asarray(c) - exact).max(axis=1) / np.abs(exact).max(axis=1)


@pytest.mark.parametrize("bc", ["not-a-knot", "natural", "clamped", "periodic", "monotone"])
def test_coefficients_match_scipy_ppoly(bc):
    y = RNG.normal(size=(X.size, 2))
    if bc == "periodic":
        y[-1] = y[0]
    if bc == "monotone":
        spline, ref = cubic_spline(X, y, monotone=True), interpolate.PchipInterpolator(X, y)
    else:
        spline, ref = cubic_spline(X, y, bc=bc), interpolate.CubicSpline(X, y, bc_type=bc)
    c = jax.jit(cubic_spline_coefficients)(spline)  # the spline knows how it was fitted
    assert c.shape == ref.c.shape
    scale = np.abs(ref.c).max(axis=(1, 2), keepdims=True)
    np.testing.assert_allclose(c / scale, ref.c / scale, atol=1e-12)


def test_coefficients_against_exact_arithmetic_on_a_fine_grid():
    """Data that vary over 500 knot spacings: the highest coefficient carries
    rounding of order eps (f / (h**3 f3)) in either form, f3 the third
    derivative; the moment form keeps the constant smaller."""
    x = np.cumsum(np.r_[0.0, np.random.default_rng(11).uniform(0.5, 1.5, 39)])
    y = np.sin(0.002 * x) + 0.3 * np.cos(0.0014 * x)
    exact = _exact_natural([Fraction(v) for v in x], [Fraction(v) for v in y])
    spline = cubic_spline(x, y, bc="natural")
    chosen = _block_errors(cubic_spline_coefficients(spline), exact)
    as_c1 = spline._replace(smooth=jnp.asarray(False))  # same slopes, coefficients from them
    slope_form = _block_errors(cubic_spline_coefficients(as_c1), exact)
    assert np.all(chosen[:3] <= slope_form[:3]), (chosen, slope_form)
    assert chosen[0] < 1e-11 and chosen[1] < 2e-12 and chosen[2] < 1e-15, chosen


def test_tensor_product_cross_block_against_exact_arithmetic():
    """Two natural splines in turn, as in NEO_JAX's spl2d. The bound 4.3e-10 on
    the d_x^3 d_y^3 block, relative to its maximum, is the error of NEO_JAX's
    own second-derivative code measured at frequency 0.01 against exact
    arithmetic when the replacement was attempted."""
    t = np.arange(24.0)
    f = np.sin(0.01 * t[:, None] + 0.02 * t[None, :]) + np.cos(0.013 * t[:, None] * t[None, :])
    along_x = cubic_spline_coefficients(cubic_spline(t, f, bc="natural"))  # (4, 23, 24)
    both = cubic_spline_coefficients(cubic_spline(t, jnp.moveaxis(along_x, 2, 0), bc="natural"))
    ft = [Fraction(v) for v in t]
    rows = [_exact_natural(ft, [Fraction(v) for v in f[:, j]])[0] for j in range(t.size)]
    cross = [_exact_natural(ft, [rows[j][i] for j in range(t.size)])[0] for i in range(t.size - 1)]
    error = _block_errors(np.asarray(both[0, :, 0, :]).T, cross).max()
    assert error < 4.3e-10, error
    tensor = tensor_spline_coefficients(t, t, f, bc=("natural", "natural"))  # (4, 23, 4, 23)
    np.testing.assert_allclose(tensor, jnp.moveaxis(both, (0, 1), (2, 3)), rtol=1e-8, atol=1e-14)


@pytest.mark.parametrize(("freq", "neo"), [(0.01, 4.31e-10), (0.07, 9.84e-13)])
def test_tensor_cross_block_on_the_neo_jax_grid(freq, neo):
    """The 9 x 7 grid (spacings 0.1, 0.2) and data of NEO_JAX's spline tests.
    ``neo`` is the error of NEO_JAX's spl2d there against exact arithmetic; the
    two differ by the order of the rounding, up to a factor 1.4 either way over
    frequencies 0.003 to 0.3. Differencing secants before the moment solve gave
    2.7 and 2.3 times ``neo``, slope-formed coefficients ten times."""
    x, y = np.arange(9) * 0.1, np.arange(7) * 0.2
    f = np.sin(np.arange(63.0).reshape(9, 7) * freq)
    fx, fy = [Fraction(v) for v in x], [Fraction(v) for v in y]
    rows = [_exact_natural(fx, [Fraction(v) for v in f[:, j]])[0] for j in range(y.size)]
    cross = [_exact_natural(fy, [rows[j][i] for j in range(y.size)])[0] for i in range(x.size - 1)]
    c = tensor_spline_coefficients(x, y, f, bc=("natural", "natural"))
    cross = np.array([[float(v) for v in row] for row in cross])
    error = np.abs(np.asarray(c[0, :, 0, :]) - cross).max() / np.abs(cross).max()
    assert error <= 1.5 * neo, error


def test_coefficients_of_a_batch_of_mixed_splines_under_vmap():
    """A stack of C2 and monotone fits: each keeps its own coefficient form."""
    y = np.stack([np.sin(X), np.cumsum(np.random.default_rng(3).uniform(size=X.size))])
    fits = [cubic_spline(X, y[0]), cubic_spline(X, y[1], monotone=True)]
    stack = jax.tree_util.tree_map(lambda *a: jnp.stack(a), *fits)
    c = jax.vmap(cubic_spline_coefficients)(stack)
    refs = [interpolate.CubicSpline(X, y[0]), interpolate.PchipInterpolator(X, y[1])]
    for k in range(2):
        np.testing.assert_allclose(c[k], refs[k].c, atol=1e-12 * np.abs(refs[k].c).max())
        v = jax.vmap(piecewise_cubic_evaluate, (None, 0, None))(X, c, P)[k]
        np.testing.assert_allclose(v, cubic_spline_evaluate(fits[k], P), atol=1e-12)


def test_coefficient_gradients_and_joint_evaluation():
    y = np.sin(X)
    def coefficients(values):
        return cubic_spline_coefficients(cubic_spline(X, values))

    def loss(values):
        return jnp.sum(coefficients(values) ** 2)

    # The coefficient map C is linear in the data. Check all components
    # against 2 C.T C y, including directions prone to cancellation.
    gradient = jax.grad(loss)(y)
    columns = jax.vmap(coefficients)(np.eye(X.size)).reshape(X.size, -1)
    exact = 2 * columns @ coefficients(y).ravel()
    np.testing.assert_allclose(gradient, exact, rtol=1e-9, atol=1e-9)
    # Centered differences are exact for this quadratic in exact arithmetic.
    # A larger step reduces roundoff on the closely spaced knots.
    v, eps = RNG.normal(size=X.size), 1e-4
    fd = (loss(y + eps * v) - loss(y - eps * v)) / (2 * eps)
    np.testing.assert_allclose(np.vdot(gradient, v), fd, rtol=1e-6)
    batched = jax.vmap(coefficients)(np.stack([y, 2 * y]))
    np.testing.assert_allclose(batched[1], 2 * batched[0], atol=1e-12)
    spline = cubic_spline(X, RNG.normal(size=(X.size, 3)), bc="periodic")
    joint = cubic_spline_evaluate(spline, P, derivative=(0, 1, 2))  # eager: same operations
    for k, value in enumerate(joint):
        np.testing.assert_array_equal(value, cubic_spline_evaluate(spline, P, derivative=k))
    fused = jax.jit(lambda p: cubic_spline_evaluate(spline, p, derivative=(0, 1)))(P)
    np.testing.assert_allclose(fused[1], joint[1], atol=1e-14 * np.abs(joint[1]).max())
    with pytest.raises(ValueError, match="tuple"):
        cubic_spline_evaluate(spline, P, derivative=(0, 3))


@pytest.mark.parametrize("bc", ["not-a-knot", "natural", "clamped", "periodic", "monotone"])
@pytest.mark.parametrize("uniform", [False, True])
def test_stored_coefficients_evaluate_as_the_spline(bc, uniform):
    x = np.linspace(0.0, 2.0, 15) if uniform else X
    y = RNG.normal(size=(x.size, 2))
    if bc == "periodic":
        y[-1] = y[0]
    monotone = bc == "monotone"
    spline = cubic_spline(x, y, monotone=True) if monotone else cubic_spline(x, y, bc=bc)
    c = cubic_spline_coefficients(spline)
    q = np.r_[P, x]  # inside, at the knots and beyond the ends
    stored = jax.jit(
        lambda c, q: piecewise_cubic_evaluate(
            x, c, q, derivative=(0, 1, 2), uniform=uniform, periodic=bc == "periodic"
        )
    )(c, q)
    for k, value in enumerate(stored):
        ref = cubic_spline_evaluate(spline, q, derivative=k)
        keep = slice(None, P.size) if (monotone and k == 2) else slice(None)  # C1: jumps at knots
        np.testing.assert_allclose(value[keep], ref[keep], atol=1e-11 * (1 + np.abs(ref).max()))
    periodic = bc == "periodic"
    one = lambda c, p: piecewise_cubic_evaluate(x, c, p, uniform=uniform, periodic=periodic)[0]  # noqa: E731
    gp = jax.vmap(jax.grad(one, argnums=1), (None, 0))(c, q[:5])
    slope = cubic_spline_evaluate(spline, q[:5], derivative=1)[:, 0]
    np.testing.assert_allclose(gp, slope, atol=1e-11 * (1 + np.abs(slope).max()))
    v, eps = RNG.normal(size=c.shape), 1e-2  # linear in c: the difference is exact
    gc = jax.grad(one)(c, 0.37)
    fd = (one(c + eps * v, 0.37) - one(c - eps * v, 0.37)) / (2 * eps)
    np.testing.assert_allclose(np.vdot(gc, v), fd, rtol=1e-8)
    if uniform and not periodic:  # far points must not overflow the interval index
        far = np.array([1e12, -1e12])
        np.testing.assert_array_equal(
            piecewise_cubic_evaluate(x, c, far, uniform=True), piecewise_cubic_evaluate(x, c, far)
        )
    if uniform:
        with pytest.raises(ValueError, match="equally spaced"):
            piecewise_cubic_evaluate(
                X, cubic_spline_coefficients(cubic_spline(X, X)), q, uniform=True
            )
    for bad in (True, 0.0, (1, False)):
        with pytest.raises(ValueError, match="tuple"):
            piecewise_cubic_evaluate(x, c, q, derivative=bad)


@pytest.mark.parametrize("method", ["akima", "makima"])
@pytest.mark.parametrize("n", [2, 3, 5, 11])
def test_akima_slopes_match_scipy(method, n):
    """SciPy's Akima1DInterpolator, extrapolated with its end cubics as here."""
    rng = np.random.default_rng(n)
    x = np.sort(np.r_[0.0, rng.uniform(0.0, 2.0, n - 2), 2.0])
    y = np.stack([rng.normal(size=n), np.r_[-1, -1, -1, 0, 1, 1, 1, 1, 1, 0, 0][:n]], axis=1)
    p = np.r_[np.linspace(-0.3, 2.3, 41), x]
    spline = jax.jit(lambda x, y: cubic_spline(x, y, slopes=method))(x, y)
    ref = interpolate.Akima1DInterpolator(x, y, method=method, extrapolate=True)
    if n == 2:  # the line, as SciPy >= 1.16; older SciPy returns other slopes here
        ref = interpolate.CubicHermiteSpline(x, y, np.diff(y, axis=0)[[0, 0]] / (x[1] - x[0]))
    for k in range(2):
        np.testing.assert_allclose(
            cubic_spline_evaluate(spline, p, derivative=k), ref(p, k), atol=1e-12
        )
    np.testing.assert_allclose(cubic_spline_coefficients(spline), ref.c, atol=1e-11)
    np.testing.assert_allclose(
        cubic_spline_integrate(spline, 0.1, 1.9), ref.integrate(0.1, 1.9), atol=1e-12
    )
    one = jax.vmap(lambda y: cubic_spline_evaluate(cubic_spline(x, y, slopes=method), p), 1, 1)(y)
    np.testing.assert_allclose(one, cubic_spline_evaluate(spline, p), atol=1e-14)


def test_akima_reproduces_a_quadratic_on_uniform_knots():
    """Equal weights on equal spacing: the slope is the mean secant, exact on a parabola."""
    x = np.linspace(0.0, 1.0, 11)
    p = np.linspace(0.0, 1.0, 201)
    spline = cubic_spline(x, 1.0 - x**2, slopes="akima")
    np.testing.assert_allclose(cubic_spline_evaluate(spline, p), 1.0 - p**2, atol=1e-13)


def test_given_slopes_match_scipy_hermite_and_differentiate():
    rng = np.random.default_rng(21)
    y = np.exp(1j * X) + rng.normal(size=X.size)  # complex data, real knots
    dydx = rng.normal(size=X.size) + 1j * rng.normal(size=X.size)
    spline = cubic_spline(X, y, slopes=dydx)
    for part in (np.real, np.imag):
        ref = interpolate.CubicHermiteSpline(X, part(y), part(dydx))
        for k in range(3):
            got = part(cubic_spline_evaluate(spline, P, derivative=k))
            np.testing.assert_allclose(got, ref(P, k), atol=1e-11 * (1 + np.abs(ref(P, k)).max()))
        np.testing.assert_allclose(part(cubic_spline_coefficients(spline)), ref.c, atol=1e-11)
    two = cubic_spline(X[:2], y[:2], slopes=dydx[:2])  # the minimum knot count
    np.testing.assert_allclose(two.slopes, dydx[:2])
    with pytest.raises(ValueError, match="slopes"):
        cubic_spline(X, y, bc="natural", slopes=dydx)
    with pytest.raises(ValueError, match="slopes"):
        cubic_spline(X, y, slopes="spline")
    with pytest.raises(ValueError, match="real"):
        cubic_spline(X, y, slopes="akima")


@pytest.mark.parametrize("slopes", ["akima", "makima", "secant-mean", "bessel", "given"])
def test_slope_modes_against_finite_differences(slopes):
    rng = np.random.default_rng(31)
    y, s = np.sin(X) + 0.1 * rng.normal(size=X.size), rng.normal(size=X.size)
    p = np.linspace(0.05, 1.95, 7)

    def loss(x, y, p, s):
        spline = cubic_spline(x, y, slopes=s if slopes == "given" else slopes)
        return jnp.sum(jnp.sin(cubic_spline_evaluate(spline, p)))

    args = [X, y, p, s]
    grads = jax.jit(jax.grad(loss, argnums=(0, 1, 2, 3)))(*args)
    for arg, g in enumerate(grads if slopes == "given" else grads[:3]):
        v, eps = rng.normal(size=np.shape(args[arg])), 1e-6
        plus, minus = list(args), list(args)
        plus[arg], minus[arg] = args[arg] + eps * v, args[arg] - eps * v
        fd = (loss(*plus) - loss(*minus)) / (2 * eps)
        np.testing.assert_allclose(np.vdot(g, v), fd, rtol=1e-7, atol=1e-9)
        _, tangent = jax.jvp(
            lambda a, arg=arg: loss(*args[:arg], a, *args[arg + 1 :]), (args[arg],), (v,)
        )
        np.testing.assert_allclose(tangent, np.vdot(g, v), rtol=1e-12)


GX = np.sort(np.r_[0.0, np.random.default_rng(41).uniform(0.0, 2.0, 7), 2.0])  # 9 knots
GY = np.sort(np.r_[-1.0, np.random.default_rng(42).uniform(-1.0, 1.0, 5), 1.0])  # 7 knots
ORDERS = [(i, j) for i in range(3) for j in range(3)]


def _nested(x, y, f, bc, px, py, i, j):
    """Nested 1-D SciPy splines on the grid px x py: along x, then along y."""
    along_x = interpolate.CubicSpline(x, f, bc_type=bc[0], axis=0)(px, i)
    return interpolate.CubicSpline(y, along_x, bc_type=bc[1], axis=1)(py, j)


@pytest.mark.parametrize(
    "bc",
    [
        ("not-a-knot", "not-a-knot"),
        ("periodic", "periodic"),
        ("periodic", "natural"),
        ("clamped", "not-a-knot"),
        (("natural", "clamped"), ("not-a-knot", "natural")),
    ],
)
def test_tensor_spline_against_nested_scipy(bc):
    rng = np.random.default_rng(43)
    f = rng.normal(size=(GX.size, GY.size, 2))
    for axis in (0, 1):
        if bc[axis] == "periodic":
            f[(slice(None),) * axis + (-1,)] = f[(slice(None),) * axis + (0,)]
    c = jax.jit(lambda x, y, f: tensor_spline_coefficients(x, y, f, bc=bc))(GX, GY, f)
    assert c.shape == (4, GX.size - 1, 4, GY.size - 1, 2)
    px, py = np.linspace(-0.2, 2.2, 13), np.linspace(-1.3, 1.3, 11)  # beyond the ends
    periodic = tuple(b == "periodic" for b in bc)
    ev = jax.jit(
        lambda c, px, py, d: piecewise_bicubic_evaluate(
            GX, GY, c, px, py, derivative=d, periodic=periodic
        ),
        static_argnums=3,
    )
    grid = ev(c, px[:, None], py[None, :], tuple(ORDERS))
    for (i, j), got in zip(ORDERS, grid, strict=True):
        ref = _nested(GX, GY, f, bc, px, py, i, j)
        np.testing.assert_allclose(got, ref, atol=1e-11 * (1 + np.abs(ref).max()))
        scattered = ev(c, px[:11], py, (i, j))  # one point per pair: the diagonal of the grid
        np.testing.assert_allclose(
            scattered, ref[np.arange(11), np.arange(11)], atol=1e-11 * (1 + np.abs(ref).max())
        )


def test_tensor_spline_matches_rect_bivariate_spline_and_bicubics():
    """FITPACK's interpolating bicubic (s=0) is the not-a-knot spline on each axis;
    a not-a-knot spline reproduces any bicubic polynomial (de Boor 2001, ch. XVII)."""
    rng = np.random.default_rng(44)
    a = rng.normal(size=(4, 4))
    poly = lambda x, y: np.polynomial.polynomial.polyval2d(x, y, a)  # noqa: E731
    xx, yy = np.meshgrid(GX, GY, indexing="ij")
    f = np.stack([poly(xx, yy), np.sin(2 * xx) * np.cos(3 * yy)], axis=-1)
    c = tensor_spline_coefficients(GX, GY, f)
    px, py = rng.uniform(-0.2, 2.2, 50), rng.uniform(-1.2, 1.2, 50)
    rbs = interpolate.RectBivariateSpline(GX, GY, f[..., 1], s=0)
    for i, j in ORDERS:
        got = piecewise_bicubic_evaluate(GX, GY, c, px, py, derivative=(i, j))
        exact = np.polynomial.polynomial.polyval2d(
            px,
            py,
            np.polynomial.polynomial.polyder(
                np.polynomial.polynomial.polyder(a, i, axis=0), j, axis=1
            ),
        )
        np.testing.assert_allclose(got[:, 0], exact, atol=1e-10 * (1 + np.abs(exact).max()))
        inside = (px >= 0) & (px <= 2) & (py >= -1) & (py <= 1)  # FITPACK does not extrapolate
        ref = rbs.ev(px[inside], py[inside], dx=i, dy=j)
        np.testing.assert_allclose(got[inside, 1], ref, atol=1e-11 * (1 + np.abs(ref).max()))


def test_tensor_spline_uniform_index_minimum_knots_and_errors():
    x, y = np.linspace(0.0, 1.0, 5), np.linspace(0.0, 2.0, 2)  # two knots: a line in y
    f = np.add.outer(np.sin(3 * x), 0.5 * y)
    c = tensor_spline_coefficients(x, y, f, bc=("periodic", "not-a-knot"))
    p, q = np.linspace(-0.5, 1.5, 9), np.linspace(-0.5, 2.5, 9)
    for d in ORDERS:
        searched = piecewise_bicubic_evaluate(x, y, c, p, q, derivative=d, periodic=(True, False))
        uniform = piecewise_bicubic_evaluate(
            x, y, c, p, q, derivative=d, periodic=(True, False), uniform=(True, True)
        )
        np.testing.assert_allclose(uniform, searched, atol=1e-12)
    np.testing.assert_allclose(
        piecewise_bicubic_evaluate(x, y, c, 0.3, q, derivative=(0, 1)), 0.5, atol=1e-13
    )
    c = tensor_spline_coefficients(x, y, f, bc=("akima", "monotone"))
    ref = interpolate.Akima1DInterpolator(x, f, extrapolate=True)(0.37)
    np.testing.assert_allclose(piecewise_bicubic_evaluate(x, y, c, 0.37, y), ref, atol=1e-13)
    for bad in ((0, 3), (1,), 0):
        with pytest.raises(ValueError, match="pair"):
            piecewise_bicubic_evaluate(x, y, c, p, q, derivative=bad)
    empty = piecewise_bicubic_evaluate(x, y, c[..., None], np.zeros((0, 3)), 0.5)
    assert empty.shape == (0, 3, 1)


def test_tensor_spline_derivatives_jit_and_vmap():
    rng = np.random.default_rng(45)
    f = rng.normal(size=(GX.size, GY.size))
    f[-1] = f[0]
    bc = ("periodic", "not-a-knot")
    px, py = rng.uniform(0.05, 1.95, 6), rng.uniform(-0.95, 0.95, 6)

    def loss(x, y, f, px, py):
        c = tensor_spline_coefficients(x, y, f, bc=bc)
        v = piecewise_bicubic_evaluate(
            x, y, c, px, py, derivative=((0, 0), (1, 1)), periodic=(True, False)
        )
        return jnp.sum(jnp.sin(v[0]) + 0.1 * v[1])

    args = [GX, GY, f, px, py]
    grads = jax.jit(jax.grad(loss, argnums=range(5)))(*args)
    for arg, g in enumerate(grads):
        v, eps = rng.normal(size=np.shape(args[arg])), 1e-6
        if arg == 0:
            v[[0, -1]] = 0.0  # the period is fixed by the end knots
        if arg == 2:
            v[-1] = v[0]
        plus, minus = list(args), list(args)
        plus[arg], minus[arg] = args[arg] + eps * v, args[arg] - eps * v
        fd = (loss(*plus) - loss(*minus)) / (2 * eps)
        np.testing.assert_allclose(np.vdot(g, v), fd, rtol=1e-6, atol=1e-8)
        _, t = jax.jvp(
            lambda a, arg=arg: loss(*args[:arg], a, *args[arg + 1 :]), (args[arg],), (v,)
        )
        np.testing.assert_allclose(t, np.vdot(g, v), rtol=1e-11, atol=1e-13)
    fs = rng.normal(size=(3, GX.size, GY.size))

    def one(f):
        return piecewise_bicubic_evaluate(GX, GY, tensor_spline_coefficients(GX, GY, f), px, py)

    together = piecewise_bicubic_evaluate(
        GX, GY, tensor_spline_coefficients(GX, GY, np.moveaxis(fs, 0, -1)), px, py
    )
    np.testing.assert_allclose(jax.vmap(one)(fs), np.moveaxis(together, -1, 0), atol=1e-13)


@pytest.mark.parametrize(
    "bc", [("monotone", "monotone"), ("not-a-knot", "akima"), ("akima", ("natural", "clamped"))]
)
def test_tensor_spline_with_slope_rules_is_the_bicubic_hermite_patch(bc):
    """A slope rule is not linear, so it is applied to the knot values and to the
    x-slopes along y (the corner data f, f_x, f_y, f_xy of a bicubic Hermite patch),
    as NTX's interp2d_at does; the reference nests SciPy's 1-D Hermite splines."""
    rng = np.random.default_rng(46)
    f = rng.normal(size=(GX.size, GY.size))
    rules = {
        "monotone": interpolate.PchipInterpolator,
        "akima": lambda t, v, axis: interpolate.Akima1DInterpolator(
            t, v, axis=axis, extrapolate=True
        ),
        "not-a-knot": lambda t, v, axis: interpolate.CubicSpline(t, v, axis=axis),
        ("natural", "clamped"): lambda t, v, axis: interpolate.CubicSpline(
            t, v, axis=axis, bc_type=("natural", "clamped")
        ),
    }
    fx = rules[bc[0]](GX, f, axis=0)(GX, 1)
    px, py = rng.uniform(-0.1, 2.1, 40), rng.uniform(-1.1, 1.1, 40)
    c = tensor_spline_coefficients(GX, GY, f, bc=bc)
    for i, j in ORDERS:
        values, slopes = (rules[bc[1]](GY, g, axis=1)(py, j) for g in (f, fx))  # (nx, 40)
        ref = [
            interpolate.CubicHermiteSpline(GX, values[:, k], slopes[:, k])(px[k], i)
            for k in range(40)
        ]
        got = piecewise_bicubic_evaluate(GX, GY, c, px, py, derivative=(i, j))
        np.testing.assert_allclose(got, ref, atol=1e-11 * (1 + np.abs(ref).max()))


# Per-end conditions and the parabolic run-out end. The run-out end sets the cubic
# term of the end interval to zero, f'''(x0+) = 0: the end condition of Kershaw
# that is exact for quadratics (de Boor, "end conditions in univariate spline
# interpolation", https://pages.cs.wisc.edu/~deboor/toast/pages011.html).
ENDS = ("not-a-knot", "natural", "clamped", "parabolic-runout")
PAIRS = [(a, b) for a in ENDS for b in ENDS]


def _dense_spline(x, y, ends, end_slopes=(0.0, 0.0)):
    """Power coefficients ``(4, n - 1, *batch)`` from the defining equations,
    solved as one dense system in the 4 (n - 1) coefficients: interpolation at
    both knots of each interval, continuity of the first and second derivative
    at the interior knots, and one row per end condition (zero cubic term of the
    end interval for run-out, third derivative continuous for not-a-knot)."""
    from math import factorial

    n, h = x.size, np.diff(x)
    m = n - 1

    def row(i, u, k):  # k-th derivative of interval i at offset u
        r = np.zeros(4 * m, dtype=complex if np.iscomplexobj(y) else float)
        for j, power in enumerate((3, 2, 1, 0)):
            if power >= k:
                r[4 * i + j] = factorial(power) // factorial(power - k) * u ** (power - k)
        return r

    zero = np.zeros(y.shape[1:], y.dtype)
    eqs = []
    for i in range(m):
        eqs += [(row(i, 0.0, 0), y[i]), (row(i, h[i], 0), y[i + 1])]
    for i in range(m - 1):
        eqs += [(row(i, h[i], k) - row(i + 1, 0.0, k), zero) for k in (1, 2)]
    for side, kind in enumerate(ends):
        i, u = (0, 0.0) if side == 0 else (m - 1, h[-1])
        j = 0 if side == 0 else m - 2
        eqs.append(
            {
                "parabolic-runout": (row(i, u, 3), zero),
                "natural": (row(i, u, 2), zero),
                "clamped": (row(i, u, 1), zero + end_slopes[side]),
                "not-a-knot": (row(j, h[j], 3) - row(j + 1, 0.0, 3), zero),
            }[kind]
        )
    a = np.array([e[0] for e in eqs])
    b = np.array([e[1] for e in eqs]).reshape(4 * m, -1)
    return np.linalg.solve(a, b).reshape((m, 4) + y.shape[1:]).swapaxes(0, 1)


@pytest.mark.parametrize("bc", ["not-a-knot", "natural", "clamped", "periodic"])
def test_single_string_is_the_same_condition_at_both_ends_bit_for_bit(bc):
    for n in (2, 3, 4, X.size):
        if bc == "periodic" and n < 4:
            continue
        y = RNG.normal(size=(n, 3))
        one = cubic_spline(X[:n], y, bc=bc, end_slopes=(0.3, -0.2))
        two = cubic_spline(X[:n], y, bc=(bc, bc), end_slopes=(0.3, -0.2))
        for a, b in zip(one, two, strict=True):
            np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(
            cubic_spline_coefficients(one), cubic_spline_coefficients(two)
        )
    f = RNG.normal(size=(GX.size, GY.size))
    f[-1] = f[0]
    f[:, -1] = f[:, 0]
    np.testing.assert_array_equal(
        tensor_spline_coefficients(GX, GY, f, bc=(bc, bc)),
        tensor_spline_coefficients(GX, GY, f, bc=((bc, bc), (bc, bc))),
    )


@pytest.mark.parametrize("pair", [p for p in PAIRS if "parabolic-runout" not in p])
@pytest.mark.parametrize("n", [2, 3, 4, 11])
def test_per_end_conditions_match_scipy(pair, n):
    x, y = X[:n], RNG.normal(size=(n, 2, 3))
    slopes = (0.7, -1.3)
    scipy_bc = tuple(
        (1, np.full((2, 3), s)) if e == "clamped" else e for e, s in zip(pair, slopes, strict=True)
    )
    ref = interpolate.CubicSpline(x, y, bc_type=scipy_bc, axis=0)
    spline = cubic_spline(x, y, bc=pair, end_slopes=slopes)
    p = x[0] + (x[-1] - x[0]) * np.linspace(-0.15, 1.15, 53)  # inside, at and beyond the ends
    scale = np.abs(ref(p)).max()
    for k, v in enumerate(_eval_all(spline, p)):
        tol = 5e-13 * scale / np.diff(x).min() ** k  # rounding of a k-th derivative
        np.testing.assert_allclose(v, ref(p, k), rtol=0, atol=tol)


@pytest.mark.parametrize("pair", PAIRS)
@pytest.mark.parametrize("n", [3, 4, 11])
def test_per_end_conditions_solve_the_defining_equations(pair, n):
    if n == 3 and pair == ("not-a-knot", "not-a-knot"):
        pytest.skip("the two not-a-knot rows coincide on three knots: the parabola")
    x, y = X[:n], RNG.normal(size=(n, 2))
    slopes = (0.7, -1.3)
    c = cubic_spline_coefficients(cubic_spline(x, y, bc=pair, end_slopes=slopes))
    ref = _dense_spline(x, y, pair, slopes)
    np.testing.assert_allclose(c, ref, rtol=0, atol=1e-11 * np.abs(ref).max())
    for side, kind in enumerate(pair):
        if kind == "parabolic-runout":  # the end interval is a parabola
            assert np.abs(c[0, -side]).max() < 1e-11 * np.abs(c).max()


def test_runout_end_reproduces_every_quadratic():
    q = np.polynomial.Polynomial(RNG.normal(size=3))
    hmin = np.diff(X).min()
    dq = q.deriv()
    cases = [
        (("parabolic-runout", "parabolic-runout"), X),
        (("parabolic-runout", "not-a-knot"), X),
        (("clamped", "parabolic-runout"), X),
        (("parabolic-runout", "clamped"), X[:4]),
        (("parabolic-runout", "parabolic-runout"), X[:3]),  # the parabola through three points
        (("clamped", "parabolic-runout"), X[:2]),  # the parabola with the given slope
        (("parabolic-runout", "parabolic-runout"), X[:2]),  # the line
    ]
    for pair, x in cases:
        secant = (q(x[-1]) - q(x[0])) / (x[-1] - x[0])  # the line: q(x0) + secant (t - x0)
        line = np.polynomial.Polynomial([q(x[0]), secant], domain=[x[0], x[0] + 1], window=[0, 1])
        f = q if x.size > 2 or "clamped" in pair else line
        spline = cubic_spline(x, q(x), bc=pair, end_slopes=(dq(x[0]), dq(x[-1])))
        p = x[0] + (x[-1] - x[0]) * np.linspace(-0.15, 1.15, 53)  # inside, at and beyond the ends
        scale = np.abs(q(p)).max()
        for k, v in enumerate(_eval_all(spline, p)):  # secants carry eps |y| / h of rounding
            np.testing.assert_allclose(
                v, f.deriv(k)(p), rtol=0, atol=3e-14 * scale / hmin ** (k + 1)
            )
    xx, yy = np.meshgrid(GX, GY, indexing="ij")
    qy = np.polynomial.Polynomial(RNG.normal(size=3))
    c = tensor_spline_coefficients(
        GX, GY, q(xx) * qy(yy), bc=(("parabolic-runout",) * 2, ("parabolic-runout", "not-a-knot"))
    )
    px, py = np.linspace(-0.2, 2.2, 7), np.linspace(-1.2, 1.2, 7)
    np.testing.assert_allclose(
        piecewise_bicubic_evaluate(GX, GY, c, px, py), q(px) * qy(py), rtol=0, atol=1e-11
    )


def test_runout_convergence_orders():
    """Value error h^4 in the interior and next to a not-a-knot end, h^3 next to a
    run-out end (measured 3.0-3.1 there, 3.9-4.2 elsewhere, at 64-256 intervals)."""
    f = lambda t: np.exp(np.sin(3 * t)) * (1 + t * t)  # noqa: E731
    errors = []
    for n in (64, 128, 256):
        t = np.linspace(0.0, 1.0, n + 1)
        t[1:-1] += 0.3 * (t[1] - t[0]) * np.sin(5 * t[1:-1])  # smooth non-uniform grid
        spline = cubic_spline(t, f(t), bc=("not-a-knot", "parabolic-runout"))
        regions = [(t[0], t[1]), (0.3, 0.7), (t[-2], t[-1])]
        errors.append(
            [
                np.abs(cubic_spline_evaluate(spline, q) - f(q)).max()
                for q in (np.linspace(a, b, 201) for a, b in regions)
            ]
        )
    orders = np.log2(np.asarray(errors[:-1]) / np.asarray(errors[1:]))
    for k, expected in enumerate((4, 4, 3)):
        assert np.all(np.abs(orders[:, k] - expected) < 0.25), (k, orders[:, k])


def _essos_radial_reference(grid, scaled, s):
    """The spline of ESSOS ``essos/fields.py::_radial_interp`` (uwplasma/ESSOS main,
    e32495f), in NumPy, for the already scaled table (the axis powers left out):
    slopes per grid step from rows m0 = m1 = step0 (a line in the first interval),
    m[i-1] + 4 m[i] + m[i+1] = 3 (f[i+1] - f[i-1]) and m[n-2] + m[n-1] = 2 step[-1]
    (a parabola in the last), cubic Hermite on uniform s, continued past the last
    node by the parabola with the end value, slope and curvature."""
    n, step = len(grid), np.diff(scaled, axis=0)
    a = np.zeros((n, n))
    a[0, 0] = a[1, 1] = a[-1, -1] = a[-1, -2] = 1.0
    for i in range(2, n - 1):
        a[i, i - 1 : i + 2] = (1.0, 4.0, 1.0)
    rhs = np.concatenate([step[:1], step[:1], 3 * (scaled[3:] - scaled[1:-2]), 2 * step[-1:]])
    slope = np.linalg.solve(a, rhs)
    ds = grid[1] - grid[0]
    i = np.clip(np.floor((s - grid[0]) / ds).astype(int), 0, n - 2)
    u = ((s - grid[i]) / ds)[:, None]
    t = np.minimum(u, 1.0)
    h = [(1 + 2 * t) * (1 - t) ** 2, t * (1 - t) ** 2, t * t * (3 - 2 * t), t * t * (t - 1)]
    over = np.maximum(u - 1.0, 0.0)
    beyond = over * slope[i + 1] + 0.5 * over**2 * (
        6 * (scaled[i] - scaled[i + 1]) + 2 * slope[i] + 4 * slope[i + 1]
    )
    return (
        h[0] * scaled[i] + h[1] * slope[i] + h[2] * scaled[i + 1] + h[3] * slope[i + 1] + beyond,
        slope / ds,
    )


@pytest.mark.parametrize("half", [False, True])
def test_reproduces_the_essos_radial_spline(half):
    """Clamped left end (the secant of the first interval), run-out right end, and
    that secant prepended as the slope of the first node: the C1 spline of ESSOS,
    whose continuation beyond the last node is the end parabola."""
    ns = 51
    ds = 1.0 / (ns - 1)
    grid = np.linspace(ds / 2, 1 - ds / 2, ns - 1) if half else np.linspace(0.0, 1.0, ns)
    k = np.arange(4)
    scaled = np.exp(np.sin(3 * grid[:, None] + k)) * (1 + grid[:, None] ** 2) * (k + 1)
    s = np.linspace(-0.05, 1.08, 400)
    ref, ref_slopes = _essos_radial_reference(grid, scaled, s)
    d0 = (scaled[1] - scaled[0]) / (grid[1] - grid[0])
    tail = cubic_spline(
        grid[1:], scaled[1:], bc=("clamped", "parabolic-runout"), end_slopes=(d0, 0)
    )
    slopes = jnp.concatenate([d0[None], tail.slopes])
    spline = CubicSpline(grid, scaled, slopes, tail.period, jnp.asarray(False))
    scale = np.abs(ref).max()
    np.testing.assert_allclose(slopes, ref_slopes, rtol=0, atol=1e-12 * np.abs(ref_slopes).max())
    np.testing.assert_allclose(cubic_spline_evaluate(spline, s), ref, rtol=0, atol=1e-12 * scale)


def test_per_end_conditions_jit_vmap_float32_and_complex():
    pair = ("clamped", "parabolic-runout")
    ys = RNG.normal(size=(4, X.size))
    fit = jax.jit(
        lambda y: cubic_spline_evaluate(cubic_spline(X, y, bc=pair, end_slopes=(0.5, 0)), P)
    )
    together = fit(ys.T)
    np.testing.assert_allclose(jax.vmap(fit)(ys), together.T, atol=1e-13)
    ref = cubic_spline_evaluate(_from_coefficients(_dense_spline(X, ys.T, pair, (0.5, 0.0))), P)
    np.testing.assert_allclose(together, ref, atol=1e-11)
    s32 = cubic_spline(X.astype(np.float32), ys[0].astype(np.float32), bc=pair, end_slopes=(0.5, 0))
    v32 = cubic_spline_evaluate(s32, P.astype(np.float32))
    assert v32.dtype == jnp.float32
    np.testing.assert_allclose(v32, together[:, 0], atol=1e-4 * (1 + np.abs(together).max()))
    z = np.exp(1j * X) + RNG.normal(size=X.size)
    spline = cubic_spline(X, z, bc=("parabolic-runout", "natural"))
    for k in range(3):
        v = np.asarray(cubic_spline_evaluate(spline, P, derivative=k))
        for part in (np.real, np.imag):
            other = cubic_spline(X, part(z), bc=("parabolic-runout", "natural"))
            np.testing.assert_allclose(
                part(v), cubic_spline_evaluate(other, P, derivative=k), atol=1e-12
            )
    ref = _dense_spline(X, z, ("parabolic-runout", "natural"))
    np.testing.assert_allclose(
        cubic_spline_coefficients(spline), ref, rtol=0, atol=1e-12 * np.abs(ref).max()
    )


def _from_coefficients(c):
    """The spline with knot slopes c[2] (and the end slope of the last interval) on X."""
    h = np.diff(X)[(slice(None),) + (None,) * (c.ndim - 2)]
    last = 3 * c[0, -1] * h[-1] ** 2 + 2 * c[1, -1] * h[-1] + c[2, -1]
    y = np.concatenate(
        [c[3], (((c[0, -1] * h[-1] + c[1, -1]) * h[-1] + c[2, -1]) * h[-1] + c[3, -1])[None]]
    )
    return CubicSpline(X, y, np.concatenate([c[2], last[None]]), 0.0, True)


def test_per_end_condition_errors():
    with pytest.raises(ValueError, match="periodic"):
        cubic_spline(X, np.zeros(X.size), bc=("periodic", "natural"))
    for bad in (
        ("natural",),
        ("natural", "natural", "natural"),
        ("natural", "cyclic"),
        ["natural", "natural"],
    ):
        with pytest.raises(ValueError, match="unknown bc"):
            cubic_spline(X, np.zeros(X.size), bc=bad)
    with pytest.raises(ValueError, match="no boundary"):
        cubic_spline(X, np.zeros(X.size), bc=("not-a-knot", "parabolic-runout"), monotone=True)
    with pytest.raises(ValueError, match="no boundary"):
        cubic_spline(X, np.zeros(X.size), bc=("clamped", "natural"), slopes="akima")
    same = cubic_spline(X, np.sin(X), bc=("not-a-knot", "not-a-knot"), monotone=True)
    np.testing.assert_array_equal(same.slopes, cubic_spline(X, np.sin(X), monotone=True).slopes)
    with pytest.raises(ValueError, match="at least 2"):
        cubic_spline(X[:1], np.zeros(1), bc=("clamped", "parabolic-runout"))
    with pytest.raises(ValueError, match="periodic"):
        tensor_spline_coefficients(
            GX, GY, np.zeros((GX.size, GY.size)), bc=(("periodic", "clamped"), "natural")
        )


@pytest.mark.parametrize("n", [2, 3, 7, 33, 128])
@pytest.mark.parametrize("periodic", [False, True])
def test_uniform_index_equals_the_search_bit_for_bit(n, periodic):
    """On equally spaced knots the direct index of cubic_spline_evaluate picks the
    interval of the search at every point: at each knot the interval to its right,
    at x[-1] the last interval, beyond the ends the end interval, and at NaN the
    last interval; so the results and the data gradients are identical.
    (piecewise_cubic_evaluate keeps the plain floor, which may pick the other
    neighbour at a knot.)"""
    if periodic and n < 4:
        pytest.skip("periodic needs four knots")
    x = np.linspace(0.1, 0.7, n)  # spacings that do not divide exactly
    y = RNG.normal(size=(n, 2))
    if periodic:
        y[-1] = y[0]
    spline = cubic_spline(x, y, bc="periodic" if periodic else "not-a-knot")
    h = x[1] - x[0]
    p = np.r_[x, x + 1e-17, np.nextafter(x, -np.inf), np.nextafter(x, np.inf), x[0] - h, x[-1] + h]
    p = np.r_[p, RNG.uniform(-0.2, 1.0, 50), 1e12, -1e12, np.nan]
    orders = (0, 1, 2)
    jitted = jax.jit(cubic_spline_evaluate, static_argnames=("derivative", "uniform"))
    for f in (
        lambda u: cubic_spline_evaluate(spline, p, derivative=orders, uniform=u),
        lambda u: jitted(spline, p, derivative=orders, uniform=u),
    ):
        for searched, direct in zip(f(False), f(True), strict=True):
            np.testing.assert_array_equal(searched, direct)

    def data_gradient(u):
        def total(y, s):
            spline_ys = CubicSpline(spline.x, y, s, spline.period, spline.smooth)
            return cubic_spline_evaluate(spline_ys, p, uniform=u).sum(axis=-1)

        return jax.vjp(total, spline.y, spline.slopes)[1](np.ones(p.size))

    for searched, direct in zip(data_gradient(False), data_gradient(True), strict=True):
        np.testing.assert_array_equal(searched, direct)  # the NaN rows included
    slope = jax.vmap(jax.grad(lambda q: cubic_spline_evaluate(spline, q, uniform=True)[0]))(p[:9])
    ref = cubic_spline_evaluate(spline, p[:9], derivative=1)[:, 0]
    np.testing.assert_allclose(slope, ref, rtol=1e-14, atol=1e-14 * np.abs(ref).max())
    with pytest.raises(ValueError, match="equally spaced"):
        cubic_spline_evaluate(cubic_spline(X, X), P, uniform=True)


@pytest.mark.parametrize("npts", [1, 40])
def test_constant_points_leave_the_index_to_xla(npts, monkeypatch):
    """An optimization barrier keeps a searched index of traced points out of the
    gathers that use it. Constant points are left without it, so that XLA folds
    their search at compile time as before: under jit, with and without vmap over
    the data, the results equal those of the code with the barrier removed."""
    x = np.sort(np.r_[0.0, RNG.uniform(0.0, 1.0, 46), 1.0])  # binary search
    ys = RNG.normal(size=(64, x.size, 3))
    p = jnp.asarray(RNG.uniform(-0.1, 1.1, npts))

    def results():
        f = lambda y: cubic_spline_evaluate(cubic_spline(x, y), p, derivative=(0, 1))  # noqa: E731
        c = lambda y: piecewise_cubic_evaluate(x, cubic_spline_coefficients(cubic_spline(x, y)), p)  # noqa: E731
        return [
            jax.jit(jax.vmap(f))(ys),
            jax.jit(jax.vmap(f))(ys[..., 0]),
            jax.jit(f)(ys[0]),
            jax.jit(c)(ys[0]),
            jax.jit(lambda y: cubic_spline_antiderivative(cubic_spline(x, y), p))(ys[0]),
        ]

    traced = jax.make_jaxpr(lambda q: cubic_spline_evaluate(cubic_spline(x, ys[0]), q))(p)
    got = results()
    monkeypatch.setattr(jax.lax, "optimization_barrier", lambda v: v)
    for a, b in zip(jax.tree.leaves(got), jax.tree.leaves(results()), strict=True):
        np.testing.assert_array_equal(a, b)
    assert ("optimization_barrier" in str(traced)) == (npts > 1)  # traced points keep it


# Akima where both weights vanish. Knots 3 to 7 lie on a line, so the four secants
# around knot 5 are equal and both of its weights are zero.
XA = np.array([0.0, 0.13, 0.3, 0.41, 0.55, 0.62, 0.8, 0.97, 1.1, 1.32, 1.5, 1.71])
YA = np.cos(3.0 * XA) + np.r_[0.4, -0.2, 0.1, 0, 0, 0, 0, 0, 0.3, -0.1, 0.2, 0.0]
YA[3:8] = 0.7 * XA[3:8] + 0.1


@pytest.mark.parametrize("eps", [0.0, 1e-10])
def test_akima_fallback_is_the_mean_of_the_inner_secants(eps):
    """Below the threshold the slope is the mean of the two secants next to the
    knot, Akima's own rule (J. ACM 17 (1970) 589). SciPy takes the mean of the two
    outer secants, which differs from it by less than the threshold: the values
    agree to 1e-9 next to that knot and to 1e-12 elsewhere. ``eps`` moves the run
    off its line but keeps both weights below the threshold."""
    y = YA.copy()
    y[5] += eps
    spline = cubic_spline(XA, y, slopes="akima")
    d = np.diff(y) / np.diff(XA)
    np.testing.assert_allclose(spline.slopes[5], 0.5 * (d[4] + d[5]), rtol=1e-15)
    p = np.linspace(-0.1, 1.8, 300)
    ref = interpolate.Akima1DInterpolator(XA, y, extrapolate=True)(p)
    err = np.abs(cubic_spline_evaluate(spline, p) - ref) / np.abs(ref).max()
    near = (p > XA[4]) & (p < XA[6])
    assert err[~near].max() <= 1e-12 and err[near].max() <= 1e-9


def test_akima_derivative_on_a_collinear_run_is_that_of_makima():
    """The Akima slope is not differentiable where both weights vanish. Automatic
    differentiation returns the derivative of the inner-secant mean, which there
    equals the derivative of makima (whose weights stay positive on a line of
    nonzero slope), in the data and in the knots."""
    for argnum in (0, 1):
        for jac in (jax.jacfwd, jax.jacrev):
            akima, makima = (
                jac(lambda x, y, m=m: cubic_spline(x, y, slopes=m).slopes[5], argnum)(XA, YA)
                for m in ("akima", "makima")
            )
            np.testing.assert_allclose(akima, makima, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("rule", ["akima", "secant-mean", "bessel"])
def test_slope_rules_follow_an_added_line_exactly(rule):
    """Adding the line a x + b to the data adds a to every secant and so to every
    slope, at the knots where Akima's weights vanish too."""
    for y in (YA, np.sin(4.0 * XA)):
        _, tangent = jax.jvp(
            lambda v: cubic_spline(XA, v, slopes=rule).slopes, (y,), (0.7 * XA - 0.2,)
        )
        np.testing.assert_allclose(tangent, 0.7, rtol=1e-12)


def _local_slopes(x, y, rule):
    """Knot slopes from their definitions, knot by knot: the mean of the secants
    on either side (the one secant at an end), or the slope at the knot of the
    parabola through it and its two neighbours (through the three end knots at an
    end), by numpy.polyfit; two knots give the line."""
    d = np.diff(y, axis=0) / np.diff(x).reshape((-1,) + (1,) * (y.ndim - 1))
    if x.size == 2 or rule == "secant-mean":
        return np.array([d[max(i - 1, 0) : i + 1].mean(axis=0) for i in range(x.size)])
    first = [min(max(i - 1, 0), x.size - 3) for i in range(x.size)]
    return np.array(
        [np.polyfit(x[j : j + 3] - x[i], y[j : j + 3], 2)[1] for i, j in enumerate(first)]
    )


@pytest.mark.parametrize("rule", ["secant-mean", "bessel"])
@pytest.mark.parametrize("n", [2, 3, 4, 11])
def test_local_slope_rules(rule, n):
    """Against the definitions; the Hermite cubics of those slopes as SciPy's;
    complex data as its two parts; Bessel reproduces every quadratic and
    secant-mean every line, inside and beyond the knots."""
    rng = np.random.default_rng(n)
    x = X if n == 11 else np.sort(rng.uniform(0.0, 2.0, n))
    y = rng.normal(size=(n, 2)) + 1j * rng.normal(size=(n, 2))
    spline = jax.jit(lambda x, y: cubic_spline(x, y, slopes=rule))(x, y)
    for part in (np.real, np.imag):
        slopes = _local_slopes(x, part(y), rule)
        np.testing.assert_allclose(part(spline.slopes), slopes, rtol=1e-12, atol=1e-12)
        ref = interpolate.CubicHermiteSpline(x, part(y), slopes)
        for k in range(3):
            want = ref(P, k)
            got = part(cubic_spline_evaluate(spline, P, derivative=k))
            np.testing.assert_allclose(got, want, atol=1e-12 * (1 + np.abs(want).max()))
    one = jax.vmap(lambda v: cubic_spline(x, v, slopes=rule).slopes, 1, 1)(y)
    np.testing.assert_allclose(one, spline.slopes, rtol=1e-15, atol=1e-15)
    a, b, c = rng.normal(size=3)
    exact = (a + b * P + c * P**2, b + 2 * c * P, 2 * c + 0 * P)
    if rule == "secant-mean" or n == 2:
        exact, c = (a + b * P, b + 0 * P, 0 * P), 0.0
    fit = cubic_spline(x, a + b * x + c * x**2, slopes=rule)
    for k in range(3):
        got = cubic_spline_evaluate(fit, P, derivative=k)
        np.testing.assert_allclose(
            got, exact[k], atol=1e-12 * (1 + abs(b) + abs(c)) / np.diff(x).min() ** k
        )
    if n == 3 and rule == "bessel":  # the parabola, as not-a-knot on three knots
        np.testing.assert_array_equal(spline.slopes, cubic_spline(x, y).slopes)


@pytest.mark.parametrize("bc", [("bessel", "secant-mean"), ("not-a-knot", "bessel")])
def test_tensor_spline_with_linear_slope_rules_is_the_tensor_product(bc):
    """Linear rules commute: the reference interpolates each row along y with
    its rule, then the results along x."""
    rng = np.random.default_rng(47)
    f = rng.normal(size=(GX.size, GY.size))
    px, py = rng.uniform(-0.1, 2.1, 30), rng.uniform(-1.1, 1.1, 30)
    c = tensor_spline_coefficients(GX, GY, f, bc=bc)

    def along(t, v, rule, q, k):  # (len(t), m) data -> (len(q), m)
        if rule == "not-a-knot":
            return interpolate.CubicSpline(t, v)(q, k)
        return interpolate.CubicHermiteSpline(t, v, _local_slopes(t, v, rule))(q, k)

    for i, j in ORDERS:
        rows = along(GY, f.T, bc[1], py, j)  # (30, nx): row k at py[k]
        ref = [along(GX, rows[k], bc[0], px[k : k + 1], i)[0] for k in range(30)]
        got = piecewise_bicubic_evaluate(GX, GY, c, px, py, derivative=(i, j))
        np.testing.assert_allclose(got, ref, atol=1e-11 * (1 + np.abs(ref).max()))


def test_extrapolate_false_is_nan_outside_with_finite_gradients_inside():
    """NaN outside the knots, as SciPy's ``extrapolate=False``; inside the values
    are those of the default; a periodic axis wraps as before. Outside points get
    zero gradient and the inside gradients are those of the inside points alone."""
    rng = np.random.default_rng(48)
    y = rng.normal(size=(X.size, 2))
    p = np.r_[P, X[0], X[-1], np.nextafter(X[-1], np.inf), np.nan]
    inside = (p >= X[0]) & (p <= X[-1])
    spline = cubic_spline(X, y)
    c = cubic_spline_coefficients(spline)
    ref = interpolate.CubicSpline(X, y, extrapolate=False)
    for k in (0, 1, 2):
        for f in (
            lambda e, k=k: cubic_spline_evaluate(spline, p, derivative=k, extrapolate=e),
            lambda e, k=k: piecewise_cubic_evaluate(X, c, p, derivative=k, extrapolate=e),
        ):
            got = f(False)
            np.testing.assert_array_equal(np.isnan(got), np.isnan(ref(p, k)))
            np.testing.assert_array_equal(got[inside], f(True)[inside])
    wrap = cubic_spline(X, np.r_[y[:-1], y[:1]], bc="periodic")
    np.testing.assert_array_equal(
        cubic_spline_evaluate(wrap, p, extrapolate=False), cubic_spline_evaluate(wrap, p)
    )
    np.testing.assert_array_equal(
        piecewise_cubic_evaluate(X, c, p, periodic=True, extrapolate=False),
        piecewise_cubic_evaluate(X, c, p, periodic=True),
    )
    f2 = rng.normal(size=(GX.size, GY.size, 2))
    c2 = tensor_spline_coefficients(GX, GY, f2, bc=("not-a-knot", "periodic"))
    qx, qy = np.r_[-0.1, 0.5, 1.0, 2.1][:, None], np.r_[-1.5, 0.0, 1.5][None, :]
    for per in (False, True):
        got = piecewise_bicubic_evaluate(
            GX, GY, c2, qx, qy, periodic=(False, per), extrapolate=False
        )
        full = piecewise_bicubic_evaluate(GX, GY, c2, qx, qy, periodic=(False, per))
        out = (np.abs(qx - 1.0) > 1.0) | ((not per) & (np.abs(qy) > 1.0))
        np.testing.assert_array_equal(np.isnan(got[..., 0]), out)
        np.testing.assert_array_equal(got[~out], full[~out])

    q = p[:-1]  # without the NaN point
    keep = inside[:-1]

    def loss(y, q, extrapolate=False):
        values = cubic_spline_evaluate(cubic_spline(X, y), q, extrapolate=extrapolate)
        return jnp.nansum(jnp.sin(values))

    gy, gq = jax.jit(jax.grad(loss, (0, 1)))(y, q)
    ry, rq = jax.grad(loss, (0, 1))(y, q[keep], True)
    np.testing.assert_allclose(gy, ry, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(gq[keep], rq, rtol=1e-13, atol=1e-13)
    np.testing.assert_array_equal(gq[~keep], 0.0)
    _, tangent = jax.jvp(lambda v: loss(v, q), (y,), (np.ones_like(y),))
    assert np.isfinite(tangent)


@pytest.mark.parametrize("n", [2, 3, 5, 11])
def test_bessel_end_slopes_match_scipy_clamped_at_the_end_parabolas(n):
    # Bessel end condition (de Boor, A Practical Guide to Splines, ch. IV): each end
    # is clamped to the slope of the parabola through its three end knots, as in
    # VMEC's spline_cubic; two knots give the secant.
    x, y = X[:n], RNG.normal(size=(n, 2))
    k = min(n - 1, 2)
    slopes = [np.polyval(np.polyder(np.polyfit(x[i], y[i, j], k)), x[e])
              for i, e in ((slice(0, 3), 0), (slice(-3, None), -1)) for j in range(2)]
    ref = interpolate.CubicSpline(x, y, bc_type=((1, slopes[:2]), (1, slopes[2:])), axis=0)
    spline = cubic_spline(x, y, bc="clamped", end_slopes="bessel")
    p = np.linspace(x[0], x[-1], 41)
    for k, v in enumerate(_eval_all(spline, p)):
        np.testing.assert_allclose(v, ref(p, k), rtol=0, atol=1e-12 / np.diff(x).min() ** k)
    mixed = cubic_spline(x, y, bc="clamped", end_slopes=("bessel", 0.7))
    np.testing.assert_allclose(mixed.slopes[0], spline.slopes[0], rtol=1e-12)
    np.testing.assert_allclose(mixed.slopes[-1], 0.7, rtol=1e-12)
    with pytest.raises(ValueError, match="end_slopes"):
        cubic_spline(x, y, bc="clamped", end_slopes=("parabola", 0.0))
