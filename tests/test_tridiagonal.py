"""Tests for solvax.tridiagonal: batched Thomas / fused solve vs dense reference.

The Thomas kernel is ported verbatim from the parity-proven vmec_jax radial
preconditioner (``vmec_jax/core/preconditioner.py``); these tests pin it
against a dense reference, a hand-written numpy Thomas sweep, and the fused
``jax.lax.linalg`` backend.
"""

import os
import subprocess
import sys
import types
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import solvax
from solvax import (
    cyclic_tridiagonal_solve,
    tridiagonal_factor,
    tridiagonal_solve,
    tridiagonal_solve_checked,
    tridiagonal_solve_factored,
    tridiagonal_solve_factored_checked,
)
from solvax.tridiagonal import (
    _PALLAS_OK,
    _THOMAS_WITH_PIVOTS,
    _checked_tridiagonal_result,
    _pallas_thomas,
    _pallas_with_pivots,
    _scan_with_pivots,
    _thomas_pivots,
    _triton_targets_device,
)

jax.config.update("jax_enable_x64", True)


def make_tridiag(n, columns=(), n_fields=None, seed=0, dominance=5.0):
    """Random diagonally-dominant tridiagonal system + a dense per-column form."""
    rng = np.random.default_rng(seed)
    sys_shape = (n, *columns)
    lower = rng.standard_normal(sys_shape)
    upper = rng.standard_normal(sys_shape)
    diag = dominance + rng.random(sys_shape)  # dominant -> well conditioned
    rhs_shape = sys_shape if n_fields is None else sys_shape + (n_fields,)
    rhs = rng.standard_normal(rhs_shape)
    return (
        jnp.asarray(lower),
        jnp.asarray(diag),
        jnp.asarray(upper),
        jnp.asarray(rhs),
    )


def dense_solve(lower, diag, upper, rhs):
    """Reference: build the dense matrix per column and solve with numpy."""
    lower = np.asarray(lower)
    diag = np.asarray(diag)
    upper = np.asarray(upper)
    rhs = np.asarray(rhs)
    n = diag.shape[0]
    columns = diag.shape[1:]
    out = np.zeros_like(rhs)
    for idx in np.ndindex(*columns):
        a = np.diag(diag[(slice(None), *idx)])
        a += np.diag(upper[(slice(None), *idx)][:-1], 1)
        a += np.diag(lower[(slice(None), *idx)][1:], -1)
        b = rhs[(slice(None), *idx)]
        out[(slice(None), *idx)] = np.linalg.solve(a, b.reshape(n, -1)).reshape(b.shape)
    return out


def dense_cyclic_solve(lower, diag, upper, rhs):
    """Dense reference including the two periodic corner coefficients."""
    lower, diag, upper, rhs = map(np.asarray, (lower, diag, upper, rhs))
    out = np.zeros_like(rhs)
    n = diag.shape[0]
    for idx in np.ndindex(*diag.shape[1:]):
        a = np.diag(diag[(slice(None), *idx)])
        a += np.diag(upper[(slice(None), *idx)][:-1], 1)
        a += np.diag(lower[(slice(None), *idx)][1:], -1)
        a[0, -1] = lower[(0, *idx)]
        a[-1, 0] = upper[(-1, *idx)]
        b = rhs[(slice(None), *idx)]
        out[(slice(None), *idx)] = np.linalg.solve(a, b.reshape(n, -1)).reshape(b.shape)
    return out


def numpy_thomas(lower, diag, upper, rhs):
    """A textbook scalar Thomas sweep (single system, single rhs)."""
    lower, diag, upper, rhs = map(np.asarray, (lower, diag, upper, rhs))
    n = diag.size
    cp = np.zeros(n)
    dp = np.zeros(n)
    cp[0] = upper[0] / diag[0]
    dp[0] = rhs[0] / diag[0]
    for j in range(1, n):
        denom = diag[j] - lower[j] * cp[j - 1]
        cp[j] = upper[j] / denom
        dp[j] = (rhs[j] - lower[j] * dp[j - 1]) / denom
    x = np.zeros(n)
    x[-1] = dp[-1]
    for j in range(n - 2, -1, -1):
        x[j] = dp[j] - cp[j] * x[j + 1]
    return x


@pytest.mark.gpu
@pytest.mark.parametrize("method", ["thomas", "lax", "auto"])
@pytest.mark.parametrize(
    "n,columns,n_fields",
    [(5, (), None), (10, (3,), None), (8, (2, 2), 2), (20, (4,), 3), (3, (), None)],
)
def test_matches_dense(method, n, columns, n_fields):
    lower, diag, upper, rhs = make_tridiag(n, columns, n_fields)
    x = tridiagonal_solve(lower, diag, upper, rhs, method=method)
    x_ref = dense_solve(lower, diag, upper, rhs)
    assert x.shape == rhs.shape
    assert np.allclose(np.asarray(x), x_ref, atol=1e-10)


@pytest.mark.parametrize("method", ["thomas", "lax", "auto"])
@pytest.mark.parametrize("band_shape", [(), (1, 2), (5, 1)])
def test_broadcast_bands_match_dense_values_diagnostics_and_gradients(method, band_shape):
    lower = jnp.full(band_shape, 0.2)
    upper = jnp.full(band_shape, -0.3)
    diag = jnp.full((5, 2), 4.0)
    rhs = jnp.arange(30.0).reshape(5, 2, 3) / 10.0

    def reference(lo):
        return dense_solve(np.broadcast_to(lo, diag.shape), diag,
                           np.broadcast_to(upper, diag.shape), rhs)

    checked = jax.jit(lambda lo: tridiagonal_solve_checked(lo, diag, upper, rhs, method=method))
    result = checked(lower)
    np.testing.assert_allclose(result.solution, reference(lower), rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(
        result.solution, tridiagonal_solve(lower, diag, upper, rhs, method=method),
        rtol=1e-13, atol=1e-13,
    )
    assert result.diagnostics.fallback_used.shape == diag.shape[1:]
    assert not np.any(result.diagnostics.fallback_used)
    loss = lambda lo: jnp.sum(checked(lo).solution ** 2)  # noqa: E731
    directional = jnp.sum(jax.grad(loss)(lower))
    step = 1e-5
    finite_difference = (np.sum(reference(lower + step) ** 2)
                         - np.sum(reference(lower - step) ** 2)) / (2 * step)
    np.testing.assert_allclose(directional, finite_difference, rtol=2e-8, atol=1e-10)


def test_thomas_matches_textbook_reference():
    lower, diag, upper, rhs = make_tridiag(12, (), None, seed=3)
    x = tridiagonal_solve(lower, diag, upper, rhs, method="thomas")
    x_ref = numpy_thomas(lower, diag, upper, rhs)
    assert np.allclose(np.asarray(x), x_ref, atol=1e-13)


def test_factored_solve_reuses_bands_for_multiple_right_hand_sides():
    lower, diag, upper, rhs = make_tridiag(12, (3,), 2, seed=31)
    factors = jax.jit(tridiagonal_factor)(lower, diag, upper)
    solve = jax.jit(lambda value: tridiagonal_solve_factored(factors, value))

    first = solve(rhs)
    second_rhs = (1.5 - 0.2j) * rhs
    second = solve(second_rhs)
    assert first == pytest.approx(
        np.asarray(tridiagonal_solve(lower, diag, upper, rhs, method="thomas")), abs=1.0e-13
    )
    assert second == pytest.approx(
        dense_solve(lower, diag, upper, second_rhs), abs=1.0e-12
    )
    checked = tridiagonal_solve_factored_checked(factors, second_rhs)
    assert checked.solution == pytest.approx(np.asarray(second), abs=1.0e-12)
    assert not np.any(np.asarray(checked.diagnostics.fallback_used))


def test_factored_solve_preserves_vmap_and_grad_through_factors():
    systems = [make_tridiag(9, (), None, seed=seed) for seed in range(3)]
    stacked = [jnp.stack(items) for items in zip(*systems, strict=True)]
    lower, diag, upper, rhs = stacked

    def solve(lo, di, up, value):
        return tridiagonal_solve_factored(tridiagonal_factor(lo, di, up), value)

    actual = jax.jit(jax.vmap(solve))(lower, diag, upper, rhs)
    expected = jax.vmap(
        lambda lo, di, up, value: tridiagonal_solve(
            lo, di, up, value, method="thomas"
        )
    )(lower, diag, upper, rhs)
    np.testing.assert_array_equal(actual, expected)

    factored_loss = lambda d: jnp.sum(solve(lower[0], d, upper[0], rhs[0]) ** 2)  # noqa: E731
    direct_loss = lambda d: jnp.sum(  # noqa: E731
        tridiagonal_solve(lower[0], d, upper[0], rhs[0], method="thomas") ** 2
    )
    np.testing.assert_allclose(
        jax.grad(factored_loss)(diag[0]),
        jax.grad(direct_loss)(diag[0]),
        rtol=1.0e-12,
        atol=1.0e-12,
    )


def test_factored_solve_degenerate_and_invalid_rhs_shapes():
    empty = jnp.zeros((0, 2))
    factors = tridiagonal_factor(empty, empty, empty)
    assert tridiagonal_solve_factored(factors, empty).shape == (0, 2)

    lower, diag, upper, _ = make_tridiag(5, (2,), seed=32)
    factors = tridiagonal_factor(lower, diag, upper)
    with pytest.raises(ValueError, match="factor shape"):
        tridiagonal_solve_factored(factors, jnp.ones((5, 3)))
    with pytest.raises(ValueError, match="pivot_rtol"):
        tridiagonal_solve_factored_checked(factors, jnp.ones((5, 2)), pivot_rtol=-1.0)


def test_factor_rejects_integer_bands_like_the_one_shot_thomas_solve():
    lower = jnp.asarray([0, 1, 1])
    diag = jnp.asarray([4, 4, 4])
    upper = jnp.asarray([1, 1, 0])
    rhs = jnp.asarray([1, 2, 3])

    with pytest.raises(ValueError, match="not inexact|not compatible with finfo"):
        tridiagonal_solve(lower, diag, upper, rhs, method="thomas")
    with pytest.raises(ValueError, match="not inexact|not compatible with finfo"):
        tridiagonal_factor(lower, diag, upper)


def test_factored_checked_solve_preserves_singular_column_fallback():
    lower = jnp.asarray([[0.0, 0.0], [1.0, -0.2], [1.0, -0.2], [1.0, -0.2]])
    diag = jnp.asarray([[1.0, 4.0], [1.0, 4.0], [2.0, 4.0], [2.0, 4.0]])
    upper = jnp.asarray([[1.0, -0.2], [1.0, -0.2], [1.0, -0.2], [0.0, 0.0]])
    rhs = jnp.arange(16.0).reshape(4, 2, 2) + 1.0

    result = tridiagonal_solve_factored_checked(
        tridiagonal_factor(lower, diag, upper), rhs, fallback="identity"
    )
    reference = tridiagonal_solve_checked(
        lower, diag, upper, rhs, method="thomas", fallback="identity"
    )
    np.testing.assert_array_equal(result.solution, reference.solution)
    np.testing.assert_array_equal(result.diagnostics, reference.diagnostics)


def test_factored_checked_certifies_exact_bands_under_cancellation():
    lower = jnp.asarray([[0.0], [1.0e10], [1.0]], dtype=jnp.float32)
    diag = jnp.asarray([[1.0], [1.0], [4.0]], dtype=jnp.float32)
    upper = jnp.asarray([[1.0e10], [1.0], [0.0]], dtype=jnp.float32)
    rhs = jnp.asarray([[1.0], [2.0], [3.0]], dtype=jnp.float32)
    factors = tridiagonal_factor(lower, diag, upper)

    # Reconstructing diag[1] as pivot[1] + lower[1] * c'[0] loses the input
    # value completely (it becomes zero in float32), so checked reuse must
    # retain and certify against the original bands.
    reconstructed = factors.unregularized_pivots.at[1:].add(
        factors.lower[1:] * factors.normalized_upper[:-1]
    )
    assert reconstructed[1, 0] == 0.0
    np.testing.assert_array_equal(factors.diagonal, diag)
    np.testing.assert_array_equal(factors.upper, upper)

    actual = tridiagonal_solve_factored_checked(
        factors, rhs, residual_rtol=0.0, fallback="identity"
    )
    reference = tridiagonal_solve_checked(
        lower, diag, upper, rhs, method="thomas", residual_rtol=0.0,
        fallback="identity",
    )
    np.testing.assert_array_equal(actual.solution, reference.solution)
    np.testing.assert_array_equal(
        actual.diagnostics.fallback_used, reference.diagnostics.fallback_used
    )
    np.testing.assert_array_equal(
        actual.diagnostics.relative_residual,
        reference.diagnostics.relative_residual,
    )


def test_factored_checked_broadcasts_diagnostics_over_multiple_rhs_axes():
    lower, diag, upper, _ = make_tridiag(8, (2,), seed=33)
    lower = lower.at[:, 0].set(jnp.asarray([0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0]))
    diag = diag.at[:, 0].set(jnp.asarray([1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0]))
    upper = upper.at[:, 0].set(jnp.asarray([1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    rhs = jnp.arange(8 * 2 * 2 * 3.0).reshape(8, 2, 2, 3) + 1.0

    result = tridiagonal_solve_factored_checked(
        tridiagonal_factor(lower, diag, upper), rhs, fallback="identity"
    )
    reference = tridiagonal_solve_checked(
        lower, diag, upper, rhs, method="thomas", fallback="identity"
    )
    assert result.diagnostics.fallback_used.shape == (2,)
    np.testing.assert_array_equal(result.solution, reference.solution)
    np.testing.assert_array_equal(result.diagnostics, reference.diagnostics)
    np.testing.assert_array_equal(result.solution[:, 0], rhs[:, 0])


def test_auto_is_thomas_on_cpu_bit_identical():
    # On the CPU lowering platform, "auto" must select the bit-reproducible
    # Thomas path (this whole suite runs on CPU in CI).
    if jax.default_backend() != "cpu":
        pytest.skip("CPU-only backend-selection identity contract")
    lower, diag, upper, rhs = make_tridiag(15, (3,), 2, seed=4)
    x_auto = tridiagonal_solve(lower, diag, upper, rhs, method="auto")
    x_thomas = tridiagonal_solve(lower, diag, upper, rhs, method="thomas")
    assert np.array_equal(np.asarray(x_auto), np.asarray(x_thomas))


dispatched_solves = pytest.mark.parametrize(
    "solve",
    [
        lambda *a: tridiagonal_solve(*a),
        lambda *a: tridiagonal_solve(*a, method="thomas"),
        lambda *a: tridiagonal_solve_checked(*a, method="thomas").solution,
        lambda *a: cyclic_tridiagonal_solve(*a),
    ],
    ids=["auto", "thomas", "checked thomas", "cyclic"],
)


@dispatched_solves
def test_eager_dispatch_picks_the_branch_on_the_host(monkeypatch, solve):
    """Concrete inputs select the backend branch without ``platform_dependent``.

    Called outside a trace, ``jax.lax.platform_dependent`` evaluates the
    platform index on the device and copies it back, one blocking transfer per
    solve. Eager solves therefore choose from the arrays' device; traced ones
    still defer the choice to lowering, and both give the same solution
    (to rounding: ``jit`` may fuse the arithmetic around the solve).
    """
    import solvax.tridiagonal as module

    calls = []

    def counting(*args, **branches):
        calls.append(1)
        return jax.lax.platform_dependent(*args, **branches)

    monkeypatch.setattr(module, "_platform_dependent", counting)
    bands = make_tridiag(12, (5,), seed=7)
    eager = solve(*bands)
    assert not calls
    traced = jax.jit(solve)(*bands)
    assert calls
    np.testing.assert_allclose(np.asarray(eager), np.asarray(traced), rtol=1e-12)


@dispatched_solves
def test_closed_over_arrays_keep_every_platform_branch(solve):
    """Concrete arrays captured by a traced function still choose at lowering.

    A host decision there would keep only the tracing host's branch, so a
    lowering for another platform (``jax.export(..., platforms=...)``) would
    run the wrong backend.
    """
    bands = make_tridiag(12, (5,), seed=7)
    captured = str(jax.make_jaxpr(lambda: solve(*bands))())
    passed = str(jax.make_jaxpr(solve)(*bands))
    assert captured.count("platform_index") == passed.count("platform_index") > 0


class _OnPlatform:
    """An array stand-in that only names its device."""

    def __init__(self, platform, version="cuda 12.8"):
        self.device = type("Device", (), {})()
        self.device.platform = platform
        self.device.client = type("Client", (), {"platform_version": version})()

    def devices(self):
        return {self.device}


def test_host_dispatch_needs_one_platform():
    """Inputs on two platforms leave the choice, or the error, to JAX."""
    from solvax.tridiagonal import _concrete_platform

    on_cpu = jnp.ones(3)
    assert _concrete_platform([on_cpu, on_cpu]) == "cpu"
    assert _concrete_platform([_OnPlatform("gpu"), _OnPlatform("gpu")]) == "cuda"
    assert _concrete_platform([_OnPlatform("gpu", "rocm 6.3")]) == "rocm"
    assert _concrete_platform([on_cpu, _OnPlatform("gpu")]) is None
    assert _concrete_platform([on_cpu, np.ones(3)]) is None
    inside_a_trace = []
    jax.make_jaxpr(lambda: inside_a_trace.append(_concrete_platform([on_cpu])))()
    assert inside_a_trace == [None]


def test_lax_matches_thomas():
    lower, diag, upper, rhs = make_tridiag(30, (5,), 4, seed=5)
    x_lax = tridiagonal_solve(lower, diag, upper, rhs, method="lax")
    x_thomas = tridiagonal_solve(lower, diag, upper, rhs, method="thomas")
    assert np.allclose(np.asarray(x_lax), np.asarray(x_thomas), atol=1e-10)


@pytest.mark.parametrize("method", ["thomas", "lax", "auto"])
def test_complex_rhs_preserves_real_bands_and_is_differentiable(method):
    lower, diag, upper, rhs = make_tridiag(12, (3,), 2, seed=12)
    rhs = rhs + 1j * jnp.roll(rhs, 1, axis=0)
    solve = jax.jit(
        lambda value: tridiagonal_solve(lower, diag, upper, value, method=method)
    )
    solved = solve(rhs)
    assert solved == pytest.approx(dense_solve(lower, diag, upper, rhs), abs=1.0e-10)

    value, gradient = jax.value_and_grad(
        lambda scale: jnp.real(jnp.vdot(solve(scale * rhs), solve(scale * rhs)))
    )(jnp.asarray(1.0))
    assert gradient == pytest.approx(float(2.0 * value), rel=1.0e-10)


@pytest.mark.parametrize("method", ["thomas", "lax", "auto"])
def test_complex_bands_use_portable_dense_equivalent(method):
    lower, diag, upper, rhs = make_tridiag(10, (2,), 2, seed=13)
    lower = lower + 0.05j * jnp.roll(lower, 1, axis=0)
    diag = diag + 0.2j
    upper = upper - 0.05j * jnp.roll(upper, -1, axis=0)
    solved = jax.jit(
        lambda value: tridiagonal_solve(lower, diag, upper, value, method=method)
    )(rhs + 0.1j * rhs)
    assert solved == pytest.approx(
        dense_solve(lower, diag, upper, rhs + 0.1j * rhs), abs=1.0e-10
    )


@pytest.mark.gpu
def test_complex64_rhs_supports_forward_and_reverse_transforms():
    lower, diag, upper, rhs = make_tridiag(9, (2,), seed=15)
    lower, diag, upper, rhs = (value.astype(jnp.float32) for value in (lower, diag, upper, rhs))
    rhs = rhs.astype(jnp.complex64) * (1.0 + 0.2j)

    def solve(value):
        return tridiagonal_solve(lower, diag, upper, value, method="lax")

    solved, tangent = jax.jvp(solve, (rhs,), (0.1 * rhs,))
    _, pullback = jax.vjp(solve, rhs)
    assert solved.dtype == jnp.complex64
    assert solved == pytest.approx(dense_solve(lower, diag, upper, rhs), abs=2.0e-5)
    assert tangent == pytest.approx(np.asarray(0.1 * solved), abs=2.0e-6)
    assert pullback(solved)[0].shape == rhs.shape


@pytest.mark.parametrize("n", [1, 2])
def test_small_systems_use_thomas(n):
    # cuSPARSE needs n >= 3; auto/lax on tiny systems fall back to Thomas.
    lower, diag, upper, rhs = make_tridiag(n, (2,), None, seed=6)
    for method in ("auto", "lax", "thomas"):
        x = tridiagonal_solve(lower, diag, upper, rhs, method=method)
        assert np.allclose(np.asarray(x), dense_solve(lower, diag, upper, rhs), atol=1e-12)


def test_empty_system_returns_rhs():
    empty = jnp.zeros((0, 3))
    out = tridiagonal_solve(empty, empty, empty, empty)
    assert out.shape == (0, 3)


def test_unknown_method_raises():
    lower, diag, upper, rhs = make_tridiag(5)
    with pytest.raises(ValueError, match="unknown method"):
        tridiagonal_solve(lower, diag, upper, rhs, method="bogus")


@pytest.mark.gpu
@pytest.mark.parametrize("n,fields", [(1, (2,)), (2, (2, 3)), (12, (2,))])
def test_checked_solve_matches_direct_and_reports_stable_columns(n, fields):
    lower, diag, upper, _ = make_tridiag(n, (3,), seed=17)
    rhs = jnp.arange(n * 3 * np.prod(fields), dtype=float).reshape((n, 3) + fields) + 1
    result = jax.jit(
        lambda d, b: tridiagonal_solve_checked(
            lower, d, upper, b, method="thomas"
        )
    )(diag, rhs)
    expected = tridiagonal_solve(lower, diag, upper, rhs, method="thomas")
    assert result.solution == pytest.approx(np.asarray(expected), abs=1.0e-13)
    assert np.all(np.asarray(result.diagnostics.well_conditioned))
    assert np.all(np.asarray(result.diagnostics.residual_acceptable))
    assert not np.any(np.asarray(result.diagnostics.fallback_used))
    assert np.all(np.asarray(result.diagnostics.minimum_relative_pivot) > 0.8)
    assert np.all(np.asarray(result.diagnostics.relative_residual) < 1.0e-15)
    def replay(diagonal, value):
        return _checked_tridiagonal_result(
            tridiagonal_solve(lower, diagonal, upper, value, method="thomas"),
            lower, diagonal, upper, value, _thomas_pivots(lower, diagonal, upper),
            pivot_rtol=1.0e-8, residual_rtol=1.0e-8, fallback="identity",
        )

    for actual, reference in zip(
        jax.tree.leaves(result), jax.tree.leaves(jax.jit(replay)(diag, rhs)), strict=True
    ):
        np.testing.assert_array_equal(actual, reference)
    def pivot(diagonal):
        return tridiagonal_solve_checked(
            lower, diagonal, upper, rhs, method="thomas"
        ).diagnostics.minimum_relative_pivot

    replay_pivot = lambda diagonal: replay(diagonal, rhs).diagnostics.minimum_relative_pivot  # noqa: E731
    np.testing.assert_allclose(
        jax.grad(lambda diagonal: jnp.sum(pivot(diagonal)))(diag),
        jax.grad(lambda diagonal: jnp.sum(replay_pivot(diagonal)))(diag),
        rtol=1.0e-13, atol=1.0e-13,
    )
    np.testing.assert_allclose(
        jax.jvp(pivot, (diag,), (jnp.ones_like(diag),))[1],
        jax.jvp(replay_pivot, (diag,), (jnp.ones_like(diag),))[1],
        rtol=1.0e-13, atol=1.0e-13,
    )


@pytest.mark.parametrize("fallback", ["identity", "nan", "none"])
@pytest.mark.parametrize("complex_bands", [False, True])
def test_checked_solve_falls_back_only_for_singular_coefficient_column(fallback, complex_bands):
    lower = jnp.asarray(
        [[0.0, 0.0], [1.0, -0.2], [1.0, -0.2], [1.0, -0.2]]
    )
    diag = jnp.asarray(
        [[1.0, 4.0], [1.0, 4.0], [2.0, 4.0], [2.0, 4.0]]
    )
    upper = jnp.asarray(
        [[1.0, -0.2], [1.0, -0.2], [1.0, -0.2], [0.0, 0.0]]
    )
    if complex_bands:
        lower, diag, upper = 2j * lower, diag.astype(jnp.complex128), -0.5j * upper
    rhs = jnp.arange(16.0).reshape(4, 2, 2) + 1.0
    result = tridiagonal_solve_checked(
        lower, diag, upper, rhs, method="thomas", fallback=fallback
    )
    replay = _checked_tridiagonal_result(
        tridiagonal_solve(lower, diag, upper, rhs, method="thomas"),
        lower, diag, upper, rhs, _thomas_pivots(lower, diag, upper),
        pivot_rtol=1.0e-8, residual_rtol=1.0e-8, fallback=fallback,
    )
    for actual, reference in zip(jax.tree.leaves(result), jax.tree.leaves(replay), strict=True):
        np.testing.assert_array_equal(actual, reference)
    if fallback == "identity":
        np.testing.assert_array_equal(result.solution[:, 0], rhs[:, 0])
    elif fallback == "nan":
        assert np.all(np.isnan(np.asarray(result.solution[:, 0])))
    expected_safe = tridiagonal_solve(
        lower[:, 1], diag[:, 1], upper[:, 1], rhs[:, 1], method="thomas"
    )
    assert result.solution[:, 1] == pytest.approx(np.asarray(expected_safe), abs=1.0e-13)
    assert np.array_equal(
        np.asarray(result.diagnostics.fallback_used), np.asarray([fallback != "none", False])
    )
    assert result.diagnostics.minimum_relative_pivot[0] == 0.0


def test_checked_solve_relative_pivot_threshold_and_nan_policy():
    lower = jnp.asarray([0.0, 1.0, 0.2])
    diag = jnp.asarray([1.0, 1.0 + 5.0e-9, 2.0])
    upper = jnp.asarray([1.0, 0.2, 0.0])
    rhs = jnp.ones((3,))
    rejected = tridiagonal_solve_checked(
        lower,
        diag,
        upper,
        rhs,
        method="thomas",
        pivot_rtol=1.0e-8,
        fallback="nan",
    )
    assert rejected.diagnostics.fallback_used
    assert np.all(np.isnan(np.asarray(rejected.solution)))

    accepted = tridiagonal_solve_checked(
        lower,
        diag,
        upper,
        rhs,
        method="thomas",
        pivot_rtol=1.0e-10,
        fallback="identity",
    )
    assert not accepted.diagnostics.fallback_used
    assert np.all(np.isfinite(np.asarray(accepted.solution)))


def test_checked_solve_validates_policy_arguments():
    lower, diag, upper, rhs = make_tridiag(5)
    with pytest.raises(ValueError, match="pivot_rtol"):
        tridiagonal_solve_checked(lower, diag, upper, rhs, pivot_rtol=-1.0)
    with pytest.raises(ValueError, match="residual_rtol"):
        tridiagonal_solve_checked(lower, diag, upper, rhs, residual_rtol=-1.0)
    with pytest.raises(ValueError, match="fallback"):
        tridiagonal_solve_checked(lower, diag, upper, rhs, fallback="bogus")


def test_vmap_over_batch():
    def solve_one(seed):
        return make_tridiag(9, (), None, seed=seed)

    systems = [solve_one(s) for s in range(4)]
    stacked = [jnp.stack(arrs) for arrs in zip(*systems, strict=True)]
    x_batch = jax.vmap(lambda lo, di, up, b: tridiagonal_solve(lo, di, up, b))(*stacked)
    for i, (lo, di, up, b) in enumerate(systems):
        x_i = tridiagonal_solve(lo, di, up, b)
        assert np.allclose(np.asarray(x_batch[i]), np.asarray(x_i), atol=1e-12)


def test_jit_static_method():
    lower, diag, upper, rhs = make_tridiag(12, (2,), 2, seed=7)
    solve = jax.jit(lambda lo, di, up, b: tridiagonal_solve(lo, di, up, b, method="thomas"))
    x = solve(lower, diag, upper, rhs)
    assert np.allclose(np.asarray(x), dense_solve(lower, diag, upper, rhs), atol=1e-10)


@pytest.mark.parametrize("method", ["thomas", "lax"])
@pytest.mark.parametrize("n", [8, 9, 17])
@pytest.mark.parametrize("columns", [(), (4,)])
def test_gradient_through_solve(method, n, columns):
    lower, diag, upper, rhs = make_tridiag(n, columns, None, seed=8)

    def loss(d):
        return jnp.sum(tridiagonal_solve(lower, d, upper, rhs, method=method) ** 2)

    g = jax.grad(loss)(diag)
    eps = 1e-6
    index = (3,) + (0,) * len(columns)
    e = jnp.zeros_like(diag).at[index].set(eps)
    fd = (loss(diag + e) - loss(diag - e)) / (2 * eps)
    assert np.isclose(float(g[index]), float(fd), rtol=1e-5)


def test_multiple_field_axes_solved_together():
    # rhs carries two trailing field axes beyond the system shape.
    lower, diag, upper, _ = make_tridiag(10, (3,), None, seed=9)
    rng = np.random.default_rng(10)
    rhs = jnp.asarray(rng.standard_normal((10, 3, 2, 4)))
    x = tridiagonal_solve(lower, diag, upper, rhs, method="thomas")
    assert x.shape == (10, 3, 2, 4)
    # Cross-check one field slice against a fresh single-field solve.
    x_slice = tridiagonal_solve(lower, diag, upper, rhs[..., 1, 2], method="thomas")
    assert np.allclose(np.asarray(x[..., 1, 2]), np.asarray(x_slice), atol=1e-12)


@pytest.mark.parametrize("method", ["thomas", "lax", "auto"])
@pytest.mark.parametrize("columns,n_fields", [((), None), ((3,), None), ((2,), 4)])
def test_cyclic_matches_dense(method, columns, n_fields):
    lower, diag, upper, rhs = make_tridiag(12, columns, n_fields, seed=11)
    x = cyclic_tridiagonal_solve(lower, diag, upper, rhs, method=method)
    assert x.shape == rhs.shape
    assert np.allclose(np.asarray(x), dense_cyclic_solve(lower, diag, upper, rhs), atol=1e-10)


def test_cyclic_jit_vmap_and_gradient():
    systems = [make_tridiag(9, (), None, seed=seed) for seed in range(3)]
    stacked = [jnp.stack(items) for items in zip(*systems, strict=True)]
    solve = jax.jit(
        jax.vmap(lambda lo, di, up, b: cyclic_tridiagonal_solve(lo, di, up, b, method="thomas"))
    )
    result = solve(*stacked)
    for index, system in enumerate(systems):
        assert np.allclose(np.asarray(result[index]), dense_cyclic_solve(*system), atol=1e-10)

    lower, diag, upper, rhs = systems[0]

    def loss(d):
        return jnp.sum(cyclic_tridiagonal_solve(lower, d, upper, rhs) ** 2)

    gradient = jax.grad(loss)(diag)
    step = 1e-6
    perturbation = jnp.zeros_like(diag).at[4].set(step)
    finite_difference = (loss(diag + perturbation) - loss(diag - perturbation)) / (2 * step)
    assert gradient[4] == pytest.approx(float(finite_difference), rel=1e-5)


@pytest.mark.parametrize("method", ["thomas", "lax", "auto"])
def test_cyclic_complex_rhs_matches_dense(method):
    lower, diag, upper, rhs = make_tridiag(10, (2,), 2, seed=14)
    rhs = rhs + 1j * jnp.roll(rhs, 1, axis=0)
    solved = jax.jit(
        lambda value: cyclic_tridiagonal_solve(lower, diag, upper, value, method=method)
    )(rhs)
    assert solved == pytest.approx(dense_cyclic_solve(lower, diag, upper, rhs), abs=1.0e-10)


def test_cyclic_rejects_ambiguous_or_mismatched_shapes():
    lower, diag, upper, rhs = make_tridiag(2)
    with pytest.raises(ValueError, match="at least three"):
        cyclic_tridiagonal_solve(lower, diag, upper, rhs)
    lower, diag, upper, _ = make_tridiag(4, (2,))
    with pytest.raises(ValueError, match="must begin"):
        cyclic_tridiagonal_solve(lower, diag, upper, jnp.ones((4, 3)))


def test_degenerate_shapes_are_handled_rather_than_crashing():
    """The corners: an empty system, a one-row system, a dtype mismatch.

    These were the only uncovered lines in the module. They are guards, which
    is exactly the code that rots unnoticed --- nothing exercises them until a
    caller hits one, and then it fails in a way that looks like a solver bug.
    """
    # An empty right-hand side must return an empty solution and diagnostics
    # of the right shape rather than raising from inside the sweep.
    empty = solvax.tridiagonal_solve_checked(
        jnp.zeros((0, 2)), jnp.ones((0, 2)), jnp.zeros((0, 2)), jnp.zeros((0, 2))
    )
    assert empty.solution.shape == (0, 2)
    assert empty.diagnostics.well_conditioned.shape == (2,)
    assert bool(jnp.all(empty.diagnostics.well_conditioned))

    # A single row is a scalar divide, with no elimination to do.
    one = solvax.tridiagonal_solve(
        jnp.zeros((1, 1)), jnp.full((1, 1), 4.0), jnp.zeros((1, 1)), jnp.ones((1, 1))
    )
    assert jnp.allclose(one, 0.25)

    # Two rows: below the length at which any fused backend is worth using.
    two = solvax.tridiagonal_solve(
        jnp.asarray([[0.0], [1.0]]),
        jnp.asarray([[4.0], [4.0]]),
        jnp.asarray([[1.0], [0.0]]),
        jnp.asarray([[1.0], [1.0]]),
    )
    dense = jnp.asarray([[4.0, 1.0], [1.0, 4.0]])
    assert jnp.allclose(two.ravel(), jnp.linalg.solve(dense, jnp.ones(2)))


@pytest.mark.parametrize(
    "n,shape,fields", [(1, (3,), 0), (2, (5,), 2), (9, (20,), 0), (14, (3, 4), 2)]
)
@pytest.mark.skipif(not _PALLAS_OK, reason="old jax cannot lower Pallas")
def test_pallas_thomas_matches_scan_in_interpret_mode(n, shape, fields):
    rng = np.random.default_rng(n)
    lower, upper = (rng.normal(size=(n, *shape)) for _ in range(2))
    diag = 4.0 + rng.normal(size=(n, *shape))
    diag[n // 2, ..., 0] = 0.0  # exercises the zero-pivot guard
    rhs = rng.normal(size=(n, *shape, *(fields * (2,))))
    args = tuple(jnp.asarray(a) for a in (lower, diag, upper, rhs))
    got, want = _pallas_thomas(*args, interpret=True), _scan_with_pivots(*args)
    for g, w in zip(got, want, strict=True):  # FMA contraction may differ by an ulp on CPU
        np.testing.assert_allclose(g, w, rtol=1e-13, atol=1e-14)


@pytest.mark.gpu
@pytest.mark.skipif(not _PALLAS_OK, reason="old jax cannot lower Pallas")
def test_cuda_thomas_kernel_lowers_as_triton_when_jax_prefers_mosaic_gpu():
    # jax 0.9.2-0.11.1 send a pallas_call without compiler parameters to Mosaic GPU,
    # which needs Hopper and absl-py: on an A100 or A4000 the checked solve failed
    # with "Cannot lower pallas_call on platform: gpu". The kernel asks for Triton.
    if not _triton_targets_device():
        pytest.skip("this jax has no Triton target for the default device; the scan runs")
    args = tuple(jnp.ones((6, 4)) * v for v in (0.1, 2.0, 0.2, 1.0))
    solve = jax.jit(lambda *a: solvax.tridiagonal_solve_checked(*a, method="thomas").solution)
    try:
        text = solve.trace(*args).lower(lowering_platforms=("cuda",)).as_text()
    except RuntimeError as error:  # jax >= 0.12 needs a GPU to lower a Triton kernel
        if "No supported GPU devices" not in str(error):
            raise
        pytest.skip("this jax lowers Triton kernels only on a GPU")
    assert "triton" in text


@pytest.mark.parametrize("table", [None, "supported", "unsupported"])
def test_cuda_thomas_takes_the_scan_where_triton_has_no_target(monkeypatch, table):
    # jax 0.11.0-0.11.1 compile Triton only for the GPUs in their table; other jax have none.
    def get_gpu_info():
        if table == "unsupported":
            raise ValueError("Unsupported GPU device kind")

    module = None if table is None else types.SimpleNamespace(get_gpu_info=get_gpu_info)
    monkeypatch.setitem(sys.modules, "jax._src.pallas.triton.gpu_info", module)
    assert _triton_targets_device() is (table != "unsupported")
    if table == "unsupported":  # the CUDA branch then solves by the scan, on any backend
        args = tuple(jnp.ones((6, 4)) * v for v in (0.1, 2.0, 0.2, 1.0))
        for got, want in zip(_pallas_with_pivots(*args), _scan_with_pivots(*args), strict=True):
            np.testing.assert_array_equal(got, want)


@pytest.mark.gpu
def test_cuda_thomas_branch_dispatch_and_jvp_match_scan():
    rng = np.random.default_rng(0)
    args = tuple(jnp.asarray(rng.normal(size=(7, 3))) for _ in range(4))
    args = (args[0], args[1] + 5.0, args[2], args[3])
    tangents = tuple(jnp.asarray(rng.normal(size=a.shape)) for a in args)
    want = jax.jvp(_scan_with_pivots, args, tangents)
    got = jax.jvp(_THOMAS_WITH_PIVOTS, args, tangents)  # tangent rule: scan on any platform
    for g, w in zip(jax.tree.leaves(got), jax.tree.leaves(want), strict=True):
        assert jnp.array_equal(g, w)
    # The auto dispatch still lowers (and runs the scan branch) on CPU.
    solution = tridiagonal_solve(*args[:3], args[3], method="thomas")
    assert jnp.array_equal(solution, _scan_with_pivots(*args)[0])
    # Very wide batches keep the scan (the Pallas path would fail to lower on CPU).
    wide = tuple(jnp.ones((3, 4100)) * v for v in (0.1, 4.0, 0.1, 1.0))
    assert jnp.array_equal(_THOMAS_WITH_PIVOTS(*wide)[0], _scan_with_pivots(*wide)[0])


@pytest.mark.gpu
@pytest.mark.parametrize("method", ["thomas", "lax"])
@pytest.mark.parametrize("n", [1, 2, 3, 17, 400])
def test_discrete_laplacian_divides_each_eigenvector_by_its_eigenvalue(method, n):
    # tridiag(-1, 2, -1) has eigenvalues 2 - 2 cos(k pi / (n + 1)) and eigenvectors
    # sin(j k pi / (n + 1)), j, k = 1..n (LeVeque, Finite Difference Methods, 2007, section 2.10).
    theta = np.arange(1, n + 1) * np.pi / (n + 1)
    eig, vectors = 2 - 2 * np.cos(theta), np.sin(np.outer(np.arange(1, n + 1), theta))
    bands = (-np.ones(n), 2 * np.ones(n), -np.ones(n))
    x = tridiagonal_solve(*map(jnp.asarray, (*bands, vectors)), method=method)
    # Forward error of a backward-stable solve: kappa eps per column, with a margin of 100.
    err = np.abs(np.asarray(x) - vectors / eig).max(0) / np.abs(vectors / eig).max(0)
    assert err.max() < 100 * (eig.max() / eig.min()) * np.finfo(float).eps


@pytest.mark.parametrize(
    "platform",
    [
        "cpu",
        # Default platform: on the CUDA runner the Pallas branch is traced.
        pytest.param(None, marks=pytest.mark.gpu),
    ],
)
def test_jitted_checked_thomas_preserves_trace_context_and_compiles_once(platform):
    """Tracing tridiagonal_solve_checked inside jax.jit must not mutate JAX's trace context."""
    code = r"""
import logging
import sys
import jax
import jax.numpy as jnp
from jax._src import config as jconfig
from jax._src import xla_bridge

jax.config.update("jax_enable_x64", True)
jax.config.update("jax_log_compiles", True)

import solvax
from solvax import tridiagonal

assert "equinox" not in sys.modules
# Pallas appends keys to the trace context when it loads. It must load with
# solvax, not during the first traced solve. This holds on every platform.
if tridiagonal._PALLAS_OK:
    assert "jax._src.pallas.core" in sys.modules
assert not xla_bridge.backends_are_initialized()

tc_before = (
    tuple(jconfig.trace_context_names())
    if hasattr(jconfig, "trace_context_names")
    else None
)

compiles = []
class _Counter(logging.Handler):
    def emit(self, record):
        msg = record.getMessage()
        if msg.startswith("Compiling "):
            compiles.append(msg)

logger = logging.getLogger("jax")
logger.addHandler(_Counter())
logger.setLevel(logging.WARNING)

traces = [0, 0]

@jax.jit
def early(x):
    traces[0] += 1
    return x + 1.0

@jax.jit
def solve_tri(lower, diag, upper, rhs):
    traces[1] += 1
    return solvax.tridiagonal_solve_checked(
        lower, diag, upper, rhs, method="thomas"
    ).solution

early(jnp.ones(4)).block_until_ready()
a = jnp.ones((6, 4))
n_before_first = len(compiles)
solve_tri(0.1 * a, 2.0 * a, 0.2 * a, a).block_until_ready()
n_after_first = len(compiles)
solve_tri(0.1 * a, 2.0 * a, 0.2 * a, a).block_until_ready()
n_after_second = len(compiles)
early(jnp.ones(4)).block_until_ready()
n_after_early2 = len(compiles)

tc_after = (
    tuple(jconfig.trace_context_names())
    if hasattr(jconfig, "trace_context_names")
    else None
)

assert tc_after == tc_before, (tc_before, tc_after)
assert traces == [1, 1], traces
assert n_after_first > n_before_first
assert n_after_second == n_after_first, compiles[n_after_first:n_after_second]
assert n_after_early2 == n_after_second, compiles[n_after_second:n_after_early2]
"""
    env = {**os.environ, "PYTHONPATH": str(Path(solvax.__file__).parents[1])}
    if platform is None:
        env.pop("JAX_PLATFORMS", None)
    else:
        env["JAX_PLATFORMS"] = platform
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
