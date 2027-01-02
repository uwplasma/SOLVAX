"""Tests for solvax.krylov: restarted FGMRES and GCROT recycling vs dense reference."""

import os
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.linalg

from solvax import gcrot, gmres, krylov_status_name, linear_solve
from solvax.krylov import (
    BREAKDOWN,
    CONVERGED,
    HAPPY_BREAKDOWN,
    MAX_ITERATIONS,
    NONFINITE,
    PRECONDITIONER_BREAKDOWN,
    RUNNING,
    STATUS_NAMES,
    _classify_cycle_status,
)

jax.config.update("jax_enable_x64", True)


def random_system(n, seed=0, spread=0.5):
    """Random well-conditioned nonsymmetric system: eigenvalues in a disk
    of radius ~``spread`` around 1 (circular law)."""
    rng = np.random.default_rng(seed)
    a = np.eye(n) + spread * rng.standard_normal((n, n)) / np.sqrt(n)
    b = rng.standard_normal(n)
    return jnp.asarray(a), jnp.asarray(b)


def random_complex_system(n, seed=0, spread=0.25):
    """Well-conditioned non-Hermitian complex system."""
    rng = np.random.default_rng(seed)
    perturbation = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    a = (2.5 + 0.2j) * np.eye(n) + spread * perturbation / np.sqrt(n)
    b = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    return jnp.asarray(a), jnp.asarray(b)


def advection_diffusion(n=256, peclet=1e3):
    """1-D periodic advection-diffusion, central differences, unit shift.

    ``u + a u' - nu u''`` with grid Peclet ``a h / nu = peclet``; strongly
    advection-dominated, so the spectrum hugs the imaginary axis and
    unpreconditioned GMRES crawls.
    """
    h = 1.0 / n
    a_coef = 1.0
    nu = a_coef * h / peclet
    diag = 1.0 + 2.0 * nu / h**2
    up = a_coef / (2.0 * h) - nu / h**2
    lo = -a_coef / (2.0 * h) - nu / h**2
    dense = np.zeros((n, n))
    idx = np.arange(n)
    dense[idx, idx] = diag
    dense[idx, (idx + 1) % n] = up
    dense[idx, (idx - 1) % n] = lo
    return dense


@pytest.mark.gpu
@pytest.mark.parametrize("n", [50, 200])
def test_gmres_matches_dense(n):
    a, b = random_system(n, seed=n)
    sol = gmres(lambda v: a @ v, b, rtol=1e-10, restart=30)
    assert bool(sol.converged)
    assert float(sol.residual_norm) <= 1e-10 * np.linalg.norm(np.asarray(b))
    x_ref = np.linalg.solve(np.asarray(a), np.asarray(b))
    err = np.linalg.norm(np.asarray(sol.x) - x_ref) / np.linalg.norm(x_ref)
    assert err <= 1e-8


@pytest.mark.gpu
@pytest.mark.parametrize("solver_name", ["gmres", "gcrot"])
@pytest.mark.parametrize(
    "dtype,solve_rtol,error_tolerance",
    [(jnp.complex64, 1.0e-6, 2.0e-5), (jnp.complex128, 1.0e-11, 1.0e-9)],
)
def test_complex_krylov_matches_dense_under_jit(
    solver_name, dtype, solve_rtol, error_tolerance
):
    a, b = random_complex_system(48, seed=21)
    a, b = a.astype(dtype), b.astype(dtype)

    @jax.jit
    def solve(rhs):
        if solver_name == "gmres":
            return gmres(lambda v: a @ v, rhs, restart=18, rtol=solve_rtol)
        return gcrot(lambda v: a @ v, rhs, m=18, k=5, rtol=solve_rtol)

    solution = solve(b)
    reference = np.linalg.solve(np.asarray(a), np.asarray(b))
    relative_error = np.linalg.norm(np.asarray(solution.x) - reference) / np.linalg.norm(
        reference
    )
    assert bool(solution.converged)
    assert relative_error <= error_tolerance
    assert float(solution.residual_norm) <= 2.0 * solve_rtol * float(jnp.linalg.norm(b))


def test_complex_gcrot_recycle_preserves_accuracy():
    a0, b = random_complex_system(50, seed=22)
    perturbation, _ = random_complex_system(50, seed=23, spread=0.01)
    a1 = a0 + 0.01 * perturbation
    first = gcrot(lambda v: a0 @ v, b, m=15, k=5, rtol=1.0e-11)
    second = gcrot(
        lambda v: a1 @ v,
        b,
        m=15,
        k=5,
        rtol=1.0e-11,
        recycle=first.recycle,
    )
    reference = np.linalg.solve(np.asarray(a1), np.asarray(b))
    assert bool(first.converged) and bool(second.converged)
    assert np.asarray(second.x) == pytest.approx(reference, rel=1.0e-9, abs=1.0e-9)


def test_complex_pytree_gmres_matches_dense_under_jit():
    matrix, rhs = random_complex_system(7, seed=24)
    blocks = ((matrix[:4, :4], matrix[:4, 4:]),
              (matrix[4:, :4], matrix[4:, 4:]))
    tree_rhs = (rhs[:4].reshape(2, 2), {"field": rhs[4:]})

    def matvec(value):
        distribution, fields = value
        x = distribution.reshape(-1)
        field = fields["field"]
        return (
            (blocks[0][0] @ x + blocks[0][1] @ field).reshape(2, 2),
            {"field": blocks[1][0] @ x + blocks[1][1] @ field},
        )

    solution = jax.jit(
        lambda value: gmres(matvec, value, restart=5, max_restarts=4, rtol=1e-11)
    )(tree_rhs)
    flat_solution = np.concatenate(
        [np.asarray(solution.x[0]).reshape(-1), np.asarray(solution.x[1]["field"])]
    )
    reference = np.linalg.solve(np.asarray(matrix), np.asarray(rhs))
    assert bool(solution.converged)
    assert flat_solution == pytest.approx(reference, rel=1e-9, abs=1e-9)
    assert float(solution.residual_norm) <= 1e-11 * float(jnp.linalg.norm(rhs))


def test_gmres_accepts_custom_inner_product():
    matrix, rhs = random_complex_system(7, seed=25)
    weights = jnp.linspace(1.0, 2.0, rhs.size)
    def inner_product(left, right):
        return jnp.vdot(left, weights * right)
    solution = jax.jit(
        lambda value: gmres(
            lambda vector: matrix @ vector, value, restart=7,
            max_restarts=2, rtol=1e-11, inner_product=inner_product,
        )
    )(rhs)
    reference = np.linalg.solve(np.asarray(matrix), np.asarray(rhs))
    assert bool(solution.converged)
    assert np.asarray(solution.x) == pytest.approx(reference, rel=1e-9, abs=1e-9)


@pytest.mark.parametrize("fixed_work", [False, True])
def test_pytree_gmres_correction_ignores_unused_overflowing_basis_vector(fixed_work):
    @jax.jit
    def solve(rhs, scale, coupling):
        def matvec(value):
            vector, field = value
            return vector, field + coupling * vector.reshape(field.shape)

        def inner_product(left, right):
            def scale_field(field):
                return (field * scale) * scale

            return jnp.vdot(left[0], right[0]) + jnp.vdot(
                scale_field(left[1]), scale_field(right[1])
            )

        return gmres(
            matvec, rhs, inner_product=inner_product, restart=3, max_steps=3,
            rtol=0.0, atol=0.0, fixed_work=fixed_work,
        )

    dtype = jnp.float32
    rhs = (jnp.ones(1, dtype), jnp.zeros((1, 1), dtype))
    result = solve(rhs, jnp.asarray(2.0**-64, dtype), jnp.asarray(2.0**96, dtype))
    assert int(result.status) == BREAKDOWN
    assert int(result.iterations) == 1
    assert float(result.residual_norm) == 2.0**-32
    for solution, expected in zip(result.x, rhs, strict=True):
        np.testing.assert_array_equal(solution, expected)


@pytest.mark.parametrize("fixed_work", [False, True])
@pytest.mark.parametrize("case", [
    "real", "complex", "float32", "identity", "two_eigenvalues", "zero_rhs"])
@pytest.mark.parametrize("restart", [1, 2, 6, 12])
def test_flat_rotation_matrix_matches_pytree_rotation_loop(restart, case, fixed_work):
    """Flat path (Givens matrix) = pytree path (rotation loop): same iterations and solution
    for restart 1, 2 and m, breakdown at the first and the second Arnoldi step, b = 0."""
    n = 12
    system = random_complex_system if case == "complex" else random_system
    matrix, rhs = system(n, seed=5) if case == "complex" else system(n, seed=5, spread=0.4)
    if case == "float32":
        matrix, rhs = matrix.astype(jnp.float32), rhs.astype(jnp.float32)
    if case == "identity":
        matrix = jnp.eye(n)
    if case == "two_eigenvalues":
        matrix = jnp.diag(jnp.where(jnp.arange(n) < 5, 1.0, 3.0))
    if case == "zero_rhs":
        rhs = 0.0 * rhs
    tolerance = 1.0e-5 if case == "float32" else 1.0e-12
    kwargs = dict(restart=restart, max_restarts=3, rtol=tolerance, fixed_work=fixed_work)
    flat = gmres(lambda v: matrix @ v, rhs, **kwargs)
    loop = gmres(lambda v: matrix @ v, rhs, inner_product=lambda u, v: jnp.vdot(u, v), **kwargs)
    assert int(flat.iterations) == int(loop.iterations)
    assert bool(flat.converged) == bool(loop.converged)
    assert np.all(np.isfinite(np.asarray(flat.x)))
    scale = float(jnp.linalg.norm(loop.x)) + 1.0e-30
    accuracy = 1.0e-5 if case == "float32" else 1.0e-11
    assert float(jnp.linalg.norm(flat.x - loop.x)) <= accuracy * scale
    if case in ("identity", "zero_rhs"):
        assert int(flat.iterations) <= 1
    if case == "two_eigenvalues":
        assert int(flat.iterations) <= (2 if restart >= 2 else 6)


def test_pytree_gmres_validates_tree_structure_and_dtype():
    rhs = (jnp.ones(2), jnp.ones(1))
    with pytest.raises(ValueError, match="identical pytree structure"):
        gmres(lambda x: x, rhs, x0={"different": jnp.ones(3)})
    with pytest.raises(ValueError, match="common inexact dtype"):
        gmres(lambda x: x, (jnp.ones(2), jnp.ones(1, dtype=jnp.complex64)))


def test_fixed_work_gmres_matches_early_exit_and_differentiates_through_scan():
    matrix, rhs = random_system(20, seed=31, spread=0.2)
    kwargs = dict(restart=20, max_restarts=2, rtol=1.0e-12)
    early = gmres(lambda value: matrix @ value, rhs, **kwargs)
    fixed = gmres(lambda value: matrix @ value, rhs, fixed_work=True, **kwargs)

    relative_error = jnp.linalg.norm(fixed.x - early.x) / jnp.linalg.norm(early.x)
    assert bool(early.converged and fixed.converged)
    assert float(relative_error) <= 1.0e-14
    assert int(fixed.iterations) == int(early.iterations)

    diagonal = jnp.linspace(1.5, 2.5, 5)
    right_hand_sides = jnp.arange(15.0).reshape(3, 5) / 10.0 + 1.0

    def fixed_loss(shift):
        def step(previous, value):
            solution = gmres(
                lambda vector: (diagonal + shift) * vector,
                value + 0.05 * previous,
                restart=5,
                max_restarts=1,
                rtol=1.0e-13,
                fixed_work=True,
            )
            return solution.x, None

        final, _ = jax.lax.scan(step, jnp.zeros(5), right_hand_sides)
        return jnp.sum(final**2)

    def dense_loss(shift):
        def step(previous, value):
            solution = (value + 0.05 * previous) / (diagonal + shift)
            return solution, None

        final, _ = jax.lax.scan(step, jnp.zeros(5), right_hand_sides)
        return jnp.sum(final**2)

    fixed_gradient = jax.grad(fixed_loss)(jnp.asarray(0.2))
    dense_gradient = jax.grad(dense_loss)(jnp.asarray(0.2))
    assert float(fixed_gradient) == pytest.approx(float(dense_gradient), rel=1.0e-11)
    zero_gradient = jax.grad(
        lambda scale: gmres(
            lambda value: scale * value,
            jnp.asarray(0.0),
            restart=1,
            max_restarts=1,
            fixed_work=True,
        ).x
    )(jnp.asarray(2.0))
    assert float(zero_gradient) == 0.0


def test_gmres_preserves_nonfinite_array_and_pytree_residuals():
    for rhs in (jnp.ones(2), (jnp.ones(2),)):
        result = jax.jit(
            lambda value: gmres(
                lambda state: jax.tree.map(lambda leaf: jnp.full_like(leaf, jnp.nan), state),
                value,
                restart=2,
                max_restarts=1,
            )
        )(rhs)
        assert jnp.isnan(result.residual_norm)
        assert not bool(result.converged)
        assert int(result.status) == NONFINITE


def test_scalar_gmres():
    solution = gmres(lambda x: 2 * x, jnp.asarray(4.0), rtol=1.0e-12)
    assert np.asarray(solution.x) == pytest.approx(2.0)


def test_exact_inverse_preconditioner():
    a, b = random_system(80, seed=3)
    a_inv = jnp.asarray(np.linalg.inv(np.asarray(a)))
    sol = gmres(
        lambda v: a @ v, b, precond=lambda v: a_inv @ v, rtol=1e-10, restart=30
    )
    assert bool(sol.converged)
    assert int(sol.iterations) <= 2


def test_preconditioning_iteration_counts():
    n = 256
    dense = advection_diffusion(n)
    rng = np.random.default_rng(4)
    b = jnp.asarray(rng.standard_normal(n))
    a = jnp.asarray(dense)
    matvec = lambda v: a @ v  # noqa: E731

    plain = gmres(matvec, b, restart=30, rtol=1e-8, max_restarts=10)
    assert (not bool(plain.converged)) or int(plain.iterations) > 100

    # Exact inverse of the tridiagonal part (drops only the two periodic
    # corner entries, so the preconditioned operator is I + rank-2).
    tridiag = np.triu(np.tril(dense, 1), -1)
    m_inv = jnp.asarray(scipy.linalg.inv(tridiag))
    pre = gmres(
        matvec, b, precond=lambda v: m_inv @ v, restart=30, rtol=1e-8
    )
    assert bool(pre.converged)
    assert int(pre.iterations) < 30

    x_ref = np.linalg.solve(dense, np.asarray(b))
    err = np.linalg.norm(np.asarray(pre.x) - x_ref) / np.linalg.norm(x_ref)
    assert err <= 1e-7


def test_gcrot_recycling_saves_iterations():
    n = 120
    rng = np.random.default_rng(7)
    # A handful of small eigenvalues limits restarted GMRES; recycling the
    # corresponding directions across the sequence should pay off.
    d = np.concatenate([np.full(5, 0.02), rng.uniform(1.0, 2.0, n - 5)])
    a0 = np.diag(d) + 0.05 * rng.standard_normal((n, n)) / np.sqrt(n)
    b_mat = rng.standard_normal((n, n)) / np.sqrt(n)
    mats = [jnp.asarray(a0 + i * 0.01 * b_mat) for i in range(5)]
    rhs = jnp.asarray(rng.standard_normal(n))

    def solve(a, recycle):
        return gcrot(
            lambda v: a @ v, rhs, m=20, k=10, rtol=1e-10, recycle=recycle
        )

    cold_iters = []
    for a in mats:
        sol = solve(a, None)
        assert bool(sol.converged)
        cold_iters.append(int(sol.iterations))

    warm_iters = []
    recycle = None
    for a in mats:
        sol = solve(a, recycle)
        assert bool(sol.converged)
        recycle = sol.recycle
        warm_iters.append(int(sol.iterations))

    # Solve 1 is identical (no recycle yet); solves 2..5 must win in total.
    assert warm_iters[0] == cold_iters[0]
    assert sum(warm_iters[1:]) < sum(cold_iters[1:])

    # And the warm-started solutions are still correct.
    x_ref = np.linalg.solve(np.asarray(mats[-1]), np.asarray(rhs))
    err = np.linalg.norm(np.asarray(sol.x) - x_ref) / np.linalg.norm(x_ref)
    assert err <= 1e-8


def test_krylov_methods_preserve_a_multidimensional_state_shape():
    """A rank-3 state is iterated in its own layout: the operator never sees a
    raveled vector, and the result matches the flat solve exactly."""
    shape = (4, 3, 5)
    rng = np.random.default_rng(21)
    diagonal = jnp.asarray(rng.uniform(2.0, 3.0, shape))
    seen = []

    def matvec(u):
        seen.append(u.shape)
        return diagonal * u + 0.2 * jnp.roll(u, 1, 0) + 0.1 * jnp.roll(u, -1, 2)

    rhs = jnp.asarray(rng.standard_normal(shape))
    flat_matvec = lambda v: matvec(v.reshape(shape)).reshape(-1)  # noqa: E731

    solution = gcrot(matvec, rhs, m=10, k=4, rtol=1e-12)
    reference = gcrot(flat_matvec, rhs.reshape(-1), m=10, k=4, rtol=1e-12)
    assert solution.x.shape == shape
    np.testing.assert_array_equal(solution.x.reshape(-1), reference.x)
    assert all(observed == shape for observed in seen)
    # The recycle pair is a basis, so it stays in flat (n, k) columns.
    assert solution.recycle[0].shape == (60, 4)

    shaped_gmres = gmres(matvec, rhs, restart=10, rtol=1e-12)
    assert shaped_gmres.x.shape == shape
    np.testing.assert_allclose(
        shaped_gmres.x, solution.x, rtol=1e-9, atol=1e-11
    )

    # A warm start accepts the flat pair and still returns the state's shape,
    # and a mis-shaped pair is reported against the flattened size.
    warm = gcrot(matvec, rhs, m=10, k=4, rtol=1e-12, recycle=solution.recycle)
    assert warm.x.shape == shape and bool(warm.converged)
    with pytest.raises(ValueError, match="recycle pair must have shape"):
        gcrot(matvec, rhs, m=10, k=4, recycle=(jnp.zeros((60, 3)),) * 2)

    # An initial guess is accepted in the state's shape too.
    guessed = gmres(matvec, rhs, x0=solution.x, restart=10, rtol=1e-12)
    assert guessed.x.shape == shape
    np.testing.assert_allclose(guessed.x, solution.x, rtol=1e-9, atol=1e-11)


def test_gcrot_rejects_multi_leaf_pytrees():
    with pytest.raises(ValueError, match="multi-leaf pytrees"):
        gcrot(lambda v: v, {"field": jnp.ones(3), "gauge": jnp.ones(2)})


def outlying_eigenvalue_system(n=200, outliers=6, seed=0, skew=0.02):
    """Clustered spectrum plus a few eigenvalues decades closer to the origin.

    This is the regime deflated restarting exists for: the outliers alone
    determine how slowly a restarted method converges.
    """
    rng = np.random.default_rng(seed)
    eigenvalues = np.concatenate(
        [np.linspace(1.0, 2.0, n - outliers), np.logspace(-3, -2, outliers)]
    )
    basis, _ = np.linalg.qr(rng.standard_normal((n, n)))
    dense = basis @ np.diag(eigenvalues) @ basis.T
    dense = dense + skew * rng.standard_normal((n, n)) / np.sqrt(n)
    return jnp.asarray(dense), jnp.asarray(rng.standard_normal(n))


def test_harmonic_recycling_beats_fifo_on_outlying_eigenvalues():
    """GCRO-DR deflates the small eigenvalues directly; FIFO only indirectly."""
    dense, rhs = outlying_eigenvalue_system()
    matvec = lambda v: dense @ v  # noqa: E731
    options = dict(m=15, k=6, rtol=1e-10, max_restarts=60)

    fifo = gcrot(matvec, rhs, recycle_strategy="fifo", **options)
    harmonic = gcrot(matvec, rhs, recycle_strategy="harmonic", **options)
    plain = gmres(matvec, rhs, restart=15, rtol=1e-10, max_restarts=60)

    assert bool(fifo.converged) and bool(harmonic.converged)
    # Every inner iteration is one operator application, so this is a matvec
    # count: deflated restarting must win by a clear margin.
    assert int(harmonic.iterations) < int(fifo.iterations) * 0.75
    assert int(fifo.iterations) < int(plain.iterations)

    reference = np.linalg.solve(np.asarray(dense), np.asarray(rhs))
    error = np.linalg.norm(np.asarray(harmonic.x) - reference)
    assert error / np.linalg.norm(reference) <= 1e-8


def test_harmonic_recycle_pair_stays_consistent():
    """The returned pair must satisfy A U = C with orthonormal C, so that a
    warm start can use it without re-deriving anything."""
    dense, rhs = outlying_eigenvalue_system(n=120, seed=3)
    matvec = lambda v: dense @ v  # noqa: E731
    solution = gcrot(
        matvec, rhs, m=12, k=5, rtol=1e-10, recycle_strategy="harmonic"
    )
    c, u = solution.recycle
    assert c.shape == (120, 5) and u.shape == (120, 5)
    np.testing.assert_allclose(dense @ u, c, atol=1e-8)
    np.testing.assert_allclose(c.T @ c, np.eye(5), atol=1e-10)

    # The recycled directions approximate the outlying eigenvalues: their
    # Rayleigh quotients sit decades below the clustered bulk.
    quotients = np.diag(np.asarray(u.T @ dense @ u)) / np.diag(np.asarray(u.T @ u))
    assert np.max(np.abs(quotients)) < 0.1


@pytest.mark.parametrize("dtype", [jnp.float64, jnp.complex128])
def test_harmonic_recycling_without_preconditioner_matches_stored_basis(dtype):
    """Without a preconditioner the pencil uses the Arnoldi basis. A cycle that
    stops early leaves a nonzero unused vector in it, which must not enter. The
    scale makes its eigenvalue, one, larger than all others, so that a pencil
    that keeps the vector selects it."""
    dense, rhs = outlying_eigenvalue_system(n=120, seed=3)
    dense, rhs = dense.astype(dtype), rhs.astype(dtype)
    if jnp.issubdtype(dtype, jnp.complexfloating):
        dense = dense + 0.1j * jnp.eye(120)
        rhs = rhs * (1.0 + 0.5j)
    dense = 1e4 * dense

    def solve(precond):
        return gcrot(
            lambda v: dense @ v, rhs, precond=precond, m=12, k=4, rtol=1e-6,
            recycle_strategy="harmonic",
        )

    single, stored = solve(None), solve(lambda v: v)
    assert single.converged and stored.converged
    assert int(single.iterations) == int(stored.iterations)
    assert int(single.iterations) % 12 != 0  # the last cycle stopped early
    np.testing.assert_allclose(single.x, stored.x, rtol=1e-9)
    c, u = single.recycle
    np.testing.assert_allclose(dense @ u, c, atol=1e-8)
    np.testing.assert_allclose(c.conj().T @ c, np.eye(4), atol=1e-10)
    c_stored = stored.recycle[0]
    np.testing.assert_allclose(c @ c.conj().T, c_stored @ c_stored.conj().T, atol=1e-8)


def test_harmonic_recycling_warm_starts_across_a_sequence():
    n = 120
    rng = np.random.default_rng(13)
    diagonal = np.concatenate([np.full(5, 0.02), rng.uniform(1.0, 2.0, n - 5)])
    base = np.diag(diagonal) + 0.05 * rng.standard_normal((n, n)) / np.sqrt(n)
    drift = rng.standard_normal((n, n)) / np.sqrt(n)
    mats = [jnp.asarray(base + step * 0.01 * drift) for step in range(4)]
    rhs = jnp.asarray(rng.standard_normal(n))

    def solve(a, recycle):
        return gcrot(
            lambda v: a @ v, rhs, m=20, k=8, rtol=1e-10,
            recycle=recycle, recycle_strategy="harmonic",
        )

    cold = [int(solve(a, None).iterations) for a in mats]
    warm, recycle = [], None
    for a in mats:
        solution = solve(a, recycle)
        assert bool(solution.converged)
        recycle = solution.recycle
        warm.append(int(solution.iterations))
    assert warm[0] == cold[0]
    assert sum(warm[1:]) < sum(cold[1:])


def test_harmonic_recycling_handles_complex_operators():
    dense, rhs = random_complex_system(80, seed=5)
    solution = gcrot(
        lambda v: dense @ v, rhs, m=12, k=4, rtol=1e-10,
        recycle_strategy="harmonic",
    )
    assert bool(solution.converged)
    c, u = solution.recycle
    np.testing.assert_allclose(dense @ u, c, atol=1e-8)
    reference = np.linalg.solve(np.asarray(dense), np.asarray(rhs))
    error = np.linalg.norm(np.asarray(solution.x) - reference)
    assert error / np.linalg.norm(reference) <= 1e-8


def test_harmonic_recycling_is_jit_compatible():
    dense, rhs = outlying_eigenvalue_system(n=80, seed=4)

    @jax.jit
    def solve(b):
        return gcrot(
            lambda v: dense @ v, b, m=12, k=4, rtol=1e-10,
            recycle_strategy="harmonic",
        )

    compiled = solve(rhs)
    eager = gcrot(
        lambda v: dense @ v, rhs, m=12, k=4, rtol=1e-10,
        recycle_strategy="harmonic",
    )
    assert bool(compiled.converged)
    np.testing.assert_allclose(compiled.x, eager.x, rtol=1e-10)


def test_recycle_strategy_validation():
    _, rhs = random_system(20, seed=6)
    with pytest.raises(ValueError, match="unknown recycle_strategy"):
        gcrot(lambda v: v, rhs, recycle_strategy="ritz")
    with pytest.raises(ValueError, match="k <= m"):
        gcrot(lambda v: v, rhs, m=4, k=8, recycle_strategy="harmonic")


def test_gcrot_matches_dense_without_recycle():
    a, b = random_system(90, seed=9)
    sol = gcrot(lambda v: a @ v, b, m=15, k=5, rtol=1e-10)
    assert bool(sol.converged)
    c, u = sol.recycle
    assert c.shape == (90, 5) and u.shape == (90, 5)
    x_ref = np.linalg.solve(np.asarray(a), np.asarray(b))
    err = np.linalg.norm(np.asarray(sol.x) - x_ref) / np.linalg.norm(x_ref)
    assert err <= 1e-8


def test_gmres_under_jit():
    a, b = random_system(60, seed=11)
    matvec = lambda v: a @ v  # noqa: E731

    @jax.jit
    def solve(rhs):
        return gmres(matvec, rhs, rtol=1e-10, restart=25)

    sol_jit = solve(b)
    sol_ref = gmres(matvec, b, rtol=1e-10, restart=25)
    assert bool(sol_jit.converged)
    assert int(sol_jit.iterations) == int(sol_ref.iterations)
    assert np.allclose(np.asarray(sol_jit.x), np.asarray(sol_ref.x), atol=1e-12)


def test_gcrot_under_jit():
    a, b = random_system(60, seed=12)
    matvec = lambda v: a @ v  # noqa: E731

    @jax.jit
    def solve(rhs, recycle):
        return gcrot(matvec, rhs, m=12, k=4, rtol=1e-10, recycle=recycle)

    sol = solve(b, (jnp.zeros((60, 4)), jnp.zeros((60, 4))))
    sol_ref = gcrot(matvec, b, m=12, k=4, rtol=1e-10)
    assert bool(sol.converged)
    assert np.allclose(np.asarray(sol.x), np.asarray(sol_ref.x), atol=1e-10)


def test_multi_restart_convergence():
    a, b = random_system(100, seed=5, spread=0.7)
    sol = gmres(lambda v: a @ v, b, restart=10, rtol=1e-10, max_restarts=100)
    assert bool(sol.converged)
    assert int(sol.iterations) > 10  # needed more than one cycle
    x_ref = np.linalg.solve(np.asarray(a), np.asarray(b))
    err = np.linalg.norm(np.asarray(sol.x) - x_ref) / np.linalg.norm(x_ref)
    assert err <= 1e-8


def test_recycle_drift_diagnostic():
    # Cold start reports zero drift; gmres reports none; an unchanged operator
    # re-establishes the same span (machine-floor drift); and the drift grows
    # about linearly with the operator perturbation, tracking the Davis-Kahan
    # subspace-rotation bound.
    matrix, rhs = random_system(60, seed=31)
    perturbation = jnp.asarray(
        np.random.default_rng(32).standard_normal(matrix.shape)
    )

    cold = gcrot(lambda v: matrix @ v, rhs, m=20, k=8, rtol=1e-10)
    assert float(cold.recycle_drift) == 0.0
    assert gmres(lambda v: matrix @ v, rhs).recycle_drift is None

    same = gcrot(lambda v: matrix @ v, rhs, m=20, k=8, rtol=1e-10, recycle=cold.recycle)
    assert float(same.recycle_drift) < 1e-12

    drifts = []
    for eps in (1e-4, 1e-3, 1e-2):
        moved = gcrot(
            lambda v, eps=eps: (matrix + eps * perturbation) @ v,
            rhs, m=20, k=8, rtol=1e-10, recycle=cold.recycle,
        )
        drifts.append(float(moved.recycle_drift))
    assert drifts[0] < drifts[1] < drifts[2]  # monotone in the perturbation
    assert 5.0 < drifts[1] / drifts[0] < 20.0  # linear per decade (measured ~10)
    assert 5.0 < drifts[2] / drifts[1] < 20.0


def test_recycle_drift_is_jit_compatible():
    matrix, rhs = random_system(40, seed=33)
    cold = gcrot(lambda v: matrix @ v, rhs, m=16, k=6, rtol=1e-10)
    warm = jax.jit(
        lambda pair: gcrot(
            lambda v: matrix @ v, rhs, m=16, k=6, rtol=1e-10, recycle=pair
        ).recycle_drift
    )(cold.recycle)
    assert np.isfinite(float(warm))


def test_recycle_drift_is_basis_independent():
    """The diagnostic must measure the subspace, not the basis describing it.

    The previous form averaged per-column projected residuals, which is not
    what principal angles are: mix the columns of an orthonormal basis by a
    unitary and the subspace does not change, but that average does. This
    builds the same subspace in two bases and requires the same answer.
    """
    import numpy as np

    rng = np.random.default_rng(0)
    n, k = 40, 4
    new_span, _ = np.linalg.qr(rng.normal(size=(n, k)))
    old_basis, _ = np.linalg.qr(rng.normal(size=(n, k)))
    mixing, _ = np.linalg.qr(rng.normal(size=(k, k)))

    def drift(basis):
        residual = basis - new_span @ (new_span.conj().T @ basis)
        return float(np.mean(np.linalg.svd(residual, compute_uv=False)))

    def old_form(basis):
        residual = basis - new_span @ (new_span.conj().T @ basis)
        return float(np.mean(np.linalg.norm(residual, axis=0)))

    assert drift(old_basis) == pytest.approx(drift(old_basis @ mixing), abs=1e-12)
    # And the superseded form really was basis-dependent, so this test has teeth.
    assert abs(old_form(old_basis) - old_form(old_basis @ mixing)) > 1e-6


def test_recycle_drift_endpoints():
    """Zero for an unchanged subspace, one for an orthogonal one."""
    import numpy as np

    rng = np.random.default_rng(1)
    n, k = 30, 3
    basis, _ = np.linalg.qr(rng.normal(size=(n, 2 * k)))
    same, orthogonal = basis[:, :k], basis[:, k:]

    def drift(span, other):
        residual = other - span @ (span.conj().T @ other)
        return float(np.mean(np.linalg.svd(residual, compute_uv=False)))

    assert drift(same, same) == pytest.approx(0.0, abs=1e-12)
    assert drift(same, orthogonal) == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64, jnp.complex64, jnp.complex128])
def test_gcrot_drift_with_padded_recycles_and_continuation(dtype):
    """Known subspace rotations exercise the actual diagnostic, including early exits."""
    n, k = 12, 3
    complex_dtype = jnp.issubdtype(dtype, jnp.complexfloating)
    phase = np.exp(0.7j) if complex_dtype else 1.0
    angles = np.array([0.2, 0.0, 0.6])
    rtol = 5e-6 if jnp.finfo(dtype).eps > 1e-10 else 1e-11

    def rotation(offset, orthogonal=False):
        a = np.eye(n, dtype=np.dtype(dtype))
        for i, angle in enumerate(angles + offset):
            if orthogonal and i == k - 1:
                angle = np.pi / 2
            c, s = np.cos(angle), np.sin(angle)
            a[i, i] = a[k + i, k + i] = c
            a[k + i, i], a[i, k + i] = phase * s, -np.conj(phase) * s
        return jnp.asarray(a)

    @jax.jit
    def solve(a, rhs, pair, x0):
        return gcrot(
            lambda v: a @ v, rhs, recycle=pair, x0=x0,
            m=8, k=k, rtol=rtol, atol=rtol, max_restarts=4,
        )

    a, next_a = rotation(0.0), rotation(0.025)
    rhs = jnp.arange(1, n + 1, dtype=jnp.real(a).dtype).astype(dtype)
    if complex_dtype:
        rhs = rhs + 0.2j * rhs[::-1]
    for active in (0, 1, k):
        c = jnp.eye(n, k, dtype=dtype) * (jnp.arange(k) < active)
        expected = np.mean(np.sin(angles[:active])) if active else 0.0
        for mode in ("zero", "exact", "solve"):
            b = jnp.zeros_like(rhs) if mode == "zero" else rhs
            reference = a.conj().T @ b
            guess = reference if mode == "exact" else jnp.zeros_like(b)
            result = solve(a, b, (c, c), guess)
            assert result.x.dtype == dtype
            assert bool(result.converged)
            assert float(result.recycle_drift) == pytest.approx(expected, abs=4 * rtol)
            np.testing.assert_allclose(result.x, reference, rtol=4 * rtol, atol=4 * rtol)
            assert np.linalg.norm(a @ result.x - b) <= 4 * rtol * max(1, np.linalg.norm(b))
            if mode != "solve":
                assert int(result.iterations) == 0
        continued = solve(next_a, rhs, result.recycle, result.x)
        assert bool(continued.converged)
        np.testing.assert_allclose(
            continued.x, next_a.conj().T @ rhs, rtol=4 * rtol, atol=4 * rtol
        )
        updated_c, updated_u = continued.recycle
        np.testing.assert_allclose(next_a @ updated_u, updated_c, atol=10 * rtol)
        assert 0 <= float(continued.recycle_drift) <= 1 + 4 * rtol
    # The orthogonal endpoint is a diagnostic check, independent of iteration breakdowns.
    a = rotation(0.0, orthogonal=True)
    c = jnp.eye(n, k, dtype=dtype)
    for b in (jnp.zeros_like(rhs), rhs):
        exact = a.conj().T @ b
        result = solve(a, b, (c, c), exact)
        assert bool(result.converged) and int(result.iterations) == 0
        assert float(result.recycle_drift) == pytest.approx((np.sin(0.2) + 1) / k, abs=4 * rtol)


def test_gcrot_recycle_diagnostic_workspace_is_not_square():
    """A tall warm-start diagnostic must not allocate a dense n-by-n workspace."""
    n, k = 1024, 4
    diagonal = jnp.linspace(1.0, 2.0, n)
    pair = (jnp.eye(n, k), jnp.eye(n, k))
    diagnostic = jax.jit(
        lambda recycle: gcrot(
            lambda v: diagonal * v, jnp.zeros(n), recycle=recycle, m=8, k=k
        ).recycle_drift
    )
    try:
        compiled = diagnostic.lower(pair).compile()
        analysis = compiled.memory_analysis()
    except AttributeError:
        pytest.skip("this JAX has no compiled memory analysis")
    if analysis is None:
        pytest.skip("backend reports no memory analysis")
    assert analysis.temp_size_in_bytes < n * n * diagonal.dtype.itemsize // 2
    assert float(compiled(pair)) < 1e-12


def _counting_system(n: int = 60):
    rng = np.random.default_rng(12)
    a = jnp.asarray(rng.standard_normal((n, n)) / np.sqrt(n) + 3.0 * np.eye(n))
    b = jnp.asarray(rng.standard_normal(n))
    calls = []

    def matvec(v):
        jax.debug.callback(lambda: calls.append(1))
        return a @ v

    return a, b, matvec, calls


@pytest.mark.parametrize("solver", ["gmres", "gcrot"])
def test_a_zero_start_spends_no_matvec_outside_the_cycles(solver):
    a, b, matvec, calls = _counting_system()
    exact = jnp.linalg.inv(a)

    def precond(r):
        return exact @ r

    if solver == "gmres":
        solution = gmres(matvec, b, precond=precond, rtol=1e-12, restart=20)
    else:
        solution = gcrot(matvec, b, precond=precond, rtol=1e-12, m=20, k=2)
    jax.block_until_ready(solution.x)
    jax.effects_barrier()  # debug callbacks may still be in flight
    cycles = 1
    # One Arnoldi matvec per iteration plus the exact residual per cycle.
    assert len(calls) == int(solution.iterations) + cycles
    true = float(jnp.linalg.norm(b - a @ solution.x))
    assert abs(float(solution.residual_norm) - true) <= 1e-12 * float(jnp.linalg.norm(b))
    calls.clear()
    started = gmres(matvec, b, x0=jnp.zeros_like(b), precond=precond, rtol=1e-12, restart=20)
    jax.block_until_ready(started.x)
    jax.effects_barrier()
    assert len(calls) == int(solution.iterations) + cycles + 1


@pytest.mark.parametrize("strategy", ["fifo", "harmonic"])
def test_fixed_precond_single_basis_matches_flexible(strategy):
    # restart 80 > 2 chunks exercises the filled-rows-only orthogonalization.
    key = jax.random.PRNGKey(3)
    n = 200
    A = jnp.eye(n) * 4 + jax.random.normal(key, (n, n)) / jnp.sqrt(n)
    b = jnp.ones(n)
    d = jnp.diag(A)
    def precond(v):
        return v / d
    kw = dict(precond=precond, m=80, k=4, rtol=1e-12, recycle_strategy=strategy)
    flexible = gcrot(lambda v: A @ v, b, **kw)
    fixed = gcrot(lambda v: A @ v, b, fixed_precond=True, **kw)
    assert fixed.converged and int(fixed.iterations) == int(flexible.iterations)
    assert jnp.linalg.norm(b - A @ fixed.x) <= 1e-12 * jnp.linalg.norm(b)
    assert jnp.allclose(fixed.x, flexible.x, rtol=0, atol=1e-11)
    plain = gmres(lambda v: A @ v, b, precond=precond, restart=80, rtol=1e-12,
                  fixed_precond=True)
    assert plain.converged and jnp.allclose(plain.x, flexible.x, atol=1e-11)


def test_float32_block_thomas_preconditions_float64_gcrot():
    # GMRES-IR: float32 factors, float64 Krylov reaches a float64 residual.
    from solvax.direct import block_thomas_factor, block_thomas_solve, block_tridiag_matvec

    rng = np.random.default_rng(0)
    nb, m = 16, 24
    noise = rng.standard_normal((3, nb, m, m)) / np.sqrt(m)
    diag = jnp.asarray(1.8 * np.eye(m) + 0.5 * noise[0])
    lower = jnp.asarray(-np.eye(m) + 0.05 * noise[1])
    upper = jnp.asarray(-np.eye(m) + 0.05 * noise[2])
    b = jnp.asarray(rng.standard_normal((nb, m)))
    low = block_thomas_factor(*(a.astype(jnp.float32) for a in (lower, diag, upper)))

    def apply(x):
        return block_tridiag_matvec(lower, diag, upper, x)

    def precond(r):
        return block_thomas_solve(low, r.astype(jnp.float32)).astype(r.dtype)

    sol = gcrot(apply, b, precond=precond, m=20, k=2, rtol=1e-11, fixed_precond=True)
    exact = block_thomas_solve(block_thomas_factor(lower, diag, upper), b)
    assert sol.converged and int(sol.iterations) < 20
    assert jnp.linalg.norm(b - apply(sol.x)) <= 1e-11 * jnp.linalg.norm(b)
    assert jnp.allclose(sol.x, exact, rtol=0, atol=1e-8 * jnp.max(jnp.abs(exact)))


def test_warm_start_svds_stay_k_sized():
    # The recycle drift diagnostic must not SVD an n-row matrix (n-by-n workspace).
    n, k = 500, 4
    a, b = random_system(n)
    first = gcrot(lambda v: a @ v, b, m=10, k=k, rtol=1e-6)

    def warm(b):
        return gcrot(lambda v: a @ v, b, m=10, k=k, rtol=1e-6, recycle=first.recycle).x

    def walk(jaxpr):
        for eqn in jaxpr.eqns:
            if eqn.primitive.name == "svd":
                assert max(eqn.invars[0].aval.shape) <= 2 * (10 + k)
            for value in eqn.params.values():
                for item in value if isinstance(value, tuple) else (value,):
                    inner = getattr(item, "jaxpr", item)
                    if hasattr(inner, "eqns"):
                        walk(inner)

    walk(jax.make_jaxpr(warm)(b).jaxpr)
    sol = gcrot(lambda v: a @ v, b, m=10, k=k, rtol=1e-10, recycle=first.recycle)
    assert sol.converged and 0.0 <= float(sol.recycle_drift) < 1e-6


def _tree_problem(a, b, pytree, callback=None):
    half = b.shape[0] // 2

    def apply(v):
        if callback is not None:
            jax.debug.callback(callback)
        if pytree:
            out = a @ jnp.concatenate([v[0], v[1]])
            return (out[:half], out[half:])
        return a @ v

    rhs = (b[:half], b[half:]) if pytree else b
    flat = (lambda x: jnp.concatenate([x[0], x[1]])) if pytree else (lambda x: x)
    return apply, rhs, flat


@pytest.mark.parametrize("fixed_work", [False, True])
@pytest.mark.parametrize("pytree", [False, True])
@pytest.mark.parametrize("max_steps", [0, 7, 21])
def test_gmres_exact_max_steps_budget(max_steps, pytree, fixed_work):
    dense = jnp.asarray(advection_diffusion(48, peclet=1e3))
    b = jnp.asarray(np.random.default_rng(19).standard_normal(48))
    calls = []
    apply, rhs, flat = _tree_problem(dense, b, pytree, lambda: calls.append(1))
    sol = gmres(apply, rhs, restart=20, max_steps=max_steps, rtol=1e-14, fixed_work=fixed_work)
    jax.block_until_ready(sol.x)
    jax.effects_barrier()
    assert (int(sol.iterations), bool(sol.converged), int(sol.status)) == (
        max_steps,
        False,
        MAX_ITERATIONS,
    )
    assert krylov_status_name(sol.status) == "max_iterations"
    assert len(calls) == max_steps + (max_steps + 19) // 20
    true_res = float(jnp.linalg.norm(b - dense @ flat(sol.x)))
    assert float(sol.residual_norm) == pytest.approx(true_res, rel=1e-12, abs=1e-12)


def test_gcrot_max_steps_zero_recycle_and_validation():
    dense = jnp.asarray(advection_diffusion(48, peclet=1e3))
    b = jnp.asarray(np.random.default_rng(23).standard_normal(48))
    sol = gcrot(lambda v: dense @ v, b, m=20, k=4, max_steps=21, rtol=1e-14)
    assert (int(sol.iterations), bool(sol.converged)) == (21, False)
    assert int(sol.status) == MAX_ITERATIONS

    b4 = jnp.ones(4, dtype=jnp.float64)
    for strat in ("fifo", "harmonic"):
        for cap in (0, 1, None):
            s1 = gcrot(lambda x: x, b4, m=3, k=0, max_steps=cap, recycle_strategy=strat)
            assert s1.recycle[0].shape == (4, 0) and s1.recycle[1].shape == (4, 0)
            s2 = gcrot(
                lambda x: 2.0 * x,
                b4,
                m=3,
                k=0,
                max_steps=cap,
                recycle=s1.recycle,
                recycle_strategy=strat,
            )
            assert float(s2.recycle_drift) == 0.0
            if cap == 0:
                assert not bool(s1.converged) and int(s1.iterations) == 0
                assert int(s1.status) == MAX_ITERATIONS and int(s2.status) == MAX_ITERATIONS
            else:
                assert bool(s1.converged) and np.allclose(np.asarray(s1.x), 1.0)
                assert bool(s2.converged) and np.allclose(np.asarray(s2.x), 0.5)

    for kw, msg in (
        ({"restart": 0}, "restart"),
        ({"max_restarts": -1}, "max_restarts"),
        ({"max_steps": -1}, "max_steps"),
    ):
        with pytest.raises(ValueError, match=msg):
            gmres(lambda v: v, b, **kw)
    with pytest.raises(ValueError, match="Unknown Krylov status"):
        krylov_status_name(99)
    for code, name in STATUS_NAMES.items():
        assert krylov_status_name(code) == name and krylov_status_name(jnp.int32(code)) == name


@pytest.mark.parametrize("fixed_work", [False, True])
@pytest.mark.parametrize("pytree", [False, True])
@pytest.mark.parametrize("case", ["nilpotent_shift", "consistent_singular"])
def test_gmres_lucky_breakdown_converges_exactly(case, pytree, fixed_work):
    rng = np.random.default_rng(41)
    if case == "nilpotent_shift":
        blk = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]])
        a = jnp.asarray(np.eye(12) + scipy.linalg.block_diag(*([blk] * 4)))
        b, cap = jnp.asarray(rng.standard_normal(12)), 3
    else:
        a = jnp.asarray(np.diag([1.0] * 4 + [3.0] * 4 + [0.0] * 4))
        b, cap = jnp.asarray(np.concatenate([rng.standard_normal(8), np.zeros(4)])), 2
    apply, rhs, flat = _tree_problem(a, b, pytree)
    sol = gmres(apply, rhs, restart=10, max_restarts=1, rtol=1e-12, fixed_work=fixed_work)
    assert bool(sol.converged) and int(sol.status) == HAPPY_BREAKDOWN and int(sol.iterations) <= cap
    assert float(jnp.linalg.norm(b - a @ flat(sol.x))) <= 1e-12 * float(jnp.linalg.norm(b))


@pytest.mark.parametrize("fixed_work", [False, True])
@pytest.mark.parametrize("pytree", [False, True])
@pytest.mark.parametrize(
    "case,expected",
    [
        ("zero_op", BREAKDOWN),
        ("singular", BREAKDOWN),
        ("nilpotent", BREAKDOWN),
        ("nan_precond", PRECONDITIONER_BREAKDOWN),
        ("zero_precond", PRECONDITIONER_BREAKDOWN),
    ],
)
def test_gmres_breakdown_and_preconditioner_failure_avoid_nan(case, expected, pytree, fixed_work):
    b = jnp.asarray([1.0, -2.0, 0.5, 1.5, -0.5, 2.0])
    mats = {
        "zero_op": jnp.zeros((6, 6)),
        "singular": jnp.diag(jnp.array([1.0, 2.0, 3.0, 0.0, 0.0, 0.0])),
        "nilpotent": jnp.diag(jnp.ones(5), k=1),
    }
    a = mats.get(case, jnp.eye(6) * 2.0)
    precond = (
        (lambda v: jax.tree.map(lambda z: jnp.full_like(z, jnp.nan), v))
        if case == "nan_precond"
        else (lambda v: jax.tree.map(jnp.zeros_like, v))
        if case == "zero_precond"
        else None
    )
    apply, rhs, flat = _tree_problem(a, b, pytree)
    run = jax.jit(
        lambda r: gmres(
            apply, r, precond=precond, restart=6, max_restarts=2, rtol=1e-10, fixed_work=fixed_work
        )
    )
    sol = run(rhs)
    xf = flat(sol.x)
    assert not bool(sol.converged) and int(sol.status) == expected
    assert bool(jnp.all(jnp.isfinite(xf))) and bool(jnp.isfinite(sol.residual_norm))
    true_res = float(jnp.linalg.norm(b - a @ xf))
    assert float(sol.residual_norm) == pytest.approx(true_res, rel=1e-12, abs=1e-12)


def test_gmres_vmap_mixed_statuses_and_true_residual_precedence():
    blk = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]])
    mats = jnp.stack(
        [
            jnp.asarray(np.eye(6) * 4.0 + 0.01 * np.random.default_rng(7).standard_normal((6, 6))),
            jnp.asarray(np.eye(6) + scipy.linalg.block_diag(blk, blk)),
            jnp.diag(jnp.array([1.0, 2.0, 0.0, 0.0, 0.0, 0.0])),
            jnp.asarray(advection_diffusion(6, peclet=1e3)),
        ]
    )
    rhs = jnp.broadcast_to(jnp.array([1.0, -0.5, 0.8, 1.2, -0.3, 0.7]), (4, 6))
    solve_one = lambda a, b: gmres(lambda v: a @ v, b, restart=3, max_steps=5, rtol=1e-12)  # noqa: E731
    sol = jax.jit(jax.vmap(solve_one))(mats, rhs)
    assert [int(s) for s in sol.status] == [CONVERGED, HAPPY_BREAKDOWN, BREAKDOWN, MAX_ITERATIONS]
    assert [bool(c) for c in sol.converged] == [True, True, False, False]
    assert bool(jnp.all(jnp.isfinite(sol.x))) and int(sol.iterations[3]) == 5
    assert int(sol.iterations[1]) <= 3

    for st, exp in (
        (RUNNING, CONVERGED),
        (BREAKDOWN, CONVERGED),
        (PRECONDITIONER_BREAKDOWN, CONVERGED),
        (NONFINITE, CONVERGED),
        (HAPPY_BREAKDOWN, HAPPY_BREAKDOWN),
    ):
        got = _classify_cycle_status(jnp.asarray(1e-8), jnp.asarray(1e-6), jnp.int32(st))
        assert int(got) == exp
    sol_ok = gmres(
        lambda v: jnp.asarray([v[0], v[1] + 2e-2 * v[0] * (1.0 - v[0])], dtype=jnp.float64),
        jnp.asarray([1.0, 0.0], dtype=jnp.float64),
        precond=lambda v: jnp.where(jnp.abs(v[0]) > 0.5, 0.5 * v, jnp.zeros_like(v)),
        restart=4,
        max_restarts=1,
        rtol=1e-3,
        atol=0.0,
    )
    assert int(sol_ok.iterations) == 1 and float(sol_ok.residual_norm) <= 1e-3
    assert bool(sol_ok.converged) and int(sol_ok.status) == CONVERGED


@pytest.mark.parametrize("kind", ["real", "complex_hermitian", "complex_nonhermitian"])
def test_gmres_real_and_complex_ad_and_transpose_parity(kind):
    n, rng = 8, np.random.default_rng(55)
    mat = lambda: rng.standard_normal((n, n)) / np.sqrt(n)  # noqa: E731
    b0 = rng.standard_normal(n)
    if kind == "real":
        a0 = jnp.asarray(3.0 * np.eye(n) + 0.4 * mat())
        da, bv = jnp.asarray(0.2 * mat()), jnp.asarray(b0)
    else:
        p1, p2 = mat() + 1j * mat(), mat() + 1j * mat()
        if kind == "complex_hermitian":
            a0 = jnp.asarray(3.0 * np.eye(n) + 0.15 * (p1 + p1.conj().T))
            da = jnp.asarray(0.075 * (p2 + p2.conj().T))
        else:
            a0, da = jnp.asarray((3.0 + 0.4j) * np.eye(n) + 0.35 * p1), jnp.asarray(0.2 * p2)
        bv = jnp.asarray(b0 + 1j * rng.standard_normal(n))
    dense = lambda p: jnp.linalg.solve(a0 + p * da, bv)  # noqa: E731
    kw = dict(restart=5, max_steps=16, rtol=1e-13)

    def impl(p):
        a = a0 + p * da
        d = 1.0 / jnp.diag(a)
        s = lambda mv, rhs: gmres(mv, rhs, precond=lambda v: d * v, **kw).x  # noqa: E731
        return linear_solve(lambda v: a @ v, bv, solver=s, transpose_solver=s)

    def unroll(p):
        a = a0 + p * da
        return gmres(
            lambda v: a @ v, bv, precond=lambda v: v / jnp.diag(a), fixed_work=True, **kw
        ).x

    p0, dp, eps = jnp.asarray(0.3), jnp.asarray(1.0), 1e-6
    rx, rdx = jax.jvp(dense, (p0,), (dp,))
    rg = float(jax.grad(lambda p: jnp.sum(jnp.abs(dense(p)) ** 2))(p0))
    hi = jnp.sum(jnp.abs(dense(p0 + eps)) ** 2)
    lo = jnp.sum(jnp.abs(dense(p0 - eps)) ** 2)
    fd = float((hi - lo) / (2.0 * eps))
    for fn in (impl, unroll):
        x, dx = jax.jit(lambda p, f=fn: jax.jvp(f, (p,), (dp,)))(p0)
        g = float(jax.jit(jax.grad(lambda p, f=fn: jnp.sum(jnp.abs(f(p)) ** 2)))(p0))
        assert float(jnp.linalg.norm(x - rx)) <= 1e-11 * float(jnp.linalg.norm(rx))
        assert float(jnp.linalg.norm(dx - rdx)) <= 1e-10 * float(jnp.linalg.norm(rdx))
        assert g == pytest.approx(rg, rel=1e-10, abs=1e-11)
        assert g == pytest.approx(fd, rel=1e-6, abs=1e-8)


_SHARDED_LOCAL_SOURCE_SCRIPT = """
import inspect, jax, jax.numpy as jnp, numpy as np
from jax.sharding import Mesh, PartitionSpec as P
jax.config.update("jax_enable_x64", True)
try:
    from jax import shard_map
except ImportError:
    from jax.experimental.shard_map import shard_map
flag = "check_vma" if "check_vma" in inspect.signature(shard_map).parameters else "check_rep"
check_off = {flag: False}
import solvax
from solvax import axis_inner_product
from solvax.krylov import CONVERGED, MAX_ITERATIONS, NONFINITE, PRECONDITIONER_BREAKDOWN

mesh = Mesh(np.array(jax.devices()[:4]), ("x",))
n = 32
d = 2.5 + jnp.arange(n, dtype=jnp.float64) / n
b_loc = jnp.zeros(n).at[3].set(1.0)
b_spr = jnp.sin(1.0 + jnp.arange(n, dtype=jnp.float64))
A = np.diag(np.array(d)) - np.diag(np.ones(n - 1), -1) - 0.7 * np.diag(np.ones(n - 1), 1)
ref_loc, ref_spr = np.linalg.solve(A, np.array(b_loc)), np.linalg.solve(A, np.array(b_spr))

def mv(v, dl):
    L = jax.lax.ppermute(v[-1:], "x", [(i, i + 1) for i in range(3)])
    R = jax.lax.ppermute(v[:1], "x", [(i + 1, i) for i in range(3)])
    e = jnp.concatenate([L, v, R])
    return dl * v - e[:-2] - 0.7 * e[2:]

def run(mode, b_in, *, max_steps=None, fixed_precond=False, bad=None):
    def f(bl, dl):
        r0 = jax.lax.axis_index("x") == 0
        ap = lambda v: jnp.where(r0, jnp.nan, mv(v, dl)) if bad == "matvec" else mv(v, dl)
        pr = lambda v: jnp.where(r0, jnp.nan, v / dl) if bad == "precond" else v / dl
        kw = dict(restart=30, max_steps=max_steps, rtol=1e-10)
        if mode == "flat":
            s = solvax.gmres(ap, bl, precond=pr, fixed_precond=fixed_precond, axis_name="x", **kw)
            return s.x, s.converged[None], s.iterations[None], s.status[None]
        s = solvax.gmres(
            lambda t: {"u": ap(t["u"])}, {"u": bl}, precond=lambda t: {"u": pr(t["u"])},
            inner_product=axis_inner_product("x"), **kw,
        )
        return s.x["u"], s.converged[None], s.iterations[None], s.status[None]
    return jax.jit(shard_map(f, mesh=mesh, in_specs=P("x"), out_specs=P("x"), **check_off))(b_in, d)

for mode, b_in, ref, exp in (
    ("flat", b_loc, ref_loc, 24), ("pytree", b_loc, ref_loc, 24), ("pytree", b_spr, ref_spr, 23)
):
    x, c, it, st = run(mode, b_in)
    assert float(np.abs(np.array(x) - ref).max()) < 1e-10 and bool(np.all(c))
    assert np.all(np.array(it) == exp) and np.all(np.array(st) == CONVERGED)
for mode in ("flat", "pytree"):
    x, c, it, st = run(mode, b_loc, max_steps=10)
    assert bool(np.all(jnp.isfinite(x))) and not bool(np.any(c))
    assert np.all(np.array(it) == 10) and np.all(np.array(st) == MAX_ITERATIONS)
    for bad, exp in (("precond", PRECONDITIONER_BREAKDOWN), ("matvec", NONFINITE)):
        x, c, _, st = run(mode, b_loc, bad=bad)
        assert bool(np.all(jnp.isfinite(x))) and not bool(np.any(c)) and np.all(np.array(st) == exp)
x, c, _, st = run("flat", b_loc, fixed_precond=True, bad="precond")
assert bool(np.all(jnp.isfinite(x))) and not bool(np.any(c))
assert np.all(np.array(st) == PRECONDITIONER_BREAKDOWN)
print("SHARDED-LOCAL-OK")
"""


def test_gmres_four_device_local_source_and_rank0_failures():
    env = dict(os.environ, XLA_FLAGS="--xla_force_host_platform_device_count=4")
    env["JAX_PLATFORM_NAME"] = "cpu"
    res = subprocess.run(
        [sys.executable, "-c", _SHARDED_LOCAL_SOURCE_SCRIPT],
        cwd=Path(__file__).resolve().parents[1],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert res.returncode == 0, res.stderr[-2000:]
    assert "SHARDED-LOCAL-OK" in res.stdout
