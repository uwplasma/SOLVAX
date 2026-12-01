"""Tests for solvax.krylov: restarted FGMRES and GCROT recycling vs dense reference."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.linalg

from solvax import gcrot, gmres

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
