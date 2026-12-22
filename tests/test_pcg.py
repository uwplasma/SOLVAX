from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from solvax import linear_solve
from solvax.pcg import (
    CONVERGED,
    MAX_ITERATIONS,
    NON_POSITIVE_CURVATURE,
    NONFINITE,
    PRECONDITIONER_BREAKDOWN,
    PCGSolution,
    pcg,
    pcg_linear_solve,
    status_name,
)


def test_pcg_matches_dense_spd_solution_and_records_history():
    matrix = jnp.array([[5.0, 1.0], [1.0, 3.0]])
    rhs = jnp.array([2.0, -1.0])
    solution = pcg(lambda x: matrix @ x, rhs, rtol=1.0e-12, max_steps=8)

    assert isinstance(solution, PCGSolution)
    assert solution.converged
    assert int(solution.status) == CONVERGED
    assert status_name(solution.status) == "converged"
    assert jnp.allclose(solution.x, jnp.linalg.solve(matrix, rhs), rtol=1.0e-11)
    assert solution.residual_history.shape == (9,)
    assert jnp.all(solution.residual_history[1:] <= solution.residual_history[:-1] + 1.0e-14)


def test_pcg_supports_pytree_systems_and_jit():
    rhs = {"a": jnp.array([2.0, 4.0]), "b": (jnp.array([9.0]),)}

    def matvec(tree):
        return {"a": 2.0 * tree["a"], "b": (3.0 * tree["b"][0],)}

    solve = jax.jit(lambda value: pcg(matvec, value, max_steps=4))
    solution = solve(rhs)
    assert solution.converged
    assert jnp.allclose(solution.x["a"], jnp.array([1.0, 2.0]))
    assert jnp.allclose(solution.x["b"][0], jnp.array([3.0]))


def test_single_reduction_pcg_matches_classical_recurrence_and_jit():
    diagonal = jnp.logspace(0.0, 3.0, 48)
    rhs = jnp.linspace(-1.0, 2.0, diagonal.size)
    kwargs = {
        "precond": lambda residual: residual / jnp.sqrt(diagonal),
        "rtol": 1.0e-6,
        "max_steps": 80,
    }
    classical = pcg(lambda x: diagonal * x, rhs, **kwargs)
    reduced = jax.jit(
        lambda value: pcg(lambda x: diagonal * x, value, single_reduction=True, **kwargs)
    )(rhs)

    assert classical.converged and reduced.converged
    assert jnp.allclose(reduced.x, classical.x, rtol=2.0e-5, atol=2.0e-6)
    assert reduced.residual_norm <= 2.0 * classical.residual_norm


def test_single_reduction_pcg_supports_complex_and_implicit_gradients():
    matrix = jnp.array([[4.0, 1.0j], [-1.0j, 3.0]])
    rhs = jnp.array([1.0 + 2.0j, -2.0 + 0.5j])
    solution = pcg(
        lambda x: matrix @ x,
        rhs,
        rtol=1.0e-6,
        max_steps=8,
        single_reduction=True,
    )
    assert solution.converged
    assert jnp.allclose(solution.x, jnp.linalg.solve(matrix, rhs), rtol=1.0e-5)

    def objective(scale):
        solved = pcg_linear_solve(
            lambda x: scale * x,
            jnp.array([1.0, -2.0]),
            max_steps=4,
            single_reduction=True,
        )
        return jnp.sum(solved.x**2)

    assert jnp.allclose(jax.grad(objective)(3.0), -10.0 / 27.0, rtol=1.0e-6)


def test_pcg_supports_integer_rhs_and_complex_hermitian_systems():
    integer = pcg(lambda x: 2.0 * x, jnp.array([2, 4]), max_steps=2)
    assert integer.converged
    assert jnp.issubdtype(integer.x.dtype, jnp.floating)
    assert jnp.allclose(integer.x, jnp.array([1.0, 2.0]))

    matrix = jnp.array([[4.0, 1.0j], [-1.0j, 3.0]])
    rhs = jnp.array([1.0 + 2.0j, -2.0 + 0.5j])
    tolerance = max(1.0e-11, 100.0 * jnp.finfo(matrix.real.dtype).eps)
    complex_solution = pcg(lambda x: matrix @ x, rhs, rtol=tolerance, max_steps=8)
    assert complex_solution.converged
    assert jnp.allclose(complex_solution.x, jnp.linalg.solve(matrix, rhs), rtol=tolerance)
    assert jnp.issubdtype(complex_solution.residual_history.dtype, jnp.floating)


def test_pcg_reports_zero_rhs_iteration_limit_curvature_and_nonfinite():
    zero = pcg(lambda x: x, jnp.zeros(2), max_steps=0)
    assert zero.converged
    assert int(zero.iterations) == 0

    warm_start = pcg(lambda x: 2.0 * x, jnp.array([2.0]), x0=jnp.array([1.0]))
    assert warm_start.converged
    assert int(warm_start.iterations) == 0

    limited = pcg(lambda x: jnp.array([[2.0, 1.0], [1.0, 2.0]]) @ x, jnp.ones(2), max_steps=0)
    assert int(limited.status) == MAX_ITERATIONS
    assert not limited.converged

    indefinite = pcg(lambda x: -x, jnp.ones(2), max_steps=2)
    assert int(indefinite.status) == NON_POSITIVE_CURVATURE

    nonfinite = pcg(lambda x: x * jnp.nan, jnp.ones(2), max_steps=2)
    assert int(nonfinite.status) == NONFINITE

    broken_preconditioner = pcg(
        lambda x: x,
        jnp.ones(2),
        precond=lambda residual: -residual,
        max_steps=2,
    )
    assert int(broken_preconditioner.status) == PRECONDITIONER_BREAKDOWN


def test_pcg_is_scale_invariant_and_jacobi_reduces_iterations():
    diagonal = jnp.logspace(0.0, 4.0, 32)
    rhs = jnp.ones_like(diagonal)
    tolerance = max(1.0e-10, 100.0 * jnp.finfo(diagonal.dtype).eps)
    scale = 1.0e-100 if jax.config.read("jax_enable_x64") else 1.0e-10
    plain = pcg(lambda x: diagonal * x, rhs, rtol=tolerance, max_steps=80)
    jacobi = pcg(
        lambda x: diagonal * x,
        rhs,
        precond=lambda residual: residual / diagonal,
        rtol=tolerance,
        max_steps=80,
    )
    scaled = pcg(
        lambda x: scale * diagonal * x,
        scale * rhs,
        precond=lambda residual: residual / (scale * diagonal),
        rtol=tolerance,
        max_steps=80,
    )
    assert jacobi.converged and scaled.converged
    assert int(jacobi.iterations) < int(plain.iterations)
    assert jnp.allclose(jacobi.x, scaled.x, rtol=tolerance)


@pytest.mark.parametrize("single_reduction", [False, True])
@pytest.mark.parametrize("decades", [0.0, 1.0])
def test_pcg_error_obeys_the_chebyshev_bound(single_reduction, decades):
    """``|e_k|_A <= 2 ((sqrt(kappa) - 1) / (sqrt(kappa) + 1))^k |e_0|_A`` (Shewchuk 1994, Eq. 52).

    ``A = S L S`` with ``L`` the 1D Dirichlet Laplacian and ``M = S^2``, so ``kappa`` is that of
    ``L``, whose eigenvalues are ``4 sin^2(j pi / (2 (n + 1)))``. Since ``r = A e``, the stopping
    norm ``sqrt(r^T A^-1 r)`` makes the residual history the A-norm of the error.
    """
    n, steps = 32, 20
    scale = jnp.logspace(0.0, decades, n)
    laplacian = 2.0 * jnp.eye(n) - jnp.eye(n, k=1) - jnp.eye(n, k=-1)
    matrix = scale[:, None] * laplacian * scale
    inverse = jnp.linalg.inv(laplacian) / scale[:, None] / scale
    rhs = scale * jax.random.normal(jax.random.key(0), (n,))
    solution = pcg(
        lambda v: matrix @ v,
        rhs,
        precond=lambda r: r / scale**2,
        norm=lambda r: jnp.sqrt(r @ inverse @ r),
        rtol=0.0,
        max_steps=steps,
        single_reduction=single_reduction,
    )
    errors = solution.residual_history
    root = 1.0 / jnp.tan(jnp.pi / (2 * (n + 1)))  # sqrt(kappa)
    ratio = errors / (2.0 * ((root - 1) / (root + 1)) ** jnp.arange(steps + 1) * errors[0])
    error = solution.x - inverse @ rhs
    tolerance = float(jnp.finfo(rhs.dtype).eps) ** 0.5
    assert jnp.isclose(errors[-1], jnp.sqrt(error @ matrix @ error), rtol=tolerance)
    assert jnp.all(jnp.diff(errors) < 0) and jnp.all(ratio <= 1.0)


def test_pcg_validates_inputs_and_status_names():
    with pytest.raises(ValueError, match="max_steps"):
        pcg(lambda x: x, jnp.ones(1), max_steps=-1)
    with pytest.raises(ValueError, match="tolerances"):
        pcg(lambda x: x, jnp.ones(1), rtol=-1.0)
    with pytest.raises(ValueError, match="array leaf"):
        pcg(lambda x: x, {})
    with pytest.raises(ValueError, match="pytree structure"):
        pcg(lambda x: x, {"x": jnp.ones(1)}, x0=jnp.ones(1))
    with pytest.raises(ValueError, match="Unknown PCG status"):
        status_name(99)


def test_pcg_works_as_implicit_linear_solve_backend():
    rhs = jnp.array([1.0, -2.0])

    def objective(scale):
        def matvec(x):
            return scale * x

        def solver(operator, value):
            return pcg(operator, value, rtol=1.0e-13, max_steps=4).x

        return jnp.sum(linear_solve(matvec, rhs, solver) ** 2)

    scale = 3.0
    expected = -2.0 * jnp.sum(rhs**2) / scale**3
    assert jnp.allclose(jax.grad(objective)(scale), expected, rtol=1.0e-6)


def test_pcg_linear_solve_retains_diagnostics_and_uses_implicit_gradient():
    rhs = jnp.array([1.0, -2.0])

    def solve_and_sum(scale):
        diagonal = jnp.array([scale, scale + 1.0])
        solution = pcg_linear_solve(
            lambda x: diagonal * x,
            rhs,
            precond=lambda residual: residual / diagonal,
            rtol=1.0e-12,
            max_steps=4,
            transpose_rtol=1.0e-13,
            transpose_max_steps=6,
        )
        return jnp.sum(solution.x**2), solution

    objective, solution = solve_and_sum(3.0)
    expected_solution = rhs / jnp.array([3.0, 4.0])
    assert solution.converged
    assert int(solution.iterations) == 1
    assert solution.residual_history.shape == (5,)
    assert jnp.allclose(solution.x, expected_solution)
    assert jnp.allclose(objective, jnp.sum(expected_solution**2))

    gradient = jax.grad(lambda scale: solve_and_sum(scale)[0])(3.0)
    expected_gradient = -2.0 * (rhs[0] ** 2 / 3.0**3 + rhs[1] ** 2 / 4.0**3)
    assert jnp.allclose(gradient, expected_gradient, rtol=1.0e-6)


@pytest.mark.parametrize("single_reduction", [False, True])
def test_pcg_zero_start_skips_initial_matvec(single_reduction):
    matrix = jnp.array([[5.0, 1.0], [1.0, 3.0]])
    rhs = jnp.array([2.0, -1.0])
    calls = []

    def matvec(x):
        calls.append(1)
        return matrix @ x

    def count(**kw):
        calls.clear()
        jax.make_jaxpr(lambda b: pcg(matvec, b, single_reduction=single_reduction, **kw).x)(rhs)
        return len(calls)

    # The explicit start costs exactly one extra traced operator.
    assert count(x0=jnp.zeros(2)) == count() + 1
    solution = pcg(matvec, rhs, rtol=1.0e-12, single_reduction=single_reduction)
    assert jnp.allclose(solution.x, jnp.linalg.solve(matrix, rhs))


def test_pcg_linear_solve_adjoint_carries_a_nonfinite_cotangent():
    # A NaN cotangent used to be absorbed by the zero-started adjoint solve: a silent zero gradient.
    matrix = jnp.diag(jnp.array([1.0, 2.0, 3.0]))

    def total(scale, cotangent_scale):
        x = pcg_linear_solve(lambda v: scale * matrix @ v, jnp.ones(3)).x
        return jnp.sum(x * cotangent_scale)

    assert jnp.isfinite(jax.grad(total)(1.0, 1.0))
    assert jnp.isnan(jax.grad(total)(1.0, jnp.nan))


def test_pcg_linear_solve_nan_on_failure_masks_inside_the_solve():
    # jax.jacfwd used to refuse a solution masked outside the solve by its diagnostics, which
    # custom_linear_solve batches under vmap even when no input is batched.
    matrix = jnp.array([[4.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 2.0]])
    rtol = 1e3 * float(jnp.finfo(jnp.result_type(float)).eps)

    def solve(p, max_steps=50, nan_on_failure=True):
        x = pcg_linear_solve(
            lambda v: p[0] * matrix @ v, p[1] * jnp.arange(1.0, 4.0), rtol=rtol,
            max_steps=max_steps, nan_on_failure=nan_on_failure,
        ).x
        return jnp.sum(x**2)

    p = jnp.array([1.5, 0.7])
    assert jnp.allclose(jax.jacfwd(solve)(p), jax.jacrev(solve)(p), rtol=rtol, atol=0.0)
    assert jnp.allclose(jax.hessian(solve)(p), jax.jacrev(jax.jacrev(solve))(p), rtol=rtol)
    # unconverged: NaN value and derivatives with the flag, the last iterate without it
    assert jnp.isnan(solve(p, 1)) and jnp.isnan(jax.jacfwd(lambda q: solve(q, 1))(p)).all()
    assert jnp.isnan(jax.grad(lambda q: solve(q, 1))(p)).all()
    assert jnp.isfinite(solve(p, 1, False))
    assert jnp.isfinite(jax.grad(lambda q: solve(q, 1, False))(p)).all()


def test_pcg_linear_solve_start_carries_no_tangent():
    # A tangent on x0 alone reached custom_linear_solve's JVP rule as a symbolic-zero right side.
    matrix = jnp.diag(jnp.array([1.0, 2.0, 3.0]))
    _, tangent = jax.jvp(
        lambda t: pcg_linear_solve(lambda v: matrix @ v, jnp.ones(3), x0=t * jnp.ones(3)).x,
        (1.0,), (1.0,),
    )
    assert float(jnp.abs(tangent).max()) == 0.0


def test_pcg_linear_solve_supports_jacfwd_vmap_and_hessian():
    """Issue 259 check for jacfwd, vmap(jacfwd) and hessian with diagnostics."""
    a0 = jnp.array([[4.0, 1.0, 0.0], [1.0, 3.0, 0.5], [0.0, 0.5, 2.0]])
    b0 = jnp.array([1.0, -2.0, 3.0])
    theta = jnp.array([1.2, 0.5, 0.8])
    floor = 16 * float(jnp.finfo(a0.dtype).eps)
    tight = {"rtol": max(1.0e-10, floor), "atol": max(1.0e-12, floor)}
    loose = {"rtol": max(1.0e-9, floor), "atol": max(1.0e-11, floor)}

    def vec_both(t):
        sol = pcg_linear_solve(
            lambda x: (a0 + jnp.diag(t)) @ x, b0 * t[0], rtol=1.0e-12, max_steps=16
        )
        return sol.x

    def vec_const_rhs(t):
        sol = pcg_linear_solve(
            lambda x: (a0 + jnp.diag(t)) @ x, b0, rtol=1.0e-12, max_steps=16
        )
        return sol.x

    for fn, ref in (
        (vec_both, lambda t: jnp.linalg.solve(a0 + jnp.diag(t), b0 * t[0])),
        (vec_const_rhs, lambda t: jnp.linalg.solve(a0 + jnp.diag(t), b0)),
    ):
        assert jnp.allclose(jax.jacfwd(fn)(theta), jax.jacfwd(ref)(theta), **tight)
        batch = jnp.stack([theta, 1.3 * theta])
        assert jnp.allclose(
            jax.vmap(jax.jacfwd(fn))(batch),
            jax.vmap(jax.jacfwd(ref))(batch),
            **tight,
        )
        assert jnp.allclose(
            jax.hessian(lambda t, f=fn: jnp.sum(f(t) ** 2))(theta),
            jax.hessian(lambda t, r=ref: jnp.sum(r(t) ** 2))(theta),
            **loose,
        )


@pytest.mark.parametrize("single_reduction", [False, True])
@pytest.mark.parametrize("scale", [1e-16, 1e-3])
def test_zero_rhs_with_nonzero_start_returns_zero_converged(single_reduction, scale):
    """Issue 173: ``b = 0`` with a nonzero ``x0`` has the solution 0; the tolerance
    ``rtol ||b||`` is 0, so before this change 200 steps ended unconverged (50 x 50 SPD
    tridiagonal, ``rtol=1e-12``)."""
    n = 50
    A = 2 * jnp.eye(n) - jnp.eye(n, k=1) - jnp.eye(n, k=-1)
    r = pcg(lambda v: A @ v, jnp.zeros(n), x0=scale * jnp.ones(n), rtol=1e-12, max_steps=200,
            single_reduction=single_reduction)  # fmt: skip
    assert bool(r.converged) and int(r.iterations) == 0
    assert float(jnp.abs(r.x).max()) == 0.0


def _tolerance(dtype):
    return float(1.0e3 * jnp.finfo(dtype).eps)


@pytest.mark.parametrize("single_reduction", [False, True])
def test_explicit_euclidean_inner_product_reproduces_the_default_bitwise(single_reduction):
    diagonal = jnp.logspace(0.0, 3.0, 48)
    rhs = jnp.linspace(-1.0, 2.0, diagonal.size)
    kwargs = {"precond": lambda r: r / jnp.sqrt(diagonal), "rtol": 1.0e-6, "max_steps": 80,
              "single_reduction": single_reduction}  # fmt: skip
    default = pcg(lambda x: diagonal * x, rhs, **kwargs)
    explicit = pcg(lambda x: diagonal * x, rhs, inner_product=jnp.vdot, **kwargs)
    for left, right in zip(default, explicit, strict=True):
        assert jnp.array_equal(left, right)


def _weighted_cg(matrix, rhs, weights, inverse_diagonal, norm, rtol, max_steps):
    """Textbook PCG in the inner product sum(w u v), one statement per line of the algorithm."""
    dot = lambda u, v: jnp.sum(weights * u * v)  # noqa: E731
    x, residual = jnp.zeros_like(rhs), rhs
    z = inverse_diagonal * residual
    direction, rho, history = z, dot(residual, z), [norm(residual)]
    while history[-1] > rtol * norm(rhs) and len(history) <= max_steps:
        applied = matrix @ direction
        alpha = rho / dot(direction, applied)
        x, residual = x + alpha * direction, residual - alpha * applied
        z = inverse_diagonal * residual
        rho, previous = dot(residual, z), rho
        direction = z + rho / previous * direction
        history.append(norm(residual))
    return x, len(history) - 1, jnp.stack(history)


@pytest.mark.parametrize("single_reduction", [False, True])
@pytest.mark.parametrize("stopping", ["weighted", "inverse_weighted"])
def test_weighted_inner_product_matches_hand_written_weighted_cg(single_reduction, stopping):
    # A = W^-1 K is self-adjoint in <u, v>_W = u^T W v but not in the Euclidean product.
    n = 40
    key_k, key_w = jax.random.split(jax.random.PRNGKey(3))
    k = 1.0 + jax.random.uniform(key_k, (n + 1,))
    stiffness = jnp.diag(k[:-1] + k[1:]) - jnp.diag(k[1:-1], 1) - jnp.diag(k[1:-1], -1)
    weights = 1.0 + 3.0 * jax.random.uniform(key_w, (n,))
    matrix = stiffness / weights[:, None]
    inverse_diagonal = 1.0 / jnp.diag(matrix)
    rhs = jnp.sin(jnp.arange(n, dtype=matrix.dtype))
    inner = lambda u, v: jnp.sum(weights * u * v)  # noqa: E731
    norm = None if stopping == "weighted" else (lambda r: jnp.sqrt(jnp.sum(r * r / weights)))
    rtol = max(1.0e-10, _tolerance(matrix.dtype))
    x, iterations, history = _weighted_cg(matrix, rhs, weights, inverse_diagonal,
                                          norm or (lambda r: jnp.sqrt(inner(r, r))), rtol, 200)
    solution = pcg(lambda v: matrix @ v, rhs, precond=lambda r: inverse_diagonal * r, rtol=rtol,
                   max_steps=200, inner_product=inner, norm=norm, single_reduction=single_reduction)
    assert solution.converged
    assert int(solution.iterations) == iterations
    scale = _tolerance(matrix.dtype) * float(history[0])
    assert jnp.allclose(solution.residual_history[: iterations + 1], history, rtol=1e-3, atol=scale)
    assert jnp.allclose(solution.x, x, rtol=float(jnp.sqrt(jnp.finfo(matrix.dtype).eps)))
    euclidean = pcg(lambda v: matrix @ v, rhs, precond=lambda r: inverse_diagonal * r, rtol=rtol,
                    max_steps=200)
    assert int(euclidean.iterations) != iterations


def test_flexible_pcg_converges_with_a_varying_preconditioner():
    # The preconditioner is an inner CG solve to rtol 0.5: a different polynomial in A for
    # every residual. With the standard coefficient the outer directions lose A-conjugacy
    # and 300 steps do not converge; Polak-Ribiere converges in 14 (float32) to 32 (float64).
    m = 32
    rhs = jnp.sin(0.7 * jnp.arange(m * m)) + 0.1

    def laplacian(v):  # five-point Dirichlet Laplacian on an m x m grid
        u = jnp.pad(v.reshape(m, m), 1)
        return (4 * u[1:-1, 1:-1] - u[:-2, 1:-1] - u[2:, 1:-1] - u[1:-1, :-2] - u[1:-1, 2:]).ravel()

    kwargs = {"precond": lambda r: pcg(laplacian, r, rtol=0.5, max_steps=200).x,
              "rtol": max(1.0e-10, _tolerance(rhs.dtype)), "max_steps": 100}  # fmt: skip
    standard = pcg(laplacian, rhs, **kwargs)
    flexible = pcg(laplacian, rhs, flexible=True, **kwargs)
    assert flexible.converged and int(standard.status) == MAX_ITERATIONS
    assert jnp.linalg.norm(laplacian(flexible.x) - rhs) <= 2 * kwargs["rtol"] * jnp.linalg.norm(rhs)
    with pytest.raises(ValueError, match="flexible"):
        pcg(laplacian, rhs, flexible=True, single_reduction=True)


@pytest.mark.parametrize("symmetric", [False, True])
def test_pcg_linear_solve_differentiates_with_inner_product_norm_and_flexible(symmetric):
    # Padded entries, as in a field stored with a ragged owner slab: the operator, the
    # preconditioner and the masked inner product all ignore them.
    n, pad = 12, 4
    mask = jnp.arange(n + pad) < n
    k = 1.0 + jnp.linspace(0.0, 1.0, n + 1)
    stiffness = jnp.diag(k[:-1] + k[1:]) - jnp.diag(k[1:-1], 1) - jnp.diag(k[1:-1], -1)
    rhs = jnp.cos(jnp.arange(n, dtype=k.dtype))
    rtol = max(1.0e-12, _tolerance(k.dtype))

    def padded(scale, b):
        matrix = jnp.zeros((n + pad, n + pad), k.dtype)
        matrix = matrix.at[:n, :n].set(stiffness + scale * jnp.eye(n))
        diagonal = jnp.where(mask, jnp.diag(matrix), 1.0)
        solution = pcg_linear_solve(
            lambda v: matrix @ v, jnp.zeros(n + pad, k.dtype).at[:n].set(b),
            precond=lambda r: jnp.where(mask, r / diagonal, 0.0), rtol=rtol, max_steps=60,
            inner_product=lambda u, v: jnp.sum(jnp.where(mask, u * v, 0.0)),
            norm=lambda r: jnp.sqrt(jnp.sum(jnp.where(mask, r * r / diagonal, 0.0))),
            flexible=True, symmetric=symmetric)
        return solution.x[:n]

    def dense(scale, b):
        return jnp.linalg.solve(stiffness + scale * jnp.eye(n), b)

    loss = lambda solve: lambda s, b: jnp.sum(jnp.sin(solve(s, b)))  # noqa: E731
    tol = 1e3 * rtol
    for got, want in zip(jax.grad(loss(padded), argnums=(0, 1))(0.5, rhs),
                         jax.grad(loss(dense), argnums=(0, 1))(0.5, rhs), strict=True):
        assert jnp.allclose(got, want, rtol=tol, atol=tol)
    tangent = jax.jvp(lambda s: padded(s, rhs), (0.5,), (1.0,))[1]
    assert jnp.allclose(tangent, jax.jvp(lambda s: dense(s, rhs), (0.5,), (1.0,))[1], rtol=tol,
                        atol=tol)


def test_pcg_inside_shard_map_needs_axis_inner_product():
    import numpy as np
    from jax.sharding import Mesh
    from jax.sharding import PartitionSpec as P

    from solvax import axis_inner_product
    from solvax.parallel import _CHECK_KEYWORD, _shard_map

    mesh = Mesh(np.array(jax.devices()[:2]), ("m",))
    n = 32
    diagonal = 2.5 + jnp.linspace(0.0, 4.0, n) ** 2  # different spectra on the two shards
    rhs = jnp.sin(1.0 + jnp.arange(n, dtype=diagonal.dtype))
    periodic = diagonal * jnp.eye(n) - jnp.roll(jnp.eye(n), 1, 1) - jnp.roll(jnp.eye(n), -1, 1)
    exact = jnp.linalg.solve(periodic, rhs)

    def solve(inner_product):
        def local(d, b):
            def matvec(x):  # periodic three-point stencil; both halo values are the other shard's
                other = jax.lax.ppermute(jnp.stack([x[0], x[-1]]), "m", [(0, 1), (1, 0)])
                left = jnp.concatenate([other[1:], x[:-1]])
                return d * x - left - jnp.concatenate([x[1:], other[:1]])

            # rtol = 0: both shards run every step, so local products cannot desynchronise them.
            return pcg(matvec, b, rtol=0.0, max_steps=n, inner_product=inner_product).x

        mapped = _shard_map(local, mesh=mesh, in_specs=(P("m"), P("m")), out_specs=P("m"),
                            **{_CHECK_KEYWORD: False})
        return jax.jit(mapped)(diagonal, rhs)

    error = lambda x: float(jnp.linalg.norm(x - exact) / jnp.linalg.norm(exact))  # noqa: E731
    assert error(solve(axis_inner_product("m"))) < 1e2 * _tolerance(diagonal.dtype)
    assert error(solve(None)) > 1e-2
