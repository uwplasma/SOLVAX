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
