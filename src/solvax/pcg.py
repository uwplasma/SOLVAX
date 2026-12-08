"""Matrix-free preconditioned conjugate gradients on JAX pytrees."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from jax import lax

PyTree = Any
MatVec = Callable[[PyTree], PyTree]
InnerProduct = Callable[[PyTree, PyTree], jax.Array]
RUNNING = 0
CONVERGED = 1
MAX_ITERATIONS = 2
NON_POSITIVE_CURVATURE = 3
NONFINITE = 4
PRECONDITIONER_BREAKDOWN = 5

STATUS_NAMES = {
    RUNNING: "running",
    CONVERGED: "converged",
    MAX_ITERATIONS: "max_iterations",
    NON_POSITIVE_CURVATURE: "non_positive_curvature",
    NONFINITE: "nonfinite",
    PRECONDITIONER_BREAKDOWN: "preconditioner_breakdown",
}


class PCGSolution(NamedTuple):
    """Result of :func:`pcg` with fixed-shape, JIT-safe diagnostics.

    Attributes:
        x: solution pytree with the structure and common dtype of ``b``.
        residual_norm: final recursively updated residual norm (real scalar; the
            2-norm unless ``norm`` is given).
        relative_residual_norm: ``residual_norm / max(||b||, tiny)``.
        iterations: number of PCG steps taken (``int32``).
        converged: ``status == CONVERGED``.
        status: ``int32`` termination code; see :data:`STATUS_NAMES` and
            :func:`status_name`.
        residual_history: residual norms of shape ``(max_steps + 1,)``, entry 0 the
            initial residual; entries after termination repeat the final norm.
    """

    x: PyTree
    residual_norm: jax.Array
    relative_residual_norm: jax.Array
    iterations: jax.Array
    converged: jax.Array
    status: jax.Array
    residual_history: jax.Array


class PCGDiagnostics(NamedTuple):
    """Fixed-shape PCG diagnostics carried through an implicit solve.

    Attributes:
        residual_norm: final residual 2-norm, as in :class:`PCGSolution`.
        relative_residual_norm: ``residual_norm / max(||b||, tiny)``.
        iterations: number of PCG steps taken (``int32``).
        converged: ``status == CONVERGED``.
        status: ``int32`` termination code; see :func:`status_name`.
        residual_history: residual norms of shape ``(max_steps + 1,)``.
    """

    residual_norm: jax.Array
    relative_residual_norm: jax.Array
    iterations: jax.Array
    converged: jax.Array
    status: jax.Array
    residual_history: jax.Array


def status_name(status: int | jax.Array) -> str:
    """Return the host-readable name for a materialized PCG status code.

    Args:
        status: integer status code, or a concrete array convertible by ``int``
            (not a tracer).

    Returns:
        The name from :data:`STATUS_NAMES`, e.g. ``"converged"``.

    Raises:
        ValueError: for an unknown code.
    """

    code = int(status)
    if code not in STATUS_NAMES:
        raise ValueError(f"Unknown PCG status code {code}")
    return STATUS_NAMES[code]


def _tree_add_scaled(left: PyTree, scale: jax.Array, right: PyTree) -> PyTree:
    return jax.tree.map(lambda x, y: x + scale * y, left, right)


def _tree_sub(left: PyTree, right: PyTree) -> PyTree:
    return jax.tree.map(lambda x, y: x - y, left, right)


def _pcg_matvec(matvec: MatVec, value: PyTree) -> PyTree:
    """Apply the operator under a stable profiler scope."""
    with jax.named_scope("solvax.pcg.matvec"):
        return matvec(value)


def _pcg_precondition(precond: MatVec, value: PyTree) -> PyTree:
    """Apply the preconditioner under a stable profiler scope."""
    with jax.named_scope("solvax.pcg.preconditioner"):
        return precond(value)


def _tree_dot(left: PyTree, right: PyTree) -> jax.Array:
    with jax.named_scope("solvax.pcg.inner_product_reduction"):
        products = jax.tree.leaves(
            jax.tree.map(lambda x, y: jnp.vdot(x, y), left, right)
        )
        return jnp.real(sum(products[1:], products[0]))


def _tree_norm(value: PyTree, dot: InnerProduct = _tree_dot) -> jax.Array:
    return jnp.sqrt(jnp.maximum(dot(value, value), 0.0))


def _tree_multi_dot(dot: InnerProduct, *pairs: tuple[PyTree, PyTree]) -> jax.Array:
    """Evaluate independent inner products in one XLA reduction stage."""

    with jax.named_scope("solvax.pcg.batched_inner_product_reductions"):
        return jnp.stack([dot(left, right) for left, right in pairs])


def _identity(value: PyTree) -> PyTree:
    return value


def _single_reduction_pcg(
    matvec: MatVec,
    b: PyTree,
    x0: PyTree,
    precond: MatVec,
    *,
    b_norm: jax.Array,
    tolerance: jax.Array,
    tiny: jax.Array,
    scalar_dtype: jnp.dtype,
    max_steps: int,
    zero_start: bool,
    dot: InnerProduct,
    norm: Callable[[PyTree], jax.Array] | None,
) -> PCGSolution:
    """PETSc-style PCG rearrangement with one reduction stage per step."""

    residual0 = b if zero_start else _tree_sub(b, _pcg_matvec(matvec, x0))
    z0 = _pcg_precondition(precond, residual0)
    applied0 = _pcg_matvec(matvec, z0)
    rho0, delta0, residual_squared0 = _tree_multi_dot(
        dot, (residual0, z0), (z0, applied0), (residual0, residual0)
    )
    residual_norm0 = jnp.sqrt(jnp.maximum(residual_squared0, 0.0))
    residual_norm0 = residual_norm0 if norm is None else norm(residual0)
    finite0 = jnp.isfinite(residual_norm0) & jnp.isfinite(rho0) & jnp.isfinite(delta0)
    status0 = jnp.where(
        ~finite0,
        NONFINITE,
        jnp.where(
            residual_norm0 <= tolerance,
            CONVERGED,
            jnp.where(
                rho0 <= 0.0,
                PRECONDITIONER_BREAKDOWN,
                jnp.where(delta0 > 0.0, RUNNING, NON_POSITIVE_CURVATURE),
            ),
        ),
    ).astype(jnp.int32)
    history0 = jnp.full((max_steps + 1,), residual_norm0, dtype=scalar_dtype)

    def cond_fun(state):
        return (state[0] < max_steps) & (state[-2] == RUNNING)

    def body_fun(state):
        count, x, residual, z, direction, applied, rho, curvature, _, _, history = state
        safe_curvature = jnp.where(curvature > 0.0, curvature, 1.0)
        alpha = jnp.where(curvature > 0.0, rho / safe_curvature, 0.0)
        x_next = _tree_add_scaled(x, alpha, direction)
        residual_next = _tree_add_scaled(residual, -alpha, applied)
        z_next = _pcg_precondition(precond, residual_next)
        applied_z = _pcg_matvec(matvec, z_next)
        rho_next, delta_next, residual_squared = _tree_multi_dot(
            dot,
            (residual_next, z_next),
            (z_next, applied_z),
            (residual_next, residual_next),
        )
        residual_norm = jnp.sqrt(jnp.maximum(residual_squared, 0.0))
        residual_norm = residual_norm if norm is None else norm(residual_next)
        safe_rho = jnp.where(rho > 0.0, rho, 1.0)
        beta = jnp.where(rho_next > 0.0, rho_next / safe_rho, 0.0)
        curvature_next = delta_next - beta**2 * curvature
        direction_next = _tree_add_scaled(z_next, beta, direction)
        applied_next = _tree_add_scaled(applied_z, beta, applied)
        finite = (
            jnp.isfinite(alpha)
            & jnp.isfinite(beta)
            & jnp.isfinite(curvature_next)
            & jnp.isfinite(residual_norm)
            & jnp.isfinite(rho_next)
        )
        status = jnp.where(
            ~finite,
            NONFINITE,
            jnp.where(
                residual_norm <= tolerance,
                CONVERGED,
                jnp.where(
                    rho_next <= 0.0,
                    PRECONDITIONER_BREAKDOWN,
                    jnp.where(curvature_next > 0.0, RUNNING, NON_POSITIVE_CURVATURE),
                ),
            ),
        ).astype(jnp.int32)
        history = history.at[count + 1].set(residual_norm)
        return (
            count + 1,
            x_next,
            residual_next,
            z_next,
            direction_next,
            applied_next,
            rho_next,
            curvature_next,
            residual_norm,
            status,
            history,
        )

    initial = (
        jnp.zeros_like(residual_norm0, jnp.int32),
        x0,
        residual0,
        z0,
        z0,
        applied0,
        rho0,
        delta0,
        residual_norm0,
        status0,
        history0,
    )
    iterations, x, _, _, _, _, _, _, residual_norm, status, history = lax.while_loop(
        cond_fun, body_fun, initial
    )
    status = jnp.where(status == RUNNING, MAX_ITERATIONS, status).astype(jnp.int32)
    history = jnp.where(jnp.arange(max_steps + 1) <= iterations, history, residual_norm)
    return PCGSolution(
        x=x,
        residual_norm=residual_norm,
        relative_residual_norm=residual_norm / jnp.maximum(b_norm, tiny),
        iterations=iterations,
        converged=status == CONVERGED,
        status=status,
        residual_history=history,
    )


def pcg(
    matvec: MatVec,
    b: PyTree,
    *,
    x0: PyTree | None = None,
    precond: MatVec | None = None,
    rtol: float = 1.0e-8,
    atol: float = 0.0,
    max_steps: int = 500,
    single_reduction: bool = False,
    inner_product: InnerProduct | None = None,
    norm: Callable[[PyTree], jax.Array] | None = None,
    flexible: bool = False,
) -> PCGSolution:
    """Solve a symmetric positive-definite pytree system with matrix-free PCG.

    ``matvec`` and ``precond`` operate on a pytree with the same structure as
    ``b``. Set ``single_reduction=True`` to batch the three independent inner
    products in an algebraically equivalent recurrence. The residual history
    always has shape ``(max_steps + 1,)``; entries
    after termination repeat the final norm, which keeps the result compatible
    with ``jit`` and ``vmap`` without dynamic allocation. A missing ``x0`` skips
    the initial matvec (the residual is ``b``); an explicit zero ``x0`` does not.
    A zero ``b`` returns ``x = 0``, converged after 0 iterations, whatever ``x0`` is.

    Args:
        matvec: symmetric (Hermitian) positive-definite operator on pytrees shaped
            like ``b``.
        b: right-hand-side pytree with at least one array leaf; leaves are cast to
            their common dtype (at least ``float32``).
        x0: optional initial guess with the structure of ``b``; ``None`` starts
            from zero without an initial matvec.
        precond: optional SPD preconditioner ``r -> M^{-1} r``; identity if
            ``None``.
        rtol: relative tolerance; stop when ``||r|| <= max(atol, rtol * ||b||)``.
        atol: absolute residual tolerance.
        max_steps: maximum number of iterations; also fixes the history length.
        single_reduction: use the one-reduction-per-step recurrence.
        inner_product: optional ``(left, right) -> scalar`` product used for every
            inner product, as in :func:`solvax.gmres`; ``matvec`` and ``precond``
            must be self-adjoint in it. Inside ``shard_map`` pass
            :func:`solvax.axis_inner_product`, otherwise every product is a
            partial sum over the local shard. Defaults to the Euclidean product.
        norm: optional ``r -> scalar`` used for ``||b||``, the stopping test and
            the reported residual norms; defaults to ``sqrt(inner_product(r, r))``.
        flexible: use the Polak-Ribiere coefficient
            ``max(0, <r_new - r, z_new>) / <r, z>`` instead of ``<r_new, z_new> / <r, z>``.
            It keeps PCG convergent when ``precond`` varies between iterations (an
            inexact inner solve, or one applied in lower precision) (Notay 2000).
            Not available with ``single_reduction``.

    Returns:
        :class:`PCGSolution`. ``status`` is ``MAX_ITERATIONS`` if still running
        after ``max_steps``, or ``NON_POSITIVE_CURVATURE``, ``NONFINITE`` or
        ``PRECONDITIONER_BREAKDOWN`` on breakdown.

    Raises:
        ValueError: for negative ``max_steps`` or tolerances, a ``b`` without
            leaves, an ``x0`` whose structure differs from ``b``, or ``flexible``
            with ``single_reduction``.
    """

    if max_steps < 0:
        raise ValueError("max_steps must be non-negative")
    if flexible and single_reduction:
        raise ValueError("flexible PCG needs the classical recurrence (single_reduction=False)")
    if rtol < 0.0 or atol < 0.0:
        raise ValueError("PCG tolerances must be non-negative")
    leaves = jax.tree.leaves(b)
    if not leaves:
        raise ValueError("PCG right-hand side must contain at least one array leaf")
    dtype = jnp.result_type(*[jnp.asarray(leaf).dtype for leaf in leaves], jnp.float32)
    scalar_dtype = jnp.real(jnp.zeros((), dtype=dtype)).dtype
    b = jax.tree.map(lambda leaf: jnp.asarray(leaf, dtype=dtype), b)
    zero_start = x0 is None
    if zero_start:
        x0 = jax.tree.map(jnp.zeros_like, b)
    else:
        if jax.tree.structure(x0) != jax.tree.structure(b):
            raise ValueError("x0 and b must have identical pytree structure")
        x0 = jax.tree.map(lambda leaf: jnp.asarray(leaf, dtype=dtype), x0)
    precond = _identity if precond is None else precond
    dot = _tree_dot if inner_product is None else lambda u, v: jnp.real(inner_product(u, v))
    measure = (lambda value: _tree_norm(value, dot)) if norm is None else norm

    b_norm = measure(b)
    if not zero_start:  # b = 0 has the solution 0, which rtol * ||b|| = 0 never reaches from x0
        x0 = jax.tree.map(lambda leaf: jnp.where(b_norm == 0, jnp.zeros_like(leaf), leaf), x0)
    tolerance = jnp.maximum(
        jnp.asarray(atol, scalar_dtype),
        jnp.asarray(rtol, scalar_dtype) * b_norm,
    )
    tiny = jnp.asarray(jnp.finfo(scalar_dtype).tiny, dtype=scalar_dtype)
    if single_reduction:
        return _single_reduction_pcg(
            matvec,
            b,
            x0,
            precond,
            b_norm=b_norm,
            tolerance=tolerance,
            tiny=tiny,
            scalar_dtype=scalar_dtype,
            max_steps=max_steps,
            zero_start=zero_start,
            dot=dot,
            norm=norm,
        )
    residual0 = b if zero_start else _tree_sub(b, _pcg_matvec(matvec, x0))
    residual_norm0 = measure(residual0)
    z0 = _pcg_precondition(precond, residual0)
    rho0 = dot(residual0, z0)
    finite0 = jnp.isfinite(residual_norm0) & jnp.isfinite(rho0)
    status0 = jnp.where(
        ~finite0,
        NONFINITE,
        jnp.where(
            residual_norm0 <= tolerance,
            CONVERGED,
            jnp.where(rho0 > 0.0, RUNNING, PRECONDITIONER_BREAKDOWN),
        ),
    ).astype(jnp.int32)
    history0 = jnp.full((max_steps + 1,), residual_norm0, dtype=scalar_dtype)

    def cond_fun(state):
        count, _, _, _, _, _, _, status, _ = state
        return (count < max_steps) & (status == RUNNING)

    def body_fun(state):
        count, x, residual, z, direction, rho, _, _, history = state
        applied = _pcg_matvec(matvec, direction)
        curvature = dot(direction, applied)
        curvature_finite = jnp.isfinite(curvature)
        curvature_ok = curvature > 0.0
        safe_curvature = jnp.where(curvature_ok, curvature, 1.0)
        alpha = jnp.where(curvature_ok, rho / safe_curvature, 0.0)
        x_next = _tree_add_scaled(x, alpha, direction)
        residual_next = _tree_add_scaled(residual, -alpha, applied)
        residual_norm = measure(residual_next)
        z_next = _pcg_precondition(precond, residual_next)
        rho_next = dot(residual_next, z_next)
        finite = (
            curvature_finite
            & jnp.isfinite(alpha)
            & jnp.isfinite(residual_norm)
            & jnp.isfinite(rho_next)
        )
        rho_ok = rho_next > 0.0
        safe_rho = jnp.where(rho > 0.0, rho, 1.0)
        numerator = rho_next
        if flexible:  # Polak-Ribiere
            numerator = jnp.maximum(dot(_tree_sub(residual_next, residual), z_next), 0.0)
        beta = jnp.where(rho_ok, numerator / safe_rho, 0.0)
        direction_next = _tree_add_scaled(z_next, beta, direction)
        status = jnp.where(
            ~finite,
            NONFINITE,
            jnp.where(
                ~curvature_ok,
                NON_POSITIVE_CURVATURE,
                jnp.where(
                    residual_norm <= tolerance,
                    CONVERGED,
                    jnp.where(rho_ok, RUNNING, PRECONDITIONER_BREAKDOWN),
                ),
            ),
        ).astype(jnp.int32)
        history = history.at[count + 1].set(residual_norm)
        return (
            count + 1,
            x_next,
            residual_next,
            z_next,
            direction_next,
            rho_next,
            residual_norm,
            status,
            history,
        )

    initial = (
        jnp.zeros_like(residual_norm0, jnp.int32),
        x0,
        residual0,
        z0,
        z0,
        rho0,
        residual_norm0,
        status0,
        history0,
    )
    iterations, x, _, _, _, _, residual_norm, status, history = lax.while_loop(
        cond_fun, body_fun, initial
    )
    status = jnp.where(status == RUNNING, MAX_ITERATIONS, status).astype(jnp.int32)
    history = jnp.where(
        jnp.arange(max_steps + 1) <= iterations,
        history,
        residual_norm,
    )
    relative = residual_norm / jnp.maximum(b_norm, tiny)
    return PCGSolution(
        x=x,
        residual_norm=residual_norm,
        relative_residual_norm=relative,
        iterations=iterations,
        converged=status == CONVERGED,
        status=status,
        residual_history=history,
    )


def _diagnostics(solution: PCGSolution) -> PCGDiagnostics:
    return PCGDiagnostics(*solution[1:])


def pcg_linear_solve(
    matvec: MatVec,
    b: PyTree,
    *,
    x0: PyTree | None = None,
    precond: MatVec | None = None,
    rtol: float = 1.0e-8,
    atol: float = 0.0,
    max_steps: int = 500,
    single_reduction: bool = False,
    inner_product: InnerProduct | None = None,
    norm: Callable[[PyTree], jax.Array] | None = None,
    flexible: bool = False,
    symmetric: bool = False,
    transpose_precond: MatVec | None = None,
    transpose_rtol: float | None = None,
    transpose_atol: float | None = None,
    transpose_max_steps: int | None = None,
    nan_on_failure: bool = False,
) -> PCGSolution:
    """Implicitly differentiable PCG with retained forward diagnostics.

    The primal and transpose solves use :func:`jax.lax.custom_linear_solve`, so
    derivatives do not trace through iteration-count branches. The operator is
    assumed Hermitian positive definite; the transpose preconditioner defaults
    to the primal preconditioner, while transpose tolerances may be controlled
    independently. A nonfinite right-hand side of the transpose solve (a NaN cotangent) returns NaN
    rather than the zero start, so it reaches the parameters instead of vanishing.

    Args:
        matvec: Hermitian positive-definite operator on pytrees shaped like ``b``.
        b: right-hand-side pytree.
        x0: optional initial guess of the primal solve (the transpose solve
            always starts from zero). It carries no derivative.
        precond: optional primal preconditioner.
        rtol: primal relative tolerance, as in :func:`pcg`.
        atol: primal absolute tolerance.
        max_steps: primal iteration limit.
        single_reduction: use the one-reduction recurrence in both solves.
        inner_product: inner product of both solves, as in :func:`pcg`.
        norm: stopping norm of both solves, as in :func:`pcg`.
        flexible: Polak-Ribiere coefficient in both solves, as in :func:`pcg`.
        symmetric: passed to :func:`jax.lax.custom_linear_solve`: the transpose
            solve applies ``matvec`` itself instead of its traced transpose.
        transpose_precond: preconditioner of the transpose solve; defaults to
            ``precond``.
        transpose_rtol: transpose-solve ``rtol``; defaults to ``rtol``.
        transpose_atol: transpose-solve ``atol``; defaults to ``atol``.
        transpose_max_steps: transpose-solve ``max_steps``; defaults to
            ``max_steps``.
        nan_on_failure: ``x`` is NaN where its solve did not converge, and so are its
            tangents and cotangents where theirs did not. The mask is applied inside the
            solves: one applied outside from the diagnostics batches ``x`` under
            ``jax.jacfwd``, since ``jax.lax.custom_linear_solve`` batches its auxiliary
            outputs under ``jax.vmap`` even when no input is batched.

    Returns:
        :class:`PCGSolution` of the primal solve; derivatives of ``x`` with respect
        to ``b`` and to values closed over by ``matvec`` are implicit.
    """

    common: dict[str, Any] = dict(
        single_reduction=single_reduction, inner_product=inner_product, norm=norm, flexible=flexible
    )
    adjoint_precond = precond if transpose_precond is None else transpose_precond
    adjoint_rtol = rtol if transpose_rtol is None else transpose_rtol
    adjoint_atol = atol if transpose_atol is None else transpose_atol
    adjoint_steps = max_steps if transpose_max_steps is None else transpose_max_steps
    # A tangent on the start alone would reach custom_linear_solve's JVP rule as a symbolic zero
    # right-hand side, which it cannot bind; the implicit derivative never reads the start.
    x0 = jax.lax.stop_gradient(x0)

    def masked(solution: PCGSolution, failed: jax.Array) -> PyTree:
        nan = jnp.where(failed, jnp.nan, 1.0)
        return jax.tree.map(lambda leaf: leaf * nan, solution.x)

    def solve(operator: MatVec, value: PyTree):
        solution = pcg(
            operator,
            value,
            x0=x0,
            precond=precond,
            rtol=rtol,
            atol=atol,
            max_steps=max_steps,
            **common,
        )
        x = masked(solution, ~solution.converged) if nan_on_failure else solution.x
        return x, _diagnostics(solution)

    def transpose_solve(operator: MatVec, value: PyTree):
        solution = pcg(
            operator,
            value,
            precond=adjoint_precond,
            rtol=adjoint_rtol,
            atol=adjoint_atol,
            max_steps=adjoint_steps,
            **common,
        )
        # A nonfinite cotangent must reach the leaves as NaN, not be absorbed as a zero gradient.
        failed = ~solution.converged if nan_on_failure else solution.status == NONFINITE
        return masked(solution, failed), _diagnostics(solution)

    x, diagnostics = jax.lax.custom_linear_solve(
        matvec,
        b,
        solve=solve,
        transpose_solve=transpose_solve,
        symmetric=symmetric,
        has_aux=True,
    )
    return PCGSolution(x, *diagnostics)


__all__ = [
    "PCGSolution",
    "PCGDiagnostics",
    "RUNNING",
    "CONVERGED",
    "MAX_ITERATIONS",
    "NON_POSITIVE_CURVATURE",
    "NONFINITE",
    "PRECONDITIONER_BREAKDOWN",
    "STATUS_NAMES",
    "pcg",
    "pcg_linear_solve",
    "status_name",
]
