"""JAX-native acceleration for expensive contractive fixed-point maps."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from jax import lax
from jax.flatten_util import ravel_pytree

from solvax.krylov import KrylovSolution, gmres

PyTree = Any


class FixedPointSolution(NamedTuple):
    """Result of a fixed-point solve.

    Attributes:
        x: final iterate.
        residual_norm: residual norm at ``x``: ``norm(mapping(x) - x)``, or the
            caller's ``residual_norm(x)`` when one is supplied.
        iterations: number of fixed-point updates performed (``int32``).
        converged: ``residual_norm <= max(atol, rtol * max(norm(x0), 1))``.
        relaxation: final scalar relaxation factor (constant for
            :func:`fixed_point_iteration`, the last Aitken factor otherwise).
    """

    x: jax.Array
    residual_norm: jax.Array
    iterations: jax.Array
    converged: jax.Array
    relaxation: jax.Array


def aitken_relaxation(
    previous_residual: jax.Array,
    residual: jax.Array,
    previous_relaxation: jax.Array | float = 1.0,
    *,
    min_relaxation: float = 0.05,
    max_relaxation: float = 100.0,
) -> jax.Array:
    """Return one safeguarded vector Aitken relaxation update.

    Args:
        previous_residual: fixed-point residual ``G(x) - x`` of the previous iterate.
        residual: current residual; same shape as ``previous_residual``.
        previous_relaxation: relaxation factor used for the previous update.
        min_relaxation: lower clip of the returned factor; must be positive.
        max_relaxation: upper clip; must be at least ``min_relaxation``.

    Returns:
        Real scalar ``-omega * Re<r_prev, dr> / ||dr||^2`` with ``dr = r - r_prev``,
        clipped to ``[min_relaxation, max_relaxation]``; ``previous_relaxation``
        (clipped) is kept when ``||dr||^2 <= eps`` or the candidate is not finite.

    Raises:
        ValueError: for invalid bounds or mismatched residual shapes.
    """

    if min_relaxation <= 0.0 or max_relaxation < min_relaxation:
        raise ValueError("relaxation bounds must satisfy 0 < min <= max")
    previous_residual = jnp.asarray(previous_residual)
    residual = jnp.asarray(residual)
    if previous_residual.shape != residual.shape:
        raise ValueError("successive residuals must have identical shapes")
    real_dtype = jnp.real(residual).dtype
    omega = jnp.asarray(previous_relaxation, dtype=real_dtype)
    difference = residual - previous_residual
    denominator = jnp.vdot(difference, difference).real
    numerator = jnp.vdot(previous_residual, difference).real
    candidate = -omega * numerator / jnp.maximum(
        denominator, jnp.finfo(real_dtype).tiny
    )
    candidate = jnp.where(
        jnp.isfinite(candidate) & (denominator > jnp.finfo(real_dtype).eps),
        candidate,
        omega,
    )
    return jnp.clip(candidate, min_relaxation, max_relaxation)


def anderson_weights(
    residuals: jax.Array,
    *,
    regularization: float = 1.0e-8,
    condition_limit: float | None = None,
) -> jax.Array:
    """Return safeguarded affine weights for an Anderson residual history.

    The leading axis indexes history. Reuse the returned one-dimensional
    weights with ``tensordot`` to mix mapped histories whose trailing shapes
    differ, such as coupled fields and conservative flux state.

    Args:
        residuals: residual history of shape ``(m, ...)``, leading axis is history
            (oldest first); trailing axes are flattened.
        regularization: non-negative Tikhonov shift, relative to the mean Gram
            diagonal, added to the residual Gram matrix (plus ``eps``).
        condition_limit: if given (at least 1), Gram eigenvalues below
            ``lambda_max / condition_limit**2`` are discarded instead of solving the
            shifted system directly.

    Returns:
        Weights of shape ``(m,)`` in the residual dtype summing to one; falls back
        to selecting the newest entry when the solve is not finite or the weights
        sum to (nearly) zero.

    Raises:
        ValueError: for negative ``regularization``, ``condition_limit < 1`` or an
            empty history.
    """

    if regularization < 0.0:
        raise ValueError("regularization must be non-negative")
    if condition_limit is not None and condition_limit < 1.0:
        raise ValueError("condition_limit must be at least one")
    residuals = jnp.asarray(residuals)
    if residuals.ndim < 1 or residuals.shape[0] < 1:
        raise ValueError("Anderson history must contain at least one entry")

    history_size = residuals.shape[0]
    flat_residuals = residuals.reshape((history_size, -1))
    gram = jnp.conj(flat_residuals) @ flat_residuals.T
    real_dtype = jnp.real(residuals).dtype
    scale = jnp.maximum(
        jnp.trace(gram).real / history_size,
        jnp.asarray(jnp.finfo(real_dtype).tiny, dtype=real_dtype),
    )
    stabilization = (regularization + jnp.finfo(real_dtype).eps) * scale
    ones = jnp.ones((history_size,), dtype=residuals.dtype)
    if condition_limit is None:
        system = gram + stabilization * jnp.eye(
            history_size, dtype=residuals.dtype
        )
        weights = jnp.linalg.solve(system, ones)
    else:
        eigenvalues, eigenvectors = jnp.linalg.eigh(gram)
        threshold = jnp.maximum(
            eigenvalues[-1] / condition_limit**2,
            jnp.finfo(real_dtype).eps * scale,
        )
        inverse = jnp.where(
            eigenvalues >= threshold,
            1.0 / (eigenvalues + stabilization),
            0.0,
        )
        weights = eigenvectors @ (inverse * (jnp.conj(eigenvectors).T @ ones))
    denominator = jnp.sum(weights)
    fallback = jax.nn.one_hot(history_size - 1, history_size, dtype=residuals.dtype)
    valid = jnp.all(jnp.isfinite(weights)) & (
        jnp.abs(denominator) > jnp.finfo(real_dtype).tiny
    )
    return jnp.where(valid, weights / jnp.where(valid, denominator, 1.0), fallback)


def anderson_mixing(
    iterates: jax.Array,
    residuals: jax.Array,
    *,
    regularization: float = 1.0e-8,
    damping: float = 1.0,
    condition_limit: float | None = None,
) -> jax.Array:
    """Return a regularized Anderson update from a bounded fixed-point history.

    ``residuals[i]`` must equal ``mapping(iterates[i]) - iterates[i]``. The
    result is a residual-minimizing affine combination of the mapped points.
    Keeping map evaluation and stopping outside this primitive lets applications
    retain their own expensive subsystem solves and physical convergence gates.

    Args:
        iterates: iterate history of shape ``(m, ...)``, newest last.
        residuals: matching residual history, same shape as ``iterates``.
        regularization: passed to :func:`anderson_weights`.
        damping: in ``[0, 1]``; blends ``(1 - damping) * G(x_newest) + damping *
            accelerated``, so ``0`` returns the plain Picard update.
        condition_limit: passed to :func:`anderson_weights`.

    Returns:
        Next iterate with the trailing shape ``iterates.shape[1:]``.

    Raises:
        ValueError: if ``damping`` is outside ``[0, 1]`` or the histories differ in
            shape.
    """

    if not 0.0 <= damping <= 1.0:
        raise ValueError("damping must lie in [0, 1]")
    iterates = jnp.asarray(iterates)
    residuals = jnp.asarray(residuals)
    if iterates.shape != residuals.shape:
        raise ValueError("iterate and residual histories must have identical shapes")
    weights = anderson_weights(
        residuals,
        regularization=regularization,
        condition_limit=condition_limit,
    )
    mapped = iterates + residuals
    accelerated = jnp.tensordot(weights, mapped, axes=(0, 0))
    return (1.0 - damping) * mapped[-1] + damping * accelerated


def affine_fixed_point_gmres(
    mapping: Callable[[PyTree], PyTree],
    x0: PyTree,
    *,
    precond: Callable[[PyTree], PyTree] | None = None,
    transpose_precond: Callable[[PyTree], PyTree] | None = None,
    inner_product: Callable[[PyTree, PyTree], jax.Array] | None = None,
    restart: int = 30,
    rtol: float = 1.0e-8,
    atol: float = 0.0,
    max_restarts: int = 50,
    transpose_rtol: float | None = None,
    transpose_atol: float | None = None,
    transpose_max_restarts: int | None = None,
) -> KrylovSolution:
    """Solve an affine fixed-point map with implicit matrix-free FGMRES.

    For ``G(x) = L x + c``, this solves ``(I - L) delta = G(x0) - x0``
    and returns ``x0 + delta``. Each Krylov operator application evaluates
    ``mapping`` once; no explicit matrix or Jacobian is formed. The mapping
    must be affine over the trial space. Use :func:`root_solve` with a
    nonlinear primal solver for a genuinely nonlinear map.

    :func:`jax.lax.custom_linear_solve` differentiates the fixed point through
    one tangent or transposed FGMRES solve. The Krylov iterations are never
    recorded by reverse mode; the optional transpose controls set the adjoint
    preconditioner and accuracy independently of the primal.

    Args:
        mapping: affine map ``G`` on a pytree; must preserve the pytree structure.
        x0: initial pytree; also the linearization point of the correction solve.
        precond: optional (right/flexible) preconditioner passed to :func:`gmres`.
        transpose_precond: preconditioner of the adjoint solve; defaults to
            ``precond``.
        inner_product: optional inner product for GMRES and the residual norms;
            defaults to the sum of ``vdot`` over leaves.
        restart: GMRES restart length.
        rtol: relative tolerance on the fixed-point residual, scaled by the initial
            residual norm ``||G(x0) - x0||``.
        atol: absolute tolerance.
        max_restarts: maximum number of GMRES restart cycles.
        transpose_rtol: adjoint-solve ``rtol``; defaults to ``rtol``.
        transpose_atol: adjoint-solve ``atol``; defaults to ``atol``.
        transpose_max_restarts: adjoint-solve ``max_restarts``; defaults to
            ``max_restarts``.

    Returns:
        :class:`KrylovSolution` with ``x = x0 + delta``, ``residual_norm`` the
        re-evaluated ``||G(x) - x||``, the GMRES ``iterations``, ``converged`` true
        when ``residual_norm <= max(atol, rtol * ||G(x0) - x0||)``, and
        ``recycle=None``.

    Raises:
        ValueError: if ``mapping`` changes the pytree structure.
    """

    x0 = jax.tree.map(jnp.asarray, x0)
    mapped0 = mapping(x0)
    if jax.tree.structure(mapped0) != jax.tree.structure(x0):
        raise ValueError("mapping must preserve the fixed-point pytree structure")

    def tree_add(left, right):
        return jax.tree.map(lambda x, y: x + y, left, right)

    def tree_sub(left, right):
        return jax.tree.map(lambda x, y: x - y, left, right)

    residual0 = tree_sub(mapped0, x0)

    def operator(delta):
        mapped_trial = mapping(tree_add(x0, delta))
        return tree_sub(delta, tree_sub(mapped_trial, mapped0))

    # Older JAX passes symbolic zeros to the transpose solve when a result
    # leaf is unused. Pack the correction and iteration count into one leaf
    # so a partial cotangent arrives as an array with concrete zeros.
    flat_residual, unravel = ravel_pytree(residual0)
    solve_dtype = jnp.result_type(flat_residual.dtype, jnp.float32)
    zero_iteration = jnp.zeros((1,), solve_dtype)

    def unpack(value):
        return unravel(value[:-1].astype(flat_residual.dtype))

    def packed_operator(value):
        applied, _ = ravel_pytree(operator(unpack(value)))
        return jnp.concatenate((applied, value[-1:]))

    def solver(solve_precond, solve_rtol, solve_atol, solve_restarts, keep_iterations):
        def solve(linear_operator, rhs):
            def apply_correction(value):
                flat, _ = ravel_pytree(value)
                return unpack(linear_operator(jnp.concatenate((flat, zero_iteration))))

            solution = gmres(
                apply_correction,
                unpack(rhs),
                precond=solve_precond,
                inner_product=inner_product,
                restart=restart,
                rtol=solve_rtol,
                atol=solve_atol,
                max_restarts=solve_restarts,
            )
            flat, _ = ravel_pytree(solution.x)
            iterations = jnp.asarray(solution.iterations, solve_dtype)[None]
            return jnp.concatenate((flat, iterations if keep_iterations else zero_iteration))

        return solve

    adjoint_precond = precond if transpose_precond is None else transpose_precond
    adjoint_rtol = rtol if transpose_rtol is None else transpose_rtol
    adjoint_atol = atol if transpose_atol is None else transpose_atol
    adjoint_restarts = max_restarts if transpose_max_restarts is None else transpose_max_restarts

    packed_solution = jax.lax.custom_linear_solve(
        packed_operator,
        jnp.concatenate((flat_residual, zero_iteration)),
        solve=solver(precond, rtol, atol, max_restarts, True),
        transpose_solve=solver(
            adjoint_precond,
            adjoint_rtol,
            adjoint_atol,
            adjoint_restarts,
            False,
        ),
    )
    iterations = jax.lax.stop_gradient(packed_solution[-1].real).astype(jnp.int32)
    x = tree_add(x0, unpack(packed_solution))
    residual = tree_sub(mapping(x), x)
    if inner_product is None:
        products = jax.tree.leaves(jax.tree.map(jnp.vdot, residual, residual))
        squared_norm = sum(products[1:], products[0]).real
        initial_products = jax.tree.leaves(
            jax.tree.map(jnp.vdot, residual0, residual0)
        )
        initial_squared_norm = sum(initial_products[1:], initial_products[0]).real
    else:
        squared_norm = jnp.real(inner_product(residual, residual))
        initial_squared_norm = jnp.real(inner_product(residual0, residual0))
    residual_norm = jnp.sqrt(jnp.maximum(squared_norm, 0.0))
    initial_norm = jnp.sqrt(jnp.maximum(initial_squared_norm, 0.0))
    tolerance = jnp.maximum(atol, rtol * initial_norm)
    return KrylovSolution(
        x=x,
        residual_norm=residual_norm,
        iterations=iterations,
        converged=residual_norm <= tolerance,
        recycle=None,
    )


def fixed_point_iteration(
    mapping: Callable[[jax.Array], jax.Array],
    x0: jax.Array,
    *,
    residual_norm: Callable[[jax.Array], jax.Array] | None = None,
    relaxation: float = 1.0,
    rtol: float = 1.0e-8,
    atol: float = 0.0,
    max_steps: int = 100,
    fixed_steps: bool = False,
) -> FixedPointSolution:
    """Run a relaxed fixed-point iteration with an optional physical norm.

    This is the unaccelerated counterpart to :func:`aitken_fixed_point`. It
    owns the reusable loop and stopping state while allowing applications to
    supply a residual norm with their physical scaling or conservation gate.
    Set ``fixed_steps=True`` for differentiable unrolled algorithms that must
    execute the declared number of updates even after reaching tolerance.

    Args:
        mapping: Fixed-point map ``x -> G(x)``.
        x0: Initial array.
        residual_norm: Optional scalar callable evaluated on each iterate.
            Defaults to ``norm(mapping(x) - x)``.
        relaxation: Constant relaxation factor in
            ``x <- x + relaxation * (G(x) - x)``.
        rtol: Relative tolerance scaled by ``max(norm(x0), 1)``.
        atol: Absolute tolerance.
        max_steps: Maximum number of fixed-point updates.
        fixed_steps: Execute exactly ``max_steps`` updates when true.

    Returns:
        Final iterate, measured residual norm, iteration count, convergence
        flag, and the constant relaxation factor.
    """

    if max_steps < 0:
        raise ValueError("max_steps must be non-negative")
    if rtol < 0.0 or atol < 0.0:
        raise ValueError("rtol and atol must be non-negative")
    if relaxation <= 0.0:
        raise ValueError("relaxation must be positive")

    x0 = jnp.asarray(x0)
    real_dtype = jnp.real(x0).dtype
    omega = jnp.asarray(relaxation, dtype=real_dtype)
    tolerance = jnp.maximum(
        jnp.asarray(atol, dtype=real_dtype),
        jnp.asarray(rtol, dtype=real_dtype)
        * jnp.maximum(jnp.linalg.norm(x0), jnp.asarray(1.0, dtype=real_dtype)),
    )

    if fixed_steps:
        def update(_, x):
            mapped = mapping(x)
            return x + omega * (mapped - x)

        x = lax.fori_loop(0, max_steps, update, x0)
        final_norm = (
            jnp.linalg.norm(mapping(x) - x)
            if residual_norm is None
            else jnp.asarray(residual_norm(x), dtype=real_dtype)
        )
        return FixedPointSolution(
            x=x,
            residual_norm=final_norm,
            iterations=jnp.int32(max_steps),
            converged=final_norm <= tolerance,
            relaxation=omega,
        )

    def continue_iteration(iterations, norm):
        return (iterations < max_steps) & (norm > tolerance)

    if residual_norm is None:
        mapped0 = mapping(x0)
        norm0 = jnp.linalg.norm(mapped0 - x0)

        def condition(state):
            _, _, norm, iterations = state
            return continue_iteration(iterations, norm)

        def body(state):
            x, mapped, _, iterations = state
            next_x = x + omega * (mapped - x)
            next_mapped = mapping(next_x)
            next_norm = jnp.linalg.norm(next_mapped - next_x)
            return next_x, next_mapped, next_norm, iterations + 1

        initial = (x0, mapped0, norm0, jnp.int32(0))
        x, _, final_norm, iterations = lax.while_loop(condition, body, initial)
    else:
        norm0 = jnp.asarray(residual_norm(x0), dtype=real_dtype)

        def condition(state):
            _, norm, iterations = state
            return continue_iteration(iterations, norm)

        def body(state):
            x, _, iterations = state
            mapped = mapping(x)
            next_x = x + omega * (mapped - x)
            next_norm = jnp.asarray(residual_norm(next_x), dtype=real_dtype)
            return next_x, next_norm, iterations + 1

        initial = (x0, norm0, jnp.int32(0))
        x, final_norm, iterations = lax.while_loop(condition, body, initial)

    return FixedPointSolution(
        x=x,
        residual_norm=final_norm,
        iterations=iterations,
        converged=final_norm <= tolerance,
        relaxation=omega,
    )


def aitken_fixed_point(
    mapping: Callable[[jax.Array], jax.Array],
    x0: jax.Array,
    *,
    rtol: float = 1.0e-8,
    atol: float = 0.0,
    max_steps: int = 100,
    min_relaxation: float = 0.05,
    max_relaxation: float = 100.0,
) -> FixedPointSolution:
    """Solve ``mapping(x) = x`` with safeguarded vector Aitken acceleration.

    The scalar relaxation is updated from successive fixed-point residuals and
    clipped to a caller-declared interval. The implementation uses
    :func:`jax.lax.while_loop`, so it is compatible with ``jit`` and ``vmap``.
    For derivatives of a converged root, wrap this primal solver with
    :func:`solvax.root_solve` instead of differentiating through its stopping
    iterations.

    Args:
        mapping: fixed-point map ``x -> G(x)`` on an array.
        x0: initial array.
        rtol: relative tolerance scaled by ``max(norm(x0), 1)``.
        atol: absolute tolerance.
        max_steps: maximum number of updates; must be non-negative.
        min_relaxation: lower bound of the Aitken factor; must be positive.
        max_relaxation: upper bound of the Aitken factor.

    Returns:
        :class:`FixedPointSolution` with the final iterate, the re-evaluated
        residual norm ``norm(G(x) - x)``, the update count, the convergence flag and
        the last relaxation factor (the first update uses factor 1).

    Raises:
        ValueError: for negative ``max_steps`` or tolerances, or invalid bounds.
    """

    if max_steps < 0:
        raise ValueError("max_steps must be non-negative")
    if rtol < 0.0 or atol < 0.0:
        raise ValueError("rtol and atol must be non-negative")
    if min_relaxation <= 0.0 or max_relaxation < min_relaxation:
        raise ValueError("relaxation bounds must satisfy 0 < min <= max")

    x0 = jnp.asarray(x0)
    residual0 = mapping(x0) - x0
    norm0 = jnp.linalg.norm(residual0)
    real_dtype = jnp.real(x0).dtype
    scale = jnp.maximum(jnp.linalg.norm(x0), jnp.asarray(1.0, dtype=real_dtype))
    tolerance = jnp.maximum(
        jnp.asarray(atol, dtype=real_dtype),
        jnp.asarray(rtol, dtype=real_dtype) * scale,
    )
    omega0 = jnp.asarray(1.0, dtype=real_dtype)
    previous0 = jnp.zeros_like(residual0)

    def condition(state):
        _, _, _, _, residual_norm, iterations = state
        return (iterations < max_steps) & (residual_norm > tolerance)

    def body(state):
        x, residual, previous, omega, _, iterations = state
        candidate = aitken_relaxation(
            previous,
            residual,
            omega,
            min_relaxation=min_relaxation,
            max_relaxation=max_relaxation,
        )
        next_omega = jnp.where(iterations > 0, candidate, omega)
        next_x = x + next_omega * residual
        next_residual = mapping(next_x) - next_x
        next_norm = jnp.linalg.norm(next_residual)
        return next_x, next_residual, residual, next_omega, next_norm, iterations + 1

    initial = (x0, residual0, previous0, omega0, norm0, jnp.int32(0))
    x, _, _, omega, _, iterations = lax.while_loop(condition, body, initial)
    residual_norm = jnp.linalg.norm(mapping(x) - x)
    return FixedPointSolution(
        x=x,
        residual_norm=residual_norm,
        iterations=iterations,
        converged=residual_norm <= tolerance,
        relaxation=omega,
    )
