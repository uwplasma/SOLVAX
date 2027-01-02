"""Eigenpairs: implicit reverse-mode differentiation of application-solved pairs, and a
targeted generalized eigensolver for Hermitian block-tridiagonal pencils."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.scipy.linalg import lu_factor, lu_solve

from solvax.direct import (
    block_thomas_factor,
    block_tridiag_matvec,
)

__all__ = [
    "EigenpairResult",
    "InverseIterationInfo",
    "eigenpair_reverse",
    "generalized_eigenpairs",
    "inverse_iteration",
]


PrimalSolver = Callable[
    [Any, Callable[[jax.Array], jax.Array], jax.Array],
    tuple[jax.Array, jax.Array],
]
LeftSolver = Callable[
    [Any, Callable[[jax.Array], jax.Array], jax.Array, complex],
    jax.Array,
]
TangentPreconditioner = Callable[
    [Any, complex, jax.Array, jax.Array],
    Callable[[jax.Array], jax.Array],
]
TransposeTangentSolver = Callable[
    [
        Any,
        complex,
        jax.Array,
        jax.Array,
        Callable[[jax.Array], jax.Array],
        jax.Array,
    ],
    jax.Array,
]


def eigenpair_reverse(
    theta: Any,
    build: Callable[[Any], Callable[[jax.Array], jax.Array]],
    v0: jax.Array,
    *,
    primal_solver: PrimalSolver,
    left_solver: LeftSolver,
    tangent_preconditioner: TangentPreconditioner | None = None,
    transpose_tangent_solver: TransposeTangentSolver | None = None,
    sensitivity_rtol: float = 1.0e-9,
    sensitivity_restart: int = 40,
    sensitivity_max_restarts: int = 20,
    condition_limit: float = 1.0e8,
) -> tuple[jax.Array, jax.Array]:
    """Differentiate an externally solved simple eigenpair in reverse mode.

    Applications retain control of the primal and adjoint eigensolvers.  SOLVAX
    differentiates their converged eigenpair implicitly, so no Krylov or
    timestepper iteration is recorded on the autodiff tape.

    ``primal_solver(theta, apply, v0)`` returns ``(lambda, right)`` and
    ``left_solver(theta, apply, v0, lambda)`` returns a matching left
    eigenvector.  The pair is normalized internally to ``leftᴴ right = 1``.
    Eigenvalue cotangents use ``leftᴴ (dA) right``.  Eigenvector cotangents use
    Nelson's bordered reduced resolvent and therefore require one transposed
    linear solve.

    ``condition_limit`` gates the eigenvalue condition number
    ``||left|| ||right|| / |left^H right|``, which is computed from the pair the
    application supplies. That is the only pair available, and it bounds what
    the gate can see: near an exceptional point the application's own solver
    loses accuracy first, and the degraded vectors it returns can make the
    condition number look acceptable. Measured on a perturbed Jordan block at a
    separation of ``1e-18``, the true condition number is ``5e8`` -- above the
    default limit -- while the gate saw ``4.5e7``, accepted, and the pipeline
    returned a derivative of ``0.955`` where the analytic value is ``0.5``. A
    condition number within an order of magnitude of the limit therefore
    deserves independent confirmation rather than trust.

    ``transpose_tangent_solver`` may replace generic GMRES with an
    application-specific solver.  ``tangent_preconditioner`` supplies an
    approximate inverse for the bordered operator; its linear transpose is
    used automatically in the pullback.

    A large ``||left|| ||right|| / |leftᴴ right|`` signals a nearly defective
    eigenvalue.  The function rejects that case because a single-eigenvector
    derivative is not trustworthy at an exceptional point.

    Args:
        theta: Differentiable parameter pytree.
        build: Maps ``theta`` to the linear operator ``v -> A(theta) v``.
        v0: Starting vector passed to both solvers; its size caps the GMRES restart.
        primal_solver: ``(theta, apply, v0) -> (lambda, right)``.
        left_solver: ``(theta, apply, v0, lambda) -> left`` eigenvector.
        tangent_preconditioner: Optional ``(theta, lambda, right, left) -> precond``
            for the bordered operator ``A - lambda I + right leftᴴ``; ``None`` means
            unpreconditioned GMRES.
        transpose_tangent_solver: Optional ``(theta, lambda, right, left, matvec,
            rhs) -> x`` replacing GMRES for the transposed bordered solve.
        sensitivity_rtol: Positive GMRES relative tolerance for the derivative solves.
        sensitivity_restart: GMRES restart length, capped at ``v0.size``.
        sensitivity_max_restarts: GMRES restart cycles; an unconverged solve yields NaN.
        condition_limit: Largest accepted eigenvalue condition number (must exceed one);
            larger values raise ``ValueError`` in the forward pass of the VJP.

    Returns:
        ``(lambda, right)`` exactly as ``primal_solver`` returned them, with a custom
        reverse-mode rule attached.
    """

    if sensitivity_rtol <= 0.0:
        raise ValueError("sensitivity_rtol must be positive")
    if sensitivity_restart < 1 or sensitivity_max_restarts < 1:
        raise ValueError("sensitivity iteration limits must be positive")
    if condition_limit <= 1.0:
        raise ValueError("condition_limit must exceed one")
    restart = min(int(v0.size), int(sensitivity_restart))

    def solve_pair(parameters):
        apply = build(parameters)
        value, right = primal_solver(parameters, apply, v0)
        value = jnp.asarray(value)
        right = jnp.asarray(right)
        left = jnp.asarray(
            left_solver(parameters, apply, v0, complex(value)),
        )
        overlap = jnp.vdot(left, right)
        overlap_abs = abs(complex(overlap))
        condition = float(
            jnp.linalg.norm(left) * jnp.linalg.norm(right) / max(overlap_abs, np.finfo(float).tiny)
        )
        if not np.isfinite(condition) or condition > condition_limit:
            raise ValueError(
                "eigenpair sensitivity is ill-conditioned: "
                f"condition number {condition:.3e} exceeds "
                f"{condition_limit:.3e}; differentiate an invariant subspace "
                "or smooth the branch selection"
            )
        return value, right, left / jnp.conj(overlap)

    @jax.custom_vjp
    def pair(parameters):
        apply = build(parameters)
        value, right = primal_solver(parameters, apply, v0)
        return jnp.asarray(value), jnp.asarray(right)

    def pair_fwd(parameters):
        value, right, left = solve_pair(parameters)
        return (value, right), (parameters, value, right, left)

    def pair_bwd(residual, cotangents):
        parameters, value, right, left = residual
        value_cotangent, vector_cotangent = cotangents
        apply = build(parameters)

        def bordered(vector):
            return apply(vector) - value * vector + right * jnp.vdot(left, vector)

        preconditioner = (
            None
            if tangent_preconditioner is None
            else tangent_preconditioner(parameters, complex(value), right, left)
        )
        if preconditioner is None:
            transpose_preconditioner = None
        else:
            transpose_action = jax.linear_transpose(
                preconditioner,
                jnp.zeros_like(v0),
            )

            def transpose_preconditioner(vector):
                return transpose_action(vector)[0]

        from solvax.implicit import linear_solve
        from solvax.krylov import gmres

        def gmres_solve(matvec, rhs, *, precond):
            solution = gmres(
                matvec,
                rhs,
                precond=precond,
                restart=restart,
                rtol=sensitivity_rtol,
                max_restarts=sensitivity_max_restarts,
            )
            return jax.tree.map(
                lambda leaf: jnp.where(
                    solution.converged,
                    leaf,
                    jnp.full_like(leaf, jnp.nan),
                ),
                solution.x,
            )

        def solve(matvec, rhs):
            return gmres_solve(matvec, rhs, precond=preconditioner)

        def transpose_solve(matvec, rhs):
            if transpose_tangent_solver is not None:
                return transpose_tangent_solver(
                    parameters,
                    complex(value),
                    right,
                    left,
                    matvec,
                    rhs,
                )
            return gmres_solve(
                matvec,
                rhs,
                precond=transpose_preconditioner,
            )

        def tangent_from_operator_image(image):
            value_tangent = jnp.vdot(left, image)
            vector_tangent = linear_solve(
                bordered,
                value_tangent * right - image,
                solve,
                transpose_solver=transpose_solve,
            )
            return value_tangent, vector_tangent

        _zero, image_pullback = jax.vjp(
            tangent_from_operator_image,
            jnp.zeros_like(right),
        )
        (image_cotangent,) = image_pullback((value_cotangent, vector_cotangent))
        _image, parameter_pullback = jax.vjp(
            lambda p: build(p)(right),
            parameters,
        )
        (parameter_cotangent,) = parameter_pullback(image_cotangent)
        return (parameter_cotangent,)

    pair.defvjp(pair_fwd, pair_bwd)
    return pair(theta)


class EigenpairResult(NamedTuple):
    """Result of :func:`generalized_eigenpairs`. Only ``values`` and ``vectors`` carry derivatives.

    Attributes:
        values: ``(count,)`` real eigenvalues nearest the target, ascending.
        vectors: ``(n_blocks, m, count)`` eigenvectors, ``G``-normalized
            (``y^H G y = 1``), each defined up to a phase.
        residuals: ``(count,)`` relative residuals
            ``||F y - lam G y|| / ((||F|| + |lam| ||G||) ||y||)``, with ``||.||`` the
            infinity norm (largest absolute row sum) of a band.
        orthogonality: ``max |Y^H G Y - I|``.
        iterations: sweeps performed after the first, each applying the shift-invert operator six
            times (fewer if ``n_blocks m`` is small).
        converged: ``max(residuals) <= tol``, ``hermitian_defect <= tol``, and either
            ``excluded_residual <= tol`` or the gap is resolved: the error bounds
            ``e = ||r||_{G^-1}`` of the excluded pair and of the farthest-erring selected one sum
            to at most ``gap / 2``. False if a residual is not finite.
        gap: ``|lam - target|`` of the nearest excluded Ritz value minus that of the
            farthest selected one. When ``converged`` it is known to within ``gap / 2``, but it
            only sees the subspace: an
            eigenvalue the iteration never captured is not counted. Zero means the selection
            may split a degenerate or tied set; ``inf`` if every Ritz value was selected.
        fallback: True if ``probe_residual`` is above ``max(tol, eps**0.75)`` (or not
            finite), at any size; the dense pivoted path then ran if
            ``n_blocks * m <= dense_limit``.
        excluded_residual: relative residual of the Ritz pair that sets ``gap`` (the nearest
            excluded one); zero if every Ritz value was selected. It may exceed ``tol`` when
            ``converged``, if that pair resolved the gap.
        probe_residual: backward error ``||b - A x|| / (||A|| ||x|| + ||b||)`` of the
            block-Thomas probe solve ``A x = b``, ``b = A p``, at the shift; above
            ``max(tol, eps**0.75)`` (or not finite) it sets ``fallback``.
        hermitian_defect: the larger over ``F`` and ``G`` of ``||A - A_h|| / ||A_h||``, with
            ``A_h`` the Hermitian band the solver uses (``diag`` made Hermitian, ``lower[k]`` set
            to ``upper[k-1]^H``); ``A - A_h`` counts ``diag`` and ``lower[1:]``, and only ``diag``
            when ``lower`` is None. Above ``tol`` ``converged`` is False: the pairs are those of
            the Hermitian part, not of the input.
    """

    values: jax.Array
    vectors: jax.Array
    residuals: jax.Array
    orthogonality: jax.Array
    iterations: jax.Array
    converged: jax.Array
    gap: jax.Array
    fallback: jax.Array
    excluded_residual: jax.Array
    probe_residual: jax.Array
    hermitian_defect: jax.Array


def _hermitian(band):
    """``(lower, diag, upper)`` with ``lower`` rebuilt as ``upper^H`` and ``diag`` Hermitian."""
    _, diag, upper = band
    upper = upper.at[-1].set(0)
    adjoint = lambda a: jnp.conj(jnp.swapaxes(a, -1, -2))  # noqa: E731
    return jnp.roll(adjoint(upper), 1, axis=0), (diag + adjoint(diag)) / 2, upper


def _defect(band):
    """``||band - _hermitian(band)|| / ||_hermitian(band)||`` over ``diag`` and ``lower[1:]``
    (``lower=None``: ``diag`` only)."""
    h = _hermitian(band)
    off = () if band[0] is None else (band[0].at[0].set(0) - h[0],)
    return _norm((band[1] - h[1], *off)) / _norm(h)


def _shift(F, G, sigma):
    return tuple(f - sigma * g for f, g in zip(F, G, strict=True))


def _norm(band):
    """Infinity norm: the largest absolute row sum of the band."""
    return sum(jnp.abs(a).sum(-1) for a in band).max()


def _dense(band):
    lower, diag, upper = band
    n, m = diag.shape[:2]
    i = jnp.arange(n)
    full = jnp.zeros((n, n, m, m), diag.dtype).at[i, i].set(diag)
    full = full.at[i[:-1], i[1:]].set(upper[:-1]).at[i[1:], i[:-1]].set(lower[1:])
    return jnp.swapaxes(full, 1, 2).reshape(n * m, n * m)


def _ritz(Fp, Gp):
    """Eigenpairs of the Hermitian pencil ``(Fp, Gp)`` with ``Gp`` positive semidefinite.

    ``Gp`` is the Gram matrix of a Krylov basis. A safeguard against a basis that has lost rank,
    where a Cholesky factor would be NaN: ``Gp = U s U^H`` and the directions with
    ``s <= sqrt(eps) max(s)`` are cut. They come back as zero vectors with ``theta = 0`` and rank
    last; if one were ever selected, its residual is NaN and ``converged`` is False.
    """
    herm = lambda a: (a + jnp.conj(a.T)) / 2  # noqa: E731
    s, U = jnp.linalg.eigh(herm(Gp))
    keep = s > jnp.sqrt(jnp.finfo(s.dtype).eps) * s.max()
    Q = U * jnp.where(keep, 1 / jnp.sqrt(jnp.where(keep, s, 1)), 0)
    theta, W = jnp.linalg.eigh(herm(jnp.conj(Q.T) @ Fp @ Q))
    return theta, Q @ W


def _thomas(factors, b):
    """Solve from :func:`block_thomas_factor` factors with two scans, so compile time does not
    grow with ``n_blocks``. ``b`` is ``(n_blocks, m)`` or ``(n_blocks, m, k)``.

    ``b`` rides in the scan carry: JAX before 0.10 cannot transpose a scan whose linear inputs
    are ``xs``, and the tangent rule of ``_attach`` applies this solve to a linear right-hand side.
    """
    lu, piv, lower, upper = factors
    read = lambda a, k: jax.lax.dynamic_index_in_dim(a, k, 0, keepdims=False)  # noqa: E731
    write = lambda a, v, k: jax.lax.dynamic_update_index_in_dim(a, v, k, 0)  # noqa: E731

    def sweep(step, band, carry, **kw):
        def body(carry, xs):
            v, buf = carry
            k, block, lu_k, piv_k = xs
            v = step(read(buf, k), block @ v, lambda r: lu_solve((lu_k, piv_k), r))
            return (v, write(buf, v, k)), None

        xs = (jnp.arange(b.shape[0]), band, lu, piv)
        return jax.lax.scan(body, (jnp.zeros_like(b[0]), carry), xs, **kw)[0][1]

    # z_k = Delta_k^{-1} (b_k - U_k z_{k+1}), then x_k = z_k - Delta_k^{-1} L_k x_{k-1};
    # the last U_k and the first L_k meet a zero carry.
    z = sweep(lambda r, c, solve: solve(r - c), upper, b, reverse=True)
    return sweep(lambda r, c, solve: r - solve(c), lower, z)


def _shifted_solver(band, dense_limit, tol=0.0):
    """``(solve, fallback, probe residual)`` for a Hermitian band: block Thomas, else dense LU.

    Block Thomas does not pivot across blocks, so it breaks down on an invertible matrix with a
    singular Schur complement such as ``[[0, 1], [1, 0]]``, and loses accuracy when a shift near
    an eigenvalue of a trailing block of the band makes a pivot small and the next ones large.
    A probe solve whose backward error ``||b - A x|| / (||A|| ||x|| + ||b||)`` is above
    ``max(tol, eps**0.75)``, or is not finite, selects the dense path, which is compiled in only
    if ``n_blocks * m <= dense_limit``: solves with backward error ``beta`` give the eigenpairs of
    a pencil perturbed by about ``beta``, and the iteration may stall near ``beta``, so a probe
    above ``tol`` predicts that ``tol`` may not be reached. The returned residual is computed
    from the bands and holds at any probe value. The probe is ``b = A p`` for a fixed ``p``.
    With ``b`` fixed instead, a shift near an eigenvalue
    gives a solution dominated by that eigenvector, whose backward error stays near ``eps``
    even when the factors are wrong by much more in the other directions.
    """
    n, m = band[1].shape[:2]
    size = n * m
    factors = block_thomas_factor(*band)
    thomas = lambda b: _thomas(factors, b)  # noqa: E731
    p = jnp.sin(1.0 + jnp.arange(size)).reshape(n, m).astype(band[1].dtype)
    probe = block_tridiag_matvec(*band, p)
    x = thomas(probe)
    residual = jnp.linalg.norm(probe - block_tridiag_matvec(*band, x)) / (
        _norm(band) * jnp.linalg.norm(x) + jnp.linalg.norm(probe)
    )
    ok = residual <= jnp.maximum(tol, jnp.finfo(band[1].dtype).eps ** 0.75)
    if size > dense_limit:
        return thomas, ~ok, residual
    lu = jax.lax.cond(
        ok,
        lambda: (jnp.zeros((size, size), band[1].dtype), jnp.zeros(size, jnp.int32)),
        lambda: lu_factor(_dense(band)),
    )
    dense = lambda b: lu_solve(lu, b.reshape(size, -1)).reshape(b.shape)  # noqa: E731
    return (lambda b: jax.lax.cond(ok, thomas, dense, b)), ~ok, residual


def _scale(values, nF, nG):
    return (nF + jnp.abs(values) * nG) / nG


def _cluster_tol(values, nF, nG):
    """Ritz values closer than this to a value are degenerate with it."""
    return jnp.sqrt(jnp.finfo(values.dtype).eps) * _scale(values, nF, nG)


_KRYLOV_BLOCKS = 6  # shift-invert applications per Rayleigh-Ritz step


def _gap_resolved(distance, error, count):
    """Error intervals of the excluded pair (``error[count]``) and the selected ones are disjoint
    with margin: their radii sum to at most half the gap of the sorted ``distance``."""
    return error[count] + error[:count].max() <= (distance[count] - distance[count - 1]) / 2


def _subspace_iteration(F, G, target, count, tol, max_iter, dense_limit, start=None):
    """Shift-invert subspace iteration; returns the result and each value's Ritz separation."""
    n, m = F[1].shape[:2]
    size = n * m
    dtype = jnp.result_type(F[1], G[1])
    real = jnp.zeros((), dtype).real.dtype
    nF, nG = _norm(F), _norm(G)
    target = jnp.real(target).astype(real)  # real spectrum: nearest z is nearest Re z
    # A shift on an eigenvalue makes the factorization singular, and one within delta of it
    # leaves a solve error of about eps / delta in the other directions: nudge by sqrt(eps).
    sigma = target + jnp.sqrt(jnp.finfo(real).eps) * (nF + jnp.abs(target) * nG) / nG
    solve, fallback, probe = _shifted_solver(_shift(F, G, sigma), dense_limit, tol)
    matvec = lambda A, X: block_tridiag_matvec(*A, X)  # noqa: E731
    width = min(2 * count + 8, size)
    keep = min(count + 1, width)  # the selected pairs and the nearest excluded one
    blocks = max(1, min(_KRYLOV_BLOCKS, size // width))  # Krylov blocks per sweep, V full rank
    adjoint = lambda a: jnp.conj(a.T)  # noqa: E731
    apply = lambda A, Z: matvec(A, Z.reshape(n, m, -1)).reshape(size, -1)  # noqa: E731
    invert = lambda Z: solve(Z.reshape(n, m, -1)).reshape(size, -1)  # noqa: E731
    g_factors = block_thomas_factor(*G)  # G is positive definite: no pivoting across blocks

    def sweep(Y):
        """Rayleigh-Ritz for ``S = (F - sigma G)^-1 G`` on the block Krylov space of ``Y``.

        ``S`` is ``G``-self-adjoint with real Ritz values ``mu``; the wanted pairs have the largest
        ``|mu|`` (``lam = sigma + 1 / mu``). Rayleigh-Ritz on ``F`` itself is indefinite near the
        target: a mixture of eigenvectors on both sides of it is a ghost pair with ``theta`` near
        the target and a large residual, which outranks, and then never leaves, the iteration.
        A ``Y`` as wide as the problem has no ghost pairs; ``F`` is used if it should round less.
        """
        basis, images = [jnp.linalg.qr(Y)[0]], []
        for j in range(blocks):
            images.append(invert(apply(G, basis[-1])))
            if j < blocks - 1:  # orthogonalize twice against the blocks so far
                Z = images[-1]
                for _ in range(2):
                    P = jnp.concatenate(basis, 1)
                    Z = Z - P @ (adjoint(P) @ Z)
                basis.append(jnp.linalg.qr(Z)[0])
        V, SV = jnp.concatenate(basis, 1), jnp.concatenate(images, 1)
        GV = apply(G, V)
        mu, C = _ritz(adjoint(GV) @ SV, adjoint(GV) @ V)
        order = jnp.argsort(-jnp.abs(mu))
        C = C[:, order[:width]]
        if width == size:
            # Estimated rounding of a wanted value: ``eps max|mu| / mu**2`` with ``S`` and
            # ``eps ||F|| / ||G||`` with ``F``. Take the smaller, and ``F`` if the solve failed.
            far = jnp.abs(mu[order[count - 1]])
            use_s = jnp.isfinite(mu).all() & (jnp.abs(mu[order[0]]) / far * nG <= nF * far)
            if size > dense_limit:
                use_s &= ~fallback
            C, SV = jax.lax.cond(  # without ``S``, its images do not start the next sweep either
                use_s,
                lambda: (C, SV),
                lambda: (_ritz(adjoint(V) @ apply(F, V), adjoint(GV) @ V)[1], V),
            )
        X, GX = V @ C, GV @ C
        FX = apply(F, X)
        theta = jnp.real(jnp.sum(jnp.conj(X) * FX, 0))  # Rayleigh quotients, X^H G X = I
        order = jnp.argsort(jnp.abs(theta - target))[:keep]
        R = FX[:, order] - GX[:, order] * theta[order]
        scale = (nF + jnp.abs(theta[order]) * nG) * jnp.linalg.norm(X[:, order], axis=0)
        # ``||r||_{G^-1}`` with ``x^H G x = 1`` bounds ``|theta - lam|`` for some eigenvalue lam.
        GiR = _thomas(g_factors, R.reshape(n, m, -1)).reshape(size, -1)
        error = jnp.sqrt(jnp.maximum(jnp.real(jnp.sum(jnp.conj(R) * GiR, 0)), 0))
        res = jnp.linalg.norm(R, axis=0) / scale
        return SV @ C, theta, order, res, X[:, order], error

    def done(theta, res, error):
        """Selected pairs at ``tol``; the excluded one at ``tol`` or resolving the gap."""
        if keep == count:
            return res.max() <= tol
        resolved = _gap_resolved(jnp.sort(jnp.abs(theta - target)), error, count)
        return (res[:count].max() <= tol) & ((res[count] <= tol) | resolved)

    Y = jax.random.normal(jax.random.PRNGKey(0), (size, width), dtype)
    if start is not None:  # warm start: the given columns first, the random block after them
        start = jnp.asarray(start, dtype).reshape(size, -1)
        Y = Y.at[:, : start.shape[1]].set(start)
    finite = lambda res: jnp.isfinite(res.max())  # noqa: E731
    running = lambda s: (s[0] < max_iter) & ~done(s[2], s[4], s[6]) & finite(s[4])  # noqa: E731
    iterations, _, theta, order, res, X, error = jax.lax.while_loop(
        running,
        lambda s: (s[0] + 1, *sweep(s[1])),
        (jnp.zeros((), jnp.int32), *sweep(Y)),
    )
    converged = done(theta, res, error) & finite(res)
    excluded = res[count] if keep > count else jnp.zeros((), real)
    perm = jnp.argsort(theta[order[:count]])  # ascending values among the selected
    sel, res = order[:count][perm], res[:count][perm]
    vectors, values = X[:, :count][:, perm].reshape(n, m, count), theta[sel]
    distance = jnp.sort(jnp.abs(theta - target))
    gap = distance[count] - distance[count - 1] if width > count else jnp.asarray(jnp.inf, real)
    gram = adjoint(X[:, :count][:, perm]) @ matvec(G, vectors).reshape(size, count)
    # Distance from each value to the nearest Ritz value outside its (degenerate) cluster.
    others = jnp.abs(values[:, None] - theta[None, :])
    others = jnp.where(others > _cluster_tol(values, nF, nG)[:, None], others, jnp.inf)
    result = EigenpairResult(
        values, vectors, res, jnp.abs(gram - jnp.eye(count)).max(), iterations,
        converged, gap, fallback, excluded, probe, jnp.zeros((), res.dtype),
    )  # fmt: skip
    return result, others.min(axis=1)


@partial(jax.custom_jvp, nondiff_argnums=(5,))
def _attach(F, G, values, vectors, sep, dense_limit):
    """Identity on ``(values, vectors)`` that carries the first-order derivative rule."""
    return values, vectors


def _first_order(F, G, dF, dG, values, vectors, sep, dense_limit):
    """Tangents ``(d values, d vectors)`` of ``_attach`` for the band tangents ``dF, dG``."""
    matvec = lambda A, X: block_tridiag_matvec(*A, X)  # noqa: E731
    inner = lambda a, b: jnp.einsum("kic,kic->c", jnp.conj(a), b)  # noqa: E731
    dGY = matvec(dG, vectors)
    dA = matvec(dF, vectors) - values * dGY
    dvalues = jnp.real(inner(vectors, dA))
    GY = matvec(G, vectors)
    nF, nG = _norm(F), _norm(G)
    scale = _scale(values, nF, nG)
    # ``cluster[j, i]``: eigenpair j is degenerate with i (itself included). ``sep`` is the
    # distance to the nearest Ritz value outside it, so the shifted solves are never singular.
    cluster = jnp.abs(values[:, None] - values[None, :]) <= _cluster_tol(values, nF, nG)[None, :]
    dot = lambda a, b: jnp.einsum("kij,ki->j", jnp.conj(a), b)  # noqa: E731

    def one(i):
        lam, c = values[i], cluster[:, i]
        solve = _shifted_solver(
            _shift(F, G, lam + jnp.minimum(sep[i], scale[i]) / 1e3), dense_limit
        )[0]
        Yc, GYc = vectors * c, GY * c
        project = lambda x: x - Yc @ dot(GYc, x)  # noqa: E731 - G-orthogonal to the cluster
        rhs = GYc @ dot(Yc, dA[..., i]) - dA[..., i]
        x = project(solve(rhs))
        for _ in range(3):  # shift is off by <= sep / 1e3: refine on the exact operator
            x = x + project(solve(rhs - (matvec(F, x) - lam * matvec(G, x))))
        # No rotation inside the cluster: its block of ``Y^H G dY`` is ``-Y^H dG Y / 2``.
        return x - 0.5 * Yc @ dot(vectors, dGY[..., i])

    return dvalues, jnp.stack([one(i) for i in range(values.size)], -1)


@_attach.defjvp
def _attach_jvp(dense_limit, primals, tangents):
    F, G, values, vectors, sep = primals
    dF, dG = tangents[:2]
    # Re-enter ``_attach`` so ``values`` and ``vectors`` are differentiable inside this rule too.
    values, vectors = _attach(F, G, values, vectors, sep, dense_limit)
    return (values, vectors), _first_order(F, G, dF, dG, values, vectors, sep, dense_limit)


@partial(jax.jit, static_argnames=("count", "dense_limit"))
def generalized_eigenpairs(
    F,
    G,
    target,
    count: int = 8,
    tol: float | None = None,
    max_iter: int = 100,
    dense_limit: int = 0,
    start=None,
) -> EigenpairResult:
    """The ``count`` eigenpairs of ``F y = lam G y`` nearest ``target`` (block-tridiagonal pencil).

    ``F`` and ``G`` are SOLVAX band triples ``(lower, diag, upper)`` of shape
    ``(n_blocks, m, m)``: real symmetric or complex Hermitian, with ``G`` positive definite.
    Both may depend on the parameters being differentiated. ``lower`` may be None (not
    provided). The solver uses the Hermitian band: ``lower[k] = upper[k-1]^H`` (the conjugate
    transpose, not the transpose) and ``diag`` replaced by its Hermitian part. What that changes
    in the input is returned as ``hermitian_defect``, and ``converged`` is False above ``tol``.

    The method is shift-invert subspace iteration over ``min(2 count + 8, n_blocks m)`` vectors,
    factoring ``F - sigma G`` with :func:`block_thomas_factor`. Each sweep applies the shift-invert
    operator ``S = (F - sigma G)^-1 G`` six times (a block Krylov space; fewer if it would exceed
    ``n_blocks m``) and extracts the pairs by Rayleigh-Ritz for ``S``, ranked by ``|mu|``, so that
    Ritz ghosts between eigenvalues on either side of ``target`` cannot be selected. If ``n_blocks m
    <= 2 count + 8`` the basis spans the whole space, and the pairs come from ``F`` and ``G``
    directly when that is estimated to round less, or when the shifted solve failed without a dense
    one. ``sigma`` is ``target`` moved by ``sqrt(eps) (||F|| + |target| ||G||) / ||G||``, so that a
    target equal to an eigenvalue does not give a singular factor. A probe solve checks every
    factorization (see ``_shifted_solver``); its backward error is ``probe_residual``, and
    ``fallback`` is True when it is above ``max(tol, eps**0.75)``. A dense pivoted LU then takes
    over, for the solve and for the derivative solves (whose probes use ``eps**0.75``), only if
    ``n_blocks * m <= dense_limit``, which is 0 by default: without it a breakdown in a larger
    problem gives large or non-finite residuals and ``converged=False``. Under ``vmap`` a ``cond``
    runs both branches, so a nonzero ``dense_limit`` pays for the dense factorization on every call
    there. ``count`` and ``dense_limit`` are static; everything else may be traced, so changing
    ``max_iter`` does not compile again.

    Derivatives are implicit, so the iteration is not differentiated, and are valid only when
    ``converged`` is True. They support ``jax.jvp``, ``jax.grad`` and ``jax.jacfwd/jacrev``.
    The second derivative of ``values`` is tested; that of ``vectors`` is not. ``target``,
    ``tol``, ``max_iter``, ``start`` and the diagnostics have zero derivative.

    * ``values``: ``d lam = Re y^H (dF - lam dG) y``. For a degenerate or clustered selected
      set the individual values are not differentiable but their sum is:
      ``d mean(values) = tr(Y^H (dF - Lam dG) Y) / count``, the trace of the perturbation
      projected on the cluster. This needs ``gap > 0``: if an excluded eigenvalue ties a
      selected one, the selection itself jumps.
    * ``vectors``: ``dy`` solves ``(F - lam G) dy = -(dF - lam dG) y + d lam G y`` with
      ``Re(y^H G dy) = -y^H dG y / 2`` and the phase condition ``Im(y^H G dy) = 0``, so only
      phase-invariant functions of ``vectors`` (``y y^H``, ``|y|``) are meaningful. The singular
      system is solved on the ``G``-orthogonal complement of ``y`` at the shift ``lam + sep/1e3``,
      ``sep`` being the distance to the nearest Ritz value outside the cluster of ``y``, followed
      by three refinement sweeps on the exact operator. Ritz values within
      ``sqrt(eps) (||F|| + |lam| ||G||) / ||G||`` of ``lam`` are degenerate with it; for such a
      cluster the tangent is the gauge-fixed subspace tangent, with no rotation inside the
      cluster (its block of ``Y^H G dY`` is ``-Y^H dG Y / 2``) and only the out-of-cluster
      components from the solve. It is finite, never NaN, in forward and reverse mode; only
      subspace-invariant functions of ``vectors`` (the projector) are meaningful there. Value and
      cluster-mean tangents are unaffected. Certify the selection with ``gap``.

    Float64 is the validated precision. ``tol`` is the stopping relative residual.

    Args:
        F: stiffness band triple.
        G: mass band triple, positive definite.
        target: number to search near. The eigenvalues are real, so those nearest a complex
            target are those nearest its real part, which is the value used (also for ``gap``).
        count: number of eigenpairs, at most ``n_blocks * m``.
        tol: relative residual to stop at; None (the default) means ``max(1e-10, 100 eps)``
            of the pencil's dtype (1e-10 in float64, 1.2e-5 in float32).
        max_iter: maximum sweeps (see ``iterations``); a non-integer value is rounded up.
        dense_limit: largest ``n_blocks * m`` for which the dense fallback is compiled; 0 (the
            default) compiles none.
        start: optional ``(n_blocks, m, k)`` warm start, ``k <= min(2 count + 8, n_blocks m)``,
            for example the ``vectors`` of a nearby pencil; it replaces the first ``k`` columns of
            the random starting block. None (the default) is the cold start. A non-finite
            entry makes every value NaN and ``converged`` False; a complex ``start`` on a real
            pencil raises ValueError.

    Returns:
        An :class:`EigenpairResult` with the selected values, ``G``-normalized vectors
        and convergence diagnostics.
    """
    defect = jax.lax.stop_gradient(jnp.maximum(_defect(F), _defect(G)))
    if tol is None:
        tol = max(1e-10, 100 * float(jnp.finfo(jnp.result_type(F[1], G[1])).eps))
    F, G = _hermitian(F), _hermitian(G)
    if not 1 <= count <= F[1].shape[0] * F[1].shape[1]:
        raise ValueError("count must lie in [1, n_blocks * m]")
    stop = lambda t: jax.tree_util.tree_map(jax.lax.stop_gradient, t)  # noqa: E731
    start = None if start is None else jnp.asarray(start)
    if start is not None and jnp.iscomplexobj(start) and not jnp.iscomplexobj(F[1]):
        raise ValueError("start is complex but the pencil is real")
    if start is not None and not (start.ndim == 3 and start.shape[:2] == F[1].shape[:2]):
        raise ValueError("start must have shape (n_blocks, m, k)")
    if start is not None and start.shape[2] > min(2 * count + 8, F[1].size // F[1].shape[2]):
        raise ValueError("start has more columns than the subspace, min(2 count + 8, n_blocks m)")
    start = None if start is None else stop(start)
    solved = _subspace_iteration(stop(F), stop(G), target, count, tol, max_iter, dense_limit, start)
    result, sep = stop(solved)
    values, vectors = _attach(F, G, result.values, result.vectors, sep, dense_limit)
    defect = defect.astype(result.residuals.dtype)
    return result._replace(
        values=values, vectors=vectors, hermitian_defect=defect,
        converged=result.converged & (defect <= tol),
    )  # fmt: skip


class InverseIterationInfo(NamedTuple):
    """Certificate of :func:`inverse_iteration`.

    Attributes:
        converged: traced boolean: ``residual <= tol``, the eigenvalue is finite and positive and
            every weight is positive.
        residual: ``||K^{-1} W v - mu v||_W / (|mu| ||v||_W)`` for the returned ``v`` and
            ``mu = 1 / lam``; ``|lam - lam_k| <= residual * lam`` for the nearest eigenvalue
            ``lam_k``.
        iterations: inverse-iteration steps taken.
    """

    converged: jax.Array
    residual: jax.Array
    iterations: jax.Array


def inverse_iteration(
    solve: Callable[[jax.Array], jax.Array],
    weight: jax.Array,
    v0: jax.Array,
    *,
    tol: float,
    max_steps: int,
) -> tuple[jax.Array, jax.Array, InverseIterationInfo]:
    """Smallest eigenpair of the symmetric-definite pencil ``K v = lam W v``, from ``K^{-1}``.

    ``W = diag(weight)`` with ``weight > 0`` (real arrays of any shape), ``K`` real symmetric
    positive definite and known only through ``solve = K^{-1}``, which may close over traced
    parameters.
    Iterates ``v <- K^{-1} W v`` from ``v0`` in a ``lax.while_loop`` until the residual of
    :class:`InverseIterationInfo` is at most ``tol`` or ``max_steps`` is reached: one solve per step
    plus two, about ``log(tol) / log(lam_1 / lam_2)`` steps. The residual certifies an eigenpair,
    not that it is the smallest: ``v0`` must have a ``W``-component along the lowest mode. ``v`` is
    ``W``-normalized, its sign arbitrary.

    Derivative contract: ``lam`` is the Rayleigh quotient ``v.Wv / (Wv.K^{-1}Wv)`` of the converged
    ``v`` held fixed. It is stationary there, so its first derivative in whatever ``solve`` and
    ``weight`` depend on is exact, differentiating through ``solve`` once and never the loop. Second
    derivatives of ``lam`` are not supported. The derivative of ``v`` is not supported: it is
    returned under ``stop_gradient`` (zero), so differentiate only functionals of ``lam``. If not
    converged, ``lam`` is NaN and so are its derivatives, provided ``solve`` carries a NaN
    cotangent (:func:`solvax.pcg_linear_solve` does).

    Args:
        solve: Action of ``K^{-1}`` on an array shaped like ``weight``.
        weight: Positive real diagonal of ``W``, any shape.
        v0: Starting vector, cast to the dtype of ``weight``.
        tol: Residual threshold that stops the loop. ``converged`` requires the
            residual at most ``tol``, a positive Rayleigh quotient of ``K^{-1}``
            and every entry of ``weight`` positive.
        max_steps: Maximum number of inverse-iteration steps.

    Returns:
        ``(lam, v, info)``: the eigenvalue estimate (NaN if not converged), the
        ``W``-normalized eigenvector (under ``stop_gradient``) and an
        :class:`InverseIterationInfo`.
    """
    fixed = lax.stop_gradient(weight)

    def norm(v):
        return jnp.sqrt(jnp.sum(fixed * v * v))

    def measure(w, v, u):
        wv = w * v
        mu = jnp.sum(wv * u) / jnp.sum(wv * v)
        return mu, jnp.sqrt(jnp.sum(w * (u - mu * v) ** 2) / jnp.sum(wv * v)) / jnp.abs(mu)

    def unfinished(carry):
        v, u, count = carry
        return (measure(fixed, v, u)[1] > tol) & (count < max_steps)

    def step(carry):
        u = carry[1]
        v = u / norm(u)
        return v, solve(fixed * v), carry[2] + 1

    v = jnp.asarray(v0, fixed.dtype)
    v = v / norm(v)
    v, _, count = lax.while_loop(unfinished, step, (v, solve(fixed * v), jnp.int32(0)))
    v = lax.stop_gradient(v)
    mu, residual = measure(weight, v, solve(weight * v))
    ok = (residual <= tol) & (mu > 0.0) & jnp.all(weight > 0.0)
    return (1.0 / mu) * jnp.where(ok, 1.0, jnp.nan), v, InverseIterationInfo(ok, residual, count)
