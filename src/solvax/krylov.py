"""Flexible restarted GMRES and GCROT-style Krylov subspace recycling.

Right-preconditioned flexible GMRES (FGMRES) builds the Arnoldi relation

    A Z_m = V_{m+1} Hbar_m,      Z_m = [M_1^{-1} v_1, ..., M_m^{-1} v_m],

where ``V_{m+1}`` is orthonormal and ``Hbar_m`` is (m+1) x m upper
Hessenberg. Because the preconditioned vectors ``z_j`` are stored
explicitly, the preconditioner may change from step to step (flexible
mode); the correction is ``x += Z_m y`` with ``y`` minimizing
``|| beta e_1 - Hbar_m y ||``, solved incrementally with Givens rotations
so the residual norm is available at every inner step. Orthogonalization
uses classical Gram-Schmidt applied twice (CGS2), which reduces the
sequential inner-product latency of modified Gram-Schmidt on accelerators
while retaining O(eps) loss of orthogonality.

GCROT(m, k)-style recycling maintains an outer pair ``(C, U)`` with
``A U = C`` and ``C^H C = I``. Each outer iteration first minimizes over
the recycled space (``x += U C^H r``, ``r -= C C^H r``), then runs one
FGMRES(m) cycle on the deflated operator ``(I - C C^H) A``, giving

    (I - C C^H) A Z_m = V_{m+1} Hbar_m,     B_m = C^H A Z_m,

so the cycle correction is ``dx = Z_m y - U B_m y`` with
``A dx = V_{m+1} Hbar_m y`` orthogonal to ``C``. In this v0.1 the recycle
space is updated with *one* direction per cycle (the cycle's own optimal
correction ``(dx, A dx)``, normalized and inserted FIFO) rather than the
harmonic Ritz vectors of GCRO-DR. This is a deliberate simplification: it
keeps the update O(nk) and shape-static, and it retains the directions
that restarting would otherwise discard, but it deflates slowly-converging
eigenmodes only indirectly. Recycle pairs may be passed between solves in
a parameter continuation; on entry ``A U`` is recomputed and the pair is
re-orthonormalized (thin QR) so ``A U = C`` holds for the *current*
operator, as in Parks et al.

References
----------
- Y. Saad, *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM
  (2003), sections 6.3-6.5 and 9.4 (GMRES, restarting, FGMRES).
- R. B. Morgan, "GMRES with deflated restarting", SIAM J. Sci. Comput. 24,
  20 (2002), GMRES-DR.
- M. L. Parks, E. de Sturler, G. Mackey, D. D. Johnson & S. Maiti,
  "Recycling Krylov subspaces for sequences of linear systems", SIAM J.
  Sci. Comput. 28, 1651 (2006), GCRO-DR, recycling across a sequence.
- E. de Sturler, "Truncation strategies for optimal Krylov subspace
  methods", SIAM J. Numer. Anal. 36, 864 (1999), GCROT.
- L. Giraud, J. Langou, M. Rozloznik & J. van den Eshof, "Rounding error
  analysis of the classical Gram-Schmidt orthogonalization process",
  Numer. Math. 101, 87 (2005), CGS2 stability.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from jax import lax
from jax.scipy.linalg import solve_triangular

from solvax._reuse import reuse_compile

PyTree = Any
MatVec = Callable[[PyTree], PyTree]
InnerProduct = Callable[[PyTree, PyTree], jax.Array]

RUNNING = 0
CONVERGED = 1
MAX_ITERATIONS = 2
NONFINITE = 4
PRECONDITIONER_BREAKDOWN = 5
BREAKDOWN = 6
HAPPY_BREAKDOWN = 7

STATUS_NAMES = {
    RUNNING: "running",
    CONVERGED: "converged",
    MAX_ITERATIONS: "max_iterations",
    NONFINITE: "nonfinite",
    PRECONDITIONER_BREAKDOWN: "preconditioner_breakdown",
    BREAKDOWN: "breakdown",
    HAPPY_BREAKDOWN: "happy_breakdown",
}


def krylov_status_name(status: int | jax.Array) -> str:
    """Return the host-readable name for a materialized Krylov status code.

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
        raise ValueError(f"Unknown Krylov status code {code}")
    return STATUS_NAMES[code]


_SINGULAR_STEP = -1


class KrylovSolution(NamedTuple):
    """Result of :func:`gmres` or :func:`gcrot`.

    Attributes:
        x: approximate solution with the same structure and leaf shapes as ``b``.
        residual_norm: true residual norm ``||b - A x||`` (recomputed once
            after the iteration, not the Givens estimate).
        iterations: total inner (Arnoldi) iterations across all cycles,
            ``int32``.
        converged: whether ``status`` is :data:`CONVERGED` or
            :data:`HAPPY_BREAKDOWN` (true residual within tolerance).
        recycle: updated recycle pair ``(C, U)`` with fixed shapes
            ``(n, k)`` for :func:`gcrot`, ``None`` for :func:`gmres`.
            Unfilled columns are zero.
        recycle_drift: for a warm-started :func:`gcrot`, the mean principal-
            angle sine between the incoming recycle image space and its
            re-established span under the *current* operator, a direct
            measure of how far the operator has drifted since the pair was
            built (0 for an unchanged operator, up to 1 for an orthogonal
            rotation). ``0.0`` on a cold start, ``None`` for :func:`gmres`.

            On when to act on it, see :data:`RECYCLE_DRIFT_ADVISORY`. The
            short version, from the calibration recorded there: reuse keeps
            paying much further into the drift range than one might guess, and
            the penalty for keeping a stale pair is small, so this is a
            monitor rather than a trigger.
        status: ``int32`` termination code from :data:`STATUS_NAMES`
            (converted on the host with :func:`krylov_status_name`).
    """

    x: PyTree
    residual_norm: jax.Array
    iterations: jax.Array
    converged: jax.Array
    recycle: tuple[jax.Array, jax.Array] | None = None
    recycle_drift: jax.Array | None = None
    status: jax.Array | None = None


#: Drift above which dropping the recycle pair is worth considering.
#:
#: Calibrated on a continuation of a 200x200 diagonally dominant operator
#: perturbed along a fixed direction, ``m = 20``, ``k = 8``, ``rtol = 1e-10``,
#: comparing a warm-started solve against a cold one at the same parameter:
#:
#: =======  ======================  =======================
#: drift    warm / cold iterations  verdict
#: =======  ======================  =======================
#: 3.5e-05  12 / 21                 reuse helps
#: 3.5e-03  16 / 21                 reuse helps
#: 3.5e-02  18 / 21                 reuse helps
#: 0.33     28 / 30                 reuse helps
#: 0.58     69 / 70                 reuse helps
#: 0.73     449 / 432               reuse costs 4%
#: 0.87     neither converges       operator is the problem
#: =======  ======================  =======================
#:
#: Two things that calibration settles. Reuse pays over almost the whole range
#: -- a pair whose subspace has rotated by a third of a right angle on average
#: still beats starting cold -- so a conservative threshold throws away most of
#: the benefit. And the downside is mild: keeping an obviously stale pair cost
#: four percent, not a factor. Dropping is therefore worth doing above roughly
#: this value and not worth agonizing over below it.
#:
#: This is one operator family. A problem whose spectrum reorganizes rather
#: than shifts can invalidate a recycle pair at much lower drift, so treat the
#: number as a starting point and confirm it by comparing against a cold solve
#: on your own continuation.
RECYCLE_DRIFT_ADVISORY = 0.6


def _identity(v: jax.Array) -> jax.Array:
    return v


def _resolve_budget(
    restart: int,
    max_restarts: int | None,
    max_steps: int | None,
    *,
    fixed_work: bool,
    min_cycle_size: int = 1,
) -> tuple[int, int, int]:
    """Resolve static ``(cycle_size, max_cycles, step_budget)`` from caller limits."""
    if restart < 1:
        raise ValueError(f"restart must be at least 1, got {restart}")
    if max_restarts is not None and max_restarts < 0:
        raise ValueError(f"max_restarts must be non-negative, got {max_restarts}")
    if max_steps is not None and max_steps < 0:
        raise ValueError(f"max_steps must be non-negative, got {max_steps}")
    if max_steps is None:
        cycles = 50 if max_restarts is None else max_restarts
        return restart, cycles, restart * cycles
    if max_steps == 0:
        return restart, 0, 0
    cycle_size = max(min_cycle_size, min(restart, max_steps))
    min_cycles = (max_steps + cycle_size - 1) // cycle_size
    if max_restarts is None:
        cycles = min_cycles if fixed_work else max_steps
    else:
        cycles = min(max_restarts, min_cycles) if fixed_work else max_restarts
    step_budget = min(max_steps, restart * cycles) if max_restarts is not None else max_steps
    return cycle_size, cycles, step_budget


def _initial_status(res0: jax.Array, tol: jax.Array) -> jax.Array:
    """Classify the initial residual before entering the restart loop."""
    finite0 = jnp.isfinite(res0) & jnp.isfinite(tol)
    return jnp.where(
        ~finite0, NONFINITE, jnp.where(res0 <= tol, CONVERGED, RUNNING)
    ).astype(jnp.int32)


def _step_cycle_status(
    h_unrot: jax.Array,
    h_next: jax.Array,
    rho: jax.Array,
    res_est: jax.Array,
    tol: jax.Array,
    breakdown_scale: jax.Array,
    extra_finite: jax.Array | bool = True,
) -> tuple[jax.Array, jax.Array]:
    """Classify one Arnoldi step from globally reduced scalars only."""
    col_sq = jnp.sum(jnp.real(h_unrot) ** 2 + jnp.imag(h_unrot) ** 2)
    step_finite = jnp.isfinite(h_next) & jnp.isfinite(col_sq) & extra_finite
    pivot_tol = breakdown_scale * lax.stop_gradient(_root(col_sq))
    rho_mag = lax.stop_gradient(jnp.abs(rho))
    singular_pivot = (~jnp.isfinite(rho_mag)) | (rho_mag <= pivot_tol)
    vanished = lax.stop_gradient(h_next) <= pivot_tol
    accept = step_finite & (~singular_pivot)
    status = jnp.where(
        ~step_finite,
        NONFINITE,
        jnp.where(
            singular_pivot,
            _SINGULAR_STEP,
            jnp.where(
                vanished,
                jnp.where(res_est <= tol, HAPPY_BREAKDOWN, BREAKDOWN),
                RUNNING,
            ),
        ),
    ).astype(jnp.int32)
    return accept, status


def _resolve_cycle_status(
    cycle_status: jax.Array,
    precond: MatVec,
    bad_vector: Callable[[], PyTree],
    norm_fn: Callable[[PyTree], jax.Array],
) -> jax.Array:
    """Classify rejected steps against ``precond`` once after the Arnoldi loop."""
    if precond is not _identity:
        check = (cycle_status == NONFINITE) | (cycle_status == _SINGULAR_STEP)

        def is_bad():
            z_norm = norm_fn(_gmres_precondition(precond, bad_vector()))
            return (~jnp.isfinite(z_norm)) | (z_norm == 0)

        precond_failed = lax.cond(check, is_bad, lambda: jnp.asarray(False))
        cycle_status = jnp.where(precond_failed, PRECONDITIONER_BREAKDOWN, cycle_status)
    return jnp.where(cycle_status == _SINGULAR_STEP, BREAKDOWN, cycle_status).astype(jnp.int32)


def _classify_cycle_status(
    res: jax.Array,
    tol: jax.Array,
    cycle_status: jax.Array,
    cand_ok: jax.Array | bool = True,
) -> jax.Array:
    """Map cycle status and recomputed true residual norm to outer status."""
    finite_res = jnp.isfinite(res) & jnp.isfinite(tol)
    reached = finite_res & (res <= tol)
    eff_status = jnp.where(
        cand_ok | (cycle_status == PRECONDITIONER_BREAKDOWN) | (cycle_status == NONFINITE),
        cycle_status,
        NONFINITE,
    )
    return jnp.where(
        reached,
        jnp.where(eff_status == HAPPY_BREAKDOWN, HAPPY_BREAKDOWN, CONVERGED),
        jnp.where(
            ~finite_res,
            NONFINITE,
            jnp.where(
                eff_status == PRECONDITIONER_BREAKDOWN,
                PRECONDITIONER_BREAKDOWN,
                jnp.where(
                    eff_status == NONFINITE,
                    NONFINITE,
                    jnp.where(eff_status == BREAKDOWN, BREAKDOWN, RUNNING),
                ),
            ),
        ),
    ).astype(jnp.int32)


def _reshaped(fn: MatVec, shape: tuple[int, ...]) -> MatVec:
    """Run ``fn`` on the caller's array shape while the solver stays flat.

    The reshapes are metadata-only for contiguous arrays, so a
    multidimensional state costs nothing to iterate on and the operator
    never sees a raveled vector.
    """

    def apply(value: jax.Array) -> jax.Array:
        return jnp.reshape(fn(value.reshape(shape)), -1)

    return apply


def _adjoint(matrix: jax.Array) -> jax.Array:
    """Return the conjugate transpose used by complex Krylov projections."""
    return jnp.conj(matrix).T


def _tree_add_scaled(left: PyTree, scale: jax.Array, right: PyTree) -> PyTree:
    return jax.tree.map(lambda x, y: x + scale * y, left, right)


def _tree_sub(left: PyTree, right: PyTree) -> PyTree:
    return jax.tree.map(lambda x, y: x - y, left, right)


def _gmres_matvec(matvec: MatVec, value: PyTree) -> PyTree:
    """Apply the operator under a stable profiler scope."""
    with jax.named_scope("solvax.gmres.matvec"):
        return matvec(value)


def _gmres_precondition(precond: MatVec, value: PyTree) -> PyTree:
    """Apply the preconditioner under a stable profiler scope."""
    with jax.named_scope("solvax.gmres.preconditioner"):
        return precond(value)


def _tree_dot(left: PyTree, right: PyTree) -> jax.Array:
    products = jax.tree.leaves(jax.tree.map(jnp.vdot, left, right))
    return sum(products[1:], products[0])


def _root(squared: jax.Array) -> jax.Array:
    """Square root of a squared norm, with a zero derivative at and below zero."""
    squared = jnp.maximum(jnp.real(squared), 0.0)
    positive = squared > 0
    norm = jnp.where(positive, jnp.sqrt(jnp.where(positive, squared, 1.0)), 0.0)
    return jnp.where(jnp.isnan(squared), squared, norm)


def _tree_norm(value: PyTree, inner_product: InnerProduct) -> jax.Array:
    return _root(inner_product(value, value))


def _array_norm(value: jax.Array, axis_name: str | None = None) -> jax.Array:
    """Euclidean norm with a finite zero cotangent at the zero vector."""
    squared = jnp.vdot(value, value)
    if axis_name is not None:
        squared = lax.psum(squared, axis_name)
    return _root(squared)


def _tree_basis(value: PyTree, size: int) -> PyTree:
    return jax.tree.map(lambda x: jnp.zeros_like(x, x.dtype, shape=(size, *x.shape)), value)


def _tree_basis_dot(
    basis: PyTree, value: PyTree, inner_product: InnerProduct
) -> jax.Array:
    if inner_product is not _tree_dot:
        return jax.vmap(inner_product, in_axes=(0, None))(basis, value)
    products = jax.tree.leaves(
        jax.tree.map(
            lambda vectors, x: jnp.conj(vectors).reshape(vectors.shape[0], -1)
            @ x.reshape(-1),
            basis,
            value,
        )
    )
    return sum(products[1:], products[0])


def _tree_basis_sum(coefficients: jax.Array, basis: PyTree) -> PyTree:
    return jax.tree.map(lambda vectors: jnp.tensordot(coefficients, vectors, axes=1), basis)


def _tree_basis_set(basis: PyTree, index: jax.Array, value: PyTree) -> PyTree:
    return jax.tree.map(lambda vectors, x: vectors.at[index].set(x), basis, value)


def _tree_basis_get(basis: PyTree, index: jax.Array) -> PyTree:
    return jax.tree.map(lambda vectors: vectors[index], basis)


def _complex_givens(a: jax.Array, b: jax.Array):
    r"""Return a unitary Givens rotation that annihilates ``b``.

    The returned real ``c`` and possibly-complex ``s`` satisfy

    ``[[c, s], [-conj(s), c]] @ [a, b] == [r, 0]``.

    This is the complex ``xLARTG`` convention used by LAPACK. Scaling by
    ``max(abs(a), abs(b))`` avoids avoidable overflow in the norm.
    """
    real_dtype = jnp.real(a).dtype
    scale = jnp.maximum(jnp.abs(a), jnp.abs(b))
    safe_scale = jnp.where(scale > 0, scale, jnp.asarray(1.0, real_dtype))
    rho = safe_scale * jnp.sqrt(
        (jnp.abs(a) / safe_scale) ** 2 + (jnp.abs(b) / safe_scale) ** 2
    )
    abs_a = jnp.abs(a)
    safe_abs_a = jnp.where(abs_a > 0, abs_a, jnp.asarray(1.0, real_dtype))
    alpha = jnp.where(abs_a > 0, a / safe_abs_a, jnp.asarray(1.0, a.dtype))
    safe_rho = jnp.where(rho > 0, rho, jnp.asarray(1.0, real_dtype))
    c = jnp.where(rho > 0, abs_a / safe_rho, jnp.asarray(1.0, real_dtype))
    s = jnp.where(rho > 0, alpha * jnp.conj(b) / safe_rho, 0.0)
    r = jnp.where(rho > 0, alpha * rho, jnp.asarray(0.0, a.dtype))
    return c, s, r


_ORTHO_CHUNK = 32


def _filled_cgs(V: jax.Array, w: jax.Array, rows: jax.Array):
    """One classical Gram-Schmidt pass against the first ``rows`` rows of ``V``.

    ``V`` has a row count that is a multiple of ``_ORTHO_CHUNK``; only the
    chunks holding filled rows are touched, so step ``j`` costs O(j n)
    instead of O(m n) against the whole zero-padded basis.
    """
    c = _ORTHO_CHUNK
    chunks = (rows + c - 1) // c

    def project(i, h):
        block = lax.dynamic_slice_in_dim(V, i * c, c)
        return lax.dynamic_update_slice_in_dim(h, jnp.conj(block) @ w, i * c, 0)

    h = lax.fori_loop(0, chunks, project, jnp.zeros_like(w, w.dtype, shape=(V.shape[0],)))

    def subtract(i, w):
        block = lax.dynamic_slice_in_dim(V, i * c, c)
        return w - lax.dynamic_slice_in_dim(h, i * c, c) @ block

    return h, lax.fori_loop(0, chunks, subtract, w)


def _reduced_cgs2(V: jax.Array, w: jax.Array, axis_name: str):
    """Two Gram-Schmidt passes on row shards of ``V`` and ``w`` in two reductions.

    The second reduction also carries ``||w||^2`` after the first pass, which
    gives the final norm by Pythagoras: the second pass removes only the
    rounding left in the span of ``V``, so the subtraction does not cancel
    short of breakdown.
    """
    h1 = lax.psum(jnp.conj(V) @ w, axis_name)
    w = w - h1 @ V
    reduced = lax.psum(jnp.append(jnp.conj(V) @ w, jnp.vdot(w, w)), axis_name)
    h2, squared = reduced[:-1], jnp.real(reduced[-1])
    norm = _root(squared - jnp.sum(jnp.abs(h2) ** 2))
    return h1 + h2, w - h2 @ V, norm


def _masked_rotations(apply_rotation, count, size, values):
    """Apply rotations ``0..count-1`` with a static ``size``-trip loop.

    Masking keeps every result bitwise identical to ``fori_loop(0, count)``.
    The static bound matters on GPU: XLA executes a loop whose trip count is
    a traced value as a while loop that copies its predicate to the host on
    every trip, so one Arnoldi step paid ``count`` host round trips.
    """
    def body(i, current):
        return jnp.where(i < count, apply_rotation(i, current), current)

    return lax.fori_loop(0, size, body, values)


def _fgmres_cycle(
    matvec: MatVec,
    precond: MatVec,
    r0: jax.Array,
    beta: jax.Array,
    tol: jax.Array,
    m: int,
    C: jax.Array,
    U: jax.Array,
    *,
    fixed_work: bool,
    store_z: bool = True,
    axis_name: str | None = None,
    step_limit: jax.Array | int | None = None,
):
    """One flexible Arnoldi cycle of size ``m`` on the deflated operator.

    Builds ``(I - C C^H) A Z = V Hbar`` with CGS2 orthogonalization and an
    incremental Givens-rotation least-squares solve, stopping early (via
    ``lax.while_loop`` over a zero-padded fixed-size basis) once the
    residual estimate drops below ``tol``, the cycle step budget is reached,
    or a happy or singular breakdown occurs. Plain FGMRES is the special
    case ``k = 0`` (empty ``C``/``U``).

    Args:
        matvec: the operator ``v -> A v``.
        precond: right preconditioner ``v -> M^{-1} v``.
        r0: current residual, already orthogonal to ``range(C)``.
        beta: ``||r0||``.
        tol: absolute residual tolerance for early exit.
        m: static cycle size.
        C: orthonormal recycle image basis, shape ``(n, k)`` (``k`` may
            be 0, zero columns are inert).
        U: recycle source basis with ``A U = C``, shape ``(n, k)``.
        store_z: keep ``Z = M^{-1} V``. With a fixed preconditioner it is
            dropped and ``dx`` is formed as ``M^{-1} (V y)``, one extra
            preconditioner application per cycle for half the basis memory
            (the returned factorization then carries an empty ``Z``).
        axis_name: mesh axis the vectors are split over inside ``shard_map``
            (``k = 0`` only). The cycle then runs in stages with a static
            basis size of 32, 64, 128, ... rows, so a step works on filled
            rows without an inner loop.
        step_limit: optional dynamic cap ``<= m`` on inner steps for this cycle.

    Returns:
        Tuple ``(dx, adx, k_done, res_est, factorization, cycle_status)``: the
        correction ``dx = Z y - U B y``, its image ``adx = A dx``
        (reconstructed from the Arnoldi relation, no extra matvec), the number
        of inner steps taken (``int32``), the final least-squares residual
        norm, the cycle's Arnoldi factorization ``(V, Z, H, B)`` for deflated
        restarting, and the cycle's ``int32`` status code.
    """
    n = r0.shape[0]
    dtype = r0.dtype
    real_dtype = jnp.real(r0).dtype
    k = C.shape[1]
    limit = jnp.asarray(m if step_limit is None else step_limit, dtype=jnp.int32)
    breakdown_scale = jnp.asarray(4.0, real_dtype) * jnp.finfo(real_dtype).eps

    beta_safe = jnp.where(beta > 0, beta, 1.0)
    # Long cycles orthogonalize against the filled rows only, chunk by chunk.
    # The basis is padded to whole chunks (rows past m stay zero).
    partial = axis_name is None and not fixed_work and m + 1 > 2 * _ORTHO_CHUNK
    rows = -(-(m + 1) // _ORTHO_CHUNK) * _ORTHO_CHUNK if partial else m + 1
    zeros = functools.partial(jnp.zeros_like, r0, dtype)  # typed like r0 inside shard_map
    V = zeros(shape=(rows, n)).at[0].set(r0 / beta_safe)
    Z = zeros(shape=(m if store_z else 0, n))
    H = zeros(shape=(m + 1, m))  # Hessenberg (Arnoldi relation)
    R = zeros(shape=(m, m))  # Givens-rotated triangular factor
    B = zeros(shape=(k, m))
    Q = zeros(shape=(m + 1, m + 1)) + jnp.eye(m + 1, dtype=dtype)
    g = zeros(shape=(m + 1,)).at[0].set(beta)

    def cond_fun(state, stop=m):
        j, _, _, _, _, _, _, _, res_est, cycle_status = state
        return (j < jnp.minimum(stop, limit)) & (res_est > tol) & (cycle_status == RUNNING)

    def body_fun(state, stop=m):
        j, V, Z, H, R, B, Q, g, res_est, _ = state

        z = _gmres_precondition(precond, V[j])
        w = _gmres_matvec(matvec, z)
        with jax.named_scope("solvax.gmres.arnoldi_reductions"):
            b_j = _adjoint(C) @ w  # project out the recycled image space
            if axis_name is None:
                w = w - C @ b_j

            # CGS2: two passes of classical Gram-Schmidt against the padded
            # basis (zero rows beyond j contribute nothing).
            if axis_name is not None:
                h, w, h_next = _reduced_cgs2(V[:stop], w, axis_name)
                h = jnp.pad(h, (0, m + 1 - stop))
            elif partial:
                h1, w = _filled_cgs(V, w, j + 1)
                h2, w = _filled_cgs(V, w, j + 1)
                h = (h1 + h2)[: m + 1]
            else:
                h1 = jnp.conj(V) @ w
                w = w - h1 @ V
                h2 = jnp.conj(V) @ w
                w = w - h2 @ V
                h = h1 + h2
            if axis_name is None:
                h_next = _array_norm(w)

        h_unrot = h.at[j + 1].set(h_next)
        # Accumulated Givens rotations as one matrix: a matvec instead of a sequential loop.
        h_rot = Q @ h_unrot
        c_j, s_j, rho = _complex_givens(h_rot[j], h_rot[j + 1])
        h_rot = h_rot.at[j].set(rho).at[j + 1].set(0.0)
        g_j = g[j]
        g_next_j = c_j * g_j
        g_next_j1 = -jnp.conj(s_j) * g_j
        res_est_cand = jnp.abs(g_next_j1)
        extra_finite = jnp.all(jnp.isfinite(b_j)) if k > 0 else True
        accept_step, next_status = _step_cycle_status(
            h_unrot, h_next, rho, res_est_cand, tol, breakdown_scale, extra_finite
        )

        next_v = jnp.where(accept_step, w / jnp.where(h_next > 0, h_next, 1.0), 0.0)
        V = V.at[j + 1].set(next_v)
        H = H.at[:, j].set(jnp.where(accept_step, h_unrot, 0.0))
        R = R.at[:, j].set(jnp.where(accept_step, h_rot[:m], 0.0))
        B = B.at[:, j].set(jnp.where(accept_step, b_j, 0.0))
        if store_z:
            Z = Z.at[j].set(jnp.where(accept_step, z, 0.0))
        Qj, Qj1 = Q[j], Q[j + 1]
        Q = Q.at[j].set(c_j * Qj + s_j * Qj1).at[j + 1].set(-jnp.conj(s_j) * Qj + c_j * Qj1)
        g = g.at[j].set(g_next_j).at[j + 1].set(g_next_j1)
        res_est = jnp.where(accept_step, res_est_cand, res_est)
        return (j + accept_step.astype(jnp.int32), V, Z, H, R, B, Q, g, res_est, next_status)

    zero_i32 = jnp.zeros_like(beta, jnp.int32)
    init = (zero_i32, V, Z, H, R, B, Q, g, beta, zero_i32)
    if fixed_work:
        def scan_body(carry, index):
            used_count, V, Z, H, R, B, Q, g, res_est, cycle_status = carry
            active = (index < limit) & (res_est > tol) & (cycle_status == RUNNING)
            current = (used_count, V, Z, H, R, B, Q, g, res_est, cycle_status)
            candidate = lax.cond(active, body_fun, lambda state: state, current)
            return candidate, None

        fixed_final, _ = lax.scan(scan_body, init, jnp.arange(m, dtype=jnp.int32))
        j_f, V, Z, H, R, B, Q, g, res_est, cycle_status = fixed_final
    elif axis_name is not None:
        state, stop = init, 0
        while stop < m:
            stop = min(max(2 * stop, _ORTHO_CHUNK), m)
            state = lax.while_loop(
                functools.partial(cond_fun, stop=stop),
                functools.partial(body_fun, stop=stop), state,
            )
        j_f, V, Z, H, R, B, Q, g, res_est, cycle_status = state
    else:
        j_f, V, Z, H, R, B, Q, g, res_est, cycle_status = lax.while_loop(
            cond_fun, body_fun, init
        )

    cycle_status = _resolve_cycle_status(
        cycle_status,
        precond,
        lambda: V[j_f],
        lambda v: _array_norm(v, axis_name),
    )
    # Triangular solve on the accepted leading block. Unused columns get a unit
    # diagonal and a zero right-hand side so they contribute y_i = 0.
    used = jnp.arange(m) < j_f
    R = R + jnp.diag(jnp.where(used, 0.0, 1.0).astype(dtype))
    y = solve_triangular(R, jnp.where(used, g[:m], 0.0), lower=False)
    y_ok = jnp.all(jnp.isfinite(y))
    y_safe = jnp.where(y_ok, y, 0.0)

    V = V[: m + 1]
    if store_z:
        dx = y_safe @ Z - U @ (B @ y_safe)
    else:
        def correction():
            raw = _gmres_precondition(precond, y_safe @ V[:m])
            # Skip the empty recycle product inside a mapped conditional.
            # Its varying-axis annotation can conflict with checked shard_map.
            return raw - U @ (B @ y_safe) if k else raw

        dx = lax.cond(j_f > 0, correction, lambda: jnp.zeros_like(r0))
    adx = (H @ y_safe) @ V
    return dx, adx, j_f, res_est, (V, Z, H, B), cycle_status, y_ok


def _orthonormalize_recycle(
    c_new: jax.Array, u_new: jax.Array, threshold: jax.Array
):
    """Re-establish ``A U = C`` with orthonormal ``C`` by a thin QR.

    Given any consistent pair ``(C_new, U_new)`` with ``A U_new = C_new``,
    the QR factorization ``C_new = Q R`` gives the equivalent pair
    ``(Q, U_new R^{-1})`` spanning the same space with an orthonormal image
    basis. Numerically rank-deficient columns (zero padding from a short
    solve, or duplicated directions) are masked out and sorted to the back
    so FIFO insertion refills them first.

    Args:
        c_new: candidate image basis ``(n, k)``.
        u_new: matching source basis ``(n, k)``.
        threshold: relative floor on ``|diag(R)|`` below which a column is
            treated as rank deficient.

    Returns:
        ``(C, U, fill)`` with ``fill`` the number of retained columns.
    """
    q, r = jnp.linalg.qr(c_new)
    magnitudes = jnp.abs(jnp.diagonal(r))
    good = magnitudes > threshold * jnp.max(magnitudes, initial=0.0)
    r_safe = r + jnp.diag(jnp.where(good, 0.0, 1.0).astype(r.dtype))
    u_scaled = solve_triangular(r_safe.T, u_new.T, lower=True).T
    order = jnp.argsort(jnp.logical_not(good), stable=True)
    return (
        (q * good)[:, order],
        (u_scaled * good)[:, order],
        jnp.sum(good).astype(jnp.int32),
    )


def _harmonic_recycle(
    C: jax.Array,
    U: jax.Array,
    factorization,
    j_f: jax.Array,
    m: int,
    k: int,
    threshold: jax.Array,
):
    r"""Rebuild the recycle pair from the smallest harmonic Ritz pairs.

    This is the deflated restart of GCRO-DR (Parks et al. 2006, section 3).
    Over the *augmented* space ``W = [U, Z]``, the recycled directions
    together with the cycle's preconditioned Krylov basis, the two stored
    relations ``A U = C`` and ``A Z = C B + V_{m+1} Hbar`` combine into

        A W = Y Gbar,   Y = [C, V_{m+1}],
        Gbar = [[I_k, B], [0, Hbar]].

    Harmonic Ritz pairs ``(theta, W g)`` impose ``A W g - theta W g ⊥
    range(A W)``, i.e. ``(AW)^H (AW) g = theta (AW)^H W g``. Since ``Y`` is
    orthonormal (``V`` is built orthogonal to ``C``), this is the small
    dense generalized problem ``Gbar^H Gbar g = theta Gbar^H Y^H W g``,
    which is solved here as the ordinary eigenproblem

        (Gbar^H Gbar)^{-1} Gbar^H (Y^H W) g = mu g,   mu = 1 / theta,

    keeping the ``k`` largest ``|mu|``. Those approximate the eigenvalues
    nearest the origin, exactly the ones that make a restarted method
    stall, and what the FIFO update reaches only indirectly. Augmenting
    with ``U`` is what lets the space *accumulate* across cycles instead of
    being rebuilt from a Krylov space that the deflation has already
    emptied of those directions.

    The new pair is reconstructed from the stored bases,

        U_new = W G,     C_new = Y (Gbar G) = A U_new,

    so deflated restarting costs no operator applications at all. Columns
    beyond an early exit are padded to the identity to keep every shape
    static; their ``Y^H W`` columns vanish, so they carry ``mu = 0`` and are
    never selected, and the selected vectors are masked back onto the used
    block so the reconstruction stays exact.

    For a real operator the eigenvectors come in conjugate pairs. Rather
    than splitting a pair across the cut (which would need ``k + 1``
    columns), the real span of the selected vectors is taken and truncated
    to its leading ``k`` singular directions, keeping the shapes static.

    Args:
        C: current recycle image basis ``(n, k)``.
        U: current recycle source basis ``(n, k)`` with ``A U = C``.
        factorization: the cycle's ``(V, Z, H, B)``.
        j_f: number of inner steps the cycle actually took.
        m: static cycle size.
        k: static number of recycle directions.
        threshold: relative rank floor for the re-orthonormalization.

    Returns:
        ``(C, U, fill)`` for the next cycle.
    """
    V, Z, H, B = factorization
    dtype = H.dtype
    used = jnp.arange(m) < j_f
    active = jnp.concatenate([jnp.ones((k,), bool), used])
    identity_basis = Z.shape[0] == 0
    source_basis = V[:m] if identity_basis else Z

    # Gbar = [[I_k, B], [0, Hbar]], with the unused Hessenberg columns padded
    # to the identity so the pencil keeps full column rank.
    hessenberg = H + jnp.pad(
        jnp.diag(jnp.where(used, 0.0, 1.0).astype(dtype)), ((0, 1), (0, 0))
    )
    top = jnp.concatenate([jnp.eye(k, dtype=dtype), B], axis=1)
    bottom = jnp.concatenate([jnp.zeros((m + 1, k), dtype), hessenberg], axis=1)
    gbar = jnp.concatenate([top, bottom], axis=0)

    # Y^H W, the only quantity that needs the long vectors (four products).
    c_z = _adjoint(C) @ source_basis.T
    v_z = jnp.conj(V) @ source_basis.T
    if identity_basis:
        # The last Arnoldi vector can still be nonzero after early exit. Mask
        # its projected column as the stored Z would, without copying V.
        c_z = jnp.where(used, c_z, 0)
        v_z = jnp.where(used, v_z, 0)
    yw = jnp.concatenate(
        [
            jnp.concatenate([_adjoint(C) @ U, c_z], axis=1),
            jnp.concatenate([jnp.conj(V) @ U, v_z], axis=1),
        ],
        axis=0,
    )
    pencil = jnp.linalg.solve(_adjoint(gbar) @ gbar, _adjoint(gbar) @ yw)

    values, vectors = jnp.linalg.eig(pencil)
    basis = vectors[:, jnp.argsort(-jnp.abs(values))[:k]]
    if jnp.issubdtype(dtype, jnp.complexfloating):
        basis = basis.astype(dtype)
    else:
        parts = jnp.concatenate([jnp.real(basis), jnp.imag(basis)], axis=1)
        left, _, _ = jnp.linalg.svd(parts, full_matrices=False)
        basis = left[:, :k].astype(dtype)
    basis = jnp.where(active[:, None], basis, 0.0)

    u_new = U @ basis[:k] + source_basis.T @ basis[k:]
    image = gbar @ basis
    c_new = C @ image[:k] + V.T @ image[k:]
    return _orthonormalize_recycle(c_new, u_new, threshold)


def _restarted(
    matvec: MatVec,
    b: jax.Array,
    x0: jax.Array,
    precond: MatVec,
    m: int,
    tol: jax.Array,
    max_restarts: int,
    max_steps: int,
    C: jax.Array,
    U: jax.Array,
    fill: jax.Array,
    recycling: str,
    *,
    fixed_work: bool,
    zero_initial: bool = False,
    fixed_precond: bool = False,
    axis_name: str | None = None,
):
    """Outer restart loop shared by :func:`gmres` (k = 0) and :func:`gcrot`.

    The carried residual is recomputed exactly as ``b - A x`` at every cycle
    boundary, so it is reported directly. ``zero_initial`` (a static flag set
    when ``x0`` defaulted to zero) skips the initial ``A x0``.

    Args:
        matvec, b, x0, precond, m, tol, max_restarts, max_steps: as in
            :func:`gmres`.
        C: recycle image basis ``(n, k)``, orthonormal up to zero padding.
        U: recycle source basis ``(n, k)`` with ``A U = C``.
        fill: number of recycle columns filled so far (``int32``).
        axis_name: mesh axis the vectors are split over, for ``"none"`` only.
        recycling: static recycle update: ``"none"`` skips it entirely
            (``k`` may be 0), ``"fifo"`` keeps the cycle's own correction,
            ``"harmonic"`` deflates the smallest harmonic Ritz pairs.

    Returns:
        ``(x, residual_norm, iterations, converged, C, U, fill, status)``.
    """
    dtype = b.dtype
    eps = jnp.finfo(dtype).eps
    k = C.shape[1]
    # The identity leaves the Arnoldi basis unchanged, including for harmonic
    # recycling. A nontrivial preconditioner needs Z in the harmonic pencil.
    store_z = precond is not _identity and (
        not fixed_precond or (k > 0 and recycling == "harmonic")
    )
    r0 = b if zero_initial else b - _gmres_matvec(matvec, x0)
    res0 = _array_norm(r0, axis_name)
    status0 = _initial_status(res0, tol)

    def cond_fun(state):
        _, _, _, iters, cycles, _, _, _, status = state
        return (status == RUNNING) & (cycles < max_restarts) & (iters < max_steps)

    def body_fun(state):
        x, r, res_prev, iters, cycles, C, U, fill, _ = state

        # Minimize over the recycled space first: x += U C^H r, r ⊥ C.
        ctr = _adjoint(C) @ r
        x_base = x + U @ ctr
        r_base = r - C @ ctr
        beta = _array_norm(r_base, axis_name)
        step_limit = jnp.minimum(m, max_steps - iters)

        dx, adx, k_done, _, factorization, cycle_status, y_ok = _fgmres_cycle(
            matvec, precond, r_base, beta, tol, m, C, U, fixed_work=fixed_work,
            store_z=store_z,
            axis_name=axis_name, step_limit=step_limit,
        )
        x_cand = x_base + dx
        # Recompute the true unpreconditioned residual at the restart boundary
        # so CGS2 drift cannot mask an unconverged iterate.
        r_cand = b - _gmres_matvec(matvec, x_cand)
        res_cand = _array_norm(r_cand, axis_name)
        cand_ok = jnp.isfinite(res_cand) & y_ok
        keep_res = cand_ok | (k_done == 0)
        x = jnp.where(cand_ok, x_cand, x)
        r = jnp.where(keep_res, r_cand, r)
        res = jnp.where(keep_res, res_cand, res_prev)
        next_status = _classify_cycle_status(res, tol, cycle_status, cand_ok)
        recycle_ok = (
            cand_ok
            & (cycle_status != NONFINITE)
            & (cycle_status != PRECONDITIONER_BREAKDOWN)
            & jnp.isfinite(res)
        )

        if k > 0 and recycling == "fifo":
            proj = _adjoint(C) @ adx
            c_new = adx - C @ proj
            u_new = dx - U @ proj
            nc = _array_norm(c_new)
            ok = recycle_ok & (nc > eps * (1.0 + _array_norm(adx)))
            nc_safe = jnp.where(ok, nc, 1.0)
            slot = jnp.mod(fill, k)
            C = jnp.where(ok, C.at[:, slot].set(c_new / nc_safe), C)
            U = jnp.where(ok, U.at[:, slot].set(u_new / nc_safe), U)
            fill = fill + ok.astype(fill.dtype)
        elif k > 0 and recycling == "harmonic":
            C, U, fill = lax.cond(
                recycle_ok & (k_done > 0),
                lambda: _harmonic_recycle(
                    C, U, factorization, k_done, m, k, C.shape[0] * eps
                ),
                lambda: (C, U, fill),
            )

        return (x, r, res, iters + k_done, cycles + 1, C, U, fill, next_status)

    zero_i32 = jnp.zeros_like(res0, jnp.int32)
    init = (x0, r0, res0, zero_i32, zero_i32, C, U, fill, status0)
    if fixed_work:
        def scan_body(state, _):
            active = (state[-1] == RUNNING) & (state[3] < max_steps)
            return lax.cond(active, body_fun, lambda value: value, state), None

        final, _ = lax.scan(scan_body, init, xs=None, length=max_restarts)
    else:
        final = lax.while_loop(cond_fun, body_fun, init)
    x, _, res, iters, _, C, U, fill, status = final
    status = jnp.where(status == RUNNING, MAX_ITERATIONS, status).astype(jnp.int32)
    converged = (status == CONVERGED) | (status == HAPPY_BREAKDOWN)
    return x, res, iters, converged, C, U, fill, status


def _pytree_fgmres_cycle(
    matvec: MatVec,
    precond: MatVec,
    inner_product: InnerProduct,
    residual: PyTree,
    beta: jax.Array,
    tolerance: jax.Array,
    restart: int,
    dtype: jnp.dtype,
    *,
    fixed_work: bool,
    step_limit: jax.Array | int | None = None,
):
    """Run one FGMRES cycle without flattening a pytree operand."""
    real_dtype = jnp.real(beta).dtype
    limit = jnp.asarray(restart if step_limit is None else step_limit, dtype=jnp.int32)
    breakdown_scale = jnp.asarray(4.0, real_dtype) * jnp.finfo(real_dtype).eps
    basis = _tree_basis(residual, restart + 1)
    store_z = precond is not _identity
    preconditioned = _tree_basis(residual, restart) if store_z else None
    beta_safe = jnp.where(beta > 0, beta, 1.0)
    basis = _tree_basis_set(
        basis, jnp.int32(0), jax.tree.map(lambda x: x / beta_safe, residual)
    )
    zeros = functools.partial(jnp.zeros_like, beta, dtype)  # typed like beta in shard_map
    triangular = zeros(shape=(restart, restart))
    cosines = jnp.zeros_like(beta, real_dtype, shape=(restart,))
    sines = zeros(shape=(restart,))
    rotated_rhs = zeros(shape=(restart + 1,)).at[0].set(beta)

    def cond_fun(state):
        index, _, _, _, _, _, _, residual_estimate, cycle_status = state
        return (index < limit) & (residual_estimate > tolerance) & (cycle_status == RUNNING)

    def body_fun(state):
        index, basis, z_basis, triangular, cosines, sines, rhs, residual_estimate, _ = state
        z = _gmres_precondition(precond, _tree_basis_get(basis, index))
        applied = _gmres_matvec(matvec, z)

        with jax.named_scope("solvax.gmres.arnoldi_reductions"):
            first = _tree_basis_dot(basis, applied, inner_product)
            applied = _tree_sub(applied, _tree_basis_sum(first, basis))
            second = _tree_basis_dot(basis, applied, inner_product)
            applied = _tree_sub(applied, _tree_basis_sum(second, basis))
            column = first + second
            next_norm = _tree_norm(applied, inner_product)

        column = column.at[index + 1].set(next_norm)
        h_unrot = column

        def apply_rotation(i, values):
            first_value, second_value = values[i], values[i + 1]
            return values.at[i].set(
                cosines[i] * first_value + sines[i] * second_value
            ).at[i + 1].set(
                -jnp.conj(sines[i]) * first_value + cosines[i] * second_value
            )

        column = _masked_rotations(apply_rotation, index, restart, column)
        cosine, sine, diagonal = _complex_givens(column[index], column[index + 1])
        column = column.at[index].set(diagonal).at[index + 1].set(0.0)
        rhs_value = rhs[index]
        rhs_next_i = cosine * rhs_value
        rhs_next_i1 = -jnp.conj(sine) * rhs_value
        estimate_cand = jnp.abs(rhs_next_i1)
        accept_step, next_status = _step_cycle_status(
            h_unrot, next_norm, diagonal, estimate_cand, tolerance, breakdown_scale
        )

        next_vector = jax.tree.map(
            lambda x: jnp.where(accept_step, x / jnp.where(next_norm > 0, next_norm, 1.0), 0.0),
            applied,
        )
        basis = _tree_basis_set(basis, index + 1, next_vector)
        if store_z:
            z_basis = _tree_basis_set(
                z_basis, index, jax.tree.map(lambda x: jnp.where(accept_step, x, 0.0), z)
            )
        triangular = triangular.at[:, index].set(jnp.where(accept_step, column[:restart], 0.0))
        cosines = cosines.at[index].set(cosine)
        sines = sines.at[index].set(sine)
        rhs = rhs.at[index].set(rhs_next_i).at[index + 1].set(rhs_next_i1)
        residual_estimate = jnp.where(accept_step, estimate_cand, residual_estimate)
        return (
            index + accept_step.astype(jnp.int32),
            basis,
            z_basis,
            triangular,
            cosines,
            sines,
            rhs,
            residual_estimate,
            next_status,
        )

    zero_i32 = jnp.zeros_like(beta, jnp.int32)
    initial = (
        zero_i32,
        basis,
        preconditioned,
        triangular,
        cosines,
        sines,
        rotated_rhs,
        beta,
        zero_i32,
    )
    if fixed_work:
        def scan_body(carry, index):
            active = (index < limit) & (carry[7] > tolerance) & (carry[8] == RUNNING)
            current = carry
            candidate = lax.cond(active, body_fun, lambda state: state, current)
            return candidate, None

        fixed_final, _ = lax.scan(
            scan_body, initial, jnp.arange(restart, dtype=jnp.int32)
        )
        used_count, basis, z_basis, triangular, _, _, rhs, _, cycle_status = fixed_final
    else:
        used_count, basis, z_basis, triangular, _, _, rhs, _, cycle_status = lax.while_loop(
            cond_fun, body_fun, initial
        )
    cycle_status = _resolve_cycle_status(
        cycle_status,
        precond,
        lambda: _tree_basis_get(basis, used_count),
        lambda v: _tree_norm(v, inner_product),
    )
    used = jnp.arange(restart) < used_count
    triangular = triangular + jnp.diag(jnp.where(used, 0.0, 1.0).astype(dtype))
    coefficients = solve_triangular(
        triangular, jnp.where(used, rhs[:restart], 0.0), lower=False
    )
    y_ok = jnp.all(jnp.isfinite(coefficients))
    safe_coefficients = jnp.where(y_ok, coefficients, 0.0)
    if store_z:
        correction = _tree_basis_sum(safe_coefficients, z_basis)
    else:
        # Only accepted vectors belong in the correction. The next normalized
        # vector can overflow when the inner product weights a component lightly.
        basis = _tree_basis_set(basis, used_count, jax.tree.map(jnp.zeros_like, residual))
        correction = _tree_basis_sum(safe_coefficients, jax.tree.map(lambda v: v[:restart], basis))
    return correction, used_count, cycle_status, y_ok


def _pytree_gmres(
    matvec: MatVec,
    b: PyTree,
    x0: PyTree,
    precond: MatVec,
    inner_product: InnerProduct,
    restart: int,
    tolerance: jax.Array,
    max_restarts: int,
    max_steps: int,
    dtype: jnp.dtype,
    zero_initial: bool,
    *,
    fixed_work: bool,
):
    """Restarted FGMRES implementation for matching pytree operands."""
    residual = b if zero_initial else _tree_sub(b, _gmres_matvec(matvec, x0))
    residual_norm = _tree_norm(residual, inner_product)
    status0 = _initial_status(residual_norm, tolerance)

    def cond_fun(state):
        _, _, _, iterations, cycles, status = state
        return (status == RUNNING) & (cycles < max_restarts) & (iterations < max_steps)

    def body_fun(state):
        x, residual, res_prev, iterations, cycles, _ = state
        beta = _tree_norm(residual, inner_product)
        step_limit = jnp.minimum(restart, max_steps - iterations)
        correction, used, cycle_status, y_ok = _pytree_fgmres_cycle(
            matvec, precond, inner_product, residual, beta,
            tolerance, restart, dtype, fixed_work=fixed_work, step_limit=step_limit
        )
        x_cand = _tree_add_scaled(x, 1.0, correction)
        r_cand = _tree_sub(b, _gmres_matvec(matvec, x_cand))
        res_cand = _tree_norm(r_cand, inner_product)
        cand_ok = jnp.isfinite(res_cand) & y_ok
        keep_res = cand_ok | (used == 0)
        x = jax.tree.map(lambda new, old: jnp.where(cand_ok, new, old), x_cand, x)
        residual = jax.tree.map(lambda new, old: jnp.where(keep_res, new, old), r_cand, residual)
        next_norm = jnp.where(keep_res, res_cand, res_prev)
        next_status = _classify_cycle_status(next_norm, tolerance, cycle_status, cand_ok)
        return (x, residual, next_norm, iterations + used, cycles + 1, next_status)

    count = jnp.zeros_like(residual_norm, jnp.int32)
    initial = (x0, residual, residual_norm, count, count, status0)
    if fixed_work:
        def scan_body(state, _):
            active = (state[-1] == RUNNING) & (state[3] < max_steps)
            return lax.cond(active, body_fun, lambda value: value, state), None

        final, _ = lax.scan(scan_body, initial, xs=None, length=max_restarts)
        x, _, residual_norm, iterations, _, status = final
    else:
        x, _, residual_norm, iterations, _, status = lax.while_loop(
            cond_fun, body_fun, initial
        )
    status = jnp.where(status == RUNNING, MAX_ITERATIONS, status).astype(jnp.int32)
    converged = (status == CONVERGED) | (status == HAPPY_BREAKDOWN)
    return KrylovSolution(x, residual_norm, iterations, converged, None, None, status)


def _gmres_impl(
    matvec: MatVec,
    b: PyTree,
    *,
    x0: PyTree | None = None,
    precond: MatVec | None = None,
    inner_product: InnerProduct | None = None,
    restart: int = 30,
    rtol: float = 1e-8,
    atol: float = 0.0,
    max_restarts: int | None = None,
    max_steps: int | None = None,
    fixed_work: bool = False,
    fixed_precond: bool = False,
    axis_name: str | None = None,
) -> KrylovSolution:
    """Restarted flexible GMRES with right preconditioning.

    Solves ``A x = b`` for a matrix-free operator, stopping when
    ``||b - A x|| <= max(atol, rtol * ||b||)``. Fully jit-able: all loop
    state has fixed shapes (the Krylov basis is zero-padded to the cycle
    size and early convergence exits via ``lax.while_loop``).

    The iteration is structure-preserving: scalars, arrays of any rank, and
    arbitrary pytrees are all iterated in their own layout, so a
    multidimensional state (species, speed, pitch, and two angles, say)
    never has to be raveled and unraveled around each operator application.
    Flat ``(n,)`` arrays take a dedicated matrix path.

    Args:
        matvec: the operator ``v -> A v`` on an array or pytree; must be pure
            JAX (traceable) and preserve the input structure. Outside ``jax.jit`` the function is
            traced on every call. New arrays reuse the compiled solve, unless the
            function is itself jitted. A new Python or NumPy scalar compiles
            again, so pass such a value as ``jnp.asarray(value)``. Every call compiles
            with ``jax.debug.callback``, and with a ``jax.pure_callback`` whose host
            function is a new object, such as a lambda or a method like ``A.dot``
            written inside ``matvec``.
        b: right-hand side: a scalar, an array of any rank, or a pytree.
            Pytree leaves must have one common inexact dtype.
        x0: initial guess (defaults to zeros).
        precond: right preconditioner ``v -> M^{-1} v`` (defaults to the
            identity). May be flexible, i.e. nonlinear or changing between
            inner steps. The update uses the stored preconditioned
            vectors. Without a preconditioner only ``V`` is stored.
        inner_product: optional ``(left, right) -> scalar`` product used for
            PyTree Arnoldi projections and norms. Defaults to the Euclidean
            product. Supplying it also selects the PyTree path for array inputs.
        restart: static Arnoldi cycle size ``m``.
        rtol: relative tolerance on ``||b||``.
        atol: absolute tolerance floor.
        max_restarts: optional static maximum number of cycles. Defaults to 50
            when ``max_steps`` is omitted, and otherwise bounds cycles alongside
            ``max_steps``.
        max_steps: optional static upper bound on total Arnoldi iterations
            across all cycles. The final cycle uses at most the remaining step
            budget rather than rounding up to ``restart``.
        fixed_work: execute every statically configured Arnoldi and restart
            slot with converged updates masked. This replaces data-dependent
            ``while_loop`` control flow with reverse-mode-compatible
            ``scan`` control flow for bounded-cost embedding in an outer scan.
        fixed_precond: declare ``precond`` a fixed linear map. The flat path
            then keeps only the ``V`` basis and applies ``M^{-1}`` once more
            per cycle to form the update, halving the basis memory; the
            iterates match the flexible ones to roundoff. Leave ``False``
            for a flexible (nonlinear or varying) preconditioner, and for a
            nearly singular one: forming ``M^{-1}(V y)`` amplifies roundoff
            by ``||M^{-1}||`` (a 1e8 gain made a cycle diverge).
        axis_name: mesh axis that splits a flat ``b`` inside ``shard_map``
            (called with ``check_vma=False``). ``b``, ``x0`` and the operands
            of ``matvec`` and ``precond`` are then local shards, and an
            iteration makes two reductions: the first Gram-Schmidt pass, and
            the second one together with the norm. For arrays of higher rank
            or pytrees use ``inner_product``.

    Returns:
        A :class:`KrylovSolution` with ``recycle=None``.
    """
    cycle_size, max_cycles, step_budget = _resolve_budget(
        restart, max_restarts, max_steps, fixed_work=fixed_work
    )
    if axis_name is not None and (inner_product is not None or jnp.ndim(b) != 1):
        raise ValueError("axis_name needs a flat array b and no inner_product")
    if (inner_product is not None or jax.tree.structure(b) != jax.tree.structure(0)
            or jnp.ndim(b) != 1):
        b = jax.tree.map(jnp.asarray, b)
        structure = jax.tree.structure(b)
        leaves = jax.tree.leaves(b)
        if not leaves:
            raise ValueError("b must contain at least one array leaf")
        dtype = jnp.result_type(*[leaf.dtype for leaf in leaves])
        if not jnp.issubdtype(dtype, jnp.inexact) or any(
            leaf.dtype != dtype for leaf in leaves
        ):
            raise ValueError("pytree leaves must have one common inexact dtype")
        zero_initial = x0 is None
        if zero_initial:
            x0 = jax.tree.map(jnp.zeros_like, b)
        elif jax.tree.structure(x0) != structure:
            raise ValueError("x0 and b must have identical pytree structure")
        else:
            x0 = jax.tree.map(lambda x: jnp.asarray(x, dtype), x0)
        precond = _identity if precond is None else precond
        inner_product = _tree_dot if inner_product is None else inner_product
        tol = jnp.maximum(atol, rtol * _tree_norm(b, inner_product))
        return _pytree_gmres(
            matvec, b, x0, precond, inner_product, cycle_size, tol,
            max_cycles, step_budget, dtype, zero_initial, fixed_work=fixed_work
        )

    b = jnp.asarray(b)
    n = b.shape[0]
    zero_initial = x0 is None
    x0 = jnp.zeros_like(b) if x0 is None else jnp.asarray(x0)
    precond = _identity if precond is None else precond
    tol = jnp.maximum(atol, rtol * _array_norm(b, axis_name))

    empty = jnp.zeros((n, 0), b.dtype)
    x, res, iters, converged, _, _, _, status = _restarted(
        matvec, b, x0, precond, cycle_size, tol, max_cycles, step_budget,
        empty, empty, jnp.int32(0), recycling="none",
        fixed_work=fixed_work, zero_initial=zero_initial,
        fixed_precond=fixed_precond, axis_name=axis_name,
    )
    return KrylovSolution(x, res, iters, converged, None, None, status)


def _gcrot_impl(
    matvec: MatVec,
    b: jax.Array,
    *,
    x0: jax.Array | None = None,
    precond: MatVec | None = None,
    m: int = 30,
    k: int = 10,
    rtol: float = 1e-8,
    atol: float = 0.0,
    max_restarts: int | None = None,
    max_steps: int | None = None,
    recycle: tuple[jax.Array, jax.Array] | None = None,
    recycle_strategy: str = "fifo",
    fixed_precond: bool = False,
) -> KrylovSolution:
    """GCROT(m, k)-style FGMRES with Krylov subspace recycling.

    Like :func:`gmres`, but maintains a recycle pair ``(C, U)`` with
    ``A U = C`` that deflates the operator between restarts and can be
    carried across solves in a slowly-varying sequence (parameter
    continuation): pass ``solution.recycle`` of one solve as ``recycle=``
    of the next. On warm start ``A U`` is recomputed for the current
    operator and the pair is re-orthonormalized by thin QR (rank-deficient
    columns (e.g. zero padding from a short previous solve) are dropped),
    so a stale pair is always consistent, merely less effective.

    Two strategies decide *what* the recycle space keeps:

    - ``"fifo"`` (default) inserts one direction per cycle, the cycle's own
      optimal correction, normalized, into fixed-shape ``(n, k)`` storage.
      It is cheap, O(nk), and retains what restarting would otherwise throw
      away, but it deflates slowly-converging eigenmodes only indirectly.
    - ``"harmonic"`` is deflated restarting (GCRO-DR, Parks et al. 2006):
      each cycle recomputes the pair from the ``k`` harmonic Ritz pairs of
      smallest magnitude, which approximate the eigenvalues nearest the
      origin, the ones that actually stall a restarted method. The
      eigenproblem is ``m x m`` dense and the new pair is reconstructed from
      the Arnoldi relation, so no extra operator applications are needed.
      Because the eigenproblem is posed over the current cycle's Krylov
      space rather than over the space augmented by ``U``, the previously
      recycled directions influence it only through the deflated operator.
      This strategy calls :func:`jax.numpy.linalg.eig`, which JAX implements
      on CPU, and is not intended to be differentiated through, take
      gradients with :func:`solvax.implicit.linear_solve`, which needs no
      derivative of the solver.

    Like :func:`gmres`, the iteration preserves the operand's shape: an
    array of any rank is handed to ``matvec`` and ``precond`` in its own
    layout, so a multidimensional state needs no ravel/unravel around each
    application. The recycle pair itself is stored as flat ``(n, k)``
    columns, since it is a *basis*, not a state. Multi-leaf pytrees are not
    supported here, use :func:`gmres`, which is pytree-native.

    Args:
        matvec: the operator ``v -> A v``, on arrays shaped like ``b``;
            traced on every call, as in :func:`gmres`.
        b: right-hand side, an array of any rank; ``n`` below is its size.
        x0: initial guess (defaults to zeros).
        precond: right preconditioner ``v -> M^{-1} v`` (identity default).
        m: static inner FGMRES cycle size.
        k: static number of recycle directions kept.
        rtol: relative tolerance on ``||b||``.
        atol: absolute tolerance floor.
        max_restarts: optional static maximum number of outer cycles. Defaults
            to 50 when ``max_steps`` is omitted.
        max_steps: optional static upper bound on total Arnoldi iterations
            across all cycles.
        recycle: optional ``(C, U)`` pair of shape ``(n, k)`` from a
            previous :class:`KrylovSolution` to warm-start deflation.
        recycle_strategy: ``"fifo"`` or ``"harmonic"``, as above.
        fixed_precond: declare ``precond`` a fixed linear map. The cycle
            then keeps only the ``V`` basis and applies ``M^{-1}`` once more
            per cycle to form the update, halving the basis memory (``"harmonic"``
            still keeps ``Z`` for its eigenproblem when there is a
            preconditioner); the
            iterates match the flexible ones to roundoff. Leave ``False``
            for a flexible (nonlinear or varying) preconditioner, and for a
            nearly singular one: forming ``M^{-1}(V y)`` amplifies roundoff
            by ``||M^{-1}||`` (a 1e8 gain made a cycle diverge).

    Returns:
        A :class:`KrylovSolution` whose ``x`` has the shape of ``b`` and
        whose ``recycle`` field holds the updated ``(C, U)`` pair,
        zero-padded to shape ``(n, k)``.
    """
    if recycle_strategy not in ("fifo", "harmonic"):
        raise ValueError(
            f"unknown recycle_strategy {recycle_strategy!r}; "
            "expected 'fifo' or 'harmonic'"
        )
    if k < 0:
        raise ValueError(f"k must be non-negative, got {k}")
    if recycle_strategy == "harmonic" and k > m:
        raise ValueError("harmonic recycling needs k <= m")
    cycle_size, max_cycles, step_budget = _resolve_budget(
        m,
        max_restarts,
        max_steps,
        fixed_work=False,
        min_cycle_size=k if recycle_strategy == "harmonic" else 1,
    )
    if jax.tree.structure(b) != jax.tree.structure(0):
        raise ValueError(
            "gcrot operates on a single array; use gmres for multi-leaf pytrees"
        )
    b = jnp.asarray(b)
    shape = b.shape
    if b.ndim != 1:
        # Keep the caller's layout: the operator and preconditioner always see
        # the state's own shape, and only the Krylov bookkeeping is flat.
        matvec = _reshaped(matvec, shape)
        precond = None if precond is None else _reshaped(precond, shape)
        b = b.reshape(-1)
        x0 = None if x0 is None else jnp.asarray(x0).reshape(-1)
    n = b.shape[0]
    dtype = b.dtype
    zero_initial = x0 is None
    x0 = jnp.zeros_like(b) if x0 is None else jnp.asarray(x0)
    precond = _identity if precond is None else precond
    tol = jnp.maximum(atol, rtol * _array_norm(b))

    if recycle is not None:
        C_in, U_in = recycle
        if C_in.shape != (n, k) or U_in.shape != (n, k):
            raise ValueError(
                f"recycle pair must have shape {(n, k)}, got "
                f"{C_in.shape} and {U_in.shape}"
            )
    if recycle is None or k == 0:
        C = U = jnp.zeros_like(b, dtype, shape=(n, k))
        fill = jnp.zeros_like(b, jnp.int32, shape=())
        drift = jnp.zeros_like(b, jnp.real(b).dtype, shape=())
    else:
        # Re-establish A U = C for the *current* operator (Parks et al.
        # 2006, section 4): W = A U, thin QR W = Q R, then C <- Q,
        # U <- U R^{-1}. Numerically rank-deficient columns (zero padding
        # from an early-converged previous solve) are masked out and
        # sorted to the back so FIFO insertion refills them first.
        U_in = jnp.asarray(U_in, dtype)
        W = jnp.stack([_gmres_matvec(matvec, U_in[:, i]) for i in range(k)], axis=1)
        C, U, fill = _orthonormalize_recycle(W, U_in, n * jnp.finfo(dtype).eps)
        # Operator-drift diagnostic: how far the current operator moved the
        # recycled space, as the mean sine of the principal angles between the
        # old filled image columns and the new span.
        #
        # This is deliberately computed from singular values rather than from
        # per-column projected residuals. Principal angles are a property of
        # the two subspaces; the mean of ||(I - C C^H) c_i|| over a basis is
        # not -- mix the columns by a unitary and the subspace is unchanged
        # while that average moves. Measured on random 4-dimensional subspaces
        # of R^40, a unitary remixing shifted the per-column average by 1e-4
        # while the singular-value form held to 1e-16. A reduced SVD of the
        # n-by-k residual avoids n-by-n workspace, with k the recycle dimension.
        C_in = jnp.asarray(recycle[0], dtype)
        filled = jnp.linalg.norm(C_in, axis=0) > 0.5
        # Zero-padded columns must not enter the overlap; they would register
        # as a right angle and inflate the drift.
        masked = jnp.where(filled[None, :], C_in, 0.0)
        # The singular values of the *projected residual* are the sines
        # directly. Going through cosines and sqrt(1 - c^2) instead would
        # cancel catastrophically exactly where this diagnostic is used: for
        # two nearly equal subspaces every cosine is near one, and the
        # subtraction throws away half the digits -- an unchanged subspace
        # measured 1.6e-08 rather than zero. The residual form has no such
        # cancellation and stays basis-independent, because right-multiplying
        # by a unitary leaves singular values alone.
        residual_cols = masked - C @ (_adjoint(C) @ masked)
        # Thin QR first, so the SVD only ever sees the k-by-k factor: a
        # direct SVD of the n-by-k residual asked a backend for an n-by-n
        # workspace (113 GB on a 119k-unknown deck). Same singular values.
        _, r_cols = jnp.linalg.qr(residual_cols, mode="reduced")
        sines = jnp.linalg.svd(r_cols, compute_uv=False)
        count = jnp.maximum(jnp.sum(filled), 1)
        # Only the leading `count` values belong to filled columns; the rest
        # are structural zeros from the padding.
        keep = jnp.arange(sines.shape[0]) < count
        drift = (jnp.sum(jnp.where(keep, sines, 0.0)) / count).real
    x, res, iters, converged, C, U, _, status = _restarted(
        matvec, b, x0, precond, cycle_size, tol, max_cycles, step_budget, C, U, fill,
        recycling=recycle_strategy, fixed_work=False, zero_initial=zero_initial,
        fixed_precond=fixed_precond,
    )
    return KrylovSolution(x.reshape(shape), res, iters, converged, (C, U), drift, status)


gmres = reuse_compile(
    _gmres_impl,
    ("precond", "inner_product"),
    ("restart", "max_restarts", "max_steps", "fixed_work", "fixed_precond", "axis_name"),
)
gcrot = reuse_compile(
    _gcrot_impl,
    ("precond",),
    ("m", "k", "max_restarts", "max_steps", "recycle_strategy", "fixed_precond"),
)
