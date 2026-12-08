"""Backend-aware batched tridiagonal solve (Thomas / cuSPARSE fast paths).

A scalar tridiagonal system ``lower[j] x[j-1] + diag[j] x[j] + upper[j]
x[j+1] = rhs[j]`` is the banded special case ``lower_bw = upper_bw = 1`` of
:mod:`solvax.banded`, but it is common and structured enough to deserve a
dedicated, hardware-aware fast path, this module specializes it. The system
lives on the **leading** axis; every trailing axis of ``rhs`` (extra columns,
stacked fields, batch dimensions) is solved simultaneously in one call, which
is exactly the layout that maps a stack of independent tridiagonal systems
onto the vendor batched kernels without an outer :func:`jax.vmap`.

Two backends, selected per *lowering platform* at trace time:

- **Thomas** (``method="thomas"``): the classic two-sweep elimination

      c'[0] = upper[0] / diag[0],           d'[0] = rhs[0] / diag[0],
      c'[j] = upper[j] / (diag[j] - lower[j] c'[j-1]),
      d'[j] = (rhs[j] - lower[j] d'[j-1]) / (diag[j] - lower[j] c'[j-1]),
      x[n-1] = d'[n-1],   x[j] = d'[j] - c'[j] x[j+1],

  implemented as two ``jax.lax.scan`` sweeps over the radial axis with a
  ``sqrt(eps)*||A||`` guard on vanishing pivots. Fully jit/vmap/grad-transparent
  and, because the arithmetic is fixed, **bitwise reproducible**, the CPU
  path.

- **Fused** (``method="lax"``): XLA's batched
  :func:`jax.lax.linalg.tridiagonal_solve` (cuSPARSE ``gtsv2`` on CUDA,
  LAPACK ``gtsv`` on CPU). On a GPU the ``n`` sequential scan steps of Thomas
  serialize into ``n`` kernel launches (latency-bound, independent of how many
  columns ride along), so vendor kernels can be faster for sufficiently large systems.
  Short systems can instead be dominated by vendor launch overhead.
  Numerically equivalent to Thomas (same solution to roundoff) but not
  bit-identical.

``method="auto"`` (default) uses :func:`jax.lax.platform_dependent` to pick
Thomas when the code lowers for CPU (bit parity, honouring a
``JAX_PLATFORMS=cpu`` / :func:`jax.default_device` pin even on an accelerator
host) and the fused kernel everywhere else. Systems with fewer than three rows
always use Thomas, the cuSPARSE kernel requires ``n >= 3``.

This solver is a drop-in preconditioner core: hand ``lambda r:
tridiagonal_solve(lower, diag, upper, r)`` to :func:`solvax.precond.
coarse_operator` or use it as a line solve inside
:func:`solvax.precond.line_smoother`.

References
----------
- L. H. Thomas, *Elliptic Problems in Linear Difference Equations over a
  Network*, Watson Sci. Comput. Lab. Report, Columbia University (1949).
  Describes the tridiagonal elimination algorithm.
- G. H. Golub & C. F. Van Loan, *Matrix Computations*, 4th ed., section 4.3
  (tridiagonal / banded Gaussian elimination).
- NVIDIA cuSPARSE ``gtsv2`` batched tridiagonal solver, exposed in JAX as
  :func:`jax.lax.linalg.tridiagonal_solve`.
- W. H. Press et al., *Numerical Recipes*, 3rd ed., section 2.7.3, cyclic
  tridiagonal systems as a rank-one correction.
"""

from __future__ import annotations

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax._src.core import trace_state_clean

try:  # jax >= 0.4.16: per-lowering-platform branch selection.
    from jax.lax import platform_dependent as _platform_dependent
except ImportError:  # pragma: no cover - very old jax
    _platform_dependent = None


def _concrete_platform(leaves):
    """The one platform of concrete arrays outside any trace, else ``None``."""
    # No public JAX API reports an active trace at both 0.4.38 and 0.12.
    if not trace_state_clean() or not leaves:
        return None
    if any(isinstance(x, jax.core.Tracer) or not hasattr(x, "devices") for x in leaves):
        return None
    devices = [device for x in leaves for device in x.devices()]
    if len({device.platform for device in devices}) != 1:
        return None
    platform = devices[0].platform
    if platform == "gpu":  # platform_dependent names the GPU runtime
        version = devices[0].client.platform_version.lower()
        platform = "rocm" if "rocm" in version else "cuda"
    return platform


def _dispatch(*args, **branches):
    """``platform_dependent`` that reads the platform on the host for concrete arrays.

    Outside a trace, ``jax.lax.platform_dependent`` computes the platform index
    on the device and copies it back: one blocking transfer per call. Concrete
    arrays on one platform already name it, so the branch is chosen from it.
    Inside a trace, even on closed-over arrays, and for inputs on several
    platforms, the choice is left to ``platform_dependent``.
    """
    platform = _concrete_platform(jax.tree.leaves(args))
    if platform is None:
        return _platform_dependent(*args, **branches)
    return branches.get(platform, branches["default"])(*args)


def _pivot_guard(*arrays: jax.Array) -> jax.Array:
    """Scale- and dtype-aware substitute for a vanishing pivot.

    A fixed ``1e-12`` is neither: it is enormous next to a float32 system whose
    entries are of order one, and negligible next to a float64 system scaled to
    ``1e12``, so the same constant is simultaneously too aggressive and too
    timid depending on the caller. The guard is instead ``sqrt(eps)`` of the
    working dtype times the largest coefficient magnitude, which is the same
    rule the banded factorization already uses for its static-pivot floor, and
    which tracks both the precision and the scaling of the problem it is
    handed. A system of all zeros has no scale to borrow, so the dtype's own
    ``sqrt(eps)`` is the floor.
    """
    dtype = jnp.result_type(*arrays)
    real_dtype = jnp.zeros((), dtype).real.dtype
    # Reduce along the solve axis only, never over the batch axes. A global
    # maximum would be an all-reduce the moment the batch is sharded across
    # devices, which turns a collective-free banded solve into a communicating
    # one -- `test_sharded_batched_tridiagonal_is_collective_free...` catches
    # exactly that, and caught this. Reducing along axis 0 is local to each
    # shard, and it is also the better quantity: each system in the batch gets
    # a guard scaled to its own coefficients rather than to the largest system
    # anywhere in the batch.
    scale = None
    for array in arrays:
        column_max = jnp.max(jnp.abs(jnp.asarray(array)), axis=0)
        scale = column_max if scale is None else jnp.maximum(scale, column_max)
    root_eps = jnp.asarray(jnp.sqrt(jnp.finfo(real_dtype).eps), real_dtype)
    return jnp.maximum(root_eps * scale, root_eps).astype(dtype)


class TridiagonalSolveDiagnostics(NamedTuple):
    """Per-coefficient-column diagnostics from a checked tridiagonal solve.

    ``minimum_relative_pivot`` and the boolean fields have shape
    ``diag.shape[1:]``.  Extra right-hand-side axes are reduced when evaluating
    ``relative_residual`` so a coefficient column has one conservative status.

    Attributes:
        minimum_relative_pivot: smallest ``|modified pivot| / |diag|`` along the system
            axis (``inf`` where the diagonal is zero but the pivot is not, ``0`` where
            both are zero).
        relative_residual: normwise backward residual
            ``max|A x - rhs| / (max|rhs| + (max|diag| + max|lower| + max|upper|) max|x|)``,
            maxima over the system axis and any extra right-hand-side axes; the raw
            ``max|A x - rhs|`` where that denominator is zero.
        well_conditioned: ``True`` where every modified pivot is finite and exceeds
            ``pivot_rtol * |diag|``.
        residual_acceptable: ``True`` where ``relative_residual`` is finite and at most
            ``residual_rtol``.
        fallback_used: ``True`` where the column failed either check and the fallback
            replaced its solution; always ``False`` with ``fallback="none"``.
    """

    minimum_relative_pivot: jax.Array
    relative_residual: jax.Array
    well_conditioned: jax.Array
    residual_acceptable: jax.Array
    fallback_used: jax.Array


class TridiagonalSolveResult(NamedTuple):
    """Solution and diagnostics returned by :func:`tridiagonal_solve_checked`.

    Attributes:
        solution: solution array with the shape of ``rhs``; columns that failed the
            checks are replaced according to the ``fallback`` policy.
        diagnostics: per-coefficient-column :class:`TridiagonalSolveDiagnostics`.
    """

    solution: jax.Array
    diagnostics: TridiagonalSolveDiagnostics


class TridiagonalFactors(NamedTuple):
    """Reusable Thomas factors from :func:`tridiagonal_factor`.

    Every array has the coefficient-system shape ``(n, *columns)``. The exact
    broadcast coefficient bands are retained so a checked factored solve
    certifies the operator supplied by the caller rather than a
    floating-point reconstruction of it. Keeping only arrays in the factor
    object makes it transparent to ``jit``, ``vmap``, and differentiation.

    Attributes:
        lower: sub-diagonal broadcast to ``diag``'s shape and the common dtype.
        diagonal: main diagonal in the common dtype.
        upper: super-diagonal broadcast to ``diag``'s shape and the common dtype.
        normalized_upper: Thomas multipliers ``c'[j] = upper[j] / pivots[j]``.
        pivots: modified pivots used by the solve; exact zeros are replaced by the
            ``sqrt(eps)``-scaled guard.
        unregularized_pivots: the same modified pivots before the zero guard, used
            by the checked solve's pivot test.
    """

    lower: jax.Array
    diagonal: jax.Array
    upper: jax.Array
    normalized_upper: jax.Array
    pivots: jax.Array
    unregularized_pivots: jax.Array


def tridiagonal_factor(
    lower: jax.Array,
    diag: jax.Array,
    upper: jax.Array,
) -> TridiagonalFactors:
    """Factor a batched scalar tridiagonal system for repeated solves.

    The system follows :func:`tridiagonal_solve`'s leading-axis layout. The
    returned Thomas factors can be applied to any number of right-hand sides
    with :func:`tridiagonal_solve_factored`, avoiding the elimination sweep
    whenever the coefficient bands are unchanged.

    Args:
        lower: sub-diagonal, ``lower[0]`` ignored; broadcastable to ``diag``.
        diag: main diagonal of shape ``(n, *columns)``.
        upper: super-diagonal, ``upper[-1]`` ignored; broadcastable to ``diag``.

    Returns:
        :class:`TridiagonalFactors` with every array of shape ``diag.shape`` in the
        common dtype of the three bands.
    """
    lower, diag, upper = map(jnp.asarray, (lower, diag, upper))
    lower = jnp.broadcast_to(lower, diag.shape)
    upper = jnp.broadcast_to(upper, diag.shape)
    dtype = jnp.result_type(lower, diag, upper)
    lower, diag, upper = (value.astype(dtype) for value in (lower, diag, upper))
    if diag.shape[0] == 0:
        return TridiagonalFactors(lower, diag, upper, upper, diag, diag)

    eps = _pivot_guard(diag, lower, upper)
    pivot0 = jnp.where(diag[0] != 0.0, diag[0], eps)
    upper0 = upper[0] / pivot0

    def eliminate(previous, values):
        upper_j, diagonal_j, lower_j = values
        unregularized = diagonal_j - previous * lower_j
        pivot = jnp.where(unregularized != 0.0, unregularized, eps)
        normalized = upper_j / pivot
        return normalized, (normalized, pivot, unregularized)

    _, (upper_rest, pivot_rest, unregularized_rest) = _sweep(
        eliminate, upper0, (upper[1:], diag[1:], lower[1:])
    )
    normalized_upper = jnp.concatenate((upper0[None], upper_rest))
    pivots = jnp.concatenate((pivot0[None], pivot_rest))
    unregularized_pivots = jnp.concatenate((diag[:1], unregularized_rest))
    return TridiagonalFactors(
        lower, diag, upper, normalized_upper, pivots, unregularized_pivots
    )


def tridiagonal_solve_factored(
    factors: TridiagonalFactors,
    rhs: jax.Array,
) -> jax.Array:
    """Solve with reusable factors returned by :func:`tridiagonal_factor`.

    ``rhs`` must begin with the factor-system shape and may append any number
    of trailing right-hand-side axes. The solve is a pair of linear scans and
    remains compatible with ``jit``, ``vmap``, and differentiation through
    both the factors and the right-hand side.

    Args:
        factors: factors from :func:`tridiagonal_factor`.
        rhs: right-hand side of shape ``(n, *columns)`` or
            ``(n, *columns, *fields)``.

    Returns:
        Solution with the shape of ``rhs`` in the common dtype of factors and
        ``rhs``.

    Raises:
        ValueError: if ``rhs`` does not begin with the factor shape.
    """
    lower, _, _, normalized_upper, pivots, _ = map(jnp.asarray, factors)
    rhs = jnp.asarray(rhs)
    if rhs.ndim < pivots.ndim or rhs.shape[: pivots.ndim] != pivots.shape:
        raise ValueError("rhs must begin with the tridiagonal factor shape")
    if rhs.shape[0] == 0:
        return rhs

    dtype = jnp.result_type(lower, normalized_upper, pivots, rhs)
    lower = lower.astype(dtype)
    normalized_upper = normalized_upper.astype(dtype)
    pivots = pivots.astype(dtype)
    rhs = rhs.astype(dtype)
    if rhs.ndim > pivots.ndim:
        expand = (1,) * (rhs.ndim - pivots.ndim)
        lower = lower.reshape(lower.shape + expand)
        normalized_upper = normalized_upper.reshape(normalized_upper.shape + expand)
        pivots = pivots.reshape(pivots.shape + expand)

    first = rhs[0] / pivots[0]

    def forward(previous, values):
        lower_j, pivot_j, rhs_j = values
        result = (rhs_j - previous * lower_j) / pivot_j
        return result, result

    _, rest = _sweep(forward, first, (lower[1:], pivots[1:], rhs[1:]))
    values = jnp.concatenate((first[None], rest))

    def backward(following, values):
        upper_j, value_j = values
        result = value_j - upper_j * following
        return result, result

    _, body = _sweep(
        backward,
        values[-1],
        (normalized_upper[:-1], values[:-1]),
        reverse=True,
    )
    return jnp.concatenate((body, values[-1:]))


def tridiagonal_solve_factored_checked(
    factors: TridiagonalFactors,
    rhs: jax.Array,
    *,
    pivot_rtol: float = 1.0e-8,
    residual_rtol: float = 1.0e-8,
    fallback: str = "identity",
) -> TridiagonalSolveResult:
    """Solve from reusable factors and certify the original system.

    This is the repeated-right-hand-side counterpart of
    :func:`tridiagonal_solve_checked`. The factor object retains the exact
    coefficient bands and unregularized modified pivots for the same pivot and
    backward-residual checks, without repeating coefficient elimination.

    Args:
        factors: factors from :func:`tridiagonal_factor`.
        rhs: right-hand side of shape ``(n, *columns)`` or
            ``(n, *columns, *fields)``.
        pivot_rtol: a column is well conditioned only if every unregularized pivot
            satisfies ``|pivot| > pivot_rtol * |diag|``; must be non-negative.
        residual_rtol: largest accepted normwise backward residual; must be
            non-negative.
        fallback: what a failing column returns: ``"identity"`` (its ``rhs``),
            ``"nan"`` (NaNs) or ``"none"`` (the unmodified solution).

    Returns:
        :class:`TridiagonalSolveResult` with the (possibly replaced) solution and
        per-column diagnostics.

    Raises:
        ValueError: for a negative tolerance or an unknown ``fallback``.
    """
    _validate_checked_policy(pivot_rtol, residual_rtol, fallback)
    lower, diagonal, upper, _, _, unregularized_pivots = map(jnp.asarray, factors)
    rhs = jnp.asarray(rhs)
    solution = tridiagonal_solve_factored(factors, rhs)
    return _checked_tridiagonal_result(
        solution,
        lower,
        diagonal,
        upper,
        rhs,
        unregularized_pivots,
        pivot_rtol=pivot_rtol,
        residual_rtol=residual_rtol,
        fallback=fallback,
    )


def tridiagonal_solve(
    lower: jax.Array,
    diag: jax.Array,
    upper: jax.Array,
    rhs: jax.Array,
    *,
    method: str = "auto",
) -> jax.Array:
    r"""Solve a batched scalar tridiagonal system along the leading axis.

    Solves ``lower[j] x[j-1] + diag[j] x[j] + upper[j] x[j+1] = rhs[j]`` for
    ``j = 0 .. n-1`` (with ``lower[0]`` and ``upper[-1]`` ignored), for every
    trailing column of ``rhs`` at once. The band arrays ``lower``, ``diag``,
    ``upper`` share the *system* shape (leading axis ``n`` plus any batch
    columns); ``rhs`` may carry **extra trailing axes** beyond that shape.
    The solver handles stacked right-hand sides or fields in one pass.
    Real bands with a complex ``rhs`` use independent real and imaginary solves,
    preserving real storage and fused accelerator kernels. Genuinely complex
    bands use the portable Thomas implementation.

    Args:
        lower: sub-diagonal, couples row ``j`` to ``j-1``; ``lower[0]``
            ignored. Shape broadcastable to ``diag``.
        diag: main diagonal; its shape ``(n, *columns)`` defines the system
            extent.
        upper: super-diagonal, couples row ``j`` to ``j+1``; ``upper[-1]``
            ignored. Shape broadcastable to ``diag``.
        rhs: right-hand side, shape ``diag.shape`` or ``diag.shape + fields``.
        method: backend selection.

            - ``"thomas"``: two-sweep ``lax.scan`` Thomas (bit-reproducible
              CPU path).
            - ``"lax"``: fused :func:`jax.lax.linalg.tridiagonal_solve`
              (cuSPARSE on GPU).
            - ``"auto"`` (default): Thomas when lowering for CPU, fused
              otherwise, chosen with :func:`jax.lax.platform_dependent`;
              systems with ``n < 3`` always use Thomas.

            Complex coefficient matrices use Thomas for every method because
            the fused JAX primitive is real-only on supported JAX releases.

    Returns:
        The solution with the same shape as ``rhs``.

    Raises:
        ValueError: if ``method`` is not one of ``"auto"``, ``"thomas"``,
            ``"lax"``.
    """
    lower, diag, upper, rhs = map(jnp.asarray, (lower, diag, upper, rhs))
    lower = jnp.broadcast_to(lower, diag.shape)
    upper = jnp.broadcast_to(upper, diag.shape)
    n_rows = int(rhs.shape[0])
    if n_rows == 0:
        return rhs
    if method not in ("auto", "thomas", "lax"):
        raise ValueError(f"unknown method {method!r}; expected 'auto', 'thomas' or 'lax'")

    band_dtype = jnp.result_type(lower, diag, upper)
    bands_are_complex = jnp.issubdtype(band_dtype, jnp.complexfloating)
    rhs_is_complex = jnp.issubdtype(rhs.dtype, jnp.complexfloating)
    if rhs_is_complex and not bands_are_complex:
        # A real matrix acts independently on the real and imaginary parts.
        dtype = jnp.result_type(lower, diag, upper, rhs.real)
        bands = tuple(value.astype(dtype) for value in (lower, diag, upper))

        def solve(value):
            return tridiagonal_solve(*bands, value.astype(dtype), method=method)

        return lax.complex(solve(rhs.real), solve(rhs.imag))

    dtype = jnp.result_type(lower, diag, upper, rhs)
    lower = lower.astype(dtype)
    diag = diag.astype(dtype)
    upper = upper.astype(dtype)
    rhs = rhs.astype(dtype)
    if bands_are_complex or method == "thomas" or n_rows < 3:
        return _thomas_solve(lower, diag, upper, rhs)
    if method == "lax":
        return _lax_solve(lower, diag, upper, rhs)
    if _platform_dependent is not None:
        return _dispatch(lower, diag, upper, rhs, cpu=_thomas_solve, default=_lax_solve)
    if jax.default_backend() == "cpu":  # pragma: no cover - old-jax fallback
        return _thomas_solve(lower, diag, upper, rhs)
    return _lax_solve(lower, diag, upper, rhs)  # pragma: no cover


def tridiagonal_solve_checked(
    lower: jax.Array,
    diag: jax.Array,
    upper: jax.Array,
    rhs: jax.Array,
    *,
    method: str = "auto",
    pivot_rtol: float = 1.0e-8,
    residual_rtol: float = 1.0e-8,
    fallback: str = "identity",
) -> TridiagonalSolveResult:
    r"""Solve and guard a batched tridiagonal preconditioner.

    The ordinary direct solve intentionally retains its historical behavior.
    This opt-in interface checks Thomas elimination on the
    coefficient bands, evaluates the smallest modified pivot relative to the
    corresponding original diagonal, and verifies a normwise backward
    residual.  A failed coefficient column can then be replaced by the
    identity action instead of injecting an arbitrarily amplified but finite
    update into an outer nonlinear or Krylov iteration.

    ``fallback="identity"`` is intended for preconditioners: unsafe columns
    return their original right-hand side.  ``"nan"`` makes failure visible to
    a caller's non-finite guard, while ``"none"`` reports diagnostics without
    altering the direct solution.

    Diagnostics are per coefficient column (``diag.shape[1:]``); any extra
    right-hand-side axes are reduced conservatively.  The operation remains
    compatible with ``jit``, ``vmap``, and differentiation away from the
    discrete fallback boundary.

    Args:
        lower: sub-diagonal, ``lower[0]`` ignored; broadcastable to ``diag``.
        diag: main diagonal of shape ``(n, *columns)``.
        upper: super-diagonal, ``upper[-1]`` ignored; broadcastable to ``diag``.
        rhs: right-hand side, shape ``diag.shape`` or ``diag.shape + fields``.
        method: backend of the direct solve, as in :func:`tridiagonal_solve`.
        pivot_rtol: a column is well conditioned only if every modified pivot
            satisfies ``|pivot| > pivot_rtol * |diag|``; must be non-negative.
        residual_rtol: largest accepted normwise backward residual; must be
            non-negative.
        fallback: what a failing column returns: ``"identity"`` (its ``rhs``),
            ``"nan"`` (NaNs) or ``"none"`` (the unmodified solution).

    Returns:
        :class:`TridiagonalSolveResult` with the (possibly replaced) solution of
        ``rhs``'s shape and per-column diagnostics.

    Raises:
        ValueError: for a negative tolerance or an unknown ``fallback``.
    """
    _validate_checked_policy(pivot_rtol, residual_rtol, fallback)
    lower, diag, upper, rhs = map(jnp.asarray, (lower, diag, upper, rhs))
    lower = jnp.broadcast_to(lower, diag.shape)
    upper = jnp.broadcast_to(upper, diag.shape)
    dtype = jnp.result_type(lower, diag, upper, rhs)
    if (method == "thomas" and rhs.shape[0]
            and _platform_dependent is not None
            and lower.dtype == diag.dtype == upper.dtype == dtype
            and not jnp.issubdtype(dtype, jnp.complexfloating)):
        solution, pivots = _dispatch(
            *(value.astype(dtype) for value in (lower, diag, upper, rhs)),
            cuda=_THOMAS_WITH_PIVOTS, default=_thomas_and_pivots,
        )
    else:
        solution = tridiagonal_solve(lower, diag, upper, rhs, method=method)
        pivots = _thomas_pivots(lower, diag, upper) if rhs.shape[0] else diag
    return _checked_tridiagonal_result(
        solution,
        lower,
        diag,
        upper,
        rhs,
        pivots,
        pivot_rtol=pivot_rtol,
        residual_rtol=residual_rtol,
        fallback=fallback,
    )


def _validate_checked_policy(pivot_rtol, residual_rtol, fallback):
    """Reject invalid checked-solve policy arguments before doing any work."""
    if pivot_rtol < 0.0:
        raise ValueError("pivot_rtol must be non-negative")
    if residual_rtol < 0.0:
        raise ValueError("residual_rtol must be non-negative")
    if fallback not in ("identity", "nan", "none"):
        raise ValueError("fallback must be 'identity', 'nan', or 'none'")


def _checked_tridiagonal_result(
    solution,
    lower,
    diag,
    upper,
    rhs,
    pivots,
    *,
    pivot_rtol,
    residual_rtol,
    fallback,
):
    """Apply the shared pivot, residual, and fallback policy."""
    if rhs.shape[0] == 0:
        empty_columns = jnp.ones(diag.shape[1:], dtype=bool)
        empty_values = jnp.full(diag.shape[1:], jnp.inf, dtype=jnp.float32)
        diagnostics = TridiagonalSolveDiagnostics(
            minimum_relative_pivot=empty_values,
            relative_residual=jnp.zeros_like(empty_values),
            well_conditioned=empty_columns,
            residual_acceptable=empty_columns,
            fallback_used=jnp.zeros_like(empty_columns),
        )
        return TridiagonalSolveResult(rhs, diagnostics)

    abs_pivots = jnp.abs(pivots)
    abs_diagonal = jnp.abs(diag)
    pivot_threshold = jnp.asarray(pivot_rtol, dtype=abs_pivots.dtype) * abs_diagonal
    pivot_ok = jnp.isfinite(abs_pivots) & (abs_pivots > pivot_threshold)
    well_conditioned = jnp.all(pivot_ok, axis=0)

    relative_pivots = jnp.where(
        abs_diagonal > 0.0,
        abs_pivots / abs_diagonal,
        jnp.where(abs_pivots > 0.0, jnp.inf, 0.0),
    )
    minimum_relative_pivot = jnp.min(relative_pivots, axis=0)

    residual = _tridiagonal_matvec(lower, diag, upper, solution) - rhs
    extra_rhs_axes = tuple(range(diag.ndim, rhs.ndim))
    reduce_axes = (0, *extra_rhs_axes)
    residual_norm = jnp.max(jnp.abs(residual), axis=reduce_axes)
    rhs_norm = jnp.max(jnp.abs(rhs), axis=reduce_axes)
    solution_norm = jnp.max(jnp.abs(solution), axis=reduce_axes)
    coefficient_scale = (
        jnp.max(jnp.abs(diag), axis=0)
        + jnp.max(jnp.abs(lower), axis=0)
        + jnp.max(jnp.abs(upper), axis=0)
    )
    denominator = rhs_norm + coefficient_scale * solution_norm
    relative_residual = jnp.where(
        denominator > 0.0,
        residual_norm / denominator,
        residual_norm,
    )
    residual_acceptable = (
        jnp.isfinite(relative_residual)
        & (relative_residual <= jnp.asarray(residual_rtol, dtype=relative_residual.dtype))
    )
    safe = well_conditioned & residual_acceptable

    if fallback != "none":
        mask = safe.reshape((1, *safe.shape, *((1,) * (rhs.ndim - diag.ndim))))
        if fallback == "identity":
            replacement = rhs
        else:
            replacement = jnp.full_like(solution, jnp.nan)
        solution = jnp.where(mask, solution, replacement)

    diagnostics = TridiagonalSolveDiagnostics(
        minimum_relative_pivot=minimum_relative_pivot,
        relative_residual=relative_residual,
        well_conditioned=well_conditioned,
        residual_acceptable=residual_acceptable,
        fallback_used=(~safe) if fallback != "none" else jnp.zeros_like(safe),
    )
    return TridiagonalSolveResult(solution, diagnostics)


def cyclic_tridiagonal_solve(
    lower: jax.Array,
    diag: jax.Array,
    upper: jax.Array,
    rhs: jax.Array,
    *,
    method: str = "auto",
) -> jax.Array:
    """Solve periodic tridiagonal systems along the leading axis.

    ``lower[0]`` couples row zero to the last unknown and ``upper[-1]``
    couples the last row to unknown zero. A Sherman--Morrison correction turns
    the periodic system into one ordinary tridiagonal solve with two stacked
    right-hand sides, retaining the backend selected by
    :func:`tridiagonal_solve`.

    The system arrays have shape ``(n, *columns)``. ``rhs`` may append extra
    trailing field axes, which are solved simultaneously.

    Args:
        lower: sub-diagonal; ``lower[0]`` is the top-right corner coupling row 0 to
            the last unknown. Broadcastable to ``diag``.
        diag: main diagonal of shape ``(n, *columns)`` with ``n >= 3``.
        upper: super-diagonal; ``upper[-1]`` is the bottom-left corner coupling the
            last row to unknown 0. Broadcastable to ``diag``.
        rhs: right-hand side, shape ``diag.shape`` or ``diag.shape + fields``.
        method: backend of the inner solve, as in :func:`tridiagonal_solve`.

    Returns:
        The solution with the same shape as ``rhs``.

    Raises:
        ValueError: if ``n < 3`` or ``rhs`` does not begin with ``diag.shape``.
    """
    lower = jnp.broadcast_to(jnp.asarray(lower), jnp.shape(diag))
    diag = jnp.asarray(diag)
    upper = jnp.broadcast_to(jnp.asarray(upper), diag.shape)
    rhs = jnp.asarray(rhs)
    if diag.shape[0] < 3:
        raise ValueError("cyclic tridiagonal systems require at least three rows")
    if rhs.ndim < diag.ndim or rhs.shape[: diag.ndim] != diag.shape:
        raise ValueError("rhs must begin with the cyclic tridiagonal system shape")

    # Numerical Recipes names the bottom-left corner alpha and top-right beta;
    # the public band arrays store those at upper[-1] and lower[0].
    alpha, beta = upper[-1], lower[0]
    eps = _pivot_guard(diag, lower, upper)
    gamma = jnp.where(jnp.abs(diag[0]) > eps, -diag[0], -jnp.ones_like(diag[0]))
    core_diag = diag.at[0].set(diag[0] - gamma)
    core_diag = core_diag.at[-1].set(diag[-1] - alpha * beta / gamma)
    core_lower = lower.at[0].set(0.0)
    core_upper = upper.at[-1].set(0.0)

    correction_rhs = jnp.zeros_like(diag).at[0].set(gamma).at[-1].set(alpha)
    extra_axes = rhs.ndim - diag.ndim
    correction_rhs = jnp.broadcast_to(
        correction_rhs.reshape(correction_rhs.shape + (1,) * extra_axes), rhs.shape
    )
    solved = tridiagonal_solve(
        core_lower,
        core_diag,
        core_upper,
        jnp.stack((rhs, correction_rhs), axis=-1),
        method=method,
    )
    solution, correction = solved[..., 0], solved[..., 1]
    corner_shape = alpha.shape + (1,) * extra_axes
    beta_rhs = beta.reshape(corner_shape)
    gamma_rhs = gamma.reshape(corner_shape)
    scale = (solution[0] + beta_rhs * solution[-1] / gamma_rhs) / (
        1.0 + correction[0] + beta_rhs * correction[-1] / gamma_rhs
    )
    return solution - correction * scale[None, ...]


def _lax_solve(lower: jax.Array, diag: jax.Array, upper: jax.Array, rhs: jax.Array) -> jax.Array:
    """Differentiable wrapper around the fused tridiagonal primitive."""

    def matvec(value):
        extra = (1,) * (value.ndim - diag.ndim)
        lo = lower.reshape(lower.shape + extra)
        middle = diag.reshape(diag.shape + extra)
        up = upper.reshape(upper.shape + extra)
        result = middle * value
        result = result.at[1:].add(lo[1:] * value[:-1])
        return result.at[:-1].add(up[:-1] * value[1:])

    def solve(_, value):
        return _lax_solve_raw(lower, diag, upper, value)

    transpose_lower = jnp.concatenate((jnp.zeros_like(upper[:1]), upper[:-1]))
    transpose_upper = jnp.concatenate((lower[1:], jnp.zeros_like(lower[:1])))

    def transpose_solve(_, value):
        return _lax_solve_raw(transpose_lower, diag, transpose_upper, value)

    return lax.custom_linear_solve(
        matvec, rhs, solve=solve, transpose_solve=transpose_solve
    )


def _lax_solve_raw(
    lower: jax.Array, diag: jax.Array, upper: jax.Array, rhs: jax.Array
) -> jax.Array:
    """Fused batched solve via :func:`jax.lax.linalg.tridiagonal_solve`.

    Maps the leading-axis / trailing-column layout onto the ``lax.linalg``
    convention (system dimension *last* in the bands, *second-to-last* in the
    right-hand side; columns become batch dimensions and any extra field axes
    flatten into the multiple-RHS axis). ``lower[0]`` / ``upper[-1]`` are
    zeroed (required to be zero by cuSPARSE) and vanishing diagonal entries
    get the same ``eps`` guard as the Thomas path.
    """
    d = jnp.broadcast_to(diag, diag.shape)
    du = jnp.broadcast_to(upper, d.shape)
    dl = jnp.broadcast_to(lower, d.shape)
    dl = dl.at[0].set(0.0)
    du = du.at[-1].set(0.0)
    eps = _pivot_guard(d, dl, du)
    d = jnp.where(d != 0.0, d, eps)
    tail = rhs.shape[d.ndim :]
    n_fields = int(np.prod(tail, dtype=np.int64)) if tail else 1
    rhs_in = rhs.reshape(d.shape + (n_fields,))
    solution_t = jax.lax.linalg.tridiagonal_solve(
        jnp.moveaxis(dl, 0, -1),
        jnp.moveaxis(d, 0, -1),
        jnp.moveaxis(du, 0, -1),
        jnp.moveaxis(rhs_in, 0, -2),
    )
    return jnp.moveaxis(solution_t, -2, 0).reshape(rhs.shape)


def _sweep(body, initial, values, *, reverse=False):
    """Keep CPU sweep order; amortize batched accelerator launches two rows at a time."""
    def cpu(carry, rows):
        return lax.scan(body, carry, rows, reverse=reverse)

    def accelerator(carry, rows):
        return lax.scan(body, carry, rows, reverse=reverse, unroll=2)

    if min(leaf.size for leaf in jax.tree.leaves(initial)) < 4:
        return cpu(initial, values)
    if _platform_dependent is not None:
        return _dispatch(initial, values, cpu=cpu, default=accelerator)
    run = cpu if jax.default_backend() == "cpu" else accelerator  # pragma: no cover
    return run(initial, values)  # pragma: no cover


def _thomas_solve(lower: jax.Array, diag: jax.Array, upper: jax.Array, rhs: jax.Array,
                  *, return_pivots: bool = False):
    """Two-sweep ``lax.scan`` Thomas elimination (bit-reproducible)."""
    pivot_shape = diag.shape
    if rhs.ndim > diag.ndim:
        expand = (1,) * (rhs.ndim - diag.ndim)
        upper = upper.reshape(upper.shape + expand)
        diag = diag.reshape(diag.shape + expand)
        lower = lower.reshape(lower.shape + expand)
    n_rows = int(rhs.shape[0])
    if n_rows == 0:  # pragma: no cover - guarded upstream by tridiagonal_solve
        return rhs

    eps = _pivot_guard(diag, lower, upper)
    diag0 = jnp.where(diag[0] != 0.0, diag[0], eps)
    upper0 = upper[0] / diag0
    x0 = rhs[0] / diag0

    def forward(carry, inputs):
        upper_prev, x_prev = carry[:2]
        upper_j, diag_j, lower_j, rhs_j = inputs
        denom = diag_j - upper_prev * lower_j
        denom = jnp.where(denom != 0.0, denom, eps)
        upper_new = upper_j / denom
        x_new = (rhs_j - x_prev * lower_j) / denom
        next_carry, values = (upper_new, x_new), (upper_new, x_new)
        if return_pivots:
            # Keep the diagnostic's unregularized recurrence, including its
            # unit substitute at zero pivots, alongside the guarded solve.
            pivot = diag_j - carry[2] * lower_j
            checked_upper = upper_j / jnp.where(pivot != 0.0, pivot, jnp.ones_like(pivot))
            next_carry += (checked_upper,)
            values += (pivot,)
        return next_carry, values

    if n_rows == 1:
        solution = x0[None, ...]
        return (solution, diag.reshape(pivot_shape)) if return_pivots else solution
    inputs = (upper[1:], diag[1:], lower[1:], rhs[1:])
    initial = (upper0, x0)
    if return_pivots:
        initial += (upper[0] / jnp.where(diag[0] != 0.0, diag[0], jnp.ones_like(diag[0])),)
    _, values = _sweep(forward, initial, inputs)
    upper_rest, x_rest = values[:2]
    upper_norm = jnp.concatenate([upper0[None, ...], upper_rest], axis=0)
    x = jnp.concatenate([x0[None, ...], x_rest], axis=0)

    def backward(x_next, inputs):
        upper_j, x_j = inputs
        x_new = x_j - upper_j * x_next
        return x_new, x_new

    x_last = x[-1]
    _, x_body = _sweep(backward, x_last, (upper_norm[:-1], x[:-1]), reverse=True)
    solution = jnp.concatenate([x_body, x_last[None, ...]], axis=0)
    if return_pivots:
        pivots = jnp.concatenate((diag[:1], values[2]), axis=0).reshape(pivot_shape)
        return solution, pivots
    return solution


def _thomas_pivots(lower: jax.Array, diag: jax.Array, upper: jax.Array) -> jax.Array:
    """Return unregularized modified pivots from Thomas elimination."""
    lower, diag, upper = map(jnp.asarray, (lower, diag, upper))
    pivot0 = diag[0]
    safe0 = jnp.where(pivot0 != 0.0, pivot0, jnp.ones_like(pivot0))
    upper0 = upper[0] / safe0

    def eliminate(previous_upper, values):
        upper_j, diagonal_j, lower_j = values
        pivot = diagonal_j - previous_upper * lower_j
        safe_pivot = jnp.where(pivot != 0.0, pivot, jnp.ones_like(pivot))
        normalized_upper = upper_j / safe_pivot
        return normalized_upper, pivot

    if int(diag.shape[0]) == 1:
        return pivot0[None, ...]
    _, remaining = _sweep(
        eliminate, upper0, (upper[1:], diag[1:], lower[1:])
    )
    return jnp.concatenate((pivot0[None, ...], remaining), axis=0)


_scan_with_pivots = partial(_thomas_solve, return_pivots=True)

_UNROLL, _BLOCK = 4, 16  # rows per loop trip; systems per Pallas program
_MAX_WIDTH = 4096  # beyond this many systems the parallel scan is faster on GPU


def _thomas_kernel(l_ref, d_ref, u_ref, r_ref, eps_ref, x_ref, uu_ref, p_ref, *, n):
    """Fused forward/backward Thomas sweep for ``_BLOCK`` independent systems.

    Same recurrences, in the same order, as ``_thomas_solve``, so results are
    bitwise equal. ``n`` is ``1 + k * _UNROLL`` (the host pads with identity rows).
    """
    eps = eps_ref[...]
    d0 = d_ref[0, :]
    dg = jnp.where(d0 != 0.0, d0, eps)
    uu_ref[0, :], x_ref[0, :], p_ref[0, :] = u_ref[0, :] / dg, r_ref[0, :] / dg, d0
    c0 = u_ref[0, :] / jnp.where(d0 != 0.0, d0, 1.0)

    def forward(i, carry):
        up, xp, cp = carry
        j0 = 1 + i * _UNROLL
        rows = [tuple(ref[j0 + k, :] for ref in (l_ref, d_ref, u_ref, r_ref))
                for k in range(_UNROLL)]
        for k, (lj, dj, uj, rj) in enumerate(rows):
            den = dj - up * lj
            den = jnp.where(den != 0.0, den, eps)
            piv = dj - cp * lj
            up, xp, cp = (uj / den, (rj - xp * lj) / den,
                          uj / jnp.where(piv != 0.0, piv, 1.0))
            uu_ref[j0 + k, :], x_ref[j0 + k, :], p_ref[j0 + k, :] = up, xp, piv
        return up, xp, cp

    lax.fori_loop(0, (n - 1) // _UNROLL, forward,
                  (uu_ref[0, :], x_ref[0, :], c0))

    def backward(i, x_next):
        j0 = n - 2 - i * _UNROLL
        rows = [(x_ref[j0 - k, :], uu_ref[j0 - k, :]) for k in range(_UNROLL)]
        for k, (xj, uj) in enumerate(rows):
            x_next = xj - uj * x_next
            x_ref[j0 - k, :] = x_next
        return x_next

    lax.fori_loop(0, (n - 1) // _UNROLL, backward, x_ref[n - 1, :])


def _pallas_thomas(lower, diag, upper, rhs, *, interpret=False):
    """Solve and return pivots with one fused Pallas launch (CUDA branch)."""
    pl, pltriton = _pallas, _pltriton
    assert pl is not None and (interpret or pltriton is not None)
    pivot_shape = diag.shape
    if rhs.ndim > diag.ndim:
        expand = (1,) * (rhs.ndim - diag.ndim)
        lower, diag, upper = (a.reshape(a.shape + expand) for a in (lower, diag, upper))
    n0, full = rhs.shape[0], rhs.shape
    eps = _pivot_guard(diag, lower, upper)
    n = 1 + -(-(n0 - 1) // _UNROLL) * _UNROLL
    width = int(np.prod(full[1:], dtype=np.int64))
    wpad = -(-width // _BLOCK) * _BLOCK

    def prep(a, fill=0.0):
        a = jnp.broadcast_to(a, full).reshape(n0, width)
        return jnp.pad(a, ((0, n - n0), (0, wpad - width)), constant_values=fill)

    eps = jnp.pad(jnp.broadcast_to(eps, full[1:]).reshape(width), (0, wpad - width),
                  constant_values=1.0)
    spec = pl.BlockSpec((n, _BLOCK), lambda i: (0, i))
    x, _, piv = pl.pallas_call(
        partial(_thomas_kernel, n=n),
        out_shape=[jax.ShapeDtypeStruct((n, wpad), rhs.dtype)] * 3,
        grid=(wpad // _BLOCK,),
        in_specs=[spec] * 4 + [pl.BlockSpec((_BLOCK,), lambda i: (i,))],
        out_specs=[spec] * 3,
        interpret=interpret,
        # A Triton kernel: jax 0.9.2-0.11.1 otherwise route it to Mosaic GPU,
        # which needs Hopper and absl-py and fails to lower on other GPUs.
        compiler_params=None if interpret else pltriton.CompilerParams(),
    )(prep(lower), prep(diag, 1.0), prep(upper), prep(rhs), eps)
    piv = piv[:n0, :width].reshape(full)
    piv = piv[(slice(None),) * len(pivot_shape) + (0,) * (rhs.ndim - len(pivot_shape))]
    return x[:n0, :width].reshape(full), piv


def _triton_targets_device():
    """False where this jax's Triton backend refuses the default GPU.

    jax 0.11.0-0.11.1 compile Triton kernels only for GPUs in their own table
    (A100, H100, ...): an RTX A4000 raises "No supported GPU devices found".
    """
    try:
        from jax._src.pallas.triton.gpu_info import get_gpu_info

        get_gpu_info()
    except ImportError:  # jax <= 0.10 and >= 0.12 have no such table
        return True
    except ValueError:
        return False
    return True


@jax.custom_jvp
def _pallas_with_pivots(lower, diag, upper, rhs):
    if int(np.prod(rhs.shape[1:], dtype=np.int64)) > _MAX_WIDTH or not _triton_targets_device():
        return _scan_with_pivots(lower, diag, upper, rhs)
    return _pallas_thomas(lower, diag, upper, rhs)


@_pallas_with_pivots.defjvp
def _thomas_with_pivots_jvp(primals, tangents):
    # Tangents go through the scan, which JAX can differentiate.
    return jax.jvp(_scan_with_pivots, primals, tangents)


# jax < 0.6 lowers every platform branch, and Pallas cannot lower for CPU.
_PALLAS_OK = jax.__version_info__ >= (0, 6, 2)
_pallas = None
_pltriton = None
if _PALLAS_OK:
    # Load Pallas at module import rather than inside _pallas_thomas: importing
    # jax._src.pallas.core appends keys to JAX's global trace context, which
    # mid-trace invalidates earlier JIT entries and compiles the lane twice.
    try:
        from jax.experimental import pallas as _pallas
        from jax.experimental.pallas import triton as _pltriton
    except ImportError:  # pragma: no cover - JAX build without Pallas/Triton
        _PALLAS_OK = False
_THOMAS_WITH_PIVOTS = _pallas_with_pivots if _PALLAS_OK else _scan_with_pivots


def _thomas_and_pivots(lower, diag, upper, rhs):
    """Keep the separate-sweep CPU implementation."""
    return _thomas_solve(lower, diag, upper, rhs), _thomas_pivots(lower, diag, upper)


def _tridiagonal_matvec(
    lower: jax.Array,
    diag: jax.Array,
    upper: jax.Array,
    value: jax.Array,
) -> jax.Array:
    """Apply a leading-axis tridiagonal matrix to one or more right sides."""
    extra = (1,) * (value.ndim - diag.ndim)
    lower_e = lower.reshape(lower.shape + extra)
    diagonal_e = diag.reshape(diag.shape + extra)
    upper_e = upper.reshape(upper.shape + extra)
    result = diagonal_e * value
    result = result.at[1:].add(lower_e[1:] * value[:-1])
    return result.at[:-1].add(upper_e[:-1] * value[1:])


def _reusable_tridiagonal_solver(lower, diag, upper):
    """Cache CPU Thomas factors while retaining the fused accelerator path."""
    lower, diag, upper = map(jnp.asarray, (lower, diag, upper))
    band_dtype = jnp.result_type(lower, diag, upper)
    lower, diag, upper = (value.astype(band_dtype)
        for value in (lower, diag, upper))
    factors = tridiagonal_factor(lower, diag, upper)

    def thomas(rhs):
        return tridiagonal_solve_factored(factors, rhs)

    def solve(rhs):
        rhs = jnp.asarray(rhs)
        if rhs.dtype != band_dtype:
            return tridiagonal_solve(lower, diag, upper, rhs)
        if jnp.issubdtype(band_dtype, jnp.complexfloating) or rhs.shape[0] < 3:
            return thomas(rhs)
        if _platform_dependent is not None:
            return _dispatch(rhs, cpu=thomas,
                default=lambda value: _lax_solve(lower, diag, upper, value))
        if jax.default_backend() == "cpu":  # pragma: no cover - old JAX
            return thomas(rhs)
        return _lax_solve(lower, diag, upper, rhs)  # pragma: no cover

    return solve
