"""Right preconditioners for the Krylov solvers in ``solvax.krylov``.

Every builder in this module returns a callable ``precond(v) -> v``
applying an approximate inverse ``M^{-1}``, suitable for the ``precond=``
argument of :func:`solvax.krylov.gmres` and :func:`solvax.krylov.gcrot`
(right preconditioning: the solver iterates on ``A M^{-1}`` and applies
``x = M^{-1} y`` internally, so the *residual* being minimized is that of
the original system). All factorizations happen once, at build time, and
are closed over. Applying the preconditioner is factor-solve only.

The catalogue, roughly in order of increasing structure exploited:

- :func:`jacobi` / :func:`block_jacobi`, (block-)diagonal scaling,
  ``M = diag(A)`` or the block diagonal with batched LU (Saad, ch. 10).
- :func:`coarse_operator`, *the* physics-based pattern: precondition a
  hard operator with an exact/structured solve of a simplified one
  (physics-coarsened, coupling-dropped), e.g. a fluid/moment approximation
  of a kinetic Jacobian (Chen & Chacón) or the "preconditioner matrix"
  handed to LU in production PETSc codes.
- :func:`line_smoother`, alternating-direction block Jacobi: damped line
  solves along different tensor axes of a structured grid, composed as

      x <- x + omega_i * M_i^{-1} (b - A x),

  the classic remedy for anisotropic coupling (Trottenberg et al., ch. 5).
- :func:`additive_preconditioner`, a positive weighted sum of symmetric
  positive component inverse actions, suitable for PCG and additive line or
  Schwarz preconditioning on arrays and arbitrary pytrees.
- :func:`multigrid` / :func:`p_multigrid`, a V-, W-, F- or general
  mu-cycle over caller-supplied levels (pre-smooth, restrict residual,
  recurse, prolong correction, post-smooth), physics-agnostic: all
  matvecs, transfers, and smoothers are injected. Covers h-, semicoarsened
  and p-/spectral hierarchies alike. :func:`semicoarsening_hierarchy`
  assembles the levels for a structured grid from
  :mod:`solvax.transfer` plus a caller-supplied *rediscretization* of the
  operator on each coarse grid, and :func:`dense_coarse_solve` supplies
  the exact coarsest-level solve the recursion bottoms out on, probed
  straight out of the same matrix-free operator.
- :func:`galerkin_deflation`, balance a symmetric smoother around an
  adjoint-transfer Galerkin coarse correction, preserving the symmetry
  required by conjugate-gradient methods.
- :func:`low_rank_corrected`, extend any preconditioner for ``A`` to
  ``A + U V^T`` through the Sherman-Morrison-Woodbury identity, so a
  small-rank global coupling (moment-restoring collision terms, a
  constraint border, a null-space shift) is applied exactly while the
  cycle only ever sees the structured part.
- :func:`mixed_precision`, run any preconditioner in low precision;
  flexible GMRES tolerates the inexactness and the outer residual is
  still accumulated in working precision (Carson & Higham).
- :func:`kronecker_nkp` / :func:`nearest_kronecker`, inverse of a
  Kronecker product ``A ⊗ B`` at the cost of two small solve sets, with
  the factors extracted automatically from a dense matrix via the
  Van Loan-Pitsianis rearrangement (nearest Kronecker product).

A preconditioner only has to *cluster the spectrum* of ``A M^{-1}``, an
O(1)-accurate inverse of the dominant physics usually beats an expensive
exact inverse of the wrong terms. Because :func:`solvax.krylov.gmres` is
*flexible* (FGMRES), the callables returned here may themselves be inner
iterations or change between applications.

References
----------
- Y. Saad, *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM
  (2003), chapters 9-10, preconditioned Krylov methods, (block) Jacobi.
- G. Chen & L. Chacón, "An implicit energy-conserving particle-in-cell
  scheme" / moment-based preconditioning of kinetic Jacobians,
  https://arxiv.org/abs/1309.6243, solve a fluid (physics-coarsened)
  operator exactly to precondition the kinetic one; the same strategy as
  the PETSc ``Pmat`` (preconditioner-matrix) idiom of production codes.
- A. Brandt, "Multi-level adaptive solutions to boundary-value problems",
  Math. Comp. 31, 333 (1977), the multigrid algorithm and the
  smoothing/coarse-grid complementarity principle.
- U. Trottenberg, C. W. Oosterlee & A. Schüller, *Multigrid*, Academic
  Press (2001), smoothers, line relaxation, V-/W-/F-cycles,
  semicoarsening, rediscretized coarse operators.
- L. Fischer et al., https://arxiv.org/abs/2110.07663 and M. Thompson et
  al., https://arxiv.org/abs/2108.01751, p-multigrid / spectral
  coarsening with caller-supplied transfer operators.
- E. Carson & N. J. Higham, "Accelerating the solution of linear systems
  by iterative refinement in three precisions", SIAM J. Sci. Comput.
  40(2), A817 (2018), low-precision inner solves, high-precision outer.
- W. W. Hager, "Updating the inverse of a matrix", SIAM Review 31, 221
  (1989), the Sherman-Morrison-Woodbury identity and its history.
- C. F. Van Loan & N. Pitsianis, "Approximation with Kronecker products",
  in *Linear Algebra for Large Scale and Real-Time Applications*, Kluwer
  (1993), the rearrangement turning nearest-Kronecker-product
  approximation into a rank-1 SVD.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.linalg import lu_factor, lu_solve
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from solvax.parallel import _CHECK_KEYWORD, _shard_map, place
from solvax.refine import as_low_precision
from solvax.transfer import coarsening_plan, grid_transfer
from solvax.tridiagonal import (
    _reusable_tridiagonal_solver,
    cyclic_tridiagonal_solve,
)

MatVec = Callable[[jax.Array], jax.Array]
PytreePreconditioner = Callable[[Any], Any]


class _Jacobi(eqx.Module):
    """PyTree point-Jacobi application, including its array state."""

    inverse_diagonal: jax.Array

    def __call__(self, vector: jax.Array) -> jax.Array:
        return self.inverse_diagonal * vector


class _BlockJacobi(eqx.Module):
    """PyTree block-Jacobi application with reusable batched LU factors."""

    lu: jax.Array
    pivots: jax.Array
    n_blocks: int = eqx.field(static=True)
    block_size: int = eqx.field(static=True)

    def __call__(self, vector: jax.Array) -> jax.Array:
        residual = vector.reshape(self.n_blocks, self.block_size)
        batched_solve = jax.vmap(
            lambda lu_k, piv_k, rhs_k: lu_solve((lu_k, piv_k), rhs_k)
        )
        return batched_solve(self.lu, self.pivots, residual).reshape(vector.shape)


def jacobi(diagonal: jax.Array) -> MatVec:
    """Diagonal (point-Jacobi) preconditioner ``M^{-1} = diag(A)^{-1}``.

    The cheapest useful preconditioner: rescales each equation by its
    diagonal entry, which equilibrates row magnitudes and collapses the
    spectrum of diagonally dominant operators toward 1.

    Args:
        diagonal: the diagonal of ``A``, shape ``(n,)``.

    Returns:
        A callable ``precond(v) -> diagonal**-1 * v``.
    """
    return _Jacobi(1.0 / jnp.asarray(diagonal))


def block_jacobi(blocks: jax.Array) -> MatVec:
    """Block-Jacobi preconditioner from the dense diagonal blocks of ``A``.

    Each ``m x m`` diagonal block is LU-factored once (batched, with
    partial pivoting); applying the preconditioner reshapes the vector to
    ``(n_blocks, m)`` and runs one batched ``lu_solve``. Exact for
    block-diagonal ``A``, with a single block equal to the full matrix
    this is a direct solve.

    Args:
        blocks: diagonal blocks of ``A``, shape ``(n_blocks, m, m)``; the
            preconditioned vectors have length ``n_blocks * m``.

    Returns:
        A callable applying ``blockdiag(blocks)^{-1}`` to flat vectors.
    """
    blocks = jnp.asarray(blocks)
    if blocks.ndim != 3 or blocks.shape[1] != blocks.shape[2]:
        raise ValueError("blocks must have shape (n_blocks, m, m)")
    n_blocks, m, _ = blocks.shape
    lu, piv = jax.vmap(lu_factor)(blocks)
    return _BlockJacobi(lu, piv, n_blocks, m)


class _SlabBlockJacobi(eqx.Module):
    """Block-Jacobi application on the slices of an array along one axis."""

    blocks: Any
    shape: tuple[int, ...] = eqx.field(static=True)
    block_axis: int = eqx.field(static=True)
    inverse: bool = eqx.field(static=True)
    mesh: Mesh | None = eqx.field(static=True)
    worst_residual: float = eqx.field(static=True)
    finite: bool = eqx.field(static=True)
    colours: int = eqx.field(static=True)
    extraction_error: float = eqx.field(static=True)

    def _apply(self, vector: jax.Array, trans: bool) -> jax.Array:
        nb, axis = self.shape[self.block_axis], self.block_axis
        x = jnp.moveaxis(jnp.reshape(vector, self.shape), axis, 0).reshape(nb, -1)
        x = _solve_blocks(self.blocks, x, self.inverse, self.mesh, trans)
        x = jnp.moveaxis(x.reshape((nb, *np.delete(self.shape, axis))), 0, axis)
        return x.reshape(vector.shape)

    def __call__(self, vector: jax.Array) -> jax.Array:
        return self._apply(vector, False)

    def transpose(self, vector: jax.Array) -> jax.Array:
        """Apply the transpose of the block-diagonal inverse."""
        return self._apply(vector, True)


def _solve_blocks(
    blocks: Any, x: jax.Array, inverse: bool, mesh: Mesh | None, trans: bool = False
) -> jax.Array:
    """Batched block solve, one device per slab group when ``mesh`` is given."""

    def solve(blocks, x):
        if inverse:
            return jnp.einsum("kji,kj->ki" if trans else "kij,kj->ki", blocks, x)
        return jax.vmap(lambda lu, piv, b: lu_solve((lu, piv), b, trans=int(trans)))(*blocks, x)

    if mesh is None:
        return solve(blocks, x)
    spec = P(mesh.axis_names[0])
    return _shard_map(
        solve, mesh=mesh, in_specs=(spec, spec), out_specs=spec, **{_CHECK_KEYWORD: False}
    )(blocks, x)


def _slice_colours(nb: int, reach: int) -> np.ndarray:
    """Colours of ``nb`` slices so that same-colour slices are > ``reach`` apart (periodic)."""
    short = nb % (reach + 1)
    long_runs = nb - short * (reach + 2)
    if nb <= reach + 1 or long_runs < 0:
        return np.arange(nb)
    runs = [np.arange(reach + 1)] * (long_runs // (reach + 1)) + [np.arange(reach + 2)] * short
    return np.concatenate(runs)


def block_jacobi_bytes(
    shape: tuple[int, ...],
    block_axis: int,
    *,
    inverse: bool = True,
    devices: int = 1,
    columns: int = 256,
    chunk_bytes: float = 1e9,
) -> dict[str, float]:
    """Per-device float64 bytes needed by :func:`block_jacobi_from_operator`.

    Args:
        shape: Shape of the arrays the operator acts on.
        block_axis: Axis whose slices are the blocks.
        inverse: Explicit inverses (``True``) or LU factors with pivots.
        devices: Devices the blocks are split over.
        columns: Probes per operator call.
        chunk_bytes: Limit on the blocks inverted or factored at once.

    Returns:
        ``blocks`` (stored), ``probe`` (one batch of probe responses),
        ``workspace`` (raw blocks and one factorization chunk) and ``peak``,
        their sum. This estimate excludes user operator temporaries and
        backend-specific workspace.
    """
    if not shape or min(shape) < 1 or devices < 1 or columns < 1 or chunk_bytes <= 0:
        raise ValueError("positive dimensions, device count, columns and chunk_bytes required")
    nb = shape[block_axis]
    if nb % devices:
        raise ValueError(f"{nb} slices do not divide over {devices} devices")
    m = math.prod(shape) // nb
    local = nb // devices * m * m * 8
    stored = local + (0 if inverse else nb // devices * m * 4)
    probe = min(columns, m) * math.prod(shape) // devices * 8
    work = local + min(local, max(chunk_bytes, m * m * 8))
    return {"blocks": stored, "probe": probe, "workspace": work, "peak": stored + probe + work}


def block_jacobi_from_operator(
    apply: MatVec,
    shape: tuple[int, ...],
    block_axis: int,
    *,
    reach: int,
    columns: int = 256,
    mesh: Mesh | None = None,
    axis_name: str | None = None,
    inverse: bool = True,
    chunk_bytes: float = 1e9,
) -> MatVec:
    """Block-Jacobi preconditioner probed from a matrix-free operator.

    The blocks are the slices of an array of ``shape`` along ``block_axis``.
    They are found by applying ``apply`` to unit probes, with one colouring of
    the slices (Curtis, Powell and Reid, J. Inst. Math. Appl. 13 (1974)
    117-119). Block ``k`` is read from the response on slice ``k`` only, so
    slices of one colour need only not couple to each other. The colours
    run through ``0..reach`` in runs of ``reach + 1`` slices, with
    ``nb % (reach + 1)`` of the runs one slice longer (an extra colour
    ``reach + 1``); two slices of one colour are then at least ``reach + 1``
    apart, including across the seam of a periodic block axis, so the same
    probing is correct on periodic and non-periodic axes, with ``reach + 1``
    or ``reach + 2`` colours. Slice counts too small for that rule get one
    colour per slice. This assumes ``apply`` couples slices ``k`` and ``k'``
    only within cyclic distance ``reach``. With a ``mesh`` the probes
    are split along the block axis, each device writes, inverts or factors
    only its own blocks, and applying the preconditioner never gathers the
    vector or the blocks (Saad, Iterative Methods for Sparse Linear Systems,
    2nd ed., SIAM, 2003, ch. 10). See :func:`block_jacobi_bytes` for an
    estimate of per-device storage.

    For a multi-process mesh, pass the preconditioner as an argument to
    compiled functions, for example ``jax.jit(lambda p, x: p(x))(pre, x)``.
    JAX cannot capture arrays on other processes as constants.

    Args:
        apply: Linear map from an array of ``shape`` to an array of ``shape``;
            it is called through ``jax.vmap`` on batches of ``columns`` probes.
        shape: Shape of the arrays ``apply`` acts on.
        block_axis: Axis whose slices are the blocks. Within a block, rows and
            columns follow C order of the remaining axes.
        reach: Largest cyclic distance at which ``apply`` couples slices.
        columns: Probes applied per call, which bounds probe memory.
        mesh: One-axis mesh (see :func:`solvax.slab_mesh`) that splits the
            blocks; ``None`` runs on one device.
        axis_name: Mesh axis to use; defaults to the first one.
        inverse: Store explicit block inverses; otherwise store LU factors.
        chunk_bytes: Limit on the blocks inverted or factored at once on one
            device.

    Returns:
        A callable acting on an array of ``shape`` or a flat vector, with a
        ``transpose`` method for the transposed solve. Its ``finite``
        attribute is ``True`` when every block and the solve residual are finite. Its
        ``worst_residual`` attribute is the largest relative residual
        ``|A_k solve_k(b) - b| / |b|`` over the blocks for one random ``b``,
        or ``inf`` when a block is not finite. Its ``extraction_error``
        attribute checks each slice against ``apply`` using one independent
        random vector per slice, batched by colour. It reports the maximum
        entrywise discrepancy divided by the larger output magnitude on
        that slice, maximized over slices (infinite if nonfinite).
        The ``colours`` attribute gives the number of colours used.

    Raises:
        ValueError: If the slice count does not divide by the mesh size.
    """
    shape = tuple(shape)
    if not shape or min(shape) < 1 or reach < 0 or columns < 1 or chunk_bytes <= 0:
        raise ValueError(
            "positive dimensions, columns and chunk_bytes and nonnegative reach required"
        )
    nb = shape[block_axis]
    block_axis %= len(shape)
    m = math.prod(shape) // nb
    rest = tuple(int(n) for n in np.delete(shape, block_axis))
    colour = jnp.asarray(_slice_colours(nb, reach))
    ncol = int(colour.max()) + 1
    if mesh is not None and (
        len(mesh.axis_names) != 1 or axis_name not in (None, mesh.axis_names[0])
    ):
        raise ValueError("expected a one-axis mesh matching axis_name")
    name = mesh.axis_names[0] if mesh is not None else None
    spec = P(name)
    if mesh is not None and nb % mesh.shape[name]:
        raise ValueError(f"{nb} slices do not divide over {mesh.shape[name]} devices")
    local = nb // (1 if mesh is None else mesh.shape[name])
    check = {_CHECK_KEYWORD: False}

    def per_device(function, in_specs, out_specs):
        if mesh is None:
            return function
        return _shard_map(function, mesh=mesh, in_specs=in_specs, out_specs=out_specs, **check)

    def slices():  # global indices of the slices this device holds
        first = 0 if mesh is None else jax.lax.axis_index(name) * local
        return first + jnp.arange(local)

    width = min(columns, m)

    def write(blocks, response, c, j0):
        keep = (colour[slices()] == c)[:, None, None]
        new = jnp.swapaxes(response, 0, 1).swapaxes(1, 2)
        old = jax.lax.dynamic_slice_in_dim(blocks, j0, width, axis=2)
        return jax.lax.dynamic_update_slice_in_dim(blocks, jnp.where(keep, new, old), j0, axis=2)

    update = per_device(write, (spec, P(None, name), P(), P()), spec)

    def assemble(blocks, c, j0):
        # Keep the offset and colour dynamic so the same executable fills every batch.
        j = jnp.arange(m)[None, None, :]
        unit = (colour[None, :, None] == c) & (j == j0 + jnp.arange(width)[:, None, None])
        batch = jnp.moveaxis(unit.reshape((width, nb, *rest)), 1, block_axis + 1).astype(dtype)
        if mesh is not None:
            partition = NamedSharding(mesh, P(*[None] * (block_axis + 1), name))
            batch = jax.lax.with_sharding_constraint(batch, partition)
        out = jax.vmap(apply)(batch)
        response = jnp.moveaxis(out, block_axis + 1, 1).reshape(width, nb, m)
        return update(blocks, response, c, j0)

    def factor(b):  # bounded chunks: lax.map vmaps over batch_size blocks at a time
        size = max(1, int(chunk_bytes // (m * m * b.dtype.itemsize)))
        one = jnp.linalg.inv if inverse else lu_factor
        return jax.lax.map(one, b, batch_size=min(size, local))

    dtype = jnp.result_type(float)
    dtype = jax.eval_shape(jax.vmap(apply), jax.ShapeDtypeStruct((1, *shape), dtype)).dtype
    blocks = jax.jit(per_device(lambda: jnp.zeros((local, m, m), dtype), (), spec))()
    fill = jax.jit(assemble, donate_argnums=(0,))
    for c in range(ncol):
        for j0 in range(0, m, width):
            # The last batch may overlap the previous one.
            blocks = fill(blocks, c, min(j0, m - width))
    finite = bool(jnp.all(jnp.isfinite(blocks)))

    def extract_error(blocks, v):
        x = jnp.moveaxis(v, block_axis, 0).reshape(nb, m)
        expected = jnp.einsum("kij,kj->ki", blocks, x)
        scale = jnp.max(jnp.abs(expected), axis=1)

        def check_colour(c, worst):
            active = colour == c
            probe = jnp.where(active[:, None], x, 0).reshape(nb, *rest)
            out = apply(jnp.moveaxis(probe, 0, block_axis))
            actual = jnp.moveaxis(out, block_axis, 0).reshape(nb, m)
            denom = jnp.maximum(scale, jnp.max(jnp.abs(actual), axis=1))
            err = jnp.max(jnp.abs(actual - expected), axis=1) / jnp.where(denom > 0, denom, 1)
            return jnp.maximum(worst, jnp.max(jnp.where(active, err, 0)))

        return jax.lax.fori_loop(0, ncol, check_colour, jnp.zeros((), scale.dtype))

    # Unlike the shared identity columns, distinct inputs expose leakage
    # between same-colour slices when the declared reach is too small.
    samples = np.random.default_rng(1).standard_normal(shape).astype(dtype)
    error = float(jax.jit(extract_error)(blocks, place(samples, mesh, block_axis)))
    stored = jax.jit(per_device(factor, spec, spec if inverse else (spec, spec)))(blocks)
    rhs = place(np.random.default_rng(0).standard_normal((nb, m)).astype(dtype), mesh, 0)
    solved = _solve_blocks(stored, rhs, inverse, mesh)

    def residual(b, x, y):
        r = jnp.einsum("kij,kj->ki", b, x) - y
        worst = jnp.max(jnp.linalg.norm(r, axis=1) / jnp.linalg.norm(y, axis=1))
        return jax.lax.pmax(worst, name) if mesh is not None else worst

    worst = float(jax.jit(per_device(residual, (spec,) * 3, P()))(blocks, solved, rhs))
    finite = finite and math.isfinite(worst)
    worst = worst if finite else float("inf")
    error = error if np.isfinite(error) else float("inf")
    return _SlabBlockJacobi(stored, shape, block_axis, inverse, mesh, worst, finite, ncol, error)


def coarse_operator(solve: MatVec) -> MatVec:
    """Precondition with an exact solve of a *simplified* operator.

    This trivial adaptor documents the central physics-based pattern:
    when the full operator ``A`` is too hard to invert (kinetic, dense,
    matrix-free), build a simplified operator ``A_s``, physics-coarsened
    (e.g. a fluid/moment closure of a kinetic Jacobian, Chen & Chacón,
    https://arxiv.org/abs/1309.6243), or coupling-dropped (keep the
    block-tridiagonal / banded core, discard long-range terms), factor
    *it* exactly with the structured solvers in :mod:`solvax.direct` or
    :mod:`solvax.banded`, and hand ``v -> A_s^{-1} v`` to the Krylov
    method. The preconditioned operator is ``A A_s^{-1} = I + (A - A_s)
    A_s^{-1}``, so convergence is governed by how much physics ``A_s``
    captures, not by the conditioning of ``A``. This mirrors the
    "preconditioner matrix" (``Pmat``) strategy of production PETSc
    codes, where the LU of a simplified operator preconditions the true
    Jacobian.

    Args:
        solve: any callable ``v -> A_s^{-1} v`` applying the exact (or
            structured) inverse of the simplified operator, e.g. a
            closure over :func:`solvax.direct.block_thomas_factor` /
            :func:`solvax.direct.block_thomas_solve` factors, or the
            banded factors of :mod:`solvax.banded`.

    Returns:
        The callable itself, usable directly as ``precond=``.
    """

    def apply(v: jax.Array) -> jax.Array:
        return solve(v)

    return apply


def line_smoother(
    matvec: MatVec,
    line_solves: Sequence[MatVec],
    *,
    omega: float | Sequence[float] = 0.8,
    sweeps: int = 1,
) -> MatVec:
    """Alternating-direction block-Jacobi (line) smoother.

    Given exact solves along different tensor axes of a structured grid
    vector, e.g. tridiagonal x-line and y-line solves built from
    :func:`solvax.banded.lu_factor_banded` factors, each already closing
    over its axis reshape, compose them as under-relaxed corrections

        x <- x + omega_i * solve_i(r),    r = b - A x,

    starting from ``x = 0``, cycling through the directions ``sweeps``
    times. Line relaxation solves the *strongly coupled* direction
    exactly, which is the standard cure for anisotropic operators where
    point smoothers stall; alternating directions covers anisotropy of
    unknown or mixed orientation (Trottenberg et al., ch. 5).

    Args:
        matvec: the full operator ``v -> A v``, used to refresh the
            residual between line corrections.
        line_solves: callables ``r -> M_i^{-1} r`` on flat vectors, one
            per direction, applied in order.
        omega: under-relaxation weight(s); a scalar is broadcast, or one
            weight per entry of ``line_solves``.
        sweeps: number of passes over all directions (static Python int).

    Returns:
        A callable ``precond(b) -> x`` approximating ``A^{-1} b``.
    """
    line_solves = tuple(line_solves)
    if not line_solves:
        raise ValueError("line_solves must contain at least one solve")
    if isinstance(omega, (int, float)):
        omegas = (float(omega),) * len(line_solves)
    else:
        omegas = tuple(float(w) for w in omega)
        if len(omegas) != len(line_solves):
            raise ValueError("omega must be a scalar or match len(line_solves)")

    n_corrections = sweeps * len(line_solves)

    def apply(b: jax.Array) -> jax.Array:
        x = jnp.zeros_like(b)
        r = b
        step = 0
        for _ in range(sweeps):
            for w, solve in zip(omegas, line_solves, strict=True):
                x = x + w * solve(r)
                step += 1
                if step < n_corrections:  # last residual update is unused
                    r = b - matvec(x)
        return x

    return apply


def additive_preconditioner(
    preconditioners: Sequence[PytreePreconditioner],
    *,
    weights: Sequence[float] | None = None,
) -> PytreePreconditioner:
    """Combine symmetric positive inverse actions without breaking PCG.

    Returns ``sum_i weights[i] * preconditioners[i](residual)``. The default
    is the arithmetic mean, which keeps the action's scale independent of the
    number of components. Positive weights preserve self-adjoint positive
    definiteness when every component has those properties. This PCG-safe
    counterpart to multiplicative :func:`line_smoother` supports additive
    line, block, or Schwarz preconditioners.

    Inputs and component results may be arrays or matching arbitrary pytrees.
    The combination is pure JAX tree arithmetic, so JIT, differentiation, and
    the input leaves' device placement are preserved. The caller owns the
    component symmetry and positivity; this function validates only weights
    and pytree structure.

    Args:
        preconditioners: nonempty sequence of fixed inverse actions.
        weights: optional finite positive weights, one per action. Defaults to
            equal weights summing to one.

    Returns:
        A callable with the same pytree input and output structure.
    """
    preconditioners = tuple(preconditioners)
    if not preconditioners:
        raise ValueError("preconditioners must contain at least one action")
    if weights is None:
        coefficients = (1.0 / len(preconditioners),) * len(preconditioners)
    else:
        coefficients = tuple(float(weight) for weight in weights)
        if len(coefficients) != len(preconditioners):
            raise ValueError("weights must match len(preconditioners)")
        if any(not math.isfinite(weight) or weight <= 0.0 for weight in coefficients):
            raise ValueError("weights must be finite and positive")

    def apply(residual: Any) -> Any:
        structure = jax.tree_util.tree_structure(residual)
        terms = tuple(preconditioner(residual) for preconditioner in preconditioners)
        if any(jax.tree_util.tree_structure(term) != structure for term in terms):
            raise ValueError("preconditioners must preserve the input pytree structure")

        def combine(*leaves: jax.Array) -> jax.Array:
            return sum(
                coefficient * leaf
                for coefficient, leaf in zip(coefficients, leaves, strict=True)
            )

        return jax.tree_util.tree_map(combine, *terms)

    return apply


def additive_tridiagonal_line_preconditioner(
    diagonal: jax.Array,
    directions: Sequence[tuple[int, jax.Array, jax.Array]],
    *,
    periodic_last_axis: tuple[jax.Array, jax.Array] | None = None,
) -> MatVec:
    """Build an additive inverse from batched tridiagonal grid-line solves.

    Each ``(axis, lower, upper)`` entry defines ordinary tridiagonal lines
    along one array axis. Optionally, ``periodic_last_axis`` adds a cyclic
    solve along the final axis. Component inverses are combined with
    :func:`additive_preconditioner`, so their arithmetic mean is fixed,
    symmetric, differentiable, and suitable for PCG when each line operator
    is symmetric positive definite.

    Args:
        diagonal: shared cell diagonal with the same shape as a residual.
        directions: axis and lower/upper bands for each nonperiodic line set.
        periodic_last_axis: optional lower/upper bands for cyclic final-axis
            lines, including their two corner couplings.

    Returns:
        A JIT- and differentiation-transparent additive inverse action.
    """
    diagonal = jnp.asarray(diagonal)
    line_solves = []
    for axis, lower, upper in directions:
        axis %= diagonal.ndim
        permutation = (axis,) + tuple(i for i in range(diagonal.ndim) if i != axis)
        inverse = tuple(permutation.index(i) for i in range(diagonal.ndim))
        solve = _reusable_tridiagonal_solver(*(jnp.transpose(value, permutation)
            for value in (lower, diagonal, upper)))

        def solve_line(residual, solve=solve,
                       permutation=permutation, inverse=inverse):
            with jax.named_scope("solvax.line_preconditioner.tridiagonal_solve"):
                solved = solve(jnp.transpose(residual, permutation))
            return jnp.transpose(solved, inverse)

        line_solves.append(solve_line)
    if periodic_last_axis is not None:
        lower, upper = periodic_last_axis

        def solve_periodic(residual: jax.Array) -> jax.Array:
            with jax.named_scope("solvax.line_preconditioner.cyclic_solve"):
                solved = cyclic_tridiagonal_solve(
                    jnp.moveaxis(lower, -1, 0),
                    jnp.moveaxis(diagonal, -1, 0),
                    jnp.moveaxis(upper, -1, 0),
                    jnp.moveaxis(residual, -1, 0),
                )
            return jnp.moveaxis(solved, 0, -1)

        line_solves.append(solve_periodic)
    return additive_preconditioner(line_solves)


class MultigridLevel(NamedTuple):
    """One fine level of a multigrid hierarchy.

    Attributes:
        matvec: the operator on this level, ``v -> A_l v``.
        smoother: either a ``jax.Array`` with ``diag(A_l)`` for a
            damped-Jacobi sweep, or a callable
            ``smoother(matvec, x, b) -> x`` improving the iterate ``x``
            (the protocol produced by :mod:`solvax.smoothers`).
        restrict: residual transfer to the next coarser level.
        prolong: correction transfer from the next coarser level.
    """

    matvec: MatVec
    smoother: jax.Array | Callable
    restrict: MatVec
    prolong: MatVec


class MultigridHierarchy(NamedTuple):
    """Levels and grid shapes returned by :func:`semicoarsening_hierarchy`.

    Attributes:
        levels: the fine levels, finest first; ``levels[l]`` carries the
            operator, smoother and transfers of level ``l``.
        shapes: grid shapes, finest first, with ``len(shapes) ==
            len(levels) + 1``. ``shapes[-1]`` is the coarsest grid, for
            which the caller supplies ``coarse_solve``.
    """

    levels: tuple[MultigridLevel, ...]
    shapes: tuple[tuple[int, ...], ...]


def _damped_jacobi_smoother(diagonal: jax.Array, damping: float) -> Callable:
    """One damped-Jacobi sweep from a stored level diagonal."""
    inv_diag = 1.0 / jnp.asarray(diagonal)

    def smooth(matvec_l: MatVec, x: jax.Array, b: jax.Array) -> jax.Array:
        return x + damping * inv_diag * (b - matvec_l(x))

    return smooth


def multigrid(
    levels: Sequence[MultigridLevel | tuple],
    coarse_solve: MatVec,
    *,
    cycle: str = "v",
    cycle_index: int | Sequence[int] | None = None,
    pre_smooth: int = 1,
    post_smooth: int = 1,
    cycles: int = 1,
    damping: float = 2.0 / 3.0,
) -> MatVec:
    """Multigrid cycle preconditioner over an explicit level hierarchy.

    Levels are ordered finest first; level ``l`` (0 <= l < L) carries its
    operator ``A_l``, a smoother ``S_l``, and the transfers ``R_l``,
    ``P_l`` to and from level ``l + 1``. The coarsest level ``L`` is
    handled by ``coarse_solve``. One cycle on level ``l`` computes

        x <- S_l^{nu1}(0, b)                      (pre-smoothing)
        r <- R_l (b - A_l x)
        e <- cycle_{l+1}(r)                       (coarse-grid correction,
        e <- e + cycle_{l+1}(r - A_{l+1} e)        repeated to gamma_l calls)
        x <- S_l^{nu2}(x + P_l e, b)              (post-smoothing)

    with ``gamma_l = 1`` a V-cycle and ``gamma_l = 2`` a W-cycle. The
    F-cycle replaces the repetition by a single following V-cycle, which
    costs little more than a V-cycle but restores much of the convergence behavior
    of a W-cycle on hard (anisotropic, convection-dominated) operators
    (Trottenberg et al., section 2.4; Brandt 1977).

    Nothing is assumed about the transfers, so the same routine covers
    geometric h-coarsening, semicoarsening (some axes never coarsen; build
    the transfers with :func:`solvax.transfer.grid_transfer`), and
    p-/spectral coarsening. Coarse operators may be Galerkin products or
    structure-preserving rediscretizations of the
    same physics on the coarse grid.

    The recursion is plain Python over the static level list, so the whole
    cycle is jit-able and free of dynamic control flow. It is also fully
    unrolled: a W-cycle over ``L`` levels emits ``2^L`` coarse solves into
    the jaxpr, so prefer the F-cycle for deep hierarchies.

    Args:
        levels: :class:`MultigridLevel` entries (or plain
            ``(matvec, smoother, restrict, prolong)`` tuples), finest
            first.
        coarse_solve: exact (or strong) solve on the coarsest level,
            ``b -> A_L^{-1} b``.
        cycle: ``"v"`` (gamma = 1), ``"w"`` (gamma = 2) or ``"f"``
            (F-cycle: one recursive F-cycle followed by one V-cycle).
        cycle_index: explicit cycle index gamma, a scalar or one per fine
            level. Overrides ``cycle`` when given.
        pre_smooth: number of pre-smoothing sweeps ``nu1`` (may be 0).
        post_smooth: number of post-smoothing sweeps ``nu2`` (may be 0).
        cycles: number of cycles per application (static Python int);
            cycles after the first act on the residual.
        damping: relaxation weight used when a level's smoother is given
            as a diagonal array rather than a callable.

    Returns:
        A callable ``precond(b) -> x`` approximating ``A_0^{-1} b``.
    """
    levels = tuple(MultigridLevel(*level) for level in levels)
    n_fine = len(levels)
    if cycles < 1:
        raise ValueError("cycles must be >= 1")
    if pre_smooth < 0 or post_smooth < 0:
        raise ValueError("pre_smooth and post_smooth must be >= 0")
    if cycle not in ("v", "w", "f"):
        raise ValueError(f"unknown cycle {cycle!r}; expected 'v', 'w' or 'f'")

    if cycle_index is None:
        indices = ({"v": 1, "w": 2, "f": 1}[cycle],) * n_fine
        kind = "f" if cycle == "f" else "mu"
    else:
        kind = "mu"
        if isinstance(cycle_index, int):
            indices = (int(cycle_index),) * n_fine
        else:
            indices = tuple(int(value) for value in cycle_index)
            if len(indices) != n_fine:
                raise ValueError("cycle_index must be a scalar or match len(levels)")
        if any(value < 1 for value in indices):
            raise ValueError("cycle_index entries must be >= 1")

    matvecs = tuple(level.matvec for level in levels)
    restricts = tuple(level.restrict for level in levels)
    prolongs = tuple(level.prolong for level in levels)
    smooth_fns = tuple(
        level.smoother
        if callable(level.smoother)
        else _damped_jacobi_smoother(level.smoother, damping)
        for level in levels
    )

    def correct(level: int, b: jax.Array, kind_l: str) -> jax.Array:
        if level == n_fine:
            return coarse_solve(b)
        matvec_l = matvecs[level]
        smooth = smooth_fns[level]
        x = jnp.zeros_like(b)
        for _ in range(pre_smooth):
            x = smooth(matvec_l, x, b)
        r = restricts[level](b - matvec_l(x))
        e = correct(level + 1, r, kind_l)
        if level + 1 < n_fine:  # repeating an exact coarsest solve is a no-op
            extra = 1 if kind_l == "f" else indices[level] - 1
            for _ in range(extra):
                e = e + correct(level + 1, r - matvecs[level + 1](e), "mu")
        x = x + prolongs[level](e)
        for _ in range(post_smooth):
            x = smooth(matvec_l, x, b)
        return x

    def apply(b: jax.Array) -> jax.Array:
        x = correct(0, b, kind)
        for _ in range(cycles - 1):
            x = x + correct(0, b - matvecs[0](x), kind)
        return x

    return apply


def p_multigrid(
    matvecs: Sequence[MatVec],
    restricts: Sequence[MatVec],
    prolongs: Sequence[MatVec],
    coarse_solve: MatVec,
    *,
    smoothers: Sequence[jax.Array | Callable],
    cycles: int = 1,
    cycle: str = "v",
    cycle_index: int | Sequence[int] | None = None,
    pre_smooth: int = 1,
    post_smooth: int = 1,
    damping: float = 2.0 / 3.0,
) -> MatVec:
    """Multigrid cycle preconditioner from parallel per-level sequences.

    The array-of-structures spelling of :func:`multigrid`: the levels are
    given as four equal-length sequences instead of one sequence of
    :class:`MultigridLevel`. Defaults reproduce the historical behaviour
    exactly, one V-cycle with a single pre- and post-smoothing sweep and
    ``omega = 2/3`` damped Jacobi for array smoothers, and every extra
    keyword is forwarded to :func:`multigrid`.

    Despite the name the routine is agnostic to where the levels come
    from: geometric h-coarsening, semicoarsening, and p-/spectral
    coarsening (lowering polynomial or Legendre/Hermite resolution) are
    all covered. See Trottenberg et al. for the classical theory and
    https://arxiv.org/abs/2110.07663 (Fischer et al.) and
    https://arxiv.org/abs/2108.01751 (Thompson et al.) for p-multigrid
    with spectral level hierarchies.

    Args:
        matvecs: fine-level operators ``v -> A_l v``, finest first,
            length ``L`` (the coarsest level has no matvec).
        restricts: transfers ``r_l -> r_{l+1}``, length ``L``.
        prolongs: transfers ``e_{l+1} -> e_l``, length ``L``.
        coarse_solve: exact (or strong) solve on the coarsest level,
            ``b -> A_L^{-1} b``.
        smoothers: one per fine level. Either a ``jax.Array`` holding
            ``diag(A_l)``, giving one damped-Jacobi sweep
            ``x + damping * diag^{-1} (b - A_l x)``, or a callable
            ``smoother(matvec, x, b) -> x``.
        cycles: number of cycles per application (static Python int);
            cycles after the first act on the residual.
        cycle: ``"v"``, ``"w"`` or ``"f"``; see :func:`multigrid`.
        cycle_index: explicit cycle index, scalar or per level.
        pre_smooth: number of pre-smoothing sweeps.
        post_smooth: number of post-smoothing sweeps.
        damping: relaxation weight for array (diagonal) smoothers.

    Returns:
        A callable ``precond(b) -> x`` approximating ``A_0^{-1} b``.
    """
    matvecs = tuple(matvecs)
    restricts = tuple(restricts)
    prolongs = tuple(prolongs)
    smoothers = tuple(smoothers)
    if not (len(restricts) == len(prolongs) == len(smoothers) == len(matvecs)):
        raise ValueError(
            "matvecs, restricts, prolongs and smoothers must have equal length"
        )
    levels = tuple(
        MultigridLevel(*level)
        for level in zip(matvecs, smoothers, restricts, prolongs, strict=True)
    )
    return multigrid(
        levels,
        coarse_solve,
        cycle=cycle,
        cycle_index=cycle_index,
        pre_smooth=pre_smooth,
        post_smooth=post_smooth,
        cycles=cycles,
        damping=damping,
    )


def semicoarsening_hierarchy(
    shape: Sequence[int],
    coarsen: Sequence[bool],
    rediscretize: Callable[[tuple[int, ...]], tuple[MatVec, Any]],
    *,
    levels: int,
    boundary: str | Sequence[str] = "periodic",
    min_size: int = 4,
    restriction: str | Sequence[str] = "full_weighting",
    prolongation: str | Sequence[str] = "linear",
    dtype: Any = None,
) -> MultigridHierarchy:
    """Assemble semicoarsened multigrid levels by rediscretization.

    Plans the hierarchy with :func:`solvax.transfer.coarsening_plan`,
    builds the separable transfers of each step with
    :func:`solvax.transfer.grid_transfer`, and asks the caller to
    *rediscretize* the operator on every fine level's grid. Only the axes
    selected by ``coarsen`` are ever coarsened, so the strongly coupled
    directions of an anisotropic or streaming operator can be coarsened
    while the others stay fully resolved, the standard remedy when full
    coarsening would break the smoother/coarse-grid complementarity
    (Trottenberg et al., ch. 5).

    Rediscretization (rebuilding ``A`` from the same discrete physics on
    the coarse grid) is preferred here over the Galerkin product
    ``R A P``: it costs nothing beyond evaluating coefficients, and it
    keeps every coarse operator in the same structured form (tridiagonal
    lines, banded planes) that the smoothers in :mod:`solvax.smoothers`
    need. Galerkin coarse operators remain available by simply passing
    them through ``rediscretize``.

    Args:
        shape: finest grid shape.
        coarsen: one boolean per axis; False keeps that axis fine on every
            level.
        rediscretize: callable ``shape -> (matvec, smoother)`` building the
            operator and its smoother on a given grid. It is called once
            per *fine* level (never for the coarsest grid, whose solve the
            caller supplies).
        levels: maximum number of coarsening steps.
        boundary: grid closure for every axis, or one per axis; see
            :func:`solvax.transfer.coarse_axis_size`.
        min_size: smallest coarse length an axis may reach.
        restriction: restriction stencil, shared or per axis.
        prolongation: prolongation stencil, shared or per axis.
        dtype: transfer-matrix dtype.

    Returns:
        A :class:`MultigridHierarchy`; pass ``hierarchy.levels`` and a
        solve for ``hierarchy.shapes[-1]`` to :func:`multigrid`.
    """
    plan = coarsening_plan(
        shape, coarsen, levels=levels, boundary=boundary, min_size=min_size
    )
    built = []
    for index, mask in enumerate(plan.masks):
        fine_shape = plan.shapes[index]
        restrict, prolong = grid_transfer(
            fine_shape,
            mask,
            boundary=boundary,
            restriction=restriction,
            prolongation=prolongation,
            dtype=dtype,
        )
        matvec, smoother = rediscretize(fine_shape)
        built.append(MultigridLevel(matvec, smoother, restrict, prolong))
    return MultigridHierarchy(tuple(built), plan.shapes)


def dense_coarse_solve(
    matvec: MatVec,
    shape: Sequence[int],
    *,
    batch_dims: int = 0,
) -> MatVec:
    """Exact solve of a small matrix-free operator, by probing and dense LU.

    A multigrid recursion has to bottom out on an *exact* solve of the
    coarsest level, or the cycle inherits that level's condition number
    (Trottenberg et al., section 2.4; Brandt 1977). Coarsest levels are
    tiny by construction, so the cheapest exact solve is usually the
    dumbest one: materialize the operator by applying it to every unit
    vector, factor once with a dense LU, and reuse the factors. This
    builder does that for the same matrix-free ``matvec`` the fine levels
    use, so the coarsest operator needs no separate assembled form.

    ``batch_dims`` exploits the structure semicoarsening usually leaves
    behind. When the leading ``batch_dims`` axes are never coarsened *and*
    the operator does not couple across them, a per-species, per-energy or
    per-wavenumber block diagonal, one probe of a grid-local unit vector,
    broadcast over the batch axes, returns the matching column of *every*
    block at once. Both the probing cost and the factorization then drop
    from the full size to the block size: ``O(n_b n^3)`` instead of
    ``O((n_b n)^3)``. Pass ``batch_dims=0`` when the operator does couple
    the leading axes; the result is then the exact dense inverse of the
    whole level.

    Args:
        matvec: the coarsest-level operator ``v -> A v``, on arrays of
            shape ``shape``.
        shape: iterate shape, ``(*batch, *grid)``.
        batch_dims: number of leading axes over which ``A`` is block
            diagonal. The caller asserts that structure; it is not checked,
            and a coupled operator would be silently replaced by its block
            diagonal.

    Returns:
        A callable ``solve(b) -> A^{-1} b`` preserving ``shape``.

    Raises:
        ValueError: if ``batch_dims`` does not leave at least one grid axis.
    """
    shape = tuple(int(n) for n in shape)
    batch_dims = int(batch_dims)
    if not 0 <= batch_dims < len(shape):
        raise ValueError(
            f"batch_dims must leave at least one grid axis of {shape}, got {batch_dims}"
        )
    grid = shape[batch_dims:]
    size = math.prod(grid)
    blocks = math.prod(shape[:batch_dims])

    # The output dtype settles whether the probe basis must be complex;
    # eval_shape answers that by tracing, without running the operator.
    spec = jax.ShapeDtypeStruct(shape, jnp.result_type(float))
    basis = jnp.eye(size, dtype=jax.eval_shape(matvec, spec).dtype).reshape((size, *grid))

    def column(unit: jax.Array) -> jax.Array:
        return matvec(jnp.broadcast_to(unit, shape)).reshape(blocks, size)

    # (size, blocks, size) indexed [column, block, row] -> (blocks, row, column)
    matrix = jnp.transpose(jax.vmap(column)(basis), (1, 2, 0))
    factors = jax.vmap(lu_factor)(matrix)

    def solve(b: jax.Array) -> jax.Array:
        flat = jnp.reshape(b, (blocks, size))
        return jnp.reshape(jax.vmap(lu_solve)(factors, flat), shape)

    return solve


def galerkin_deflation(
    matvec: MatVec,
    smoother: MatVec,
    prolong: MatVec,
    coarse_solve: MatVec,
    coarse_template: jax.Array,
) -> MatVec:
    """Build a symmetry-preserving Galerkin deflation preconditioner.

    Restriction is the exact transpose of ``prolong``. For symmetric
    ``matvec``, ``smoother``, and ``coarse_solve``, the balanced operator

    ``S + (I - S A) P A_c^-1 P.T (I - A S)``

    is symmetric and therefore suitable for PCG. The caller constructs and
    factors the Galerkin coarse operator ``A_c = P.T A P`` once; applications
    require one smoothing solve, one coarse solve, and one balancing solve.

    Args:
        matvec: fine operator ``v -> A v``.
        smoother: symmetric fine approximate inverse ``v -> S v``.
        prolong: coarse-to-fine linear transfer ``v -> P v``.
        coarse_solve: coarse inverse ``v -> A_c^-1 v``.
        coarse_template: zero-like coarse array used to transpose ``prolong``.

    Returns:
        A callable applying the balanced fine-plus-coarse inverse.
    """
    coarse_template = jnp.asarray(coarse_template)

    def restrict(fine: jax.Array) -> jax.Array:
        return jax.linear_transpose(prolong, coarse_template)(fine)[0]

    def apply(residual: jax.Array) -> jax.Array:
        fine = smoother(residual)
        coarse = prolong(coarse_solve(restrict(residual - matvec(fine))))
        return fine + coarse - smoother(matvec(coarse))

    return apply


class _LowRankCorrected(eqx.Module):
    """Woodbury-corrected preconditioner with its precomputed factors."""

    precond: MatVec
    solved_columns: jax.Array  # M^-1 U, shape (*shape, k)
    extraction: jax.Array  # V, shape (*shape, k)
    capacitance_lu: jax.Array
    capacitance_pivots: jax.Array
    contract: tuple[int, ...] = eqx.field(static=True)

    def __call__(self, vector: jax.Array) -> jax.Array:
        base = self.precond(vector)
        weights = jnp.tensordot(
            self.extraction, base, axes=(self.contract, self.contract)
        )
        correction = lu_solve((self.capacitance_lu, self.capacitance_pivots), weights)
        return base - jnp.tensordot(
            self.solved_columns, correction, axes=((-1,), (0,))
        )


def low_rank_corrected(
    precond: MatVec, columns: jax.Array, extraction: jax.Array
) -> MatVec:
    r"""Extend a preconditioner for ``A`` to one for ``A + U V^T``.

    Many operators are a structured part plus a *small-rank* coupling that
    destroys the structure: a moment-restoring collision operator whose
    field-particle term is a handful of outer products, a constraint or
    source border, a rank-one null-space shift, a few dense long-range
    rows. Coarsening or relaxing the sum directly is hopeless, the
    correction is global, so no local smoother is complementary to it, and
    it has no coarse-grid analogue. Splitting it off instead leaves
    multigrid (or any other builder here) facing only the structured part,
    which is what it was designed for, while the coupling is applied
    *exactly* through the Sherman-Morrison-Woodbury identity

    .. math::

        (A + U V^\top)^{-1} = A^{-1} - A^{-1} U
            \left(I_k + V^\top A^{-1} U\right)^{-1} V^\top A^{-1}.

    Substituting the approximate inverse ``M^{-1}`` for ``A^{-1}`` gives an
    approximate inverse of ``A + U V^T`` that reproduces the exact inverse
    whenever ``precond`` is exact, and otherwise inherits the quality of
    ``precond`` on the structured part alone. The rank ``k`` enters only
    through a ``k x k`` dense solve, so the correction is negligible next
    to one cycle whenever ``k`` is small.

    ``M^{-1}U`` and the LU of the ``k x k`` capacitance matrix
    ``I_k + V^T M^{-1} U`` are formed once here, at build time; applying
    the result costs one ``precond`` call, two contractions against the
    factors, and one ``k x k`` triangular solve.

    Args:
        precond: callable ``v -> M^{-1} v`` approximating ``A^{-1}``.
        columns: the left factor ``U``, shape ``(*shape, k)``, where
            ``shape`` is the shape ``precond`` acts on (``(n,)`` for flat
            vectors). Applying ``precond`` to each of the ``k`` columns is
            vectorized with :func:`jax.vmap`.
        extraction: the right factor ``V``, same shape as ``columns``, so
            that the correction to ``A`` is ``sum_j U[..., j] V[..., j]^T``.

    Returns:
        A callable applying the Woodbury-corrected approximate inverse.

    Raises:
        ValueError: if the two factors have different shapes, or fewer than
            two dimensions (a rank axis is required even when ``k == 1``).

    Note:
        The capacitance matrix is singular exactly when ``-1`` is an
        eigenvalue of ``V^T M^{-1} U``, with an exact ``precond`` that is
        precisely the case where ``A + U V^T`` itself is singular. The
        factorization is not pivoted away from that: build the correction
        from a decomposition in which the sum is nonsingular.
    """
    columns = jnp.asarray(columns)
    extraction = jnp.asarray(extraction)
    if columns.shape != extraction.shape:
        raise ValueError(
            f"columns and extraction must have the same shape, got "
            f"{columns.shape} and {extraction.shape}"
        )
    if columns.ndim < 2:
        raise ValueError(
            "columns and extraction need a trailing rank axis, so at least two "
            f"dimensions; got shape {columns.shape}"
        )

    rank = columns.shape[-1]
    contract = tuple(range(columns.ndim - 1))
    solved_columns = jax.vmap(precond, in_axes=-1, out_axes=-1)(columns)
    # Pinned because this capacitance is *inverted*, so its error is amplified
    # by its own conditioning and lands in the identity above. On Ampere and
    # later NVIDIA GPUs XLA satisfies an unpinned matrix product on the tensor
    # cores in TF32 (10 mantissa bits, 4.9e-04). This contraction is
    # matrix-shaped -- ``extraction`` and ``solved_columns`` both keep their
    # rank axis free -- which is exactly when XLA reaches for them. Measured on
    # an RTX A4000 against a float64 reference, with ``precond`` exact so the
    # identity above should hold to roundoff: at a capacitance condition number
    # of 1e+03 the residual ``||(A + U V^T) M^-1 v - v||/||v||`` is 2.0e-03
    # unpinned and 1.5e-04 pinned, and at 1e+05 it is 1.1e+00 unpinned -- no
    # inverse at all -- against 1.2e-02 pinned. This runs once, at build time.
    #
    # The two contractions in ``_LowRankCorrected.__call__`` are the hot path
    # and are vector-shaped, which measured exact unpinned (2.4e-07 and
    # 8.0e-08, bit-identical to pinned); pinning them would cost tensor-core
    # throughput for nothing.
    capacitance = jnp.eye(rank, dtype=solved_columns.dtype) + jnp.tensordot(
        extraction, solved_columns, axes=(contract, contract),
        precision=jax.lax.Precision.HIGHEST,
    )
    lu, pivots = lu_factor(capacitance)
    return _LowRankCorrected(precond, solved_columns, extraction, lu, pivots, contract)


def mixed_precision(precond: MatVec, dtype=jnp.float32) -> MatVec:
    """Run any preconditioner in low precision.

    Wraps ``precond`` with :func:`solvax.refine.as_low_precision`: the
    input vector is cast down to ``dtype``, the preconditioner applied,
    and the result cast back to the input's precision. Since a right
    preconditioner only needs to *cluster the spectrum*, low-precision
    application typically changes the iteration count marginally while
    halving memory traffic, and flexible GMRES (:func:`solvax.krylov.
    gmres`) can accommodate inexact, step-dependent
    preconditioning, with residuals still accumulated in working
    precision (Carson & Higham, SIAM J. Sci. Comput. 40, A817 (2018)).

    Args:
        precond: any preconditioner callable ``v -> M^{-1} v``.
        dtype: precision to apply it in (default ``float32``).

    Returns:
        A callable with the same signature, low precision inside.
    """
    return as_low_precision(precond, dtype)


def kronecker_nkp(
    a_factors: tuple[jax.Array, jax.Array],
    b_factors: tuple[jax.Array, jax.Array],
) -> MatVec:
    """Apply ``(A ⊗ B)^{-1}`` from LU factors of the small factors.

    For ``v = vec(V)`` in row-major (C) order with ``V`` of shape
    ``(na, nb)``, the Kronecker identity reads ``(A ⊗ B) vec(V) =
    vec(A V B^T)``, so the inverse is two *small* solve sets instead of
    one ``(na*nb)``-sized one:

        X = A^{-1} V B^{-T},        (A ⊗ B)^{-1} v = vec(X),

    at O(na^2 nb + na nb^2) cost per application. Combine with
    :func:`nearest_kronecker` to build an automatic structural
    preconditioner for operators that are only *approximately* Kronecker
    (separable up to weak coupling): ``M = A ⊗ B`` nearest to the true
    operator clusters the spectrum of ``A M^{-1}`` around 1.

    Args:
        a_factors: ``jax.scipy.linalg.lu_factor`` output for ``A``,
            shape ``(na, na)``.
        b_factors: ``jax.scipy.linalg.lu_factor`` output for ``B``,
            shape ``(nb, nb)``.

    Returns:
        A callable applying ``(A ⊗ B)^{-1}`` to flat ``(na * nb,)``
        vectors.
    """
    a_lu, a_piv = a_factors
    b_lu, b_piv = b_factors
    na = a_lu.shape[0]
    nb = b_lu.shape[0]

    def apply(v: jax.Array) -> jax.Array:
        rhs = v.reshape(na, nb)
        y = lu_solve((a_lu, a_piv), rhs)  # A^{-1} V
        x = lu_solve((b_lu, b_piv), y.T).T  # A^{-1} V B^{-T}
        return x.reshape(v.shape)

    return apply


def nearest_kronecker(
    matrix: jax.Array, na: int, nb: int
) -> tuple[jax.Array, jax.Array]:
    """Nearest-Kronecker-product factors of a dense matrix.

    Finds ``A`` (``na x na``) and ``B`` (``nb x nb``) minimizing
    ``||M - A ⊗ B||_F`` via the Van Loan-Pitsianis rearrangement: the
    permutation ``R(M)[i*na + j, p*nb + q] = M[i*nb + p, j*nb + q]``
    turns every Kronecker product into a rank-1 matrix
    ``vec(A) vec(B)^T``, so the nearest one is the leading singular
    triplet of ``R(M)``, ``A = sqrt(s_1) unvec(u_1)``,
    ``B = sqrt(s_1) unvec(v_1)`` (Van Loan & Pitsianis 1993). The
    factors are unique up to the inert scaling
    ``(c A) ⊗ (B / c) = A ⊗ B``. Feed the LU of the result to
    :func:`kronecker_nkp` for an automatic structural preconditioner.

    Args:
        matrix: dense matrix of shape ``(na * nb, na * nb)``.
        na: size of the left (outer) factor.
        nb: size of the right (inner) factor.

    Returns:
        The pair ``(A, B)`` with shapes ``(na, na)`` and ``(nb, nb)``.
    """
    matrix = jnp.asarray(matrix)
    if matrix.shape != (na * nb, na * nb):
        raise ValueError(f"matrix must have shape {(na * nb, na * nb)}")
    r = matrix.reshape(na, nb, na, nb).transpose(0, 2, 1, 3)
    r = r.reshape(na * na, nb * nb)
    u, s, vt = jnp.linalg.svd(r, full_matrices=False)
    scale = jnp.sqrt(s[0])
    a = (scale * u[:, 0]).reshape(na, na)
    b = (scale * vt[0]).reshape(nb, nb)
    return a, b


def alfven_block(
    alpha_v: jax.Array,
    alpha_b: jax.Array,
    theta: jax.Array,
) -> Callable[[tuple[jax.Array, jax.Array]], tuple[jax.Array, jax.Array]]:
    r"""Exact per-mode inverse of the implicit Alfvén wave block.

    An implicit step of linearized incompressible MHD about a uniform
    guide field couples each Fourier mode of the velocity and magnetic
    fields through the 2x2 system

    .. math::

        \begin{pmatrix} \alpha_v & -i\theta \\
                        -i\theta & \alpha_b \end{pmatrix}
        \begin{pmatrix} \hat v \\ \hat b \end{pmatrix}
        =
        \begin{pmatrix} r_v \\ r_b \end{pmatrix},

    with :math:`\alpha_{v,b} = 1 + \{\nu,\eta\} k^2 \Delta t` and
    :math:`\theta = k_\parallel v_A \Delta t`. Because the determinant
    :math:`\alpha_v \alpha_b + \theta^2` is real and positive, the block
    inverts exactly and elementwise. Used as ``precond=`` for
    :func:`solvax.krylov.gmres`, it makes the iteration count of the
    linearized system independent of :math:`B_0 \Delta t k_\parallel`,
    which is the regime where a diffusion-only diagonal preconditioner
    degrades (Chacón, Phys. Plasmas 15, 056103, 2008, specialized to the
    Fourier setting where the Schur solve is exact).

    Args:
        alpha_v: velocity diagonal ``1 + nu k^2 dt``, any broadcastable
            shape.
        alpha_b: magnetic diagonal ``1 + eta k^2 dt``, same shape.
        theta: wave coupling ``k_parallel v_A dt``, same shape.

    Returns:
        A callable mapping the residual pair ``(r_v, r_b)`` to the exact
        block solve, preserving shapes and complex dtypes.
    """
    determinant = alpha_v * alpha_b + theta * theta

    def apply(residual: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
        r_v, r_b = residual
        v = (alpha_b * r_v + 1j * theta * r_b) / determinant
        b = (1j * theta * r_v + alpha_v * r_b) / determinant
        return v, b

    return apply
