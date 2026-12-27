"""Separable (fast-diagonalization) inverses and the variable-coefficient flux-form operator.

On a rectilinear cell-centred grid the finite-volume Laplacian is a Kronecker sum of
one-dimensional operators ``M_a = W_a^{-1} K_a``: ``K_a`` is the symmetric conductance matrix,
``W_a`` the cell widths. ``K_a v = lambda W_a v`` is solved once on the host, so ``shift -
coefficient * laplacian`` is inverted by three contractions and a divide (:class:`FastDiagonal`).
Each axis is homogeneous Dirichlet (the face lies half a cell from the centre), Neumann or
periodic, or a ``(lower, upper)`` pair of Dirichlet and Neumann ends, as an inflow-outflow duct's
pressure is.

:class:`FluxFormOperator` is ``A x = V (s x - c div(G grad x))`` for cell arrays ``k`` and ``s``
and a scalar ``c``, with ``V`` the cell volumes. The flux per unit area through a face is ``(x2 -
x1) / (d1/k1 + d2/k2)``, ``d`` the half widths of its two cells (a series resistance, so what
leaves one cell enters the next); a boundary face takes its cell's ``k``. Face area and cell
volume enter once, in the divergence. ``A`` is symmetric positive definite, solved by
:func:`solvax.pcg_linear_solve` preconditioned with the :class:`FastDiagonal` inverse at the
volume-mean coefficients.

References
----------
- R. E. Lynch, J. R. Rice & D. H. Thomas, "Direct solution of partial difference equations by
  tensor product methods", Numer. Math. 6, 185 (1964) -- fast diagonalization.
- S. V. Patankar, *Numerical Heat Transfer and Fluid Flow* (1980), section 4.2.3 -- the
  harmonic-mean face conductivity.
"""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Callable, Sequence
from typing import Any, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from solvax.pcg import pcg_linear_solve

__all__ = [
    "FastDiagonal",
    "FastDiagonalSchur",
    "FluxFormOperator",
    "SpdSolveInfo",
    "fast_diagonal",
    "fast_diagonal_schur",
    "flux_form_operator",
]

_KINDS = ("dirichlet", "neumann", "periodic")
_ENDS = ("dirichlet", "neumann")


def _ends(kind) -> tuple[str, str]:
    """An axis kind as its ``(lower, upper)`` ends: one of ``_KINDS`` or a pair from ``_ENDS``."""
    if isinstance(kind, str) and kind in _KINDS:
        return kind, kind
    ends = tuple(kind) if isinstance(kind, (tuple, list)) else ()
    if len(ends) != 2 or not all(isinstance(end, str) and end in _ENDS for end in ends):
        raise ValueError(
            f"axis kind must be one of {_KINDS} or a (lower, upper) pair of {_ENDS}, got {kind!r}"
        )
    return ends


def _kinds(kinds) -> tuple[Any, ...]:
    """``kinds`` validated, each pair of ends a tuple (hashable, for a static field)."""
    for kind in kinds:
        _ends(kind)  # raises on an unknown kind
    return tuple(kind if isinstance(kind, str) else tuple(kind) for kind in kinds)


def _has_dirichlet_end(kinds) -> bool:
    """A Dirichlet end on any axis removes the constants from the null space."""
    return any("dirichlet" in _ends(kind) for kind in kinds)


class SpdSolveInfo(NamedTuple):
    """Status of a symmetric positive-definite solve. A solve with ``converged`` False returns NaN.

    Attributes:
        converged: traced boolean: PCG reached ``rtol``, everything is finite and, for a singular
            operator, the right-hand side is compatible.
        iterations: PCG iterations.
        residual: final relative residual norm of the gauge-fixed system.
        status: the :func:`solvax.pcg` status code.
        defect: for a singular operator the volume mean of the right-hand side,
            ``sum(rhs) / sum(V)``, which the gauge would otherwise absorb; zero otherwise.
    """

    converged: jax.Array
    iterations: jax.Array
    residual: jax.Array
    status: jax.Array
    defect: jax.Array


def _axis_modes(widths, kind):
    """``(Q, Q^{-1}, lambda)`` with ``W^{-1} K = Q diag(lambda) Q^{-1}`` for one axis."""
    w = np.asarray(widths, dtype=np.float64)
    lower, upper = _ends(kind)
    if w.ndim != 1 or w.size == 0 or not np.all(np.isfinite(w) & (w > 0.0)):
        raise ValueError("widths must be one 1-D array of positive finite cell widths per axis")
    n, i = w.size, np.arange(w.size - 1)
    c = 2.0 / (w[:-1] + w[1:])
    k = np.zeros((n, n))
    k[i, i] += c
    k[i + 1, i + 1] += c
    k[i, i + 1] -= c
    k[i + 1, i] -= c
    if lower == "dirichlet":
        k[0, 0] += 2.0 / w[0]
    if upper == "dirichlet":
        k[-1, -1] += 2.0 / w[-1]
    if lower == "periodic":
        wrap = 2.0 / (w[0] + w[-1])
        k[0, 0] += wrap
        k[-1, -1] += wrap
        k[0, -1] -= wrap
        k[-1, 0] -= wrap
    root = np.sqrt(w)
    lam, vec = np.linalg.eigh(k / np.outer(root, root))
    lam = np.maximum(lam, 0.0)
    basis, inverse = vec / root[:, None], vec.T * root[None, :]
    if "dirichlet" not in (lower, upper):
        lam[0] = 0.0  # the constants: exactly zero, not rounding
        length = np.sqrt(w.sum())
        basis[:, 0] = 1.0 / length
        inverse[0] = w / length
    return basis, inverse, lam


def _volumes(widths) -> np.ndarray:
    return functools.reduce(np.multiply.outer, [np.asarray(w, np.float64) for w in widths])


def _contract(matrices, x: jax.Array, transpose: bool, constant_axes=()) -> jax.Array:
    for axis, m in enumerate(matrices):
        m = jnp.asarray(m, jnp.real(x).dtype)
        x = jnp.moveaxis(x, axis, 0)
        if axis in constant_axes:
            # M 1 has only its constant mode. Subtract the reference slice before
            # projecting so identical slices give exact zeros in every other mode.
            mean = jnp.tensordot(m[:1], x, axes=1)
            # Half differences also fit when two finite slices have opposite signs.
            higher = jnp.tensordot(2 * m[1:, 1:], 0.5 * x[1:] - 0.5 * x[:1], axes=1)
            x = jnp.concatenate((mean, higher), axis=0)
        else:
            x = jnp.tensordot(m.T if transpose else m, x, axes=1)
        x = jnp.moveaxis(x, 0, axis)
    return x


def _is_zero(value) -> bool:
    try:
        return bool(jnp.all(jnp.asarray(value) == 0.0))
    except jax.errors.ConcretizationTypeError:
        return False


class FastDiagonal(eqx.Module):
    """The separable operator ``shift - coefficient * sum_a weights[a] * laplacian_a``.

    It is applied and inverted spectrally. The eigenvectors are the unweighted ones: ``weights``
    (one scalar per axis) only change the eigenvalue sum, so the solve stays three contractions
    and a divide.

    Cell-space convention: ``solve(r)`` returns ``x`` with ``(shift - coefficient * laplacian) x =
    r``, ``laplacian`` the finite-volume one (per unit volume), so the operator is symmetric only
    in the volume-weighted inner product and ``transpose=True`` solves the plain transpose. With
    ``shift == 0`` and no Dirichlet end the constants are its null space (``singular``): the
    solve is the pseudo-inverse, which drops the volume-mean part of ``r`` and returns zero volume
    mean. ``shift``, ``coefficient`` and ``weights`` are leaves and differentiable (the solve is a
    direct formula in them); the widths are geometry and are not differentiated. Build with
    :func:`fast_diagonal`.

    Attributes:
        basis: Per axis, the eigenvector matrix ``Q_a`` of ``W_a^{-1} K_a``, shape ``(n_a, n_a)``.
        inverse: Per axis, ``Q_a^{-1}``, shape ``(n_a, n_a)``. The forward transform
            evaluates nonconstant modes on slice differences to preserve uniform fields.
        eigenvalues: Per axis, the eigenvalues of ``-laplacian_a``, shape ``(n_a,)``.
        volumes: Cell volumes on the grid shape (product of the per-axis widths).
        shift: Scalar ``shift``.
        coefficient: Scalar ``coefficient``.
        weights: Per-axis weights, shape ``(n_axes,)``.
        constant_axes: Axes with a constant eigenvector for eigenvalue zero.
        singular: Static flag: the constants are the null space and :meth:`solve` is
            the pseudo-inverse.
    """

    basis: tuple[jax.Array, ...]
    inverse: tuple[jax.Array, ...]
    eigenvalues: tuple[jax.Array, ...]
    volumes: jax.Array
    shift: jax.Array
    coefficient: jax.Array
    weights: jax.Array
    singular: bool = eqx.field(static=True)
    constant_axes: tuple[int, ...] = eqx.field(static=True, kw_only=True, default=())

    def _axes(self) -> list[jax.Array]:
        """The 1-D eigenvalues of ``-laplacian_a``, each broadcast along its own axis."""
        n = len(self.basis)
        return [
            lam.reshape([-1 if i == a else 1 for i in range(n)])
            for a, lam in enumerate(self.eigenvalues)
        ]

    def symbol(self) -> jax.Array:
        """The eigenvalue of every mode, on the grid shape."""
        total: Any = sum(w * lam for w, lam in zip(self.weights, self._axes(), strict=True))
        return self.shift + self.coefficient * total

    def _to_modes(self, x):
        return _contract(self.inverse, x, False, self.constant_axes)

    def matvec(self, x: jax.Array) -> jax.Array:
        """Apply the operator spectrally."""
        return _contract(self.basis, self.symbol() * self._to_modes(x), False)

    def solve(self, rhs: jax.Array, *, transpose: bool = False) -> jax.Array:
        """Return ``x`` with ``operator x = rhs`` (``operator^T x = rhs`` if ``transpose``)."""
        symbol, null = self.symbol(), (0,) * len(self.basis)
        if self.singular:
            symbol = symbol.at[null].set(1.0)
        modes = (_contract(self.basis, rhs, True) if transpose else self._to_modes(rhs)) / symbol
        if self.singular:
            modes = modes.at[null].set(0.0)
        if transpose:
            return jax.linear_transpose(self._to_modes, modes)(modes)[0]
        return _contract(self.basis, modes, False)

    @property
    def scale(self) -> jax.Array:
        """The mean eigenvalue over the non-null modes: the operator's typical size."""
        return jnp.sum(self.symbol()) / (self.volumes.size - self.singular)


def _factor(widths, kinds) -> dict[str, Any]:
    """The eigen-factors, volumes and null-space flag shared by every separable operator."""
    if len(widths) != len(kinds):
        raise ValueError("widths and kinds need one entry per axis")
    modes = [_axis_modes(w, k) for w, k in zip(widths, kinds, strict=True)]
    real = jnp.result_type(float)
    return dict(
        basis=tuple(jnp.asarray(m[0], real) for m in modes),
        inverse=tuple(jnp.asarray(m[1], real) for m in modes),
        eigenvalues=tuple(jnp.asarray(m[2], real) for m in modes),
        volumes=jnp.asarray(_volumes(widths), real),
        constant_axes=tuple(a for a, kind in enumerate(kinds) if "dirichlet" not in _ends(kind)),
    )


def fast_diagonal(widths, kinds, *, shift=0.0, coefficient=1.0, weights=None) -> FastDiagonal:
    """Factor ``shift - coefficient * sum_a weights[a] * laplacian_a`` on cells of ``widths``.

    ``widths`` is one 1-D array of cell widths per axis. ``kinds`` gives each axis
    ``"dirichlet"``, ``"neumann"`` or ``"periodic"``, or a ``(lower, upper)`` pair of
    ``"dirichlet"`` and ``"neumann"`` ends, all homogeneous (boundary data belong in the
    right-hand side). ``weights`` is one scalar per axis (default one). The widths must be
    concrete. ``shift == 0``, concretely, on a grid with no Dirichlet end is the singular case
    of :class:`FastDiagonal`.

    Args:
        widths: One concrete 1-D array of positive cell widths per axis.
        kinds: One boundary kind (or ``(lower, upper)`` pair) per axis.
        shift: Scalar ``shift``; concrete zero with no Dirichlet end gives the singular case.
        coefficient: Scalar multiplying the weighted Laplacian.
        weights: One scalar per axis; ``None`` means all ones.

    Returns:
        The factored :class:`FastDiagonal`.
    """
    real = jnp.result_type(float)
    weights = jnp.ones(len(widths), real) if weights is None else jnp.asarray(weights, real)
    if weights.shape != (len(widths),):
        raise ValueError("weights needs one scalar per axis")
    return FastDiagonal(
        **_factor(widths, kinds),
        shift=jnp.asarray(shift, real),
        coefficient=jnp.asarray(coefficient, real),
        weights=weights,
        singular=_is_zero(shift) and not _has_dirichlet_end(kinds),
    )


def _spd_solve(
    operator,
    precondition,
    rhs,
    volumes,
    scale,
    singular,
    valid,
    *,
    x0,
    rtol,
    max_steps,
    defect_rtol,
):
    """PCG on a symmetric ``V``-space operator with gauge, compatibility and failure handling.

    Singular: the rank-one term ``alpha V (V . x) / sum V`` makes the operator positive definite,
    the preconditioner gains the matching inverse on the constants, and the volume mean is
    removed afterwards.
    """
    eps = jnp.finfo(rhs.dtype).eps
    rtol = (1.0e-11 if rhs.dtype == jnp.float64 else 1.0e-5) if rtol is None else rtol
    defect_rtol = jnp.sqrt(eps) if defect_rtol is None else defect_rtol
    # |sum r| <= sum |r| is exact, but the two sums may be reduced in different orders (a GPU
    # does) and then a one-signed r fails it by an ulp: at defect_rtol >= 1 nothing is tested.
    defect_rtol = jnp.where(defect_rtol >= 1.0, jnp.finfo(rhs.dtype).max, defect_rtol)
    total = jnp.sum(volumes)
    if singular:
        alpha, base, inner = lax.stop_gradient(scale), operator, precondition

        def operator(x):
            return base(x) + alpha * volumes * jnp.sum(volumes * x) / total

        def precondition(r):
            return inner(r) + jnp.sum(r) / (alpha * total)

    # The solve masks ``x`` by its own convergence. Masked here by the diagnostics, ``x`` would be
    # batched under ``jax.jacfwd``: ``custom_linear_solve`` batches its auxiliary outputs.
    result = pcg_linear_solve(
        operator, rhs, x0=x0, precond=precondition, rtol=rtol, max_steps=max_steps,
        nan_on_failure=True,
    )
    x, checked = result.x, valid
    defect = jnp.sum(rhs) / total if singular else jnp.zeros((), rhs.dtype)
    if singular:
        x = x - jnp.sum(volumes * x) / total
        checked = checked & (jnp.abs(jnp.sum(rhs)) <= defect_rtol * jnp.sum(jnp.abs(rhs)))
    # NaN value and NaN derivatives in every input, closed-over leaves included: the factor's
    # derivative is NaN and the adjoint solve carries it (not a silent zero gradient).
    x = x * jnp.where(checked, 1.0, jnp.nan)
    ok = checked & result.converged
    return x, SpdSolveInfo(
        ok, result.iterations, result.relative_residual_norm, result.status, defect
    )


def _slab(x, axis, start, stop):
    return lax.slice_in_dim(x, start, stop, axis=axis)


def _pad(x, axis, kind, odd=False):
    """Ghost cells on both sides of ``axis``: wrapped, or the edge cell (negated at a Dirichlet
    end if ``odd``)."""
    n = x.shape[axis]
    first, last = _slab(x, axis, 0, 1), _slab(x, axis, n - 1, n)
    lower, upper = _ends(kind)
    low, high = (last, first) if lower == "periodic" else (first, last)
    if odd:
        low = -low if lower == "dirichlet" else low
        high = -high if upper == "dirichlet" else high
    return jnp.concatenate([low, x, high], axis=axis)


def _on_slabs(local, mesh, periodic, cells, last=()):
    """``local(j, shift, *cells, *last)`` on each device's planes of axis 0, ``j`` their indices.

    ``shift(x, 1)`` holds plane ``j - 1`` at ``j`` and ``shift(x, -1)`` plane ``j + 1``: one plane
    per device moves. A plane outside the grid is zero, or wrapped if ``periodic``. ``last`` are
    arrays every device gets whole. The blocks are equal: a count of planes that the devices do
    not divide is filled up with zero planes, which are cut off again.
    """
    from solvax.parallel import _CHECK_KEYWORD, _shard_map

    name, n, ndim = mesh.axis_names[0], cells[0].shape[0], cells[0].ndim
    size = -(-n // mesh.size)
    owner, end = divmod(n - 1, size)  # where the last plane is
    up = [(d, d + 1) for d in range(owner)] + [(owner, 0)] * periodic
    down = [(b, a) for a, b in up]

    def block(*args):
        device = lax.axis_index(name)
        j = (device * size + jnp.arange(size)).reshape([-1] + [1] * (ndim - 1))

        def shift(x, step):
            if step == 1:
                top = jnp.where(device == owner, x[end : end + 1], x[-1:])
                return jnp.concatenate([lax.ppermute(top, name, up), x[:-1]])
            ghost = lax.ppermute(x[:1], name, down)
            return jnp.where(j == n - 1, ghost, jnp.concatenate([x[1:], ghost]))

        return local(j, shift, *args)

    fill = [(0, size * mesh.size - n, 0)] + [(0, 0, 0)] * (ndim - 1)
    split, whole = jax.sharding.PartitionSpec(name), jax.sharding.PartitionSpec()
    check: dict[str, Any] = {_CHECK_KEYWORD: False}
    mapped = _shard_map(
        block,
        mesh=mesh,
        in_specs=(split,) * len(cells) + (whole,) * len(last),
        out_specs=split,
        **check,
    )
    return mapped(*(lax.pad(x, jnp.zeros((), x.dtype), fill) for x in cells), *last)[:n]


class FluxFormOperator(eqx.Module):
    """``A x = V (shift x - coefficient div(G grad x))`` on a rectilinear grid (module docstring).

    Leaves: ``conductivity`` and ``shift`` (cell arrays), ``coefficient`` (scalar), the widths and
    the preconditioner. They may be traced, and :meth:`with_coefficients` swaps the first three
    without changing the structure, so the compiled program is reused. ``A`` is symmetric, so its
    transpose solve is the solve itself; :meth:`solve` differentiates implicitly
    (:func:`solvax.pcg_linear_solve`) in ``rhs``, ``conductivity``, ``shift`` and ``coefficient``.
    The preconditioner stays at the volume means given at construction and carries no derivative:
    it only steers the iteration.

    ``shift == 0`` (concretely) with no Dirichlet end is the singular variant, the constants its
    null space: :meth:`solve` solves the compatible part, returns zero volume mean and reports the
    removed defect ``sum(rhs) / sum(V)`` in its info.

    Attributes:
        widths: One 1-D array of cell widths per axis.
        conductivity: Cell array ``k`` (the ``G`` of the flux).
        shift: Cell array ``s``.
        coefficient: Scalar ``c``.
        preconditioner: :class:`FastDiagonal` at the volume-mean coefficients.
        kinds: Static per-axis boundary kinds.
        slab_mesh: Static one-axis mesh that splits axis 0, or ``None``.
    """

    widths: tuple[jax.Array, ...]
    conductivity: jax.Array
    shift: jax.Array
    coefficient: jax.Array
    preconditioner: FastDiagonal
    kinds: tuple[str, ...] = eqx.field(static=True)
    slab_mesh: jax.sharding.Mesh | None = eqx.field(static=True, default=None)

    def with_coefficients(
        self, conductivity=None, shift=None, coefficient=None
    ) -> FluxFormOperator:
        """The same operator at other coefficient values (traced arrays allowed, no recompile)."""
        grid = self.conductivity.shape
        new: dict[str, Any] = {
            name: jnp.broadcast_to(
                jnp.asarray(value, self.conductivity.dtype), grid if name != "coefficient" else ()
            )
            for name, value in (
                ("conductivity", conductivity),
                ("shift", shift),
                ("coefficient", coefficient),
            )
            if value is not None
        }
        return dataclasses.replace(self, **new)

    def _along(self, axis):
        return self.widths[axis].reshape([-1 if i == axis else 1 for i in range(len(self.widths))])

    def conductances(self) -> tuple[jax.Array, ...]:
        """Per axis ``1 / (d1/k1 + d2/k2)`` on its ``n + 1`` faces: flux per unit area per jump."""
        out = []
        for axis, kind in enumerate(self.kinds):
            if axis == 0 and self.slab_mesh is not None:
                out.append(self._split_conductances(kind == "periodic"))
                continue
            k, half = _pad(self.conductivity, axis, kind), _pad(self._along(axis), axis, kind) / 2.0
            n = self.conductivity.shape[axis]
            out.append(
                1.0
                / (
                    _slab(half, axis, 0, n + 1) / _slab(k, axis, 0, n + 1)
                    + _slab(half, axis, 1, n + 2) / _slab(k, axis, 1, n + 2)
                )
            )
        return tuple(out)

    def _split_conductances(self, periodic):
        n, r = self.conductivity.shape[0], self._along(0) / 2.0 / self.conductivity

        def local(j, shift, r):
            below = shift(r, 1) if periodic else jnp.where(j == 0, r, shift(r, 1))
            return 1.0 / jnp.where(j < n, below + r, 1.0)

        g = _on_slabs(local, self.slab_mesh, periodic, (r,))
        last = g[:1] if periodic else 1.0 / (r[-1:] + r[-1:])
        # Not a concatenation: along a split axis the compiler gathers the whole array for it.
        faces = lax.pad(g, jnp.zeros((), g.dtype), [(0, 1, 0)] + [(0, 0, 0)] * (g.ndim - 1))
        return jnp.where(jnp.arange(n + 1).reshape([-1] + [1] * (g.ndim - 1)) == n, last, faces)

    def _split_difference(self, x, conductance):
        """Flux through the upper face minus flux through the lower face of each cell, axis 0."""
        n, (lower, upper) = x.shape[0], _ends(self.kinds[0])
        periodic = lower == "periodic"

        def local(j, shift, x, g, last):
            below = shift(x, 1)
            if not periodic:
                below = jnp.where(j == 0, -x if lower == "dirichlet" else x, below)
            flux = g * (x - below)
            above = shift(flux, -1)
            if not periodic:
                ghost = -x if upper == "dirichlet" else x
                above = jnp.where(j == n - 1, last * (ghost - x), above)
            return above - flux

        cells = (x, conductance[:n])
        return _on_slabs(local, self.slab_mesh, periodic, cells, (conductance[n:],))

    def _apply(self, x, conductances):
        volumes = self.preconditioner.volumes
        out = 0.0 if self.preconditioner.singular else volumes * self.shift * x
        for axis, kind in enumerate(self.kinds):
            if axis == 0 and self.slab_mesh is not None:
                step = self._split_difference(x, conductances[0])
            else:
                n = x.shape[axis]
                xp = _pad(x, axis, kind, odd=True)
                flux = conductances[axis] * (_slab(xp, axis, 1, n + 2) - _slab(xp, axis, 0, n + 1))
                step = _slab(flux, axis, 1, n + 1) - _slab(flux, axis, 0, n)
            out = out - self.coefficient * volumes / self._along(axis) * step
        return out

    def apply(
        self, x: jax.Array, *, conductances: tuple[jax.Array, ...] | None = None
    ) -> jax.Array:
        """Apply A with optional face conductances for this call only.

        Supply one array per axis in the shape and units of :meth:`conductances`.
        On a periodic axis the first face sets the seam flux at both ends.
        The last entry is redundant. Neither :meth:`lift` nor :meth:`solve`
        uses these overrides.
        """
        if conductances is None:
            return self._apply(x, self.conductances())
        if len(conductances) != len(self.kinds):
            raise ValueError("expected one conductance array per axis")
        faces = list(conductances)
        for axis, (kind, g) in enumerate(zip(self.kinds, faces, strict=True)):
            shape = list(self.conductivity.shape)
            shape[axis] += 1
            if g.shape != tuple(shape):
                raise ValueError(f"conductances on axis {axis} must have shape {tuple(shape)}")
            if kind == "periodic" and (axis > 0 or self.slab_mesh is None):
                faces[axis] = jnp.concatenate(
                    [_slab(g, axis, 0, shape[axis] - 1), _slab(g, axis, 0, 1)], axis=axis
                )
        return self._apply(x, tuple(faces))

    def lift(self, data) -> jax.Array:
        """What non-homogeneous boundary data add to the rhs: solve ``A x = rhs + lift(data)``.

        ``data[axis] = (lower, upper)`` or ``None``, each broadcastable to the boundary slab: the
        value of ``x`` on a Dirichlet face, or the gradient ``dx/d(axis)`` on a Neumann face (the
        flux is that gradient times the boundary cell's ``k``), each end by its own kind. A periodic
        axis takes none.
        """
        out = jnp.zeros_like(self.conductivity)
        for axis, (kind, pair, c) in enumerate(
            zip(self.kinds, data, self.conductances(), strict=True)
        ):
            if pair is None:
                continue
            if kind == "periodic":
                raise ValueError("a periodic axis has no boundary data")
            n, k, (lo, hi) = self.conductivity.shape[axis], self.conductivity, pair
            lower, upper = _ends(kind)
            if lower == "dirichlet":
                low = -2.0 * _slab(c, axis, 0, 1) * lo
            else:
                low = _slab(k, axis, 0, 1) * lo
            if upper == "dirichlet":
                high = 2.0 * _slab(c, axis, n, n + 1) * hi
            else:
                high = _slab(k, axis, n - 1, n) * hi
            extra = jnp.concatenate(
                [low, jnp.zeros_like(_slab(c, axis, 0, n - 1)), high], axis=axis
            )
            step = _slab(extra, axis, 1, n + 1) - _slab(extra, axis, 0, n)
            out = out + self.coefficient * self.preconditioner.volumes / self._along(axis) * step
        return out

    def solve(
        self,
        rhs: jax.Array,
        *,
        rtol: float | None = None,
        max_steps: int = 200,
        x0: jax.Array | None = None,
        defect_rtol: float | None = None,
    ) -> tuple[jax.Array, SpdSolveInfo]:
        """Return ``x`` with ``A x = rhs`` (``rhs`` includes the cell volume) and a status.

        PCG from ``x0`` (zero by default; the tangent and adjoint solves start from zero) to
        ``rtol`` of ``rhs`` (default 1e-11 in float64, 1e-5 otherwise). Unconverged, a
        nonpositive coefficient, a nonfinite value or, singular, a right-hand side whose volume
        mean exceeds ``defect_rtol`` of its absolute sum (default sqrt(eps); 1 or more tests
        nothing): NaN value and NaN derivatives in every input.
        """
        pre, g = lax.stop_gradient(self.preconditioner), self.conductances()
        volumes = pre.volumes
        valid = (
            jnp.all(self.conductivity > 0.0) & (self.coefficient > 0.0) & jnp.all(self.shift >= 0.0)
        )
        return _spd_solve(
            lambda x: self._apply(x, g),
            lambda r: pre.solve(r / volumes),
            rhs,
            volumes,
            pre.scale,
            pre.singular,
            valid,
            x0=x0,
            rtol=rtol,
            max_steps=max_steps,
            defect_rtol=defect_rtol,
        )


def flux_form_operator(
    widths, kinds, conductivity, shift, coefficient, *, slab_mesh=None
) -> FluxFormOperator:
    """Build :class:`FluxFormOperator` on cells of ``widths`` (concrete, one 1-D array per axis).

    ``conductivity`` and ``shift`` are cell arrays or scalars, ``coefficient`` a scalar. The
    preconditioner is the separable inverse at their volume means. ``kinds`` are those of
    :func:`fast_diagonal`. ``shift == 0`` selects the singular variant on a grid with no Dirichlet
    end.

    Args:
        widths: One concrete 1-D array of positive cell widths per axis.
        kinds: One boundary kind (or ``(lower, upper)`` pair) per axis.
        conductivity: Cell array or scalar ``k``, broadcast to the grid.
        shift: Cell array or scalar ``s``, broadcast to the grid.
        coefficient: Scalar ``c``.
        slab_mesh: One-axis mesh over which the caller splits axis 0. The operator and the
            conductances then send one plane to each neighbour, for any number of planes. The
            values are the same to rounding. ``None`` or one device leaves the layout to JAX.

    Returns:
        The :class:`FluxFormOperator` with its preconditioner.
    """
    if slab_mesh is not None and len(slab_mesh.axis_names) != 1:
        raise ValueError("slab_mesh needs exactly one axis")
    if slab_mesh is not None and slab_mesh.size == 1:
        slab_mesh = None
    real = jnp.result_type(float)
    shape = tuple(len(w) for w in widths)
    k = jnp.broadcast_to(jnp.asarray(conductivity, real), shape)
    s = jnp.broadcast_to(jnp.asarray(shift, real), shape)
    volumes = jnp.asarray(_volumes(widths), real)

    def mean(a):
        return jnp.sum(volumes * a) / jnp.sum(volumes)

    c = jnp.asarray(coefficient, real)
    pre = fast_diagonal(
        widths, kinds, shift=0.0 if _is_zero(s) else mean(s), coefficient=c * mean(k)
    )
    widths = tuple(jnp.asarray(w, real) for w in widths)
    return FluxFormOperator(widths, k, s, c, lax.stop_gradient(pre), _kinds(kinds), slab_mesh)


class FastDiagonalSchur(FastDiagonal):
    """The spectral multiplier of the Schur complement ``S = -D H^{-1} G`` of a constraint stage.

    The stage is ``H u + G q = b``, ``D u = 0`` with ``u`` one component per axis, ``G`` the
    gradient from the pressure cells to the component faces, ``D`` the divergence, and ``H_c = s_c
    - nu laplacian_c`` for component ``c`` (``s_c`` its shift, such as ``1 + dt * damping``; ``nu``
    the viscous coefficient, such as ``dt * viscosity``; ``q = dt * p`` for a pressure ``p``).
    Eliminating ``u`` leaves ``S q = -D H^{-1} b``. Where the viscous operator commutes with the
    gradient (periodic axes, uniform spacing) ``S`` is diagonal in the pressure eigenbasis,

        sum_c lam_c / (s_c + nu sum_a lam_a),

    a multiplier that is not a Kronecker sum (with ``nu = 0`` it is one, ``weights = 1 / s_c``).
    :meth:`solve` applies its inverse, exact on commuting axes; with walls it is a
    preconditioner, and :meth:`solve_exact` is the exact stage. Cell-space and null-space
    conventions are those of :class:`FastDiagonal` (``shift``, ``coefficient`` and ``weights`` are
    unused); ``component_shifts`` and ``viscous_coefficient`` are differentiable leaves.

    Attributes:
        basis: Per axis, the eigenvector matrix ``Q_a`` of ``W_a^{-1} K_a``, shape ``(n_a, n_a)``.
        inverse: Per axis, ``Q_a^{-1}``, shape ``(n_a, n_a)``. The forward transform
            evaluates nonconstant modes on slice differences to preserve uniform fields.
        eigenvalues: Per axis, the eigenvalues of ``-laplacian_a``, shape ``(n_a,)``.
        volumes: Cell volumes on the grid shape (product of the per-axis widths).
        shift: Scalar ``shift``.
        coefficient: Scalar ``coefficient``.
        weights: Per-axis weights, shape ``(n_axes,)``.
        constant_axes: Axes with a constant eigenvector for eigenvalue zero.
        singular: Static flag: the constants are the null space and :meth:`solve` is
            the pseudo-inverse.
        component_shifts: Per-axis component shifts ``s_c``, shape ``(n_axes,)``.
        viscous_coefficient: Scalar ``nu``.
    """

    component_shifts: jax.Array
    viscous_coefficient: jax.Array

    def symbol(self) -> jax.Array:
        return self._multiplier(self._axes())

    def _multiplier(self, axes) -> jax.Array:
        total: Any = sum(axes)
        parts = (
            a / (c + self.viscous_coefficient * total)
            for a, c in zip(axes, self.component_shifts, strict=True)
        )
        return sum(parts)  # type: ignore[return-value]

    def _solve_slabs(self, rhs, mesh):
        from solvax.parallel import map_slab_lines, shard_batch

        shape = tuple(len(v) for v in self.eigenvalues)
        if len(mesh.axis_names) != 1 or len(shape) < 2 or shape[0] % mesh.size:
            raise ValueError("Schur slabs need a 1D mesh dividing axis zero of a grid of rank >= 2")
        transverse = tuple(i - 1 for i in self.constant_axes if i > 0)
        axial = (0,) if 0 in self.constant_axes else ()

        def transform(lines, columns, valid):
            modes = _contract(self.inverse[:1], lines, False, axial)
            indices = jnp.unravel_index(columns, shape[1:])
            axes = [self.eigenvalues[0][:, None]]
            axes.extend(v[i] for v, i in zip(self.eigenvalues[1:], indices, strict=True))
            keep = valid[None, :]
            if self.singular:
                keep = keep & ((jnp.arange(shape[0])[:, None] != 0) | (columns != 0))
            scale = jnp.where(keep, self._multiplier(axes), 1)
            return _contract(self.basis[:1], jnp.where(keep, modes, 0) / scale, False)

        def local(x):
            # Project transverse axes while local. Only complete axial lines cross ranks.
            a = _contract(self.inverse[1:], jnp.moveaxis(x, 0, -1), False, transverse)
            b = map_slab_lines(transform, jnp.moveaxis(a, -1, 0), mesh)
            return jnp.moveaxis(_contract(self.basis[1:], jnp.moveaxis(b, 0, -1), False), -1, 0)

        return shard_batch(
            local,
            mesh=mesh,
            input_rank=len(shape),
            output_rank=len(shape),
            axis_name=mesh.axis_names[0],
        )(rhs)

    def solve_exact(
        self,
        rhs: jax.Array,
        gradient: Callable[[jax.Array], Sequence[jax.Array]],
        divergence: Callable[[Sequence[jax.Array]], jax.Array],
        helmholtz: Sequence[Callable[[jax.Array], jax.Array]],
        *,
        rtol: float | None = None,
        max_steps: int = 200,
        slab_mesh: jax.sharding.Mesh | None = None,
        x0: jax.Array | None = None,
        defect_rtol: float | None = None,
    ) -> tuple[jax.Array, SpdSolveInfo]:
        """Return ``q`` with ``-D H^{-1} G q = rhs`` exactly, and a :class:`SpdSolveInfo`.

        ``gradient(q)`` returns the component fields ``G q``; ``divergence(fields)`` returns ``D``
        of component fields, per unit volume; ``helmholtz[c](f)`` returns ``H_c^{-1} f``, the
        caller's own solve of the component's viscous system with its wall conditions. PCG on
        ``V S`` (``S`` is symmetric in the volume inner product) with :meth:`solve` as
        preconditioner. For ``H u + G q = b``, ``D u = 0``: ``rhs = -D H^{-1} b``, then ``u =
        H^{-1} (b - G q)``. All-Neumann pressure axes make ``S`` singular: the gauge,
        compatibility defect and failure semantics are those of :meth:`FluxFormOperator.solve`,
        and the solve is implicitly differentiable in ``rhs`` and in whatever the three callables
        close over.

        For grids of rank two or higher, pass a one-dimensional ``slab_mesh`` dividing the
        first axis to exchange preconditioner lines in two all-to-alls. The caller supplies
        the sharded right-hand side and compatible component operators. Reordering the
        separable contractions can change rounding and the iteration count.
        """
        pre, volumes = lax.stop_gradient(self), self.volumes

        def schur(p):
            return -volumes * divergence(
                [h(g) for h, g in zip(helmholtz, gradient(p), strict=True)]
            )

        valid = jnp.all(self.component_shifts > 0.0) & (self.viscous_coefficient >= 0.0)
        return _spd_solve(
            schur,
            lambda r: (
                pre.solve(r / volumes)
                if slab_mesh is None
                else pre._solve_slabs(r / volumes, slab_mesh)
            ),
            volumes * rhs,
            volumes,
            pre.scale,
            pre.singular,
            valid,
            x0=x0,
            rtol=rtol,
            max_steps=max_steps,
            defect_rtol=defect_rtol,
        )


def fast_diagonal_schur(
    widths, kinds, component_shifts, viscous_coefficient=0.0
) -> FastDiagonalSchur:
    """Build :class:`FastDiagonalSchur` for pressure cells of ``widths`` and pressure ``kinds``.

    ``component_shifts`` holds ``s_c`` for each axis' velocity component, ``viscous_coefficient``
    the scalar ``nu``. ``kinds`` are the pressure's, as in :func:`fast_diagonal` (no-flux walls
    are ``"neumann"``; an inflow-outflow axis, Neumann at the inlet and ``p = 0`` at the outlet,
    is ``("neumann", "dirichlet")``).

    Args:
        widths: One concrete 1-D array of positive pressure-cell widths per axis.
        kinds: Pressure boundary kinds, as in :func:`fast_diagonal`.
        component_shifts: ``s_c`` per axis, shape ``(n_axes,)``.
        viscous_coefficient: Scalar ``nu`` (zero gives the inviscid multiplier).

    Returns:
        The :class:`FastDiagonalSchur`; singular when no axis has a Dirichlet end.
    """
    real = jnp.result_type(float)
    shifts = jnp.asarray(component_shifts, real)
    if shifts.shape != (len(widths),):
        raise ValueError("component_shifts needs one entry per axis")
    return FastDiagonalSchur(
        **_factor(widths, kinds),
        shift=jnp.zeros((), real),
        coefficient=jnp.ones((), real),
        weights=jnp.ones(len(widths), real),
        singular=not _has_dirichlet_end(kinds),
        component_shifts=shifts,
        viscous_coefficient=jnp.asarray(viscous_coefficient, real),
    )
