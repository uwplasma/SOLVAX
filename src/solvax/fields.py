"""Magnetic field of a volume current density, by a batched Biot-Savart sum.

Each cell carries a uniform current density ``J`` over its volume ``dV`` and is
treated as a current element at its centre, so the field at ``x`` is::

    B(x) = mu_0 / (4 pi) sum_c J_c dV_c x (x - y_c) / (|x - y_c|^2 + a^2)^(3/2)

with an optional regularisation length ``a``. The midpoint rule makes the sum
second order in the cell size for points outside the current. The points are
evaluated in batches with ``jax.lax.map`` and each batch is rematerialised in
reverse mode, so the largest array is ``batch_size * n_cells * 3`` values in the
forward pass and in a gradient, whatever the number of points.
"""

import math

import jax
import jax.numpy as jnp

MU0 = 4e-7 * math.pi  # vacuum permeability [H/m], SI


def _batch_field(points, centres, moments, core2):
    """Field at a batch of points (b, 3) from the moments J dV (n, 3) at the centres (n, 3)."""
    d = points[:, None, :] - centres[None, :, :]
    r2 = jnp.sum(d * d, axis=-1) + core2
    hit = r2 == 0.0  # a point on a centre without regularisation: that cell's term is zero
    inv = jnp.where(hit, 0.0, 1.0 / jnp.where(hit, 1.0, r2) ** 1.5)
    return MU0 / (4 * math.pi) * jnp.einsum("bn,bnk->bk", inv, jnp.cross(moments[None], d))


def volume_biot_savart(
    points, centres, current_density, volumes, core_length=0.0, batch_size=1024
):
    """Magnetic field at ``points`` of a cell-centred volume current density.

    The sum above, in SI units (``J`` in A/m^2, lengths in m, ``B`` in T); the
    field is linear in ``current_density``, so any consistent unit system works
    after a rescaling by ``mu_0``. A point exactly at a cell centre gets no
    contribution from that cell, which is the field of a uniform cube at its
    centre. Composes with ``jit``, ``vmap`` and ``grad`` in every argument.

    Args:
        points: Evaluation points, shape ``(m, 3)``.
        centres: Cell centres, shape ``(n, 3)``.
        current_density: Current density at the centres, shape ``(n, 3)``.
        volumes: Cell volumes, shape ``(n,)`` or a scalar.
        core_length: Regularisation length ``a``; ``0`` is the singular kernel.
        batch_size: Points per batch, a Python int, or ``None`` for one batch.
            The peak array has ``min(batch_size, m) * n * 3`` values.

    Returns:
        ``B`` at the points, shape ``(m, 3)``, in the inputs' floating dtype.
    """
    points = jnp.asarray(points)
    dtype = jnp.result_type(points, centres, current_density, volumes, float)
    points = points.astype(dtype)
    centres = jnp.asarray(centres, dtype)
    moments = jnp.asarray(current_density, dtype) * jnp.broadcast_to(
        jnp.asarray(volumes, dtype), centres.shape[:1]
    )[:, None]
    core2 = jnp.asarray(core_length, dtype) ** 2
    m = points.shape[0]
    if m == 0:
        return points
    size = m if batch_size is None else max(1, min(int(batch_size), m))
    count = -(-m // size)
    padded = jnp.concatenate([points, jnp.zeros((count * size - m, 3), dtype)])
    field = jax.checkpoint(lambda p: _batch_field(p, centres, moments, core2))
    out = jax.lax.map(field, padded.reshape(count, size, 3))
    return out.reshape(count * size, 3)[:m]
