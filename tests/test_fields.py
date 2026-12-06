"""Biot-Savart field of a volume current, anchored to closed forms.

Ampere's law for a long wire of finite radius, the on-axis field of a circular loop,
the midpoint-rule order of a straight segment, batching equal to one batch, a
gradient against central differences, and the largest array of the batched program.
"""

import math

import jax
import jax.numpy as jnp
import numpy as np

import solvax

jax.config.update("jax_enable_x64", True)
MU0 = 4e-7 * math.pi


def _wire(radius=1.0, length=60.0, per_radius=10, dz=0.1):
    """Cells of a straight wire along z, current 1 A, on a square cross-section grid."""
    h = radius / per_radius
    c = (np.arange(-per_radius, per_radius) + 0.5) * h
    x, y = np.meshgrid(c, c, indexing="ij")
    inside = x**2 + y**2 <= radius**2
    z = (np.arange(round(length / dz)) + 0.5) * dz - length / 2
    xy = np.stack([x[inside], y[inside]], -1)
    centres = np.concatenate([np.column_stack([xy, np.full(len(xy), zk)]) for zk in z])
    jz = 1.0 / (inside.sum() * h * h)
    current = np.zeros_like(centres)
    current[:, 2] = jz
    return centres, current, h * h * dz


def test_long_wire_obeys_ampere_inside_and_outside():
    centres, current, volume = _wire()
    r = np.array([0.4, 0.8, 1.5, 3.0])  # inside points on cell corners, between eight cells
    points = np.column_stack([r, np.zeros_like(r), np.zeros_like(r)])
    b = solvax.volume_biot_savart(points, centres, current, volume, batch_size=2)
    finite = 30.0 / np.sqrt(30.0**2 + r**2)  # straight-filament length factor, exact to O(R^2/L^2)
    ampere = MU0 / (2 * math.pi) * np.where(r < 1.0, r, 1.0 / r) * finite
    np.testing.assert_allclose(b[:2, 1], ampere[:2], rtol=1.5e-2)  # staircase cross-section
    np.testing.assert_allclose(b[2:, 1], ampere[2:], rtol=1e-3)
    np.testing.assert_allclose(b[:, [0, 2]], 0.0, atol=1e-12 * ampere.max())


def test_loop_on_axis():
    n, radius, current, area = 512, 0.8, 2.0, 1e-6
    phi = (np.arange(n) + 0.5) * 2 * math.pi / n
    centres = radius * np.column_stack([np.cos(phi), np.sin(phi), np.zeros(n)])
    j = current / area * np.column_stack([-np.sin(phi), np.cos(phi), np.zeros(n)])
    z = np.linspace(-2.0, 2.0, 9)
    points = np.column_stack([np.zeros_like(z), np.zeros_like(z), z])
    b = solvax.volume_biot_savart(points, centres, j, area * radius * 2 * math.pi / n)
    exact = MU0 * current * radius**2 / (2 * (radius**2 + z**2) ** 1.5)
    np.testing.assert_allclose(b[:, 2], exact, rtol=1e-12)
    np.testing.assert_allclose(b[:, :2], 0.0, atol=1e-12 * exact.max())


def test_segment_is_second_order_in_cell_size():
    point = jnp.array([[0.3, 0.0, 0.2]])
    sines = (0.5 - 0.2) / math.hypot(0.3, 0.3) + 0.7 / math.hypot(0.3, 0.7)
    exact = MU0 / (4 * math.pi * 0.3) * sines
    errors = []
    for n in (8, 16, 32, 64):
        z = (np.arange(n) + 0.5) / n - 0.5
        centres = np.column_stack([np.zeros(n), np.zeros(n), z])
        current = np.tile([0.0, 0.0, 1.0], (n, 1))
        b = solvax.volume_biot_savart(point, centres, current, 1.0 / n)
        errors.append(abs(float(b[0, 1]) - exact))
    orders = np.log2(np.array(errors[:-1]) / np.array(errors[1:]))
    np.testing.assert_allclose(orders, 2.0, atol=0.05)


def _random(m=13, n=40, seed=0):
    k = jax.random.split(jax.random.PRNGKey(seed), 4)
    return (
        jax.random.normal(k[0], (m, 3)),
        jax.random.normal(k[1], (n, 3)),
        jax.random.normal(k[2], (n, 3)),
        jax.random.uniform(k[3], (n,), minval=0.5, maxval=1.5),
    )


def test_batched_equals_one_batch():
    points, centres, current, volumes = _random()
    one = solvax.volume_biot_savart(points, centres, current, volumes, 0.05, batch_size=None)
    for size in (1, 4, 5, 13, 100):
        b = jax.jit(solvax.volume_biot_savart, static_argnames="batch_size")(
            points, centres, current, volumes, 0.05, batch_size=size
        )
        np.testing.assert_allclose(b, one, rtol=1e-13, atol=0.0)
    lanes = jax.vmap(lambda p: solvax.volume_biot_savart(p, centres, current, volumes, 0.05, 4))
    np.testing.assert_allclose(lanes(points.reshape(1, -1, 3))[0], one, rtol=1e-13)


def test_empty_points_without_batching():
    points, centres, current, volumes = _random(m=0)
    field = jax.jit(solvax.volume_biot_savart, static_argnames="batch_size")
    result = field(points.astype(jnp.float32), centres, current, volumes, batch_size=None)
    assert result.shape == (0, 3)
    assert result.dtype == centres.dtype


def test_gradient_matches_central_differences():
    points, centres, current, volumes = _random()
    weights = jax.random.normal(jax.random.PRNGKey(1), points.shape)

    def loss(points, current, core):
        b = solvax.volume_biot_savart(points, centres, current, volumes, core, batch_size=4)
        return jnp.sum(weights * b)

    grads = jax.grad(loss, argnums=(0, 1, 2))(points, current, 0.3)
    eps = 1e-6
    for arg, grad in ((0, grads[0]), (1, grads[1])):
        base = (points, current)[arg]
        for index in [(0, 0), (3, 2), (7, 1)]:
            step = jnp.zeros_like(base).at[index].set(eps)
            args = [points, current, 0.3]
            args[arg] = base + step
            plus = loss(*args)
            args[arg] = base - step
            fd = (plus - loss(*args)) / (2 * eps)
            np.testing.assert_allclose(grad[index], fd, rtol=1e-7, atol=1e-12)
    fd = (loss(points, current, 0.3 + eps) - loss(points, current, 0.3 - eps)) / (2 * eps)
    np.testing.assert_allclose(grads[2], fd, rtol=1e-7)


def _largest(jaxpr):
    sizes = [0]
    for eqn in jaxpr.eqns:
        sizes += [math.prod(v.aval.shape) for v in eqn.outvars if hasattr(v.aval, "shape")]
        for param in eqn.params.values():
            for sub in param if isinstance(param, (list, tuple)) else [param]:
                inner = getattr(sub, "jaxpr", sub)
                if hasattr(inner, "eqns"):
                    sizes.append(_largest(inner))
    return max(sizes)


def test_batching_bounds_the_largest_array():
    points, centres, current, volumes = _random(m=200, n=40)

    def loss(points, current):
        return jnp.sum(solvax.volume_biot_savart(points, centres, current, volumes, 0.1, 8) ** 2)

    def field(points, current):
        return solvax.volume_biot_savart(points, centres, current, volumes, 0.1, 8)

    for fun in (field, jax.grad(loss, (0, 1))):
        largest = _largest(jax.make_jaxpr(fun)(points, current).jaxpr)
        assert largest <= 8 * 40 * 3, largest
