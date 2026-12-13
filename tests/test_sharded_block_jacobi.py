"""Block-Jacobi preconditioners probed from an operator and built per device."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import solvax

jax.config.update("jax_enable_x64", True)

SHAPE, AXIS = (8, 5, 8), 0
NB, M = SHAPE[AXIS], 40


def make_operator(reach):
    def apply(u):
        out = 3.0 * u + 200.0 * u + 2.0 * (100.0 + 1.0) * u
        for ax, w in ((1, 100.0), (2, 100.0)):
            out = out - w * (jnp.roll(u, 1, ax) + jnp.roll(u, -1, ax))
        for d in range(1, reach + 1):
            weight = 1.0 / d
            out = out - weight * (jnp.roll(u, d, AXIS) + jnp.roll(u, -d, AXIS))
        return out

    return apply


def meshes():
    return [
        solvax.slab_mesh(NB, devices=jax.devices()[:d])
        for d in (1, 2, 4)
        if d <= jax.device_count()
    ]


def dense_blocks(apply, shape=SHAPE):
    n, nb = int(np.prod(shape)), shape[0]
    full = np.asarray(jax.vmap(apply)(jnp.eye(n).reshape(n, *shape)).reshape(n, n)).T
    return full.reshape(nb, n // nb, nb, n // nb)[np.arange(nb), :, np.arange(nb), :]


@pytest.mark.parametrize("reach", [1, 2])
def test_probed_blocks_and_placement(reach):
    apply = make_operator(reach)
    dense = dense_blocks(apply)
    reference = solvax.block_jacobi_from_operator(apply, SHAPE, AXIS, reach=reach, columns=16)
    rng = np.random.default_rng(1)
    v = rng.standard_normal(SHAPE)
    base = np.asarray(reference(v))
    for k in range(NB):
        inv = np.asarray(reference.blocks[k])
        assert np.linalg.norm(inv @ dense[k] - np.eye(M)) < 1e-13 * np.linalg.cond(dense[k]) * 10
    assert reference.worst_residual < 1e-10
    for mesh in meshes()[1:]:
        d = mesh.devices.size
        pre = solvax.block_jacobi_from_operator(
            apply, SHAPE, AXIS, reach=reach, mesh=mesh, columns=16
        )
        diff = np.max(np.abs(np.asarray(pre.blocks) - np.asarray(reference.blocks)))
        scale = np.max(np.abs(np.asarray(reference.blocks)))
        bitwise = diff == 0.0
        assert diff <= 1e-13 * scale, f"D={d} bitwise={bitwise} diff={diff}"
        shards = pre.blocks.addressable_shards
        assert len({s.device for s in shards}) == d
        assert all(s.data.shape[0] == NB // d for s in shards)
        x = solvax.place(jnp.asarray(v), mesh, AXIS)
        np.testing.assert_allclose(
            np.asarray(pre(x)), base, rtol=1e-14, atol=1e-14 * np.abs(base).max()
        )
        np.testing.assert_allclose(
            np.asarray(pre(x.reshape(-1))), base.reshape(-1), rtol=1e-12, atol=1e-14
        )
        jitted = jax.jit(lambda solver, v: solver(v))
        np.testing.assert_allclose(
            np.asarray(jitted(pre, x)), base, rtol=1e-14, atol=1e-14 * np.abs(base).max()
        )
        hlo = jitted.lower(pre, x).compile().as_text()
        assert "all-gather" not in hlo and "all-reduce" not in hlo


def test_colour_rule_is_exact():
    shape = (8, 3, 4)  # 4 colours; only reach colours (2) would mix slices 0 and 2
    apply, dense = make_operator(2), dense_blocks(make_operator(2), shape)
    pre = solvax.block_jacobi_from_operator(apply, shape, 0, reach=2, columns=5)
    for k in range(8):
        np.testing.assert_allclose(
            np.linalg.inv(np.asarray(pre.blocks[k])), dense[k], rtol=1e-11, atol=1e-11
        )


def test_slice_colours_exhaustive():
    from solvax.precond import _slice_colours

    for reach in (1, 2, 3):
        for nb in range(1, 131):
            col = _slice_colours(nb, reach)
            assert col.shape == (nb,)
            for d in range(1, min(reach, nb - 1) + 1):
                assert np.all(col != np.roll(col, d)), (nb, reach, d)
            if nb > reach + 1 and nb - nb % (reach + 1) * (reach + 2) >= 0:
                assert col.max() + 1 <= reach + 2


@pytest.mark.parametrize(("nb", "devices"), [(61, (1,)), (64, (1, 2, 4))])
def test_periodic_block_axis_and_extraction(nb, devices):
    shape, apply = (nb, 3, 2), make_operator(2)
    dense = dense_blocks(apply, shape)
    v = np.random.default_rng(4).standard_normal((3, 2))
    for d in devices:
        if d > jax.device_count():
            continue
        mesh = solvax.slab_mesh(nb, devices=jax.devices()[:d])
        pre = solvax.block_jacobi_from_operator(apply, shape, 0, reach=2, columns=4, mesh=mesh)
        assert pre.colours == 4 and pre.finite and pre.extraction_error < 1e-12
        blocks = np.asarray(pre.blocks)
        for k in (0, 1, nb // 2, nb - 2, nb - 1):
            np.testing.assert_allclose(np.linalg.inv(blocks[k]), dense[k], rtol=1e-11, atol=1e-11)
            # independent single-slice action: the block and the known neighbour couplings
            out = np.asarray(apply(jnp.zeros(shape).at[k].set(v)))
            np.testing.assert_allclose(out[k].reshape(-1), dense[k] @ v.reshape(-1), rtol=1e-12)
            np.testing.assert_allclose(
                blocks[k] @ out[k].reshape(-1), v.reshape(-1), rtol=1e-10, atol=1e-12
            )
            for dist, w in ((1, 1.0), (2, 0.5)):
                for j in ((k + dist) % nb, (k - dist) % nb):
                    np.testing.assert_allclose(out[j], -w * v, rtol=1e-12, atol=1e-12)


def test_eager_transpose_nonfinite_and_bytes():
    apply = make_operator(1)
    mesh = solvax.slab_mesh(NB, devices=jax.devices()[:2])
    pre = solvax.block_jacobi_from_operator(
        apply, SHAPE, AXIS, reach=1, mesh=mesh, chunk_bytes=2 * M * M * 8
    )
    assert pre.finite
    v = np.random.default_rng(3).standard_normal(SHAPE)
    x = solvax.place(jnp.asarray(v), mesh, AXIS)
    inv = np.asarray(pre.blocks)
    full = np.zeros((NB * M, NB * M))
    for k in range(NB):
        full[k * M : (k + 1) * M, k * M : (k + 1) * M] = inv[k]
    flat = v.reshape(NB, M).reshape(-1)
    for fn, mat in ((pre, full), (pre.transpose, full.T)):
        want = (mat @ flat).reshape(SHAPE)
        np.testing.assert_allclose(np.asarray(fn(x)), want, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(
            np.asarray(jax.jit(lambda v, fn=fn: fn(v))(x)), want, rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(
            np.asarray(fn(x.reshape(-1))), want.reshape(-1), rtol=1e-12, atol=1e-12
        )
    bad = lambda u: apply(u).at[2].set(jnp.nan)  # noqa: E731
    broken = solvax.block_jacobi_from_operator(bad, SHAPE, AXIS, reach=1)
    assert not broken.finite and broken.worst_residual == float("inf")
    for d in (1, 2, 4):
        if d > jax.device_count():
            continue
        est = solvax.block_jacobi_bytes(SHAPE, AXIS, devices=d, columns=16)
        p = solvax.block_jacobi_from_operator(
            apply, SHAPE, AXIS, reach=1, mesh=solvax.slab_mesh(NB, devices=jax.devices()[:d])
        )
        assert est["blocks"] == p.blocks.addressable_shards[0].data.nbytes
        assert est["peak"] == est["blocks"] + est["probe"] + est["workspace"]


def test_dense_reference_blocks_exact():
    apply = make_operator(2)
    dense = dense_blocks(apply)
    for mesh in meshes():
        pre = solvax.block_jacobi_from_operator(
            apply, SHAPE, AXIS, reach=2, mesh=mesh, inverse=False
        )
        lu, piv = (np.asarray(a) for a in pre.blocks)
        for k in range(NB):
            solve = jax.scipy.linalg.lu_solve((lu[k], piv[k]), jnp.eye(M))
            np.testing.assert_allclose(np.asarray(solve) @ dense[k], np.eye(M), atol=1e-10)
            # Reconstruct the probed block from its factors and compare to the dense block.
            lower, upper = np.tril(lu[k], -1) + np.eye(M), np.triu(lu[k])
            perm = np.arange(M)
            for i, p in enumerate(piv[k]):
                perm[[i, p]] = perm[[p, i]]
            np.testing.assert_allclose(
                (lower @ upper)[np.argsort(perm)],
                dense[k],
                rtol=1e-13,
                atol=1e-13 * np.linalg.norm(dense[k]),
            )


def test_lu_matches_inverse_and_gmres():
    apply = make_operator(1)
    b = jnp.asarray(np.random.default_rng(2).standard_normal(SHAPE))
    results = []
    for mesh in meshes():
        inv = solvax.block_jacobi_from_operator(apply, SHAPE, AXIS, reach=1, mesh=mesh)
        lu = solvax.block_jacobi_from_operator(
            apply, SHAPE, AXIS, reach=1, mesh=mesh, inverse=False
        )
        np.testing.assert_allclose(np.asarray(lu(b)), np.asarray(inv(b)), rtol=1e-12, atol=1e-13)
        sol = solvax.gmres(apply, solvax.place(b, mesh, AXIS), precond=inv, rtol=1e-12)
        assert bool(sol.converged)
        results.append((int(sol.iterations), np.asarray(sol.x)))
    for iters, x in results[1:]:
        assert iters == results[0][0]
        np.testing.assert_allclose(x, results[0][1], rtol=1e-12, atol=1e-13)


@pytest.mark.skipif(jax.device_count() < 2, reason="requires two devices")
def test_memory_is_split():
    apply = make_operator(1)
    mesh = solvax.slab_mesh(NB, devices=jax.devices()[:2])
    pre = solvax.block_jacobi_from_operator(apply, SHAPE, AXIS, reach=1, mesh=mesh)
    x = solvax.place(jnp.ones(SHAPE), mesh, AXIS)
    stats = jax.jit(lambda solver, v: solver(v)).lower(pre, x).compile().memory_analysis()
    if stats is None:
        pytest.skip("memory_analysis unavailable")
    total = NB * M * M * 8 + x.nbytes
    assert stats.argument_size_in_bytes <= 0.6 * total, (stats.argument_size_in_bytes, total)


@pytest.mark.skipif(jax.device_count() < 2, reason="requires two devices")
def test_slab_mesh_and_place():
    assert solvax.slab_mesh(NB, devices=jax.devices()[:1]) is None
    with pytest.raises(ValueError):
        solvax.slab_mesh(5, devices=jax.devices()[:2])
    mesh = solvax.slab_mesh(NB, devices=jax.devices()[:2])
    tree = {"a": np.arange(24.0).reshape(6, 4), "b": np.arange(5.0), "c": 3.0}
    out = solvax.place(tree, mesh, 0)
    assert [s.data.shape for s in out["a"].addressable_shards] == [(3, 4)] * 2
    assert out["b"].addressable_shards[0].data.shape == (5,)
    assert out["c"].sharding.is_fully_replicated
    np.testing.assert_array_equal(np.asarray(out["a"]), tree["a"])
    assert solvax.place(tree, None, 0) is tree


def test_wrong_reach_and_singular_operator_are_visible():
    # Declaring reach one for a distance-two operator causes same-colour collisions.
    pre = solvax.block_jacobi_from_operator(make_operator(2), (8, 3, 2), 0, reach=1)
    assert pre.extraction_error > 1e-3  # relative to the dominant in-plane action
    bad = solvax.block_jacobi_from_operator(jnp.zeros_like, (4, 2), 0, reach=0)
    assert not bad.finite and np.isinf(bad.worst_residual)


@pytest.mark.parametrize("inverse", [True, False])
def test_nonsymmetric_last_axis(inverse):
    matrix = np.array([[3.0, 2.0], [1.0, 2.0]])
    mesh = solvax.slab_mesh(8, devices=jax.devices()[:2])

    def apply(v):
        return matrix @ v + 0.2 * jnp.roll(v, 1, axis=-1)

    x = np.arange(16.0).reshape(2, 8)
    p = solvax.block_jacobi_from_operator(apply, x.shape, -1, reach=1, mesh=mesh, inverse=inverse)
    np.testing.assert_allclose(p(x), np.linalg.solve(matrix, x), atol=1e-13)
    np.testing.assert_allclose(p.transpose(x), np.linalg.solve(matrix.T, x), atol=1e-13)


def test_wrong_reach_away_from_first_slice():
    # A distance-two coupling between slices 3 and 5 only corrupts block 3.
    def operator(v):
        return (2 * v).at[3].add(v[5])

    pre = solvax.block_jacobi_from_operator(operator, (8, 4), 0, reach=1)
    assert pre.worst_residual < 1e-12
    assert pre.extraction_error > 0.1
    correct = solvax.block_jacobi_from_operator(operator, (8, 4), 0, reach=2)
    assert correct.extraction_error < 1e-12


@pytest.mark.parametrize("scale", [1e-10, 1e10])
def test_extraction_is_relative_to_the_operator(scale):
    def apply(x):
        return scale * (2 * x + jnp.roll(x, 1, axis=1) + 0.1 * jnp.roll(x, 2, axis=0))

    good = solvax.block_jacobi_from_operator(apply, (8, 4), 0, reach=2)
    bad = solvax.block_jacobi_from_operator(apply, (8, 4), 0, reach=1)
    assert good.extraction_error < 1e-12
    assert bad.extraction_error > 1e-3
