"""Tests for solvax.autodiff: chunked Jacobians match jax.jacfwd/jacrev."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from solvax import (
    auto_chunk_size,
    checkpointed_fori_loop,
    chunk_map,
    chunked_jacfwd,
    chunked_jacobian,
    chunked_jacrev,
)

jax.config.update("jax_enable_x64", True)


def test_checkpointed_loop_matches_plain_primal_jvp_vjp_and_bounds_memory():
    """Checkpointing must preserve the finite recurrence and reduce its tape."""

    def evaluate(scale, checkpointed):
        def body(index, state):
            value, total = state
            value = jnp.sin(scale * value + 1.0e-4 * index)
            return value, total + jnp.mean(value**2)

        initial = (jnp.linspace(0.1, 0.9, 512), jnp.asarray(0.0))
        loop = checkpointed_fori_loop if checkpointed else jax.lax.fori_loop
        value, total = loop(3, 131, body, initial)
        return jnp.mean(value) + 1.0e-3 * total

    scale = jnp.asarray(0.83)

    def plain(value):
        return evaluate(value, False)

    def bounded(value):
        return evaluate(value, True)

    np.testing.assert_allclose(bounded(scale), plain(scale), rtol=0.0, atol=0.0)
    np.testing.assert_allclose(
        jax.jvp(bounded, (scale,), (jnp.ones_like(scale),)),
        jax.jvp(plain, (scale,), (jnp.ones_like(scale),)),
        rtol=2.0e-14,
        atol=2.0e-14,
    )
    np.testing.assert_allclose(jax.grad(bounded)(scale), jax.grad(plain)(scale), rtol=2.0e-14)

    initial = jnp.ones((1024,), dtype=jnp.float32)

    def reverse(loop):
        def objective(value):
            def body(index, state):
                return jnp.sin(state) + jnp.float32(index) * 1.0e-4

            return jnp.sum(loop(0, 256, body, value) ** 2)

        return jax.jit(jax.grad(objective)).lower(initial).compile()

    plain_bytes = reverse(jax.lax.fori_loop).memory_analysis().temp_size_in_bytes
    bounded_bytes = reverse(checkpointed_fori_loop).memory_analysis().temp_size_in_bytes
    assert bounded_bytes < 0.5 * plain_bytes


def test_checkpointed_loop_validates_static_bounds_and_handles_empty_range():
    def body(_index, value):
        return value + 1

    assert checkpointed_fori_loop(2, 2, body, 7) == 7
    assert checkpointed_fori_loop(0, 3, body, 0, checkpoint_size=99) == 3
    with pytest.raises(ValueError, match="upper must"):
        checkpointed_fori_loop(2, 1, body, 0)
    with pytest.raises(ValueError, match="checkpoint_size"):
        checkpointed_fori_loop(0, 1, body, 0, checkpoint_size=0)
    with pytest.raises(TypeError):
        checkpointed_fori_loop(0.0, 1, body, 0)


@pytest.mark.parametrize("steps,size", [(1, 1), (2, 8), (7, 3), (8, 4), (9, 4), (9, 1)])
def test_checkpointed_segments_and_tail_complex_derivatives(steps, size):
    """Cover exact segments, partial tails and clamping with real-linear states."""

    def objective(parameter, checkpointed):
        def body(index, state):
            z, total = state
            z = jnp.sin(parameter * z) + 0.01 * jnp.conj(z) + 0.001 * index
            return z, total + jnp.sum(jnp.abs(z) ** 2)

        initial = (jnp.array([0.1 + 0.2j, -0.2 + 0.1j]), jnp.array(0.0))
        if checkpointed:
            z, total = checkpointed_fori_loop(-3, steps - 3, body, initial, checkpoint_size=size)
        else:
            z, total = jax.lax.fori_loop(-3, steps - 3, body, initial)
        return jnp.sum(jnp.real(z)) + total

    def plain(p):
        return objective(p, False)

    def bounded(p):
        return objective(p, True)

    parameter = jnp.array(0.7)
    np.testing.assert_allclose(
        jax.jit(jax.value_and_grad(bounded))(parameter),
        jax.jit(jax.value_and_grad(plain))(parameter),
        rtol=2e-14,
        atol=2e-14,
    )
    np.testing.assert_allclose(
        jax.jvp(bounded, (parameter,), (jnp.ones_like(parameter),)),
        jax.jvp(plain, (parameter,), (jnp.ones_like(parameter),)),
        rtol=2e-14,
        atol=2e-14,
    )


def vector_fun(x):
    """R^n -> R^m with a genuinely dense Jacobian."""
    return jnp.stack(
        [
            jnp.sum(x**2),
            jnp.sum(jnp.sin(x)),
            x[0] * x[-1],
            jnp.sum(jnp.cumsum(x)),
        ]
    )


def matrix_in_out_fun(x):
    """(p, q) input -> (r,) output, to exercise shape bookkeeping."""
    return jnp.array([jnp.sum(x**2), jnp.sum(x @ x.T), x[0, 0] * x[-1, -1]])


@pytest.mark.parametrize("chunk_size", [None, 1, 2, 3, 5, 100, "auto"])
def test_jacfwd_matches_jax(chunk_size):
    x = jnp.asarray(np.random.default_rng(0).standard_normal(5))
    ref = jax.jacfwd(vector_fun)(x)
    got = chunked_jacfwd(vector_fun, chunk_size=chunk_size)(x)
    assert got.shape == ref.shape
    assert np.allclose(np.asarray(got), np.asarray(ref), atol=1e-12)


@pytest.mark.parametrize("chunk_size", [None, 1, 2, 3, 4, 100, "auto"])
def test_jacrev_matches_jax(chunk_size):
    x = jnp.asarray(np.random.default_rng(1).standard_normal(6))
    ref = jax.jacrev(vector_fun)(x)
    got = chunked_jacrev(vector_fun, chunk_size=chunk_size)(x)
    assert got.shape == ref.shape
    assert np.allclose(np.asarray(got), np.asarray(ref), atol=1e-12)


def test_chunk_none_is_bit_identical_to_jax():
    x = jnp.asarray(np.random.default_rng(2).standard_normal(7))
    assert np.array_equal(
        np.asarray(chunked_jacfwd(vector_fun, chunk_size=None)(x)),
        np.asarray(jax.jacfwd(vector_fun)(x)),
    )
    assert np.array_equal(
        np.asarray(chunked_jacrev(vector_fun, chunk_size=None)(x)),
        np.asarray(jax.jacrev(vector_fun)(x)),
    )


def test_matrix_input_shape_convention():
    x = jnp.asarray(np.random.default_rng(3).standard_normal((3, 2)))
    ref = jax.jacfwd(matrix_in_out_fun)(x)  # shape (3,) + (3, 2)
    got = chunked_jacfwd(matrix_in_out_fun, chunk_size=2)(x)
    assert got.shape == ref.shape == (3, 3, 2)
    assert np.allclose(np.asarray(got), np.asarray(ref), atol=1e-12)

    ref_r = jax.jacrev(matrix_in_out_fun)(x)
    got_r = chunked_jacrev(matrix_in_out_fun, chunk_size=1)(x)
    assert got_r.shape == ref_r.shape
    assert np.allclose(np.asarray(got_r), np.asarray(ref_r), atol=1e-12)


@pytest.mark.parametrize("mode", ["fwd", "rev", "auto"])
def test_chunked_jacobian_modes(mode):
    x = jnp.asarray(np.random.default_rng(4).standard_normal(5))
    ref = jax.jacobian(vector_fun)(x)
    got = chunked_jacobian(vector_fun, mode=mode, chunk_size=2)(x)
    assert np.allclose(np.asarray(got), np.asarray(ref), atol=1e-12)


def test_chunked_jacobian_auto_picks_by_shape():
    # Tall map (n < m): auto should still match jax.jacobian.
    def tall(x):  # R^2 -> R^5
        return jnp.array([x[0], x[1], x[0] * x[1], x[0] ** 2, x[1] ** 2])

    x = jnp.asarray([1.3, -0.7])
    got = chunked_jacobian(tall, mode="auto", chunk_size=1)(x)
    assert np.allclose(np.asarray(got), np.asarray(jax.jacobian(tall)(x)), atol=1e-12)


def test_bad_mode_raises():
    with pytest.raises(ValueError, match="mode must be"):
        chunked_jacobian(vector_fun, mode="sideways")(jnp.ones(3))


@pytest.mark.parametrize("bad", [0, -3])
def test_bad_chunk_size_raises(bad):
    with pytest.raises(ValueError, match="chunk_size must be"):
        chunked_jacfwd(vector_fun, chunk_size=bad)(jnp.ones(4))


def test_bad_chunk_string_raises():
    with pytest.raises(ValueError, match="chunk_size string"):
        chunked_jacrev(vector_fun, chunk_size="biggest")(jnp.ones(4))


def test_argnums_selects_argument():
    def f(a, x):
        return jnp.stack([jnp.sum(a * x), jnp.sum(x**2)])

    a = jnp.asarray([2.0, 3.0, 4.0])
    x = jnp.asarray([1.0, -1.0, 0.5])
    got = chunked_jacfwd(f, argnums=1, chunk_size=2)(a, x)
    ref = jax.jacfwd(f, argnums=1)(a, x)
    assert np.allclose(np.asarray(got), np.asarray(ref), atol=1e-12)


def test_jit_through_jacobian():
    x = jnp.asarray(np.random.default_rng(5).standard_normal(5))
    jac = jax.jit(chunked_jacrev(vector_fun, chunk_size=2))
    assert np.allclose(np.asarray(jac(x)), np.asarray(jax.jacrev(vector_fun)(x)), atol=1e-12)


def test_second_order_grad_through_chunked_jacobian():
    x = jnp.asarray(np.random.default_rng(6).standard_normal(4))

    def scalar(x):
        return jnp.sum(chunked_jacrev(vector_fun, chunk_size=2)(x) ** 2)

    g = jax.grad(scalar)(x)

    def scalar_ref(x):
        return jnp.sum(jax.jacrev(vector_fun)(x) ** 2)

    assert np.allclose(np.asarray(g), np.asarray(jax.grad(scalar_ref)(x)), atol=1e-10)


# --- chunk_map ---------------------------------------------------------------


@pytest.mark.parametrize("chunk_size", [None, 1, 2, 3, 4, 10])
def test_chunk_map_matches_vmap(chunk_size):
    xs = jnp.asarray(np.random.default_rng(7).standard_normal((7, 3)))

    def fun(row):
        return jnp.sum(row**2)

    got = chunk_map(fun, xs, chunk_size=chunk_size)
    assert np.allclose(np.asarray(got), np.asarray(jax.vmap(fun)(xs)), atol=1e-12)


# --- auto_chunk_size ---------------------------------------------------------


def test_auto_chunk_size_heuristic_is_sqrt_balanced():
    assert auto_chunk_size(100) == 10
    assert auto_chunk_size(101) == 11  # ceil(sqrt)
    assert auto_chunk_size(1) == 1
    assert auto_chunk_size(0) == 1


def test_auto_chunk_size_budget_mode_and_clamp():
    # budget = 0.5 * 8000 / (out=10 * 8 bytes) = 50, clamped to dim.
    assert auto_chunk_size(1000, 10, max_memory_bytes=8000) == 50
    assert auto_chunk_size(20, 10, max_memory_bytes=8000) == 20  # clamp to dim
    # A tiny budget still yields at least 1.
    assert auto_chunk_size(1000, 1000, max_memory_bytes=8) == 1


def test_auto_string_resolves_in_builder():
    x = jnp.asarray(np.random.default_rng(8).standard_normal(9))
    got = chunked_jacfwd(vector_fun, chunk_size="auto")(x)
    assert np.allclose(np.asarray(got), np.asarray(jax.jacfwd(vector_fun)(x)), atol=1e-12)


def test_chunk_map_checkpoint_matches_vmap_and_shards_across_mesh():
    import solvax

    xs = jnp.linspace(0.1, 1.5, 11)
    scale = jnp.array(2.3)

    def elem(s, x):
        y = jnp.sin(s * x) + jnp.cos(x**2)
        return y**2 + 0.5 * y

    def loss_vmap(a, s):
        return jnp.sum(jax.vmap(lambda x: elem(s, x))(a))

    def loss_ckpt(a, s):
        return jnp.sum(
            solvax.chunk_map(lambda x: elem(s, x), a, chunk_size=3, checkpoint=True)
        )

    v_ref, (gx_ref, gs_ref) = jax.value_and_grad(loss_vmap, argnums=(0, 1))(xs, scale)
    v_ck, (gx_ck, gs_ck) = jax.value_and_grad(loss_ckpt, argnums=(0, 1))(xs, scale)
    np.testing.assert_allclose(v_ck, v_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(gx_ck, gx_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(gs_ck, gs_ref, rtol=1e-12, atol=1e-12)

    mesh = jax.sharding.Mesh(np.asarray(jax.devices(), dtype=object), ("d",))

    def loss_sharded(a, s):
        return jnp.sum(
            solvax.chunk_map(
                lambda x: elem(s, x), a, chunk_size=3, mesh=mesh, checkpoint=True
            )
        )

    v_sh, (gx_sh, gs_sh) = jax.jit(jax.value_and_grad(loss_sharded, argnums=(0, 1)))(xs, scale)
    np.testing.assert_allclose(v_sh, v_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(gx_sh, gx_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(gs_sh, gs_ref, rtol=1e-12, atol=1e-12)
    with pytest.raises(ValueError, match="native backend"):
        solvax.chunk_map(jnp.sin, xs, backend="adv", checkpoint=True)
    with pytest.raises(ValueError, match="unknown chunking backend"):
        solvax.chunk_map(jnp.sin, xs, chunk_size=3, backend="bogus", checkpoint=True)


def test_chunk_map_checkpoint_lowers_reverse_mode_temporary_memory():
    import solvax

    xs = jnp.full((64, 64), 0.1)
    weight = jnp.ones((64, 64)) / 64.0

    def elem(s, x):
        for _ in range(8):
            x = jnp.sin(s * x) @ weight + x
        return jnp.sum(x**2)

    def temporary_bytes(checkpoint):
        def loss(a, s):
            mapped = solvax.chunk_map(
                lambda x: elem(s, x), a, chunk_size=8, checkpoint=checkpoint
            )
            return jnp.sum(mapped)

        compiled = jax.jit(jax.grad(loss, argnums=(0, 1))).lower(xs, jnp.array(1.1)).compile()
        return compiled.memory_analysis().temp_size_in_bytes

    # Eight chunks: the plain scan stacks all eight chunks' residuals, the
    # checkpointed one keeps the inputs and one chunk's (13x less measured on
    # CPU with JAX 0.12.1); 4x leaves room for other XLA versions.
    assert temporary_bytes(True) < 0.25 * temporary_bytes(False)


def test_chunk_map_checkpoint_pytrees_jvp_edges_and_float32(monkeypatch):
    import solvax

    rng = np.random.default_rng(3)
    tree = {"a": jnp.asarray(rng.standard_normal((7, 3))), "b": jnp.asarray(rng.standard_normal(7))}

    def elem(s, t):
        y = jnp.sin(s * t["a"]) * t["b"]
        return {"y": y, "n": jnp.sum(y**2)}

    def loss(mapper, t, s):
        out = mapper(lambda x: elem(s, x), t)
        return jnp.sum(out["y"]) + jnp.sum(out["n"])

    def ckpt(chunk):
        return lambda f, t: solvax.chunk_map(f, t, chunk_size=chunk, checkpoint=True)

    def sin_sum(v):
        return jnp.sum(solvax.chunk_map(jnp.sin, v, chunk_size=4, checkpoint=True))

    def vmapped(f, t):
        return jax.vmap(f)(t)

    s = jnp.array(0.7)
    ref = jax.value_and_grad(lambda t, s: loss(vmapped, t, s), argnums=(0, 1))(tree, s)
    ref_t = jax.jvp(lambda s: loss(vmapped, tree, s), (s,), (1.0,))
    for chunk in (3, 7, 50):  # uneven tail, one exact chunk, chunk larger than the batch
        mapper = ckpt(chunk)
        got = jax.value_and_grad(lambda t, s, m=mapper: loss(m, t, s), argnums=(0, 1))(tree, s)
        for g, r in zip(jax.tree.leaves(got), jax.tree.leaves(ref), strict=True):
            np.testing.assert_allclose(g, r, rtol=1e-13, atol=1e-13)
        got_t = jax.jvp(lambda s, m=mapper: loss(m, tree, s), (s,), (1.0,))
        np.testing.assert_allclose(got_t, ref_t, rtol=1e-13, atol=1e-13)

    empty = solvax.chunk_map(jnp.sin, jnp.zeros((0, 2)), chunk_size=4, checkpoint=True)
    assert empty.shape == (0, 2)

    x32 = jnp.linspace(0.1, 1.5, 11, dtype=jnp.float32)
    g32 = jax.grad(sin_sum)(x32)
    assert g32.dtype == jnp.float32
    np.testing.assert_allclose(g32, jnp.cos(x32), rtol=1e-6)

    # SOLVAX_CHUNK_BACKEND=adv states a preference; checkpoint=True runs natively.
    monkeypatch.setenv("SOLVAX_CHUNK_BACKEND", "adv")
    x64 = x32.astype(jnp.float64)
    np.testing.assert_allclose(jax.grad(sin_sum)(x64), jnp.cos(x64), rtol=1e-14)
    monkeypatch.delenv("SOLVAX_CHUNK_BACKEND")

    with pytest.raises(ValueError, match="needs a chunk_size"):
        solvax.chunk_map(jnp.sin, x32, checkpoint=True)
    with pytest.raises(ValueError, match="positive integer"):
        solvax.chunk_map(jnp.sin, x32, chunk_size=0)
    with pytest.raises(TypeError):
        solvax.chunk_map(jnp.sin, x32, chunk_size=2.5)
