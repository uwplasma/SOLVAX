"""Tests for solvax.direct: block-tridiagonal elimination vs dense reference."""

from functools import partial

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from solvax import (
    GeneratedBlockTridiagFactors,
    NormalizedBlockTridiagFactors,
    block_cyclic_reduction_factor,
    block_thomas,
    block_thomas_checkpointed_fn,
    block_thomas_factor,
    block_thomas_factor_fn,
    block_thomas_selected_tail_fn,
    block_thomas_solve,
    block_thomas_truncated,
    block_thomas_truncated_fn,
    block_thomas_truncated_fn_with_residual,
    block_tridiag_matvec,
    block_tridiag_relative_residual,
    direct,
)

jax.config.update("jax_enable_x64", True)


def make_system(n_blocks, m, n_rhs=None, seed=0, dominance=4.0):
    """Random well-conditioned block-tridiagonal system + its dense form."""
    rng = np.random.default_rng(seed)
    lower = rng.standard_normal((n_blocks, m, m))
    diag = rng.standard_normal((n_blocks, m, m)) + dominance * m * np.eye(m)
    upper = rng.standard_normal((n_blocks, m, m))
    shape = (n_blocks, m) if n_rhs is None else (n_blocks, m, n_rhs)
    rhs = rng.standard_normal(shape)

    dense = np.zeros((n_blocks * m, n_blocks * m))
    for k in range(n_blocks):
        s = slice(k * m, (k + 1) * m)
        dense[s, s] = diag[k]
        if k > 0:
            dense[s, slice((k - 1) * m, k * m)] = lower[k]
        if k < n_blocks - 1:
            dense[s, slice((k + 1) * m, (k + 2) * m)] = upper[k]
    return map(jnp.asarray, (lower, diag, upper, rhs)), dense


@pytest.mark.gpu
@pytest.mark.parametrize("n_rhs", [None, 3])
@pytest.mark.parametrize("n_blocks,m", [(4, 3), (12, 5), (40, 2)])
def test_block_thomas_matches_dense(n_blocks, m, n_rhs):
    (lower, diag, upper, rhs), dense = make_system(n_blocks, m, n_rhs)
    x = block_thomas(lower, diag, upper, rhs)
    x_dense = np.linalg.solve(dense, np.asarray(rhs).reshape(n_blocks * m, -1))
    assert np.allclose(np.asarray(x).reshape(n_blocks * m, -1), x_dense, atol=1e-12)


def test_factor_solve_reuse():
    (lower, diag, upper, rhs), dense = make_system(8, 4, seed=1)
    factors = block_thomas_factor(lower, diag, upper)
    x1 = block_thomas_solve(factors, rhs)
    x2 = block_thomas_solve(factors, 2.0 * rhs)
    assert np.allclose(np.asarray(x2), 2.0 * np.asarray(x1), atol=1e-12)
    x_dense = np.linalg.solve(dense, np.asarray(rhs).reshape(-1))
    assert np.allclose(np.asarray(x1).reshape(-1), x_dense, atol=1e-12)


@pytest.mark.parametrize("n_rhs", [None, 2])
@pytest.mark.parametrize("n_blocks", [1, 8])
def test_generated_factor_matches_materialized_primal_and_transpose(n_blocks, n_rhs):
    (lower, diag, upper, rhs), dense = make_system(n_blocks, 4, n_rhs, seed=14)
    generated = block_thomas_factor_fn(_fn_from_arrays(lower, diag, upper), n_blocks)
    materialized = block_thomas_factor(lower, diag, upper)
    for transpose in (False, True):
        actual = block_thomas_solve(generated, rhs, transpose=transpose)
        expected = block_thomas_solve(materialized, rhs, transpose=transpose)
        dense_expected = np.linalg.solve(
            dense.T if transpose else dense,
            np.asarray(rhs).reshape(n_blocks * 4, -1),
        )
        assert np.allclose(np.asarray(actual), np.asarray(expected), atol=1e-12)
        assert np.allclose(np.asarray(actual).reshape(n_blocks * 4, -1), dense_expected, atol=1e-12)


def test_generated_factor_jit_grad_and_float32():
    n_blocks = 6
    (lower, diag, upper, rhs), _ = make_system(n_blocks, 3, seed=15)
    lower, diag, upper, rhs = (value.astype(jnp.float32) for value in (lower, diag, upper, rhs))

    def loss(shift):
        def block_fn(index):
            diagonal = diag[index] + shift * jnp.eye(3, dtype=diag.dtype)
            return lower[index], diagonal, upper[index]

        factors = block_thomas_factor_fn(block_fn, n_blocks)
        return jnp.sum(block_thomas_solve(factors, rhs) ** 2)

    value, gradient = jax.jit(jax.value_and_grad(loss))(jnp.float32(0.1))
    assert np.isfinite(float(value))
    assert np.isfinite(float(gradient))


def test_generated_factor_assembles_each_index_once():
    n_blocks = 5
    (lower, diag, upper, rhs), _ = make_system(n_blocks, 2, seed=16)
    seen = []

    def record(index):
        seen.append(int(index))

    def solve():
        def block_fn(index):
            jax.debug.callback(record, index, ordered=True)
            return lower[index], diag[index], upper[index]

        return block_thomas_solve(block_thomas_factor_fn(block_fn, n_blocks), rhs)

    jax.jit(solve)().block_until_ready()
    assert sorted(seen) == list(range(n_blocks))


def test_generated_factor_rejects_empty_system():
    with pytest.raises(ValueError, match="positive"):
        block_thomas_factor_fn(lambda _: (None, None, None), 0)


# --- Schur-only factors: the off-diagonal bands are regenerated, not stored ---


def _pinned_singular_system(n_blocks, m, n_rhs, pin, seed):
    """A chain that is singular but for a regularizing pin, plus its dense form.

    Every block row is built so that ``L_k + D_k + U_k = 0`` with the
    out-of-domain slots zeroed, which makes the constant vector an exact null
    vector of the whole chain; ``pin`` is then added to the diagonal, the way a
    kinetic chain's constraint is pinned. Comparing *solutions* on such a system
    measures its conditioning; comparing residuals measures the code.
    """
    rng = np.random.default_rng(seed)
    lower = rng.standard_normal((n_blocks, m, m))
    upper = rng.standard_normal((n_blocks, m, m))
    lower[0] = 0.0
    upper[-1] = 0.0
    diag = -(lower + upper) + pin * np.eye(m)
    shape = (n_blocks, m) if n_rhs is None else (n_blocks, m, n_rhs)
    rhs = rng.standard_normal(shape)

    dense = np.zeros((n_blocks * m, n_blocks * m))
    for k in range(n_blocks):
        s = slice(k * m, (k + 1) * m)
        dense[s, s] = diag[k]
        if k > 0:
            dense[s, slice((k - 1) * m, k * m)] = lower[k]
        if k < n_blocks - 1:
            dense[s, slice((k + 1) * m, (k + 2) * m)] = upper[k]
    return map(jnp.asarray, (lower, diag, upper, rhs)), dense


def _relative_difference(actual, expected):
    """Largest entrywise difference, relative to the scale of the reference."""
    actual, expected = np.asarray(actual), np.asarray(expected)
    scale = np.max(np.abs(expected))
    return float(np.max(np.abs(actual - expected)) / max(scale, np.finfo(float).tiny))


def _transposed_bands(lower, diag, upper):
    """Bands of ``A^T``, for residuals of the transposed solve."""
    t = lambda a: jnp.swapaxes(a, -1, -2)  # noqa: E731
    return (
        jnp.concatenate([jnp.zeros_like(upper[:1]), t(upper[:-1])], axis=0),
        t(diag),
        jnp.concatenate([t(lower[1:]), jnp.zeros_like(lower[:1])], axis=0),
    )


@pytest.mark.parametrize("n_rhs", [None, 3])
@pytest.mark.parametrize("n_blocks,m", [(1, 3), (12, 4), (96, 3), (5, 8)])
def test_regenerated_factors_match_stored_bands_primal_and_transpose(n_blocks, m, n_rhs):
    """Dropping the bands changes storage, not arithmetic.

    ``(96, 3)`` is the shape the storage saving is for: many short block rows,
    where the bands dominate. ``n_rhs=3`` is the other axis the consumer uses.
    """
    (lower, diag, upper, rhs), dense = make_system(n_blocks, m, n_rhs, seed=41)
    block_fn = _fn_from_arrays(lower, diag, upper)
    lean = block_thomas_factor_fn(block_fn, n_blocks, store_offdiagonals=False)
    stored = block_thomas_factor(lower, diag, upper)
    assert isinstance(lean, GeneratedBlockTridiagFactors)

    for transpose in (False, True):
        actual = block_thomas_solve(lean, rhs, transpose=transpose)
        expected = block_thomas_solve(stored, rhs, transpose=transpose)
        reference = np.linalg.solve(
            dense.T if transpose else dense, np.asarray(rhs).reshape(n_blocks * m, -1)
        )
        # The two paths run the same operations in the same order --- only the
        # loop form differs --- so they agree at round-off, not merely at a
        # solver tolerance.
        assert _relative_difference(actual, expected) < 1e-13
        assert np.allclose(
            np.asarray(actual).reshape(n_blocks * m, -1), reference, atol=1e-11
        )


@pytest.mark.parametrize("transpose", [False, True])
def test_regenerated_factors_match_on_a_near_singular_chain(transpose):
    """Residuals, not solution vectors, on a chain held together by one pin."""
    n_blocks, m, n_rhs = 32, 5, 2
    (lower, diag, upper, rhs), dense = _pinned_singular_system(
        n_blocks, m, n_rhs, pin=1.0e-6, seed=42
    )
    assert np.linalg.cond(dense) > 1.0e8, "the fixture stopped being near-singular"

    block_fn = _fn_from_arrays(lower, diag, upper)
    lean = block_thomas_factor_fn(block_fn, n_blocks, store_offdiagonals=False)
    stored = block_thomas_factor(lower, diag, upper)
    actual = block_thomas_solve(lean, rhs, transpose=transpose)
    expected = block_thomas_solve(stored, rhs, transpose=transpose)

    bands = _transposed_bands(lower, diag, upper) if transpose else (lower, diag, upper)
    residual_actual = np.asarray(block_tridiag_relative_residual(*bands, actual, rhs))
    residual_expected = np.asarray(block_tridiag_relative_residual(*bands, expected, rhs))
    # Both paths solve this chain equally well. The residual is around 1e-8
    # rather than round-off *because* the chain is near-singular, which is why
    # this is the quantity compared and the solution vector is not.
    assert np.all(residual_actual <= 1.5 * residual_expected + 1e-14)
    assert np.all(residual_actual < 1.0e-6)
    assert _relative_difference(actual, expected) < 1e-13


@pytest.mark.parametrize("transpose", [False, True])
def test_regenerated_factors_compose_with_a_float32_schur_lu(transpose):
    """The 8.9 GB row of the storage table: no bands *and* a low-precision LU."""
    n_blocks, m = 24, 6
    (lower, diag, upper, rhs), _ = make_system(n_blocks, m, 2, seed=43)
    block_fn = _fn_from_arrays(lower, diag, upper)
    lean = block_thomas_factor_fn(
        block_fn, n_blocks, jnp.float32, store_offdiagonals=False
    )
    stored = block_thomas_factor(lower, diag, upper, factor_dtype=jnp.float32)
    assert lean.delta_lu.dtype == jnp.float32

    actual = block_thomas_solve(lean, rhs, transpose=transpose)
    expected = block_thomas_solve(stored, rhs, transpose=transpose)
    # The float32 factors are shared, so the two substitutions still agree at
    # round-off; accumulation stays in the working precision of the blocks.
    assert actual.dtype == rhs.dtype
    assert _relative_difference(actual, expected) < 1e-13


def test_regenerated_factors_retain_a_third_of_the_band_state():
    """Storage is the whole point, so a regression that stores bands must fail."""
    n_blocks, m = 48, 24
    (lower, diag, upper, _), _ = make_system(n_blocks, m, seed=44)
    block_fn = _fn_from_arrays(lower, diag, upper)

    def state_bytes(factors):
        return sum(int(leaf.nbytes) for leaf in jax.tree_util.tree_leaves(factors))

    stored = block_thomas_factor_fn(block_fn, n_blocks)
    lean = block_thomas_factor_fn(block_fn, n_blocks, store_offdiagonals=False)
    lean32 = block_thomas_factor_fn(
        block_fn, n_blocks, jnp.float32, store_offdiagonals=False
    )

    def band_shapes(factors):
        return [
            leaf.shape
            for leaf in jax.tree_util.tree_leaves(factors)
            if leaf.ndim == 3
        ]

    assert band_shapes(stored) == [(n_blocks, m, m)] * 3
    assert band_shapes(lean) == [(n_blocks, m, m)]

    # Three float64 bands -> one, and -> a float32 sixth. The pivots add
    # 1/(2m) on top of each block band, which is why these are not exactly
    # 1/3 and 1/6.
    assert state_bytes(lean) < state_bytes(stored) / 2.9
    assert state_bytes(lean32) < state_bytes(stored) / 5.5


def test_regenerated_solve_reuses_the_elimination():
    """Reusable factors, not a one-shot solver: an apply factorizes nothing.

    ``block_thomas_checkpointed_fn`` re-eliminates on every call, which is what
    makes it unusable as a preconditioner. The distinction is structural and is
    checked structurally: the solve's jaxpr must contain no ``lu`` primitive.
    """
    n_blocks, m = 16, 4
    (lower, diag, upper, rhs), _ = make_system(n_blocks, m, seed=45)
    block_fn = _fn_from_arrays(lower, diag, upper)
    lean = block_thomas_factor_fn(block_fn, n_blocks, store_offdiagonals=False)

    solve_only = str(jax.make_jaxpr(lambda b: block_thomas_solve(lean, b))(rhs))
    assert " lu " not in solve_only and "lu[" not in solve_only
    assert "triangular_solve" in solve_only

    factor_and_solve = str(
        jax.make_jaxpr(
            lambda b: block_thomas_solve(
                block_thomas_factor_fn(block_fn, n_blocks, store_offdiagonals=False), b
            )
        )(rhs)
    )
    assert "lu[" in factor_and_solve or " lu " in factor_and_solve

    # And one elimination really does serve several right-hand sides.
    first = block_thomas_solve(lean, rhs)
    second = block_thomas_solve(lean, 2.0 * rhs)
    assert np.allclose(np.asarray(second), 2.0 * np.asarray(first), atol=1e-12)


def test_regenerated_solve_calls_the_generator_twice_per_row():
    """The documented trade: one assembly per row to factor, two per solve."""
    n_blocks = 4
    (lower, diag, upper, rhs), _ = make_system(n_blocks, 2, seed=46)
    seen = []

    def run():
        def block_fn(index):
            jax.debug.callback(lambda k: seen.append(int(k)), index, ordered=True)
            return lower[index], diag[index], upper[index]

        factors = block_thomas_factor_fn(block_fn, n_blocks, store_offdiagonals=False)
        return block_thomas_solve(factors, rhs)

    jax.jit(run)().block_until_ready()
    counts = [seen.count(index) for index in range(n_blocks)]
    # One factorization pass plus one downward and one upward substitution pass.
    assert counts == [3] * n_blocks
    assert len(seen) == 3 * n_blocks


@pytest.mark.parametrize("transpose", [False, True])
def test_regenerated_solve_gradient_matches_the_stored_path(transpose):
    """The property that fails silently if it fails: the reverse rule."""
    n_blocks, m = 10, 3
    (lower, diag, upper, rhs), _ = make_system(n_blocks, m, seed=47)
    eye = jnp.eye(m)

    def loss(shift, store):
        def block_fn(index):
            return lower[index], diag[index] + shift * eye, upper[index]

        factors = block_thomas_factor_fn(block_fn, n_blocks, store_offdiagonals=store)
        return jnp.sum(block_thomas_solve(factors, rhs, transpose=transpose) ** 2)

    shift = jnp.asarray(0.1)
    lean_grad = jax.grad(loss)(shift, False)
    stored_grad = jax.grad(loss)(shift, True)
    assert np.isclose(float(lean_grad), float(stored_grad), rtol=1e-12, atol=0.0)

    eps = 1e-6
    fd = (loss(shift + eps, False) - loss(shift - eps, False)) / (2 * eps)
    assert np.isclose(float(lean_grad), float(fd), rtol=1e-5)

    # Forward mode too: the scans carry no state reverse mode has to guess at.
    tangent = jnp.ones_like(shift)
    _, lean_jvp = jax.jvp(lambda s: loss(s, False), (shift,), (tangent,))
    _, stored_jvp = jax.jvp(lambda s: loss(s, True), (shift,), (tangent,))
    assert np.isclose(float(lean_jvp), float(stored_jvp), rtol=1e-12, atol=0.0)


def test_regenerated_solve_band_gradients_match_the_stored_path():
    """Gradients with respect to the individual blocks."""
    n_blocks, m = 8, 3
    (lower, diag, upper, rhs), _ = make_system(n_blocks, m, seed=48)

    def loss(bands, store, transpose):
        factors = block_thomas_factor_fn(
            _fn_from_arrays(*bands), n_blocks, store_offdiagonals=store
        )
        return jnp.sum(block_thomas_solve(factors, rhs, transpose=transpose) ** 2)

    for transpose in (False, True):
        lean = jax.grad(loss)((lower, diag, upper), False, transpose)
        stored = jax.grad(loss)((lower, diag, upper), True, transpose)
        for a, b in zip(lean, stored, strict=True):
            assert np.allclose(np.asarray(a), np.asarray(b), rtol=1e-10, atol=1e-12)


def test_regenerated_solve_transpose_matches_linear_transpose():
    """``transpose=True`` is the adjoint of the primal solve, not an approximation."""
    n_blocks, m = 9, 4
    (lower, diag, upper, rhs), _ = make_system(n_blocks, m, 2, seed=49)
    lean = block_thomas_factor_fn(
        _fn_from_arrays(lower, diag, upper), n_blocks, store_offdiagonals=False
    )

    (via_transpose,) = jax.linear_transpose(
        lambda b: block_thomas_solve(lean, b), rhs
    )(rhs)
    via_flag = block_thomas_solve(lean, rhs, transpose=True)
    assert np.allclose(np.asarray(via_transpose), np.asarray(via_flag), atol=1e-11)


def test_regenerated_solve_satisfies_the_adjoint_identity():
    """The same property stated in arithmetic rather than through JAX.

    ``<A^-T u, v> == <u, A^-1 v>`` is what ``transpose=True`` claims, and it
    holds or fails independently of whether any JAX release can transpose the
    implementation. Checking it directly means the guarantee is pinned by the
    mathematics, not by the transposition machinery that
    :func:`test_regenerated_solve_transpose_matches_linear_transpose` exercises.
    """
    n_blocks, m = 11, 4
    (lower, diag, upper, rhs), _ = make_system(n_blocks, m, seed=52)
    rng = np.random.default_rng(52)
    u = jnp.asarray(rng.standard_normal((n_blocks, m)))
    lean = block_thomas_factor_fn(
        _fn_from_arrays(lower, diag, upper), n_blocks, store_offdiagonals=False
    )

    left = float(jnp.sum(block_thomas_solve(lean, u, transpose=True) * rhs))
    right = float(jnp.sum(u * block_thomas_solve(lean, rhs)))
    assert np.isclose(left, right, rtol=1e-11, atol=0.0)


def test_regenerated_solve_keeps_the_right_hand_side_out_of_scan_inputs():
    """Guards the hazard that made this path untransposable on older JAX.

    ``lax.scan`` cannot be transposed when a value linear in the differentiated
    input arrives as a scan *input*: the transpose rule classifies every ``xs``
    of a plainly traced scan as a residual and then asserts that no residual is
    an undefined primal. JAX 0.10.0 fixed it; every earlier release this library
    supports raises, and only ``jax.linear_transpose`` shows the symptom, so the
    cheap local check is to confirm the structure rather than the behaviour.

    Both sweeps must therefore carry the right-hand side and take only the
    index and the Schur factors as inputs. A scan whose ``xs`` grew a
    right-hand-side-shaped entry would pass every test on current JAX and fail
    on the supported minimum, which is exactly what happened once.
    """
    n_blocks, m = 6, 3
    for n_rhs in (None, 2):
        (lower, diag, upper, rhs), _ = make_system(n_blocks, m, n_rhs, seed=53)
        lean = block_thomas_factor_fn(
            _fn_from_arrays(lower, diag, upper), n_blocks, store_offdiagonals=False
        )
        jaxpr = jax.make_jaxpr(partial(block_thomas_solve, lean))(rhs)

        scans = [
            equation
            for equation in jaxpr.jaxpr.eqns
            if equation.primitive.name == "scan"
        ]
        assert len(scans) == 2, "the solve should be exactly two sweeps"
        for equation in scans:
            # Identify the scan inputs without reading the primitive's
            # bookkeeping parameters, which are not stable across JAX releases
            # (0.11 dropped ``num_consts``/``num_carry``). What is stable is the
            # shapes: a scan input is sliced along its leading axis before the
            # body sees it, so its body aval is the outer one minus that axis,
            # while constants and carries keep identical avals.
            body = equation.params["jaxpr"]
            body_vars = getattr(body, "jaxpr", body).invars
            xs_avals = [
                outer.aval
                for outer, inner in zip(equation.invars, body_vars, strict=True)
                if outer.aval.shape != inner.aval.shape
                and outer.aval.shape[1:] == inner.aval.shape
            ]
            assert xs_avals, "no scan inputs found; the structure check is stale"

            # Per step the inputs are the row index and that row's Schur
            # factors. Only the pivots share the right-hand side's block shape,
            # and they are integers; a *floating* input of that shape would be
            # the right-hand side, sigma or the solution travelling as an ``xs``.
            offenders = [
                aval.shape
                for aval in xs_avals
                if jnp.issubdtype(aval.dtype, jnp.floating)
                and aval.shape[1:] == rhs.shape[1:]
            ]
            assert not offenders, (
                f"a right-hand-side-shaped floating scan input reappeared: "
                f"{offenders}; it must travel in the carry"
            )


def test_regenerated_factors_are_a_pytree_and_survive_jit_and_vmap():
    n_blocks, m = 7, 3
    (lower, diag, upper, rhs), _ = make_system(n_blocks, m, seed=50)
    eye = jnp.eye(m)
    lean = block_thomas_factor_fn(
        _fn_from_arrays(lower, diag, upper), n_blocks, store_offdiagonals=False
    )

    leaves, treedef = jax.tree_util.tree_flatten(lean)
    assert len(leaves) == 2  # only the Schur LU factors and their pivots
    rebuilt = jax.tree_util.tree_unflatten(treedef, leaves)
    assert rebuilt.n_blocks == n_blocks

    passed = jax.jit(block_thomas_solve)(lean, rhs)
    reference = block_thomas_solve(block_thomas_factor(lower, diag, upper), rhs)
    assert _relative_difference(passed, reference) < 1e-13

    def solve_shifted(shift):
        def block_fn(index):
            return lower[index], diag[index] + shift * eye, upper[index]

        factors = block_thomas_factor_fn(block_fn, n_blocks, store_offdiagonals=False)
        return block_thomas_solve(factors, rhs)

    shifts = jnp.asarray([0.0, 0.25])
    batched = jax.vmap(solve_shifted)(shifts)
    for index, shift in enumerate(shifts):
        expected = block_thomas_solve(
            block_thomas_factor(lower, diag + shift * eye, upper), rhs
        )
        assert np.allclose(np.asarray(batched[index]), np.asarray(expected), atol=1e-12)


def test_regenerated_solve_rejects_a_mismatched_right_hand_side():
    n_blocks = 4
    (lower, diag, upper, rhs), _ = make_system(n_blocks, 3, seed=51)
    lean = block_thomas_factor_fn(
        _fn_from_arrays(lower, diag, upper), n_blocks, store_offdiagonals=False
    )
    with pytest.raises(ValueError, match="leading dimension"):
        block_thomas_solve(lean, rhs[:-1])


@pytest.mark.parametrize("n_blocks,checkpoint_size", [(1, 1), (7, None), (10, 20)])
@pytest.mark.parametrize("n_rhs", [None, 2])
@pytest.mark.parametrize("transpose", [False, True])
def test_checkpointed_generated_solve_matches_factors(n_blocks, checkpoint_size, n_rhs, transpose):
    (lower, diag, upper, rhs), _ = make_system(n_blocks, 4, n_rhs, seed=17)
    actual = block_thomas_checkpointed_fn(
        _fn_from_arrays(lower, diag, upper),
        n_blocks,
        rhs,
        checkpoint_size,
        transpose=transpose,
    )
    factors = block_thomas_factor(lower, diag, upper)
    expected = block_thomas_solve(factors, rhs, transpose=transpose)
    assert np.allclose(np.asarray(actual), np.asarray(expected), atol=1e-12)


@pytest.mark.parametrize("transpose", [False, True])
def test_checkpointed_generated_solve_jit_jvp_and_vjp(transpose):
    n_blocks, m = 7, 3
    (lower, diag, upper, rhs), _ = make_system(n_blocks, m, seed=18)
    eye = jnp.eye(m)

    def solve(shift):
        def block_fn(k):
            return lower[k], diag[k] + shift * eye, upper[k]

        return block_thomas_checkpointed_fn(block_fn, n_blocks, rhs, 3, transpose=transpose)

    def reference(shift):
        factors = block_thomas_factor(lower, diag + shift * eye, upper)
        return block_thomas_solve(factors, rhs, transpose=transpose)

    shift = jnp.asarray(0.1)
    actual, tangent = jax.jit(lambda s: jax.jvp(solve, (s,), (jnp.ones_like(s),)))(shift)
    expected = reference(shift)
    assert np.allclose(np.asarray(actual), np.asarray(expected), atol=1e-12)
    assert np.all(np.isfinite(np.asarray(tangent)))
    actual_grad = jax.grad(lambda s: jnp.sum(solve(s) ** 2))(shift)
    expected_grad = jax.grad(lambda s: jnp.sum(reference(s) ** 2))(shift)
    assert np.allclose(np.asarray(actual_grad), np.asarray(expected_grad), atol=1e-12)


def test_checkpointed_generated_solve_bounds_compiled_factor_storage():
    n_blocks, m, checkpoint_size = 64, 16, 8
    eye = jnp.eye(m)
    rhs = jax.ShapeDtypeStruct((n_blocks, m), jnp.float64)

    def block_fn(index):
        return -0.1 * eye, (3.0 + 0.001 * index) * eye, -0.1 * eye

    def full(b):
        return block_thomas_solve(block_thomas_factor_fn(block_fn, n_blocks), b)

    def checkpointed(b):
        return block_thomas_checkpointed_fn(block_fn, n_blocks, b, checkpoint_size)

    full_bytes = jax.jit(full).lower(rhs).compile().memory_analysis().temp_size_in_bytes
    checkpointed_bytes = (
        jax.jit(checkpointed).lower(rhs).compile().memory_analysis().temp_size_in_bytes
    )
    assert checkpointed_bytes < 0.4 * full_bytes


def test_checkpointed_generated_solve_validates_static_sizes():
    block_fn = lambda _: (jnp.eye(2), jnp.eye(2), jnp.eye(2))  # noqa: E731
    with pytest.raises(ValueError, match="n_blocks"):
        block_thomas_checkpointed_fn(block_fn, 0, jnp.empty((0, 2)))
    with pytest.raises(ValueError, match="checkpoint_size"):
        block_thomas_checkpointed_fn(block_fn, 2, jnp.empty((2, 2)), 0)
    with pytest.raises(ValueError, match="leading dimension"):
        block_thomas_checkpointed_fn(block_fn, 2, jnp.empty((3, 2)))


@pytest.mark.parametrize("n_rhs", [None, 3])
def test_block_operator_action_and_residual_match_dense(n_rhs):
    n_blocks, m = 7, 4
    (lower, diag, upper, rhs), dense = make_system(n_blocks, m, n_rhs, seed=11)
    x = block_thomas(lower, diag, upper, rhs)
    action = block_tridiag_matvec(lower, diag, upper, x)
    dense_action = dense @ np.asarray(x).reshape(n_blocks * m, -1)
    assert np.allclose(np.asarray(action).reshape(n_blocks * m, -1), dense_action, atol=1e-12)
    residual = block_tridiag_relative_residual(lower, diag, upper, x, rhs)
    expected_shape = () if n_rhs is None else (n_rhs,)
    assert residual.shape == expected_shape
    assert np.all(np.asarray(residual) < 1.0e-14)


@pytest.mark.parametrize("keep", [1, 3])
def test_truncated_matches_full(keep):
    n_blocks, m = 16, 4
    (lower, diag, upper, rhs), _ = make_system(n_blocks, m, seed=2)
    # Zero the rhs above the kept blocks, as the truncated solve assumes.
    rhs = rhs.at[keep:].set(0.0)
    x_full = block_thomas(lower, diag, upper, rhs)
    x_trunc = block_thomas_truncated(lower, diag, upper, rhs[:keep], keep)
    assert np.allclose(np.asarray(x_trunc), np.asarray(x_full[:keep]), atol=1e-12)


@pytest.mark.parametrize("n_rhs", [None, 2])
def test_bounded_adjoint_full_window_matches_naive_grad(n_rhs):
    # The custom-VJP bounded adjoint at a full window reproduces the exact
    # reverse-mode gradient of the direct (taped) truncated solve, bit for
    # bit up to rounding, for every input (bands and right-hand side).
    n_blocks, m, keep = 12, 4, 3
    (lower, diag, upper, rhs), _ = make_system(n_blocks, m, n_rhs, seed=5)
    rhs = rhs.at[keep:].set(0.0)
    rhs_low = rhs[:keep]

    def loss(lo, di, up, b, window):
        return jnp.sum(block_thomas_truncated(lo, di, up, b, keep, adjoint_window=window) ** 2)

    naive = jax.grad(lambda lo, di, up, b: jnp.sum(
        block_thomas_truncated(lo, di, up, b, keep) ** 2), argnums=(0, 1, 2, 3))
    bounded = jax.grad(lambda lo, di, up, b: loss(lo, di, up, b, n_blocks), argnums=(0, 1, 2, 3))
    g_naive = naive(lower, diag, upper, rhs_low)
    g_bounded = bounded(lower, diag, upper, rhs_low)
    for a, b in zip(g_naive, g_bounded, strict=True):
        assert np.allclose(np.asarray(a), np.asarray(b), atol=1e-9)


@pytest.mark.parametrize("window", [0, 1, 4])
def test_bounded_adjoint_rhs_gradient_is_exact_at_any_window(window):
    # The right-hand-side gradient is a truncated solve of the transpose and
    # is exact independent of the window (no truncation error).
    n_blocks, m, keep = 14, 3, 2
    (lower, diag, upper, rhs), _ = make_system(n_blocks, m, seed=7)
    rhs_low = rhs.at[keep:].set(0.0)[:keep]

    def rhs_grad(window_):
        return jax.grad(lambda b: jnp.sum(
            block_thomas_truncated(lower, diag, upper, b, keep, adjoint_window=window_) ** 2
        ))(rhs_low)

    exact = jax.grad(lambda b: jnp.sum(
        block_thomas_truncated(lower, diag, upper, b, keep) ** 2))(rhs_low)
    assert np.allclose(np.asarray(rhs_grad(window)), np.asarray(exact), atol=1e-9)


def test_bounded_adjoint_band_gradient_decays_geometrically():
    # The band gradient converges to the exact gradient geometrically in the
    # window for a block diagonally dominant system (Demko-Moss-Smith decay).
    n_blocks, m, keep = 24, 4, 2
    (lower, diag, upper, rhs), _ = make_system(n_blocks, m, seed=9, dominance=3.0)
    rhs_low = rhs.at[keep:].set(0.0)[:keep]
    exact = jax.grad(lambda d: jnp.sum(
        block_thomas_truncated(lower, d, upper, rhs_low, keep) ** 2))(diag)

    def rel_err(window):
        g = jax.grad(lambda d: jnp.sum(
            block_thomas_truncated(lower, d, upper, rhs_low, keep, adjoint_window=window) ** 2
        ))(diag)
        return float(jnp.linalg.norm(g - exact) / jnp.linalg.norm(exact))

    errs = [rel_err(w) for w in (0, 2, 4, 6)]
    assert all(errs[i + 1] <= errs[i] for i in range(len(errs) - 1))  # monotone decay
    assert errs[0] > 10 * errs[1]  # genuinely geometric, not flat
    assert errs[-1] < 1e-8  # converges to the exact gradient


def test_bounded_adjoint_is_jit_and_vmap_transparent():
    n_blocks, m, keep = 10, 3, 2
    (lower, diag, upper, rhs), _ = make_system(n_blocks, m, seed=3)
    rhs_low = rhs.at[keep:].set(0.0)[:keep]
    grad = jax.jit(jax.grad(lambda d: jnp.sum(
        block_thomas_truncated(lower, d, upper, rhs_low, keep, adjoint_window=3) ** 2)))
    stacked = jnp.stack([diag, diag + 0.1])
    out = jax.vmap(grad)(stacked)
    assert out.shape == stacked.shape
    assert np.all(np.isfinite(np.asarray(out)))


def test_vmap_over_batch():
    def solve_one(seed):
        (lower, diag, upper, rhs), _ = make_system(6, 3, seed=seed)
        return lower, diag, upper, rhs

    systems = [solve_one(s) for s in range(4)]
    stacked = [jnp.stack(arrs) for arrs in zip(*systems, strict=False)]
    x_batch = jax.vmap(block_thomas)(*stacked)
    for i, (lower, diag, upper, rhs) in enumerate(systems):
        x_i = block_thomas(lower, diag, upper, rhs)
        assert np.allclose(np.asarray(x_batch[i]), np.asarray(x_i), atol=1e-12)


def test_gradient_through_solve():
    (lower, diag, upper, rhs), _ = make_system(5, 3, seed=3)

    def loss(d):
        return jnp.sum(block_thomas(lower, d, upper, rhs) ** 2)

    g = jax.grad(loss)(diag)
    # Central finite difference on one entry.
    eps = 1e-6
    e = jnp.zeros_like(diag).at[2, 1, 1].set(eps)
    fd = (loss(diag + e) - loss(diag - e)) / (2 * eps)
    assert np.isclose(float(g[2, 1, 1]), float(fd), rtol=1e-5)


@pytest.mark.gpu
def test_block_thomas_derivatives_are_implicit_and_match_the_dense_solve():
    # Forward, reverse and second-order derivatives in every band and the right-hand side.
    (lower, diag, upper, rhs), _ = make_system(6, 3, 2, seed=4)
    args = (lower, diag, upper, rhs)

    def dense_solve(lower, diag, upper, rhs):
        n, m = diag.shape[:2]
        a = jnp.zeros((n * m, n * m))
        for k in range(n):
            a = a.at[k * m:(k + 1) * m, k * m:(k + 1) * m].set(diag[k])
            if k:
                a = a.at[k * m:(k + 1) * m, (k - 1) * m:k * m].set(lower[k])
            if k < n - 1:
                a = a.at[k * m:(k + 1) * m, (k + 1) * m:(k + 2) * m].set(upper[k])
        return jnp.linalg.solve(a, rhs.reshape(n * m, -1)).reshape(rhs.shape)

    tangents = tuple(jnp.sin(jnp.arange(a.size, dtype=a.dtype).reshape(a.shape)) for a in args)
    jvps = (jax.jvp(block_thomas, args, tangents), jax.jvp(dense_solve, args, tangents))
    for got, ref in zip(*jvps, strict=True):
        assert np.allclose(got, ref, atol=1e-10)
    loss = lambda f: lambda *a: jnp.sum(f(*a) ** 2)  # noqa: E731
    for got, ref in zip(jax.grad(loss(block_thomas), argnums=(0, 1, 2, 3))(*args),
                        jax.grad(loss(dense_solve), argnums=(0, 1, 2, 3))(*args), strict=True):
        assert np.allclose(got, ref, atol=1e-9)
    hess = jax.hessian(loss(block_thomas), argnums=3)(*args)
    assert np.allclose(hess, jax.hessian(loss(dense_solve), argnums=3)(*args), atol=1e-9)


@pytest.mark.parametrize("n_rhs", [None, 2])
def test_transpose_solve_matches_dense(n_rhs):
    (lower, diag, upper, rhs), dense = make_system(10, 4, n_rhs, seed=5)
    factors = block_thomas_factor(lower, diag, upper)
    x = block_thomas_solve(factors, rhs, transpose=True)
    x_dense = np.linalg.solve(dense.T, np.asarray(rhs).reshape(dense.shape[0], -1))
    assert np.allclose(np.asarray(x).reshape(dense.shape[0], -1), x_dense, atol=1e-12)


def test_transpose_solve_matches_linear_transpose():
    (lower, diag, upper, rhs), _ = make_system(6, 3, seed=6)
    factors = block_thomas_factor(lower, diag, upper)

    def fwd(v):
        return block_thomas_solve(factors, v)

    (via_lt,) = jax.linear_transpose(fwd, rhs)(rhs)
    via_flag = block_thomas_solve(factors, rhs, transpose=True)
    assert np.allclose(np.asarray(via_lt), np.asarray(via_flag), atol=1e-11)


@pytest.mark.parametrize("normalized", [False, True])
def test_solve_sweeps_are_scans_whose_program_does_not_grow_with_blocks(normalized):
    """The substitution compiles to the same program for 8 or 64 block rows, and
    its primal, transpose, linear_transpose and tangent agree with a dense solve."""

    def n_equations(n_blocks):
        (lower, diag, upper, rhs), _ = make_system(n_blocks, 3, 2, seed=n_blocks)
        factors = block_thomas_factor(lower, diag, upper, normalized=normalized)
        jaxpr = jax.make_jaxpr(lambda f, b: block_thomas_solve(f, b))(factors, rhs)
        return len(jaxpr.jaxpr.eqns)

    assert n_equations(8) == n_equations(64)

    (lower, diag, upper, rhs), dense = make_system(12, 3, 2, seed=3)
    factors = block_thomas_factor(lower, diag, upper, normalized=normalized)
    flat = np.asarray(rhs).reshape(dense.shape[0], -1)
    for transpose, matrix in ((False, dense), (True, dense.T)):
        x = block_thomas_solve(factors, rhs, transpose=transpose)
        expected = np.linalg.solve(matrix, flat)
        assert np.allclose(np.asarray(x).reshape(flat.shape), expected, atol=1e-11)
    (via_lt,) = jax.linear_transpose(lambda v: block_thomas_solve(factors, v), rhs)(rhs)
    assert np.allclose(via_lt, block_thomas_solve(factors, rhs, transpose=True), atol=1e-11)
    tangent = jnp.cos(rhs)
    _, jvp = jax.jvp(lambda v: block_thomas_solve(factors, v), (rhs,), (tangent,))
    assert np.allclose(jvp, block_thomas_solve(factors, tangent), atol=1e-11)


def test_transpose_solve_gradient():
    (lower, diag, upper, rhs), _ = make_system(5, 3, seed=7)

    def loss(d):
        f = block_thomas_factor(lower, d, upper)
        return jnp.sum(block_thomas_solve(f, rhs, transpose=True) ** 2)

    g = jax.grad(loss)(diag)
    eps = 1e-6
    e = jnp.zeros_like(diag).at[1, 2, 0].set(eps)
    fd = (loss(diag + e) - loss(diag - e)) / (2 * eps)
    assert np.isclose(float(g[1, 2, 0]), float(fd), rtol=1e-5)


def _fn_from_arrays(lower, diag, upper):
    def block_fn(k):
        return lower[k], diag[k], upper[k]

    return block_fn


@pytest.mark.parametrize("n_blocks,keep", [(16, 1), (16, 3), (16, 15), (16, 16), (2, 1), (2, 2)])
def test_truncated_fn_matches_materialized(n_blocks, keep):
    (lower, diag, upper, rhs), _ = make_system(n_blocks, 4, seed=8)
    rhs = rhs.at[keep:].set(0.0)
    x_ref = block_thomas(lower, diag, upper, rhs)
    x_fn = block_thomas_truncated_fn(
        _fn_from_arrays(lower, diag, upper), n_blocks, rhs[:keep], keep
    )
    assert np.allclose(np.asarray(x_fn), np.asarray(x_ref[:keep]), atol=1e-12)


@pytest.mark.gpu
@pytest.mark.skipif(
    jax.default_backend() != "gpu" or jax.__version_info__ < (0, 6),
    reason="GPU Schur GEMM fusion regression",
)
def test_generated_schur_factors_ignore_zero_rhs_padding():
    """RHS padding must not change the matrix LU used by its adjoint."""
    from solvax.direct import _block_thomas_truncated_fn_state

    size = 775
    rng = np.random.default_rng(20261113)
    lower, upper, diagonal = jnp.asarray(
        rng.normal(size=(3, 3, size, size)) / size**0.5
    )
    diagonal += 4 * jnp.eye(size)
    rhs = jnp.asarray(rng.normal(size=(3, size, 1)))

    @jax.jit
    def solve(lower, diagonal, upper, rhs):
        solution, lu, piv, _, _ = _block_thomas_truncated_fn_state(
            _fn_from_arrays(lower, diagonal, upper), 3, rhs, 3
        )
        return solution, lu, piv

    original, lu, piv = solve(lower, diagonal, upper, rhs)
    padded = jnp.concatenate((rhs, jnp.zeros((3, size, 129))), axis=-1)
    expanded, expanded_lu, expanded_piv = solve(lower, diagonal, upper, padded)
    np.testing.assert_array_equal(lu, expanded_lu)
    np.testing.assert_array_equal(piv, expanded_piv)
    np.testing.assert_allclose(original, expanded[..., :1], rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(expanded[..., 1:], 0.0)


def test_truncated_materialized_keep_equals_n():
    n_blocks, keep = 8, 8
    (lower, diag, upper, rhs), _ = make_system(n_blocks, 3, seed=9)
    x_ref = block_thomas(lower, diag, upper, rhs)
    x_tr = block_thomas_truncated(lower, diag, upper, rhs, keep)
    assert np.allclose(np.asarray(x_tr), np.asarray(x_ref), atol=1e-12)


def test_truncated_fn_under_jit():
    n_blocks, keep = 12, 3
    (lower, diag, upper, rhs), _ = make_system(n_blocks, 4, seed=10)
    rhs = rhs.at[keep:].set(0.0)
    fn = _fn_from_arrays(lower, diag, upper)

    @jax.jit
    def run(r):
        return block_thomas_truncated_fn(fn, n_blocks, r, keep)

    x_jit = run(rhs[:keep])
    x_ref = block_thomas(lower, diag, upper, rhs)[:keep]
    assert np.allclose(np.asarray(x_jit), np.asarray(x_ref), atol=1e-12)


@pytest.mark.parametrize(
    "n_blocks,source_blocks,keep_highest,n_rhs",
    [(16, 3, 2, None), (16, 4, 5, 2), (7, 1, 7, None), (2, 1, 1, 2)],
)
def test_selected_tail_fn_matches_full_solve(
    n_blocks, source_blocks, keep_highest, n_rhs
):
    (lower, diag, upper, rhs), _ = make_system(n_blocks, 4, n_rhs, seed=31)
    rhs = rhs.at[source_blocks:].set(0.0)
    block_fn = _fn_from_arrays(lower, diag, upper)

    selected = jax.jit(
        lambda r: block_thomas_selected_tail_fn(
            block_fn, n_blocks, r, keep_highest
        )
    )(rhs[:source_blocks])
    reference = block_thomas(lower, diag, upper, rhs)[-keep_highest:]
    assert np.allclose(np.asarray(selected), np.asarray(reference), atol=1e-12)
    low = block_thomas_truncated_fn(
        block_fn, n_blocks, rhs[:source_blocks], source_blocks
    )
    reused = block_thomas_selected_tail_fn(
        block_fn,
        n_blocks,
        rhs[:source_blocks],
        keep_highest,
        solution_low=low,
    )
    assert np.allclose(np.asarray(reused), np.asarray(reference), atol=1e-12)


def test_selected_tail_fn_is_differentiable_and_validates_lengths():
    n_blocks, source_blocks, keep_highest = 9, 3, 2
    (lower, diag, upper, rhs), _ = make_system(n_blocks, 3, seed=32)
    rhs = rhs.at[source_blocks:].set(0.0)
    block_fn = _fn_from_arrays(lower, diag, upper)

    def loss(r):
        tail = block_thomas_selected_tail_fn(
            block_fn, n_blocks, r, keep_highest
        )
        return jnp.sum(tail**2)

    gradient = jax.grad(loss)(rhs[:source_blocks])
    assert gradient.shape == rhs[:source_blocks].shape
    assert np.all(np.isfinite(np.asarray(gradient)))

    with pytest.raises(ValueError, match="rhs_low"):
        block_thomas_selected_tail_fn(block_fn, n_blocks, rhs[:0], keep_highest)
    with pytest.raises(ValueError, match="keep_highest"):
        block_thomas_selected_tail_fn(block_fn, n_blocks, rhs[:source_blocks], 0)
    with pytest.raises(ValueError, match="solution_low"):
        block_thomas_selected_tail_fn(
            block_fn,
            n_blocks,
            rhs[:source_blocks],
            keep_highest,
            solution_low=rhs[:1],
        )


def test_selected_tail_supports_singular_leading_diagonal_block():
    """Use the library's high-to-low Schur orientation, not a D0 factorization."""
    lower = jnp.asarray([[[0.0]], [[1.0]], [[1.0]]])
    diag = jnp.asarray([[[0.0]], [[2.0]], [[3.0]]])
    upper = jnp.asarray([[[1.0]], [[1.0]], [[0.0]]])
    rhs = jnp.asarray([[2.0], [0.0], [0.0]])
    block_fn = _fn_from_arrays(lower, diag, upper)

    selected = block_thomas_selected_tail_fn(block_fn, 3, rhs[:1], 2)
    reference = block_thomas(lower, diag, upper, rhs)[-2:]
    assert np.all(np.isfinite(np.asarray(selected)))
    assert np.allclose(np.asarray(selected), np.asarray(reference), atol=1e-12)


@pytest.mark.parametrize("n_rhs", [None, 2])
def test_truncated_fn_residual_includes_eliminated_tail(n_rhs):
    n_blocks, keep = 16, 3
    (lower, diag, upper, rhs), _ = make_system(n_blocks, 4, n_rhs, seed=17)
    rhs = rhs.at[keep:].set(0.0)
    block_fn = _fn_from_arrays(lower, diag, upper)

    @jax.jit
    def solve(r):
        return block_thomas_truncated_fn_with_residual(block_fn, n_blocks, r, keep)

    solution, residual = solve(rhs[:keep])
    reference = block_thomas(lower, diag, upper, rhs)[:keep]
    assert np.allclose(np.asarray(solution), np.asarray(reference), atol=1e-12)
    assert float(residual) < 1.0e-13


def test_truncated_fn_residual_can_select_one_rhs():
    n_blocks, keep = 8, 3
    (lower, diag, upper, rhs), _ = make_system(n_blocks, 3, 2, seed=18)
    rhs = rhs.at[keep:].set(0.0)
    solution, residual = block_thomas_truncated_fn_with_residual(
        _fn_from_arrays(lower, diag, upper),
        n_blocks,
        rhs[:keep],
        keep,
        residual_rhs_index=0,
    )
    assert solution.shape == rhs[:keep].shape
    assert float(residual) < 1.0e-13

    with pytest.raises(ValueError, match="multiple"):
        block_thomas_truncated_fn_with_residual(
            _fn_from_arrays(lower, diag, upper),
            n_blocks,
            rhs[:keep, :, 0],
            keep,
            residual_rhs_index=0,
        )
    with pytest.raises(ValueError, match="range"):
        block_thomas_truncated_fn_with_residual(
            _fn_from_arrays(lower, diag, upper),
            n_blocks,
            rhs[:keep],
            keep,
            residual_rhs_index=2,
        )


@pytest.mark.parametrize("n_blocks", [1, 5])
@pytest.mark.parametrize("n_rhs", [None, 2])
def test_generated_full_recovery_boundary_and_gradients(n_blocks, n_rhs):
    (lower, diag, upper, rhs), dense = make_system(n_blocks, 3, n_rhs, seed=41)
    # These boundary couplings are outside the matrix and must never contribute.
    lower = lower.at[0].set(jnp.nan)
    upper = upper.at[-1].set(jnp.nan)

    def computed(scale, r, window):
        def fn(bands, k):
            return bands[0][k], bands[1][k], bands[2][k]
        bands = (lower, diag * scale, upper)
        if window is None:
            return block_thomas_truncated_fn(lambda k: fn(bands, k), n_blocks, r, n_blocks)
        return block_thomas_truncated_fn(
            fn, n_blocks, r, n_blocks, params=bands, adjoint_window=window,
        )

    reference = np.linalg.solve(dense, np.asarray(rhs).reshape(n_blocks * 3, -1))
    for window in (None, 1):
        result = jax.jit(lambda s, r, w=window: computed(s, r, w))(1., rhs)
        np.testing.assert_allclose(
            result.reshape(reference.shape), reference, rtol=1e-11, atol=1e-12
        )
        def objective(scale, r, w=window):
            return jnp.sum(computed(scale, r, w)**2)
        grad_scale, grad_rhs = jax.jit(jax.grad(objective, argnums=(0, 1)))(1., rhs)
        expected_rhs = 2 * np.linalg.solve(dense.T, reference)
        np.testing.assert_allclose(
            grad_rhs.reshape(expected_rhs.shape), expected_rhs, rtol=1e-10, atol=1e-12
        )
        assert np.isfinite(grad_scale)
        h = 1e-4
        fd = (objective(1.+h, rhs) - objective(1.-h, rhs)) / (2*h)
        np.testing.assert_allclose(grad_scale, fd, rtol=1e-6, atol=1e-12)


def test_truncated_fn_multiple_rhs_jit_vmap_and_grad():
    n_blocks, keep, n_rhs = 9, 3, 2
    (lower, diag, upper, rhs), _ = make_system(n_blocks, 4, n_rhs, seed=12)
    rhs = rhs.at[keep:].set(0.0)
    fn = _fn_from_arrays(lower, diag, upper)

    def solve(r):
        return block_thomas_truncated_fn(fn, n_blocks, r, keep)

    x = jax.jit(solve)(rhs[:keep])
    x_full = block_thomas(lower, diag, upper, rhs)
    assert np.allclose(np.asarray(x), np.asarray(x_full[:keep]), atol=1e-12)

    batch = jnp.stack([rhs[:keep], 2.0 * rhs[:keep]])
    x_batch = jax.jit(jax.vmap(solve))(batch)
    assert np.allclose(np.asarray(x_batch[1]), 2.0 * np.asarray(x_batch[0]), atol=1e-12)

    gradient = jax.grad(lambda r: jnp.sum(solve(r) ** 2))(rhs[:keep])
    assert gradient.shape == rhs[:keep].shape
    assert np.all(np.isfinite(np.asarray(gradient)))


@pytest.mark.gpu
@pytest.mark.parametrize("dtype,atol", [(jnp.float32, 2.0e-5), (jnp.float64, 1.0e-12)])
def test_truncated_fn_low_order_recovery_by_precision(dtype, atol):
    """Three blocks represent the N_xi=2 boundary used by kinetic callers."""
    n_blocks, keep = 3, 3
    (lower, diag, upper, rhs), _ = make_system(n_blocks, 5, 2, seed=13)
    lower, diag, upper, rhs = (value.astype(dtype) for value in (lower, diag, upper, rhs))
    x_fn = block_thomas_truncated_fn(_fn_from_arrays(lower, diag, upper), n_blocks, rhs, keep)
    x_full = block_thomas(lower, diag, upper, rhs)
    assert np.allclose(np.asarray(x_fn), np.asarray(x_full), atol=atol, rtol=atol)


def _indexed_block_fn(params, index):
    lower, diag, upper = params
    return lower[index], diag[index], upper[index]


def test_generated_bounded_adjoint_matches_array_bounded_path():
    # With array params and a full window, the generated custom VJP reproduces
    # the array-path bounded adjoint bitwise (same windowed construction).
    n_blocks, m, keep = 14, 4, 2
    (lower, diag, upper, rhs), _ = make_system(n_blocks, m, seed=21, dominance=3.0)
    rhs_low = rhs.at[keep:].set(0.0)[:keep]
    operands = (lower, diag, upper, rhs_low)

    def array_loss(t):
        return jnp.sum(block_thomas_truncated(
            t[0], t[1], t[2], t[3], keep, adjoint_window=n_blocks) ** 2)

    def generated_loss(t):
        return jnp.sum(block_thomas_truncated_fn(
            _indexed_block_fn, n_blocks, t[3], keep,
            params=(t[0], t[1], t[2]), adjoint_window=n_blocks) ** 2)

    g_array = jax.grad(array_loss)(operands)
    g_generated = jax.grad(generated_loss)(operands)
    for a, b in zip(g_array, g_generated, strict=True):
        assert np.allclose(np.asarray(a), np.asarray(b), atol=1e-15)


def test_generated_bounded_adjoint_low_dim_params_match_finite_differences():
    n_blocks, m, keep = 16, 4, 2
    (lower, diag, upper, rhs), _ = make_system(n_blocks, m, seed=22, dominance=3.0)
    rhs_low = rhs.at[keep:].set(0.0)[:keep]

    def block_fn(params, index):
        nu = params[0] * (1.0 + params[1] * index / n_blocks)
        return lower[index], nu * diag[index], upper[index]

    def loss(params):
        return jnp.sum(block_thomas_truncated_fn(
            block_fn, n_blocks, rhs_low, keep, params=params, adjoint_window=8) ** 2)

    probe = jnp.asarray([1.1, 0.4])
    gradient = jax.jit(jax.grad(loss))(probe)
    eps = 1e-6
    for axis in range(2):
        step = jnp.zeros(2).at[axis].set(eps)
        finite = (loss(probe + step) - loss(probe - step)) / (2 * eps)
        assert np.isclose(float(gradient[axis]), float(finite), rtol=1e-5)


def test_generated_bounded_adjoint_memory_is_flat_in_block_count():
    # The claim the params path exists for: reverse-mode scratch independent
    # of n_blocks (no band arrays materialized in either direction).
    m, keep, window = 8, 2, 4
    rng = np.random.default_rng(23)
    coupling = jnp.asarray(0.2 * rng.standard_normal((m, m)))
    base = jnp.asarray(rng.standard_normal((m, m)) + 3.0 * m * np.eye(m))
    rhs_low = jnp.asarray(rng.standard_normal((keep, m)))

    def temp_bytes(n_blocks):
        def block_fn(params, index):
            nu = params[0] * (1.0 + params[1] * index / n_blocks)
            return coupling, nu * base, -coupling

        def loss(params):
            return jnp.sum(block_thomas_truncated_fn(
                block_fn, n_blocks, rhs_low, keep,
                params=params, adjoint_window=window) ** 2)

        compiled = jax.jit(jax.grad(loss)).lower(jnp.asarray([1.0, 0.5])).compile()
        return compiled.memory_analysis().temp_size_in_bytes

    small, large = temp_bytes(32), temp_bytes(512)
    assert large <= 1.1 * small  # flat: 16x more blocks, same reverse scratch


def test_generated_bounded_adjoint_requires_window_with_params():
    with pytest.raises(ValueError, match="adjoint_window"):
        block_thomas_truncated_fn(
            _indexed_block_fn, 4, jnp.zeros((1, 2)), 1, params=(None, None, None)
        )


def test_factor_writes_the_band_without_a_second_copy():
    """Both factor routes emit Schur factors straight from the scan, no concatenate."""
    if jax.default_backend() != "cpu":
        pytest.skip("XLA:CPU buffer-plan contract")
    n, m = 24, 16
    band = jax.ShapeDtypeStruct((n, m, m), jnp.float64)
    routes = {
        "stored": lambda lo, d, u: block_thomas_factor(lo, d, u).delta_lu,
        "normalized": lambda lo, d, u: block_thomas_factor(lo, d, u, normalized=True).coupling,
        "generated": lambda lo, d, u: block_thomas_factor_fn(
            lambda i: (lo[i], d[i], u[i]), n, store_offdiagonals=False
        ).delta_lu,
    }
    for name, route in routes.items():
        analysis = jax.jit(route).lower(band, band, band).compile().memory_analysis()
        if analysis is None:
            pytest.skip("backend reports no memory analysis")
        temp = analysis.temp_size_in_bytes
        assert temp < 0.25 * n * m * m * 8, (name, temp)


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_shifted_factor_inverts_a_minus_sigma_and_its_transpose(dtype):
    """Shift-invert building block: (A - sigma I)^-1 and its transpose from one factor."""
    rng = np.random.default_rng(3)
    nb, m, sigma = 5, 6, 0.7 - 0.2j

    def blocks():
        z = rng.standard_normal((2, nb, m, m))
        return (z[0] + 1j * z[1]).astype(dtype)

    lower, diag, upper = blocks(), blocks(), blocks()
    dense = np.zeros((nb * m, nb * m), complex)
    for k in range(nb):
        dense[k * m : (k + 1) * m, k * m : (k + 1) * m] = diag[k]
        if k:
            dense[k * m : (k + 1) * m, (k - 1) * m : k * m] = lower[k]
        if k < nb - 1:
            dense[k * m : (k + 1) * m, (k + 1) * m : (k + 2) * m] = upper[k]
    shifted = dense - sigma * np.eye(nb * m)
    factors = block_thomas_factor(lower, diag, upper, shift=sigma)
    rhs = (rng.standard_normal((nb, m)) + 1j * rng.standard_normal((nb, m))).astype(dtype)
    tol = 2e-3 if dtype == np.complex64 else 1e-9
    for transpose in (False, True):
        got = np.asarray(block_thomas_solve(factors, rhs, transpose=transpose)).reshape(-1)
        want = np.linalg.solve(shifted.T if transpose else shifted, rhs.reshape(-1))
        assert np.linalg.norm(got - want) < tol * np.linalg.norm(want)


def _dense(lower, diag, upper):
    n, m = diag.shape[0], diag.shape[-1]
    dense = np.zeros((n * m, n * m), np.result_type(diag))
    for k in range(n):
        dense[k * m : (k + 1) * m, k * m : (k + 1) * m] = diag[k]
        if k:
            dense[k * m : (k + 1) * m, (k - 1) * m : k * m] = lower[k]
        if k < n - 1:
            dense[k * m : (k + 1) * m, (k + 1) * m : (k + 2) * m] = upper[k]
    return dense


@pytest.mark.parametrize("n_rhs", [None, 1, 3])
@pytest.mark.parametrize("n_blocks,m", [(1, 2), (2, 5), (3, 1), (5, 2), (7, 5)])
def test_normalized_factors_match_dense_primal_and_transpose(n_blocks, m, n_rhs):
    """Nonsymmetric blocks with weak dominance, so the block LUs pivot."""
    (lower, diag, upper, rhs), _ = make_system(n_blocks, m, n_rhs, seed=n_blocks, dominance=0.3)
    dense = _dense(*map(np.asarray, (lower, diag, upper)))
    # The ignored boundary entries must never reach the result.
    lower, upper = lower.at[0].set(jnp.nan), upper.at[-1].set(jnp.nan)
    factors = block_thomas_factor(lower, diag, upper, normalized=True)
    assert isinstance(factors, NormalizedBlockTridiagFactors)
    assert np.all(np.asarray(factors.coupling[0]) == 0)
    flat = np.asarray(rhs).reshape(n_blocks * m, -1)
    for transpose in (False, True):
        got = np.asarray(block_thomas_solve(factors, rhs, transpose=transpose))
        want = np.linalg.solve(dense.T if transpose else dense, flat)
        np.testing.assert_allclose(got.reshape(want.shape), want, rtol=1e-10, atol=1e-12)
        assert got.shape == rhs.shape


def _schur_blocks(lu, piv):
    """``Delta_k = P_k^T L_k U_k`` rebuilt from stacked LU factors and pivots."""
    m = lu.shape[-1]
    perm = jax.vmap(lambda p: jax.lax.linalg.lu_pivots_to_permutation(p, m))(piv)
    unit = jnp.tril(lu, -1) + jnp.eye(m)
    return np.asarray(jax.vmap(lambda p, lo, up: lo[jnp.argsort(p)] @ up)(perm, unit, jnp.triu(lu)))


def test_normalized_factors_reconstruct_the_bands():
    """``U_hat L_hat = A`` blockwise: ``Delta_k C_k = L_k``, ``Delta_k + U_k C_{k+1} = D_k``."""
    (lower, diag, upper, _), _ = make_system(6, 4, seed=2, dominance=0.3)
    lu, piv, coupling, _ = block_thomas_factor(lower, diag, upper, normalized=True)
    delta = _schur_blocks(lu, piv)
    np.testing.assert_allclose(delta[1:] @ coupling[1:], lower[1:], atol=1e-12)
    np.testing.assert_allclose(delta[:-1] + upper[:-1] @ coupling[1:], diag[:-1], atol=1e-12)
    np.testing.assert_allclose(delta[-1], diag[-1], atol=1e-12)


@pytest.mark.parametrize("dtype,tol", [(np.complex128, 1e-10), (np.complex64, 2e-4)])
def test_normalized_factors_complex_transpose_is_unconjugated(dtype, tol):
    rng = np.random.default_rng(4)
    nb, m, sigma = 5, 3, 0.4 + 0.3j
    z = rng.standard_normal((3, 2, nb, m, m))
    lower, diag, upper = (z[:, 0] + 1j * z[:, 1]).astype(dtype)
    rhs = (rng.standard_normal((nb, m, 2)) + 1j * rng.standard_normal((nb, m, 2))).astype(dtype)
    shifted = _dense(lower, diag, upper) - sigma * np.eye(nb * m)
    factors = block_thomas_factor(lower, diag, upper, shift=sigma, normalized=True)
    modes = (("primal", shifted), ("transpose", shifted.T), ("adjoint", shifted.conj().T))
    for mode, matrix in modes:
        got = block_thomas_solve(
            factors, rhs, transpose=mode == "transpose", adjoint=mode == "adjoint"
        )
        want = np.linalg.solve(matrix, rhs.reshape(nb * m, -1))
        error = np.asarray(got).reshape(want.shape) - want
        assert np.linalg.norm(error) < tol * np.linalg.norm(want)


def test_normalized_factors_with_float32_schur_lu_match_the_stored_route():
    """``factor_dtype`` lowers only the LU; couplings and products stay float64."""
    (lower, diag, upper, rhs), _ = make_system(9, 4, 2, seed=5)
    stored = block_thomas_factor(lower, diag, upper, factor_dtype=jnp.float32)
    normal = block_thomas_factor(lower, diag, upper, factor_dtype=jnp.float32, normalized=True)
    assert normal.delta_lu.dtype == jnp.float32 and normal.coupling.dtype == jnp.float64
    for transpose in (False, True):
        a = block_thomas_solve(stored, rhs, transpose=transpose)
        b = block_thomas_solve(normal, rhs, transpose=transpose)
        assert b.dtype == jnp.float64
        np.testing.assert_allclose(b, a, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("normalized", [False, True])
def test_float32_factor_dtype_keeps_the_imaginary_part_of_complex_bands(normalized):
    """A real ``factor_dtype`` on complex128 bands gives complex64 factors, not a real cast."""
    (lower, diag, upper, rhs), _ = make_system(6, 4, 2, seed=8)
    rng = np.random.default_rng(9)
    bands = [b + 0.5j * jnp.asarray(rng.standard_normal(b.shape)) for b in (lower, diag, upper)]
    rhs = rhs + 1j * jnp.asarray(rng.standard_normal(rhs.shape))
    factors = block_thomas_factor(*bands, factor_dtype=jnp.float32, normalized=normalized)
    assert factors.delta_lu.dtype == jnp.complex64
    exact = block_thomas_solve(block_thomas_factor(*bands), rhs)
    for transpose in (False, True):
        got = block_thomas_solve(factors, rhs, transpose=transpose)
        want = block_thomas_solve(block_thomas_factor(*bands), rhs, transpose=transpose)
        assert got.dtype == jnp.complex128
        np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-5)
    assert np.linalg.norm(np.asarray(exact).imag) > 0


def test_normalized_solve_derivatives_match_the_dense_equation():
    """JVP and band cotangents follow ``dx = A^{-1}(db - dA x)``; jit and vmap are transparent."""
    (lower, diag, upper, rhs), _ = make_system(5, 3, seed=6, dominance=1.0)
    rng = np.random.default_rng(7)
    tangents = [jnp.asarray(rng.standard_normal(a.shape)) for a in (lower, diag, upper, rhs)]

    @jax.jit
    def solve(lo, d, u, b):
        return block_thomas_solve(block_thomas_factor(lo, d, u, normalized=True), b)

    x, dx = jax.jvp(solve, (lower, diag, upper, rhs), tuple(tangents))
    dense = _dense(*map(np.asarray, (lower, diag, upper)))
    tlo = np.asarray(tangents[0]).copy()
    tlo[0] = 0
    tup = np.asarray(tangents[2]).copy()
    tup[-1] = 0
    d_dense = _dense(tlo, np.asarray(tangents[1]), tup)
    want = np.linalg.solve(dense, np.ravel(tangents[3]) - d_dense @ np.ravel(x))
    np.testing.assert_allclose(np.ravel(dx), want, rtol=1e-9, atol=1e-11)

    weight = jnp.asarray(rng.standard_normal(rhs.shape))
    grads = jax.grad(lambda *a: jnp.vdot(weight, solve(*a)), argnums=(0, 1, 2, 3))(
        lower, diag, upper, rhs
    )
    lam = np.linalg.solve(dense.T, np.ravel(weight)).reshape(rhs.shape)
    xs = np.asarray(x)
    np.testing.assert_allclose(grads[3], lam, rtol=1e-9, atol=1e-11)
    np.testing.assert_allclose(grads[1], -lam[:, :, None] * xs[:, None, :], atol=1e-10)
    np.testing.assert_allclose(grads[0][1:], -lam[1:, :, None] * xs[:-1, None, :], atol=1e-10)
    np.testing.assert_allclose(grads[2][:-1], -lam[:-1, :, None] * xs[1:, None, :], atol=1e-10)
    assert np.all(np.asarray(grads[0][0]) == 0) and np.all(np.asarray(grads[2][-1]) == 0)

    factors = block_thomas_factor(lower, diag, upper, normalized=True)
    transpose = jax.linear_transpose(lambda b: block_thomas_solve(factors, b), rhs)
    np.testing.assert_allclose(
        transpose(weight)[0], block_thomas_solve(factors, weight, transpose=True), atol=1e-12
    )
    batch = jnp.stack([rhs, 2 * rhs, -rhs])
    np.testing.assert_allclose(
        jax.vmap(lambda b: block_thomas_solve(factors, b))(batch),
        jnp.stack([x, 2 * x, -x]),
        atol=1e-12,
    )


@pytest.mark.parametrize("transpose", [False, True])
def test_normalized_solve_derivatives_equal_those_of_its_sweeps(transpose):
    """The implicit rule returns the derivatives of the substitution itself, in the
    right-hand side and in every factor, to second order and under vmap."""
    (lower, diag, upper, rhs), _ = make_system(6, 3, 2, seed=11)
    lu, piv, *bands = block_thomas_factor(lower, diag, upper, normalized=True)

    def derivatives(solve):
        def loss(leaves, b):
            factors = NormalizedBlockTridiagFactors(leaves[0], piv, *leaves[1:])
            return jnp.sum(jnp.sin(solve(factors, b, transpose)))

        grad = jax.grad(loss, argnums=(0, 1))
        point = ([lu, *bands], rhs)
        batch = jax.vmap(grad, in_axes=(None, 0))(point[0], jnp.stack([rhs, -2.0 * rhs]))
        return jax.jvp(grad, point, jax.tree.map(jnp.cos, point)), batch

    jax.tree.map(
        lambda a, b: np.testing.assert_allclose(a, b, rtol=1e-11, atol=1e-13),
        derivatives(block_thomas_solve),
        derivatives(direct._block_thomas_solve_normalized),
    )


def test_reverse_mode_in_the_rhs_saves_no_band_of_normalized_factors():
    if jax.default_backend() != "cpu":
        pytest.skip("XLA:CPU buffer-plan contract")
    (lower, diag, upper, rhs), _ = make_system(40, 20, seed=12)
    factors = block_thomas_factor(lower, diag, upper, normalized=True)
    solve = partial(block_thomas_solve, factors)
    transforms = {
        "grad": jax.grad(lambda b: jnp.sum(jnp.sin(solve(b)))),
        "linear_transpose": lambda c: jax.linear_transpose(solve, rhs)(c)[0],
    }
    for name, transform in transforms.items():
        compiled = jax.jit(transform).lower(rhs).compile()
        used = compiled.memory_analysis().temp_size_in_bytes
        assert used < 0.25 * upper.nbytes, (name, used, upper.nbytes)


@pytest.mark.parametrize("route", ["stored", "normalized", "cyclic"])
def test_block_breakdown_is_not_a_silent_success(route):
    """``[[0, I], [I, 0]]`` is invertible, but its block elimination order is not."""
    eye, zero = jnp.eye(2), jnp.zeros((2, 2))
    lower, diag, upper = jnp.stack([zero, eye]), jnp.stack([zero, zero]), jnp.stack([eye, zero])
    if route == "cyclic":
        factors = block_cyclic_reduction_factor(lower, diag, upper, cutoff=1)
    else:
        factors = block_thomas_factor(lower, diag, upper, normalized=route == "normalized")
    x = block_thomas_solve(factors, jnp.ones((2, 2)))
    assert not np.all(np.isfinite(np.asarray(x)))


@pytest.mark.parametrize("cutoff", [1, 2, 3])
@pytest.mark.parametrize("n_rhs", [None, 3])
@pytest.mark.parametrize("n_blocks,m", [(1, 2), (2, 5), (3, 1), (5, 2), (7, 5), (12, 2)])
def test_cyclic_reduction_matches_dense_primal_and_transpose(n_blocks, m, n_rhs, cutoff):
    (lower, diag, upper, rhs), _ = make_system(n_blocks, m, n_rhs, seed=n_blocks, dominance=0.5)
    dense = _dense(*map(np.asarray, (lower, diag, upper)))
    lower, upper = lower.at[0].set(jnp.nan), upper.at[-1].set(jnp.nan)
    factors = block_cyclic_reduction_factor(lower, diag, upper, cutoff=cutoff)
    flat = np.asarray(rhs).reshape(n_blocks * m, -1)
    for transpose in (False, True):
        got = np.asarray(block_thomas_solve(factors, rhs, transpose=transpose))
        want = np.linalg.solve(dense.T if transpose else dense, flat)
        np.testing.assert_allclose(got.reshape(want.shape), want, rtol=1e-9, atol=1e-11)
        assert got.shape == rhs.shape


def test_cyclic_reduction_level_is_the_dense_schur_complement():
    """One level's reduced matrix equals dense elimination of the odd rows."""
    (lower, diag, upper, _), _ = make_system(7, 3, seed=8, dominance=0.5)
    dense = _dense(*map(np.asarray, (lower, diag, upper)))
    blocks = np.arange(21).reshape(7, 3)
    odd, even = blocks[1::2].ravel(), blocks[0::2].ravel()
    schur = dense[np.ix_(even, even)] - dense[np.ix_(even, odd)] @ np.linalg.solve(
        dense[np.ix_(odd, odd)], dense[np.ix_(odd, even)]
    )
    leaf = block_cyclic_reduction_factor(lower, diag, upper, cutoff=4).leaf
    rebuilt = np.zeros_like(schur)
    # Reconstruct the reduced matrix from its normalized Thomas factors.
    delta = _schur_blocks(leaf.delta_lu, leaf.delta_piv)
    n = delta.shape[0]
    for k in range(n):
        s_k = slice(3 * k, 3 * k + 3)
        rebuilt[s_k, s_k] = delta[k] + (leaf.upper[k] @ leaf.coupling[k + 1] if k < n - 1 else 0)
        if k:
            rebuilt[s_k, slice(3 * k - 3, 3 * k)] = delta[k] @ leaf.coupling[k]
        if k < n - 1:
            rebuilt[s_k, slice(3 * k + 3, 3 * k + 6)] = leaf.upper[k]
    np.testing.assert_allclose(rebuilt, schur, atol=1e-11)


@pytest.mark.gpu
@pytest.mark.parametrize("dtype,tol", [(np.complex128, 1e-10), (np.complex64, 2e-4)])
def test_cyclic_reduction_complex_and_float32_schur_lu(dtype, tol):
    rng = np.random.default_rng(9)
    nb, m = 9, 3
    z = rng.standard_normal((3, 2, nb, m, m))
    lower, diag, upper = (z[:, 0] + 1j * z[:, 1]).astype(dtype)
    diag = diag + 4 * np.eye(m, dtype=dtype)
    rhs = (rng.standard_normal((nb, m)) + 1j * rng.standard_normal((nb, m))).astype(dtype)
    dense = _dense(lower, diag, upper)
    factors = block_cyclic_reduction_factor(lower, diag, upper, cutoff=2)
    for mode, matrix in (("primal", dense), ("transpose", dense.T), ("adjoint", dense.conj().T)):
        got = block_thomas_solve(
            factors, rhs, transpose=mode == "transpose", adjoint=mode == "adjoint"
        )
        want = np.linalg.solve(matrix, rhs.reshape(-1))
        assert np.linalg.norm(np.ravel(got) - want) < tol * np.linalg.norm(want)
    (lo, d, up, b), _ = make_system(11, 4, 2, seed=10)
    mixed = block_cyclic_reduction_factor(lo, d, up, cutoff=2, factor_dtype=jnp.float32)
    assert mixed.leaf.delta_lu.dtype == jnp.float32
    assert mixed.levels[0].lower_transfer.dtype == jnp.float64
    reference = block_thomas_solve(block_thomas_factor(lo, d, up), b)
    np.testing.assert_allclose(block_thomas_solve(mixed, b), reference, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("n_blocks", [1, 2, 3, 5])
@pytest.mark.parametrize("cutoff", [1, 2])
@pytest.mark.parametrize("n_rhs", [None, 2])
def test_cyclic_reduction_low_precision_factors_keep_complex_kind(n_blocks, cutoff, n_rhs):
    rng = np.random.default_rng(n_blocks)
    m = 2
    z = rng.standard_normal((3, 2, n_blocks, m, m))
    lower, diag, upper = z[:, 0] + 1j * z[:, 1]
    diag = diag + 3 * np.array([[0.1, 1], [1, 0.1]]) * (1 + 1j)  # off-diagonal pivots
    shape = (n_blocks, m) if n_rhs is None else (n_blocks, m, n_rhs)
    rhs = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    dense = _dense(lower, diag, upper)
    flat = rhs.reshape(n_blocks * m, -1)
    factors = block_cyclic_reduction_factor(
        lower, diag, upper, cutoff=cutoff, factor_dtype=jnp.float32
    )
    assert factors.leaf.delta_lu.dtype == jnp.complex64
    for level in factors.levels:
        assert level.lower_transfer.dtype == jnp.complex128
    for mode, matrix in (("primal", dense), ("transpose", dense.T), ("adjoint", dense.conj().T)):
        got = block_thomas_solve(
            factors, rhs, transpose=mode == "transpose", adjoint=mode == "adjoint"
        )
        want = np.linalg.solve(matrix, flat)
        assert got.dtype == jnp.complex128
        err = np.linalg.norm(np.asarray(got).reshape(want.shape) - want)
        assert err < 1e-4 * np.linalg.norm(want)


def test_cyclic_reduction_scalar_complex_float32_regression():
    zero = jnp.zeros((2, 1, 1), complex)
    diag = jnp.array([1 + 2j, 3 + 4j])[:, None, None]
    factors = block_cyclic_reduction_factor(zero, diag, zero, cutoff=1, factor_dtype=jnp.float32)
    x = block_thomas_solve(factors, jnp.ones((2, 1)))
    np.testing.assert_allclose(x[:, 0], [0.2 - 0.4j, 0.12 - 0.16j], rtol=1e-6)


def test_cyclic_reduction_derivatives_and_transforms():
    (lower, diag, upper, rhs), _ = make_system(9, 3, seed=11, dominance=1.0)
    rng = np.random.default_rng(12)
    tangents = tuple(jnp.asarray(rng.standard_normal(a.shape)) for a in (lower, diag, upper, rhs))

    def solve(route, lo, d, u, b):
        return block_thomas_solve(route(lo, d, u), b)

    thomas = partial(solve, block_thomas_factor)
    reduced = jax.jit(partial(solve, partial(block_cyclic_reduction_factor, cutoff=2)))
    x, dx = jax.jvp(reduced, (lower, diag, upper, rhs), tangents)
    x_ref, dx_ref = jax.jvp(thomas, (lower, diag, upper, rhs), tangents)
    np.testing.assert_allclose(x, x_ref, atol=1e-11)
    np.testing.assert_allclose(dx, dx_ref, atol=1e-10)
    weight = jnp.asarray(rng.standard_normal(rhs.shape))
    grads = [
        jax.grad(lambda *a, r=r: jnp.vdot(weight, r(*a)), argnums=(0, 1, 2, 3))(
            lower, diag, upper, rhs
        )
        for r in (reduced, thomas)
    ]
    for a, b in zip(*grads, strict=True):
        np.testing.assert_allclose(a, b, atol=1e-10)
    factors = block_cyclic_reduction_factor(lower, diag, upper, cutoff=2)
    transpose = jax.linear_transpose(lambda b: block_thomas_solve(factors, b), rhs)
    np.testing.assert_allclose(
        transpose(weight)[0], block_thomas_solve(factors, weight, transpose=True), atol=1e-12
    )
    batch = jnp.stack([rhs, -2 * rhs])
    np.testing.assert_allclose(
        jax.vmap(lambda b: block_thomas_solve(factors, b))(batch),
        jnp.stack([x, -2 * x]),
        atol=1e-11,
    )
    with pytest.raises(ValueError, match="cutoff"):
        block_cyclic_reduction_factor(lower, diag, upper, cutoff=0)


ROUTES = ["stored", "normalized", "generated", "cyclic", "ops", "inverse"]


def factor_by(route, lower, diag, upper, factor_dtype=None):
    """Return ``(solve, factors)`` of one storage policy."""
    n_blocks = diag.shape[0]
    if route == "cyclic":
        factors = block_cyclic_reduction_factor(
            lower, diag, upper, factor_dtype=factor_dtype, cutoff=2
        )
    elif route == "generated":
        factors = block_thomas_factor_fn(
            lambda k: (lower[k], diag[k], upper[k]),
            n_blocks,
            store_offdiagonals=False,
            factor_dtype=factor_dtype,
        )
    elif route in ("ops", "inverse"):

        def couple(bands, k, x, which, transpose):
            inside = k > 0 if which == "lower" else k < n_blocks - 1
            block = bands[which == "upper"][k] * inside
            return (block.T if transpose else block) @ x

        store = "lu" if route == "ops" else "inverse"
        return direct.block_thomas_solve_ops, direct.block_thomas_factor_ops(
            diag, couple, (lower, upper), factor_dtype=factor_dtype, store=store
        )
    else:
        factors = block_thomas_factor(
            lower, diag, upper, factor_dtype=factor_dtype, normalized=route == "normalized"
        )
    return block_thomas_solve, factors


@pytest.mark.parametrize("factor_dtype,tol", [(None, 1e-13), (jnp.float32, 1e-6)])
@pytest.mark.parametrize("complex_bands", [False, True])
@pytest.mark.parametrize("route", ROUTES)
def test_solve_when_only_the_bands_or_only_the_rhs_are_complex(
    route, complex_bands, factor_dtype, tol
):
    """``A x = b`` holds in the complex numbers when one side is real, in both directions."""
    (lower, diag, upper, rhs), dense = make_system(7, 3, 2, seed=21)
    if complex_bands:
        (*others, _), other = make_system(7, 3, seed=24)
        lower, diag, upper = jax.tree.map(
            lambda a, b: a + 0.5j * b, [lower, diag, upper], others
        )
        dense = dense + 0.5j * other
    else:
        rhs = rhs + 1j * rhs[::-1]
    solve, factors = factor_by(route, lower, diag, upper, factor_dtype)
    b = np.asarray(rhs).reshape(21, 2)
    for transpose, matrix in ((False, dense), (True, dense.T)):
        x = np.asarray(solve(factors, rhs, transpose=transpose)).reshape(21, 2)
        assert np.linalg.norm(matrix @ x - b) < tol * np.linalg.norm(b)


@pytest.mark.parametrize("transpose", [False, True])
@pytest.mark.parametrize("route", ROUTES)
def test_complex_rhs_derivatives_are_those_of_its_two_real_solves(route, transpose):
    """With real factors ``x = x(Re b) + i x(Im b)``, and so do its jvp and vjp."""
    (lower, diag, upper, rhs), _ = make_system(7, 3, seed=23)
    solve, factors = factor_by(route, lower, diag, upper)
    varied, fixed = eqx.partition(factors, eqx.is_inexact_array)

    def whole(varied, b):
        return solve(eqx.combine(varied, fixed), b, transpose=transpose)

    def parts(varied, b):
        return whole(varied, b.real) + 1j * whole(varied, b.imag)

    point = (varied, rhs + 1j * rhs[::-1])
    tangent = jax.tree.map(jnp.cos, point)
    results = []
    for f in (whole, parts):
        x, dx = jax.jvp(f, point, tangent)
        results.append((x, dx, jax.vjp(f, *point)[1](jnp.sin(x))))
    jax.tree.map(partial(np.testing.assert_allclose, rtol=1e-10, atol=1e-13), *results)


def test_block_thomas_of_real_bands_and_complex_rhs():
    (lower, diag, upper, rhs), dense = make_system(5, 3, seed=22)
    rhs = rhs + 1j * rhs[::-1]
    x = np.asarray(block_thomas(lower, diag, upper, rhs)).ravel()
    np.testing.assert_allclose(dense @ x, np.asarray(rhs).ravel(), rtol=1e-12)


def test_complex_shift_on_real_bands_keeps_its_imaginary_part():
    """S6: ``shift`` promotes the factor dtype; a complex shift on real bands factors
    ``A - shift I`` itself, not ``A - Re(shift) I``."""
    rng = np.random.default_rng(6)
    n, m = 5, 3
    lower, diag, upper = (jnp.asarray(rng.normal(size=(n, m, m))) for _ in range(3))
    diag = diag + 4 * jnp.eye(m)
    rhs = jnp.asarray(rng.normal(size=(n, m)))
    dense = np.zeros((n * m, n * m))
    for k in range(n):
        dense[k * m:(k + 1) * m, k * m:(k + 1) * m] = diag[k]
        if k:
            dense[k * m:(k + 1) * m, (k - 1) * m:k * m] = lower[k]
        if k < n - 1:
            dense[k * m:(k + 1) * m, (k + 1) * m:(k + 2) * m] = upper[k]
    shift = 0.5 + 1.0j
    exact = np.linalg.solve(dense - shift * np.eye(n * m), np.asarray(rhs).ravel())
    x = block_thomas_solve(block_thomas_factor(lower, diag, upper, shift=shift), rhs)
    assert jnp.iscomplexobj(x)
    np.testing.assert_allclose(np.asarray(x).ravel(), exact, rtol=1e-12, atol=1e-12)


def test_shift_keeps_the_band_precision():
    """A float64 shift does not promote float32 bands; a complex one only adds the complex part."""
    lower = diag = upper = jnp.ones((3, 2, 2), jnp.float32) * jnp.eye(2, dtype=jnp.float32)
    for shift, dtype in ((np.float64(0.5), jnp.float32), (0.5 + 1j, jnp.complex64)):
        factors = block_thomas_factor(lower, 4 * diag, upper, shift=jnp.asarray(shift))
        assert factors.delta_lu.dtype == dtype


@pytest.mark.parametrize("complex_bands", [False, True])
def test_mixed_real_complex_checkpointed_and_truncated_values(complex_bands):
    """Checkpointed and truncated solves keep the imaginary part in both mixed directions."""
    n_blocks, m, keep = 6, 3, 2
    (lower, diag, upper, rhs), dense = make_system(n_blocks, m, 2, seed=25)
    if complex_bands:
        (*others, _), other = make_system(n_blocks, m, seed=26)
        lower, diag, upper = jax.tree.map(
            lambda a, b: a + 0.5j * b, [lower, diag, upper], others
        )
        dense = dense + 0.5j * other
    else:
        rhs = rhs + 1j * rhs[::-1]

    rhs_head = rhs.at[keep:].set(0.0)
    exact_full = np.linalg.solve(dense, np.asarray(rhs).reshape(n_blocks * m, 2))
    exact_head = np.linalg.solve(dense, np.asarray(rhs_head).reshape(n_blocks * m, 2))[
        : keep * m
    ]

    x_ckpt = block_thomas_checkpointed_fn(
        lambda k: (lower[k], diag[k], upper[k]), n_blocks, rhs
    )
    x_trunc = block_thomas_truncated(lower, diag, upper, rhs_head[:keep], keep)
    x_tfn = block_thomas_truncated_fn(
        lambda k: (lower[k], diag[k], upper[k]), n_blocks, rhs_head[:keep], keep
    )
    x_tfn_win = block_thomas_truncated_fn(
        lambda p, k: (p[0][k], p[1][k], p[2][k]),
        n_blocks,
        rhs_head[:keep],
        keep,
        params=(lower, diag, upper),
        adjoint_window=3,
    )

    assert jnp.iscomplexobj(x_ckpt)
    np.testing.assert_allclose(
        np.asarray(x_ckpt).reshape(n_blocks * m, 2), exact_full, rtol=1e-12, atol=1e-12
    )
    for sol in (x_trunc, x_tfn, x_tfn_win):
        assert jnp.iscomplexobj(sol)
        np.testing.assert_allclose(
            np.asarray(sol).reshape(keep * m, 2), exact_head, rtol=1e-12, atol=1e-12
        )


@pytest.mark.parametrize("complex_bands", [False, True])
@pytest.mark.parametrize(
    "kind",
    ["checkpointed", "truncated", "truncated_fn", "truncated_fn_window"],
)
def test_mixed_real_complex_checkpointed_and_truncated_gradients(kind, complex_bands):
    """Reverse-mode gradients match central finite differences in both mixed directions."""
    n_blocks, m, keep = 6, 3, 2
    (lower, diag, upper, rhs), _ = make_system(n_blocks, m, seed=27)
    if complex_bands:
        (*others, _), _ = make_system(n_blocks, m, seed=28)
        lower, diag, upper = jax.tree.map(
            lambda a, b: a + 0.5j * b, [lower, diag, upper], others
        )
    else:
        rhs = rhs + 1j * rhs[::-1]
    rhs_low = rhs[:keep]

    def solve(scale, rhs_scale):
        scaled_diag = diag * scale
        if kind == "checkpointed":
            return block_thomas_checkpointed_fn(
                lambda k: (lower[k], scaled_diag[k], upper[k]), n_blocks, rhs * rhs_scale
            )
        if kind == "truncated":
            return block_thomas_truncated(
                lower, scaled_diag, upper, rhs_low * rhs_scale, keep
            )
        if kind == "truncated_fn":
            return block_thomas_truncated_fn(
                lambda k: (lower[k], scaled_diag[k], upper[k]),
                n_blocks,
                rhs_low * rhs_scale,
                keep,
            )
        return block_thomas_truncated_fn(
            lambda p, k: (lower[k], diag[k] * p, upper[k]),
            n_blocks,
            rhs_low * rhs_scale,
            keep,
            params=scale,
            adjoint_window=n_blocks,
        )

    def loss(scale, rhs_scale):
        x = solve(scale, rhs_scale)
        return jnp.sum(jnp.real(x * jnp.conj(x)))

    point = (jnp.asarray(1.1), jnp.asarray(0.85))
    grad_scale, grad_rhs = jax.grad(loss, argnums=(0, 1))(*point)
    eps = 1e-6
    fd_scale = (loss(point[0] + eps, point[1]) - loss(point[0] - eps, point[1])) / (2 * eps)
    fd_rhs = (loss(point[0], point[1] + eps) - loss(point[0], point[1] - eps)) / (2 * eps)
    assert np.isclose(float(grad_scale), float(fd_scale), rtol=1e-5, atol=1e-8)
    assert np.isclose(float(grad_rhs), float(fd_rhs), rtol=1e-5, atol=1e-8)
