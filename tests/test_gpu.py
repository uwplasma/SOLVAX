"""Fast core-solver checks for the `gpu` CI job (they also pass on CPU)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from solvax import (
    block_thomas,
    gmres,
    lu_factor_banded,
    lu_solve_banded,
    pcg,
    tridiagonal_solve,
    tridiagonal_solve_checked,
)
from solvax.direct import block_tridiag_matvec

jax.config.update("jax_enable_x64", True)

pytestmark = pytest.mark.gpu


def _on_default_device(x):
    return {d.platform for d in x.devices()} == {jax.default_backend()}


def test_tridiagonal_solve_matches_dense():
    n = 64
    rng = np.random.default_rng(0)
    lower, upper = rng.standard_normal(n), rng.standard_normal(n)
    diag = 5.0 + rng.random(n)
    rhs = rng.standard_normal((n, 3))
    x = tridiagonal_solve(*map(jnp.asarray, (lower, diag, upper, rhs)))
    dense = np.diag(diag) + np.diag(lower[1:], -1) + np.diag(upper[:-1], 1)
    assert _on_default_device(x)
    assert np.allclose(np.asarray(x), np.linalg.solve(dense, rhs), atol=1e-10)


def test_block_thomas_matches_dense():
    n_blocks, m = 16, 4
    rng = np.random.default_rng(1)
    lower, upper = rng.standard_normal((2, n_blocks, m, m))
    diag = rng.standard_normal((n_blocks, m, m)) + 4.0 * m * np.eye(m)
    rhs = rng.standard_normal((n_blocks, m))
    dense = np.zeros((n_blocks * m, n_blocks * m))
    for k in range(n_blocks):
        s = slice(k * m, (k + 1) * m)
        dense[s, s] = diag[k]
        if k > 0:
            dense[s, (k - 1) * m : k * m] = lower[k]
        if k < n_blocks - 1:
            dense[s, (k + 1) * m : (k + 2) * m] = upper[k]
    x = block_thomas(*map(jnp.asarray, (lower, diag, upper, rhs)))
    assert _on_default_device(x)
    assert np.allclose(np.asarray(x).ravel(), np.linalg.solve(dense, rhs.ravel()), atol=1e-10)


def test_banded_lu_solves_pentadiagonal_system():
    n, lo, up = 48, 2, 2
    rng = np.random.default_rng(2)
    bands = rng.standard_normal((lo + up + 1, n))
    bands[up] = 20.0 + rng.random(n)
    dense = np.zeros((n, n))
    for r in range(lo + up + 1):
        for j in range(n):
            i = j + r - up
            if 0 <= i < n:
                dense[i, j] = bands[r, j]
            else:
                bands[r, j] = 0.0
    rhs = rng.standard_normal(n)
    x = lu_solve_banded(lu_factor_banded(jnp.asarray(bands), lo, up), jnp.asarray(rhs))
    assert _on_default_device(x)
    assert np.allclose(np.asarray(x), np.linalg.solve(dense, rhs), atol=1e-10)


def test_pcg_jit_solves_spd_system():
    n = 100
    rng = np.random.default_rng(3)
    q = rng.standard_normal((n, n))
    matrix = jnp.asarray(q @ q.T / n + np.eye(n))
    rhs = jnp.asarray(rng.standard_normal(n))
    solve = jax.jit(lambda b: pcg(lambda v: matrix @ v, b, rtol=1e-12, max_steps=300))
    solution = solve(rhs)
    assert bool(solution.converged)
    assert _on_default_device(solution.x)
    expected = np.linalg.solve(np.asarray(matrix), np.asarray(rhs))
    assert np.allclose(np.asarray(solution.x), expected, atol=1e-8)


def test_eager_solves_do_not_copy_to_the_host():
    """Called outside `jit` on device arrays, the solvers never wait on a device-to-host copy.

    A host read inside a call (`int`, `float`, `bool`, `np.asarray` of a device value)
    blocks until the device has finished, on every call. The guard sees such copies
    only on an accelerator: on CPU the host already holds the data, so there the test
    checks the solutions alone.
    """
    rng = np.random.default_rng(4)
    n, m = 32, 4
    bands = [jnp.asarray(rng.standard_normal((n, 8))) for _ in range(4)]
    bands[1] = bands[1] + 6.0
    blocks = [jnp.asarray(rng.standard_normal((n, m, m))) for _ in range(3)]
    blocks[1] = blocks[1] + 4.0 * m * jnp.eye(m)
    block_rhs = jnp.asarray(rng.standard_normal((n, m)))
    q = rng.standard_normal((n, n))
    matrix = jnp.asarray(q @ q.T / n + np.eye(n))
    lower, diag, upper, rhs = bands

    def tridiagonal(x):
        below = jnp.concatenate([jnp.zeros_like(x[:1]), x[:-1]])
        above = jnp.concatenate([x[1:], jnp.zeros_like(x[:1])])
        return lower * below + diag * x + upper * above

    def spd(x):
        return matrix @ x

    cases = {  # name: (solve, operator, right-hand side)
        "tridiagonal_solve auto": (lambda: tridiagonal_solve(*bands), tridiagonal, rhs),
        "tridiagonal_solve lax": (
            lambda: tridiagonal_solve(*bands, method="lax"),
            tridiagonal,
            rhs,
        ),
        "tridiagonal_solve thomas": (
            lambda: tridiagonal_solve(*bands, method="thomas"),
            tridiagonal,
            rhs,
        ),
        "tridiagonal_solve_checked thomas": (
            lambda: tridiagonal_solve_checked(*bands, method="thomas").solution,
            tridiagonal,
            rhs,
        ),
        "block_thomas": (
            lambda: block_thomas(*blocks, block_rhs),
            lambda x: block_tridiag_matvec(*blocks, x),
            block_rhs,
        ),
        "pcg": (lambda: pcg(spd, rhs[:, 0], rtol=1e-12).x, spd, rhs[:, 0]),
        "gmres": (lambda: gmres(spd, rhs[:, 0], rtol=1e-12).x, spd, rhs[:, 0]),
    }
    copied = []
    for name, (solve, operator, b) in cases.items():
        x = solve()
        assert _on_default_device(x), name
        assert np.abs(np.asarray(operator(x) - b)).max() < 1e-8, name
        try:
            with jax.transfer_guard_device_to_host("disallow"):
                solve()
        except Exception as error:  # JaxRuntimeError; its import path differs across JAX
            if "device-to-host" not in str(error):
                raise
            copied.append(name)
    assert not copied, f"device-to-host copy inside {copied}"
