"""Programs that stop for ever on some JAX releases without ``solvax._cpu_hangs``.

Each runs in its own process with a time limit and a pool of two threads.
"""

import os
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import solvax

LAPACK_HANGS = (0, 10) <= jax.__version_info__[:3] < (0, 11, 1)

SETUP = """
import jax, jax.numpy as jnp, sys
from concurrent.futures import ThreadPoolExecutor
if len(sys.argv) == 1: import solvax
a = [(4.0 + i) * jnp.eye(32) + jnp.ones((64, 32, 32)) for i in range(8)]
b = tuple(jnp.ones((64, 32, 32)) for _ in a)
def loop(step, x): return jax.lax.fori_loop(0, 40, lambda _, x: step(x, sum(x) / 8), x)
def solves(x, p): return tuple(jnp.linalg.solve(m, y + p) for m, y in zip(a, x))
def ffts(x, p): return (*(jnp.fft.fftn(y - p) for y in x[1:]), jnp.fft.fftn(p))
"""
PROGRAMS = {
    "solves": "jax.block_until_ready(jax.jit(lambda x: loop(solves, x))(b))",
    "gradient": """
def f(x):
    return sum(y.sum() for y in jax.lax.scan(lambda x, _: (solves(x, sum(x) / 8), None), x,
                                             length=40)[0])
jax.block_until_ready(jax.jit(jax.grad(f))(b))""",
    "programs at once": """
f = jax.jit(lambda x: loop(solves, x))
with ThreadPoolExecutor(8) as pool:
    list(pool.map(lambda _: jax.block_until_ready(f(b)), range(8)))""",
    "ffts": """
x = tuple(jnp.ones((64, 64, 64), jnp.complex64) * i for i in range(8))
jax.block_until_ready(jax.jit(lambda x: loop(ffts, x))(x))""",
    "callback": """
one = jnp.ones((300, 300))
step = jax.jit(lambda x: jnp.tanh(x @ x / 300))
unfinished = jax.jit(lambda x: jax.lax.fori_loop(0, 400, lambda _, x: step(x), x))(one)
y = jax.jit(lambda x: jax.pure_callback(lambda x: step(step(jnp.asarray(x))), x, x))(unfinished)
for _ in range(100): y = step(y)
jax.block_until_ready(y)""",
}


@pytest.mark.parametrize("program", PROGRAMS)
def test_program_finishes_on_a_small_thread_pool(program) -> None:
    # CI turns the threads of the FFTs off through XLA_FLAGS, which would hide that hang.
    env = {
        **{name: value for name, value in os.environ.items() if name != "XLA_FLAGS"},
        "JAX_PLATFORMS": "cpu",
        "PJRT_NPROC": "2",
        "PYTHONPATH": str(Path(solvax.__file__).parents[1]),
    }
    code = SETUP + PROGRAMS[program]
    subprocess.run([sys.executable, "-c", code], env=env, check=True, timeout=120)


@pytest.mark.skipif(not LAPACK_HANGS, reason="this JAX lowers batched LAPACK calls itself")
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.complex64])
def test_guarded_batches_equal_single_matrices(dtype) -> None:
    key = jax.random.key(0)
    a = jax.random.normal(key, (3, 37, 20, 20), dtype) + 9 * jnp.eye(20, dtype=dtype)
    b = a[..., :5]
    band = jnp.ones((700, 64), dtype)
    lower, upper = band.at[:, 0].set(0), band.at[:, -1].set(0)
    calls = {
        "solve": (jnp.linalg.solve, a, b),
        "cholesky": (jnp.linalg.cholesky, a @ a.mT.conj()),
        "qr": (jnp.linalg.qr, a),
        "eigh": (jnp.linalg.eigh, a + a.mT.conj()),
        "eigvals": (jnp.linalg.eigvals, a),
        "svd": (jnp.linalg.svd, a),
        "tridiagonal": (jax.lax.linalg.tridiagonal_solve, lower, 4 * band, upper, band[..., None]),
    }
    for name, (fn, *args) in calls.items():
        nbatch = 1 if name == "tridiagonal" else 2
        batched = jax.tree.leaves(jax.jit(fn)(*args))
        for index in np.ndindex(args[0].shape[:nbatch]):
            if sum(index) % 13:
                continue
            single = jax.tree.leaves(jax.jit(fn)(*(x[index] for x in args)))
            for got, want in zip(batched, single, strict=True):
                np.testing.assert_array_equal(got[index], want, err_msg=name)
