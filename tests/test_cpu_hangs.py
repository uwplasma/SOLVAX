"""Programs that stop for ever on some JAX releases without ``solvax._cpu_hangs``.

Each runs in its own process with a time limit and a pool of two threads.
"""

import os
import subprocess
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import solvax

LAPACK_HANGS = (0, 10) <= jax.__version_info__[:3] < (0, 11, 1)

SETUP = """
import jax, jax.numpy as jnp, sys, time
from concurrent.futures import ThreadPoolExecutor
if len(sys.argv) == 1: import solvax
a = [(4.0 + i) * jnp.eye(32) + jnp.ones((64, 32, 32)) for i in range(8)]
b = tuple(jnp.ones((64, 32, 32)) for _ in a)
def loop(step, x): return jax.lax.fori_loop(0, 40, lambda _, x: step(x, sum(x) / 8), x)
def solves(x, p): return tuple(jnp.linalg.solve(m, y + p) for m, y in zip(a, x))
def ffts(x, p): return (*(jnp.fft.fftn(y - p) for y in x[1:]), jnp.fft.fftn(p))
"""
CALLBACK = """
one = jnp.ones((300, 300))
step = jax.jit(lambda x: jnp.tanh(x @ x / 300))
inner = jax.jit(lambda x: jax.pure_callback(lambda x: x + 1, x, x))
if jax.__version_info__ < (0, 5): inner = step  # nested callbacks hang there by themselves
def host(x):
    time.sleep(0.2)
    return inner(step(step(jnp.asarray(x))))
long = jax.jit(lambda x: jax.lax.fori_loop(0, 400, lambda _, x: step(x), x))
f = jax.jit(lambda x: {})
for call in (f.lower(one).compile(), f, f, f):
    y = long(one)
    call(y)
    for _ in range(100): y = step(y)
    jax.block_until_ready(y)
jax.effects_barrier()"""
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
    "callback": CALLBACK.format("jax.pure_callback(host, x, x)"),
    "ordered callback without arrays": CALLBACK.format("jax.debug.callback(host, x, ordered=True)"),
    "unordered callback without arrays": CALLBACK.format("jax.debug.callback(host, x)"),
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
def test_exported_batch_of_open_size_is_split() -> None:
    a = jnp.broadcast_to(4 * jnp.eye(20), (102, 20, 20))
    shape = jax.ShapeDtypeStruct(jax.export.symbolic_shape("b,20,20"), a.dtype)
    exported = jax.export.export(jax.jit(jnp.linalg.cholesky), platforms=["cpu"])(shape)
    assert "stablehlo.while" in exported.mlir_module()
    np.testing.assert_array_equal(exported.call(a), a / 2)


@pytest.mark.skipif(jax.__version_info__[:3] >= (0, 12), reason="this JAX needs no guard")
def test_every_call_waits_for_its_callback() -> None:
    ended = []

    def host(x):
        time.sleep(0.05)
        ended.append(1)
        return x

    long = jax.jit(lambda x: jax.lax.fori_loop(0, 200, lambda _, x: jnp.tanh(x @ x / 200), x))
    f = jax.jit(lambda x: jax.pure_callback(host, x, x))
    for call in (f, f, f, f.lower(jnp.ones((200, 200))).compile()):
        ended.clear()
        call(long(jnp.ones((200, 200))))
        assert ended


@pytest.mark.skipif(jax.__version_info__[:3] >= (0, 12), reason="this JAX needs no guard")
def test_guards_are_set_once_and_can_be_turned_off() -> None:
    code = """
import importlib, sys, solvax
from jax._src.interpreters import pxla
from solvax import _cpu_hangs
wait = pxla.ExecuteReplicated._handle_token_bufs
importlib.reload(_cpu_hangs)
assert pxla.ExecuteReplicated._handle_token_bufs is wait"""
    off = """
import sys, solvax
from jax._src import compiler
assert "solvax._cpu_hangs" not in sys.modules
assert compiler.compile_or_get_cached.__module__ == "jax._src.compiler" """
    env = {**os.environ, "PYTHONPATH": str(Path(solvax.__file__).parents[1])}
    subprocess.run([sys.executable, "-c", code], env=env, check=True, timeout=120)
    env["SOLVAX_DISABLE_CPU_HANG_GUARDS"] = "1"
    subprocess.run([sys.executable, "-c", off], env=env, check=True, timeout=120)


@pytest.mark.skipif(
    not (0, 11, 1) <= jax.__version_info__[:3] < (0, 12), reason="FFTs do not hang on this JAX"
)
def test_caller_keeps_the_fft_threads_with_a_warning() -> None:
    options = {"xla_cpu_multi_thread_eigen": True}
    with pytest.warns(UserWarning, match="can stop FFTs for ever"):
        jax.jit(lambda x: x + 1, compiler_options=options)(1.0)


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
