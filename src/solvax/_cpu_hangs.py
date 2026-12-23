"""Work around three ways in which JAX releases before 0.12 can stop for ever on the CPU.

Two are in XLA's thread pool: work on a pool thread splits itself over the same
pool and waits, and when every thread does so at once, none is left to run the
parts. In the third, programs queued behind a host callback take every slot for
unfinished programs, and the JAX work inside the callback needs one.

Each guard acts only on the releases that have the defect and only on the CPU.
It covers every program traced after ``import solvax`` in this process, including
those that do not call SOLVAX. A program traced before keeps its LAPACK calls, and so
does one exported without SOLVAX or with open matrix sizes.
"""

import math
import os
import warnings

import jax
from jax import lax
from jax._src import compiler
from jax._src.interpreters import mlir, pxla
from jax._src.lax import linalg

_SPLIT = 200_000  # flops from which jaxlib splits a batch over the pool (GetLapackBatchChunkSize)
_FACTORIZATIONS = (
    "cholesky eig eigh geqp3 geqrf hessenberg householder_product lu ormqr schur svd tridiagonal"
)


def _flops(name: str, shapes: list[tuple[int, ...]], dtype) -> int:
    """Upper bound of jaxlib's own flop estimate for one matrix of the batch."""
    if name == "triangular_solve":
        flops = shapes[0][-1] * math.prod(shapes[1])
    elif name == "tridiagonal_solve":
        flops = 5 * math.prod(shapes[-1])
    else:
        largest = max(math.prod(s) * max(s) for s in shapes if len(s) == 2)
        flops = largest * (1 if name in ("lu", "cholesky") else 10)
    return max(1, flops * (3 if dtype.kind == "c" else 1))


def _in_small_batches(prim, rule):
    """Lower a batched LAPACK call as calls on batches too small to be split.

    Up to 32 calls are written out, so that the pool can run them side by side;
    more would slow compilation down and become a loop.
    """

    def lower(ctx, *args, **params):
        shapes = [a.shape for a in ctx.avals_in]
        batch = shapes[0][: -1 if prim.name == "tridiagonal_solve" else -2]
        core = [shape[len(batch) :] for shape in shapes]
        if not batch or not all(isinstance(n, int) for shape in core for n in shape):
            return rule(ctx, *args, **params)
        size = math.prod(batch)
        known = isinstance(size, int)  # jax.export can leave the batch size open
        limit = max(1, (_SPLIT - 1) // _flops(prim.name, core, ctx.avals_in[0].dtype))
        if known and size <= limit:
            return rule(ctx, *args, **params)

        def split(*xs, **params):
            xs = [x.reshape(size, *shape) for x, shape in zip(xs, core, strict=True)]
            if not known:
                out = lax.map(lambda x: prim.bind(*x, **params), xs)
            elif size > 32 * limit:
                out = lax.map(lambda x: prim.bind(*x, **params), xs, batch_size=limit)
            else:
                parts = [
                    prim.bind(*(x[i : i + limit] for x in xs), **params)
                    for i in range(0, size, limit)
                ]
                out = jax.tree.map(lambda *y: lax.concatenate(y, 0), *parts)
            return jax.tree.map(lambda y: y.reshape(*batch, *y.shape[1:]), out)

        return mlir.lower_fun(split, prim.multiple_results)(ctx, *args, **params)

    return lower


def _guard_lapack() -> None:
    """JAX 0.10.0 to 0.11.0: batched LAPACK calls that are ready together."""
    names = ("triangular_solve", "tridiagonal_solve", *_FACTORIZATIONS.split())
    prims = [getattr(linalg, f"{name}_p") for name in names]
    rules = [mlir._platform_specific_lowerings["cpu"][prim].rule for prim in prims]
    for prim, rule in zip(prims, rules, strict=True):
        mlir.register_lowering(prim, _in_small_batches(prim, rule), platform="cpu")


def _guard_fft() -> None:
    """JAX 0.11.1 and 0.11.2: FFTs that are ready together; run each on one thread.

    The option reaches every CPU program. The matrix products and convolutions measured
    took as long as without it. A caller who sets the option keeps that choice.
    """
    flag = "xla_cpu_multi_thread_eigen"
    named = flag in os.environ.get("XLA_FLAGS", "")
    compile_or_get_cached = compiler.compile_or_get_cached

    def guarded(backend, computation, devices, compile_options, *args, **kwargs):
        if backend.platform == "cpu":
            chosen = dict(compile_options.env_option_overrides).get(flag)
            if chosen is None and not named:
                compile_options.env_option_overrides = [
                    (flag, False),
                    *compile_options.env_option_overrides,
                ]
            elif str(chosen).lower() == "true":
                warnings.warn(f"{flag}=True can stop FFTs for ever on this JAX", stacklevel=2)
        return compile_or_get_cached(
            backend, computation, devices, compile_options, *args, **kwargs
        )

    compiler.compile_or_get_cached = guarded  # type: ignore[assignment]


def _guard_callbacks() -> None:
    """JAX before 0.12: wait for a program with a host callback, so that none queues behind it.

    The token of an execution is ready when the program and its callbacks have ended, also
    if it returns no arrays. Tokens of other programs are not waited for. jax.pure_callback
    declares no effect, and JAX then repeats a call without coming here; marking the
    program as one with an effect prevents that.
    """
    handle = pxla.ExecuteReplicated._handle_token_bufs

    def guarded(self, token_bufs, sharded_token):
        handle(self, token_bufs, sharded_token)
        if self.has_host_callbacks and self.backend.platform == "cpu":
            self.has_unordered_effects = True
            sharded_token.block_until_ready()

    pxla.ExecuteReplicated._handle_token_bufs = guarded  # type: ignore[method-assign]


if pxla.ExecuteReplicated._handle_token_bufs.__module__ != __name__:  # not yet guarded
    if (0, 10) <= jax.__version_info__[:3] < (0, 11, 1):
        _guard_lapack()
    if jax.__version_info__[:3] >= (0, 11, 1):
        _guard_fft()
    _guard_callbacks()
