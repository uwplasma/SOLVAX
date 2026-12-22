"""Compile an eager solve once per program, not once per operator closure.

``gmres`` and ``gcrot`` take Python callables. Called eagerly, a fresh closure
would compile the whole solve again even when only its arrays changed. Here the
solve is traced on every call, every array it reads becomes an argument, and the
executable is reused when the traced program is the same. The trace reads the
callables as they are now, wherever their arrays live: closure, object
attribute or module global. A Python or NumPy scalar is written into the
program, so a new value compiles again; pass a JAX array to avoid that.
"""

from __future__ import annotations

import functools
import inspect

import jax
import numpy as np
from jax.extend.core import ClosedJaxpr, Jaxpr, Literal, primitives


class _Same:
    """Key part compared by identity. It holds the object, so its id stays unique."""

    def __init__(self, value):
        self.value = value

    def __eq__(self, other):
        return isinstance(other, _Same) and other.value is self.value

    def __hash__(self):
        return id(self.value)


# The rules in these parameters serve differentiation; a cached program only runs forward.
_RULES = {"jvp_jaxpr_fun", "jvp_jaxpr_thunk", "fwd_jaxpr_thunk", "bwd", "out_trees"}
_WRAPPERS = [getattr(primitives, name) for name in (
    "custom_jvp_call_p", "custom_vjp_call_p", "custom_vjp_call_jaxpr_p",  # the last one: older JAX
) if hasattr(primitives, name)]
_MISSING = object()  # a slot that JAX declares but leaves unset


def _params(e, names):
    """Parameters of an equation; only JAX's own derivative wrappers carry rules to leave out."""
    params = e.params
    if any(e.primitive is wrapper for wrapper in _WRAPPERS):
        params = {k: v for k, v in params.items() if k not in _RULES}
    return _key(params, names)


def _context(ctx):
    """Settings an equation was traced under: mesh, metadata, random-number mode."""
    fields = getattr(type(ctx), "__slots__", None) or vars(ctx)
    return tuple(_key(getattr(ctx, f, _MISSING), {}) for f in fields if not f.startswith("_"))


def _numbers(value):
    """The array as NumPy; a typed random key as the integers it holds."""
    if jax.dtypes.issubdtype(getattr(value, "dtype", None), jax.dtypes.prng_key):
        with jax.ensure_compile_time_eval():
            value = jax.random.key_data(value)
    return np.asarray(value)


def _key(value, names):
    """Hashable form of a program (or a parameter in it) that names variables by order."""
    if isinstance(value, (ClosedJaxpr, Jaxpr)):
        def atoms(variables):
            return tuple(
                (_key(_numbers(v.val), names), v.aval) if isinstance(v, Literal)
                else (names.setdefault(v, len(names)), v.aval)
                for v in variables
            )

        program = getattr(value, "jaxpr", value)
        return (
            _key(tuple(getattr(value, "consts", ())), names),
            atoms(program.constvars),
            atoms(program.invars),
            tuple(
                (e.primitive, atoms(e.invars), atoms(e.outvars), _params(e, names),
                 _context(e.ctx))
                for e in program.eqns
            ),
            atoms(program.outvars),
        )
    if isinstance(value, dict):
        return tuple((k, _key(v, names)) for k, v in sorted(value.items()))
    if isinstance(value, (tuple, list)):
        return type(value), tuple(_key(v, names) for v in value)
    if isinstance(value, (np.ndarray, np.generic, jax.Array, float, complex)):
        array = _numbers(value)
        return type(value), getattr(value, "dtype", array.dtype), array.shape, array.tobytes()
    if hasattr(value, "callback_func"):  # pure_callback, io_callback: a new wrapper in each trace
        return type(value), _Same(value.callback_func), value.in_tree
    if callable(value) and not isinstance(value, type):
        return _Same(value)
    try:
        hash(value)
    except TypeError:
        return _Same(value)
    return type(value), value


_PROGRAMS: dict = {}  # least recently used first
_LIMIT = 128


def reuse_compile(impl, fn_names=(), static_argnames=()):
    """``impl`` compiled once per distinct program. The names are its callables and its options;
    any other argument that is callable counts as one."""
    signature = inspect.signature(impl)

    @functools.wraps(impl)
    def call(*positional, **kw):
        kw = signature.bind(*positional, **kw).arguments
        static = {*fn_names, *static_argnames, *(k for k, v in kw.items() if callable(v))}
        fixed = {k: kw.pop(k) for k in static if k in kw}
        leaves, tree = jax.tree.flatten(kw)

        def solve(*leaves):
            return impl(**fixed, **jax.tree.unflatten(tree, leaves))

        if any(isinstance(x, jax.core.Tracer) for x in leaves):
            return solve(*leaves)
        program, shape = jax.make_jaxpr(solve, return_shape=True)(*leaves)
        if any(isinstance(x, jax.core.Tracer) for x in program.consts):
            return solve(*leaves)
        # Without the arrays it was traced with, which are passed on each call.
        bare = program.jaxpr.replace(constvars=program.jaxpr.constvars)
        key = _key(bare, {})
        run = _PROGRAMS.pop(key, None) or jax.jit(
            functools.update_wrapper(functools.partial(jax.core.eval_jaxpr, bare), impl))
        _PROGRAMS[key] = run
        if len(_PROGRAMS) > _LIMIT:
            del _PROGRAMS[next(iter(_PROGRAMS))]
        results = run(program.consts, *leaves)
        return jax.tree.unflatten(jax.tree.structure(shape), results)

    return call
