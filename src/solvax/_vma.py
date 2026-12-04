"""Loop carries typed for ``shard_map``'s varying-manual-axes check.

Inside ``shard_map`` with ``check_vma=True`` JAX tracks, per value, the mesh
axes it varies over. A loop carry must keep one type across iterations, so a
carry started from a constant (``jnp.zeros`` Krylov basis, ``int32(0)`` step
count) but updated from shard-varying data fails to type-check; a counter
whose trip count follows a shard-varying predicate is typed replicated even
though it differs between devices, and then fails ``custom_linear_solve``'s
check when it comes back as auxiliary data. The loops below cast each initial
carry leaf to vary over the axes its update or the loop predicate vary over,
found by tracing the body to a fixed point. Outside ``shard_map``, with the
check off, or on JAX without the check, they are the ``jax.lax`` loops.
"""

from __future__ import annotations

import contextlib
import contextvars
from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

try:  # Read only to skip the extra traces when the check is off.
    from jax._src.config import _check_vma as _CHECK_VMA
except ImportError:  # JAX 0.4: no varying-axis types.
    _CHECK_VMA = None  # type: ignore[assignment]


# Set while a body is traced only for its output types. Loops nested in it then
# skip their own probes and vary every leaf, which keeps tracing linear in depth.
_probing = contextvars.ContextVar("solvax_vma_probing", default=False)


@contextlib.contextmanager
def _probe():
    token = _probing.set(True)
    try:
        yield
    finally:
        _probing.reset(token)


def _out_axes(fun: Any, *args: Any) -> list:
    with _probe():
        return [_axes(aval) for aval in jax.make_jaxpr(fun)(*args).out_avals]


def _axes(aval: Any) -> frozenset:
    mat = getattr(aval, "mat", None)  # JAX >= 0.10 keeps the axes on ``aval.mat``.
    return frozenset(mat.varying if mat is not None else getattr(aval, "vma", ()))


def _cast(leaf: Any, axes: frozenset) -> Any:
    if not axes:
        return leaf
    if hasattr(lax, "pcast"):
        return lax.pcast(jnp.asarray(leaf), tuple(axes), to="varying")
    return lax.pvary(jnp.asarray(leaf), tuple(axes))  # type: ignore[attr-defined]  # JAX 0.6-0.8


def _manual_axes() -> frozenset:
    """Manual mesh axes in scope when the varying-axis check is on, else none."""
    get_mesh = getattr(jax.sharding, "get_abstract_mesh", None)
    if _CHECK_VMA is None or not _CHECK_VMA.value or get_mesh is None:
        return frozenset()
    return frozenset(getattr(get_mesh(), "manual_axes", ()))


def _axes_of(tree: Any) -> list:
    return [_axes(jax.typeof(leaf)) for leaf in jax.tree.leaves(tree)]


def _cast_tree(tree: Any, needs: list) -> Any:
    leaves, treedef = jax.tree.flatten(tree)
    pairs = zip(leaves, needs, strict=True)
    return jax.tree.unflatten(treedef, [_cast(x, need - _axes(jax.typeof(x))) for x, need in pairs])


def _lift(fun: Any, needs: list) -> Any:
    """``fun`` with its outputs cast to ``needs``."""
    return lambda *args: _cast_tree(fun(*args), needs)


def _carry_axes(cond: Any, body: Any, init: Any) -> list | None:
    """Axes each carry leaf must vary over, or ``None`` outside a checked ``shard_map``.

    A leaf varies over the axes of its initial value, of its update, and of the
    loop predicate (the trip count then differs between devices). A body that
    does not trace with the uncast carry gets every leaf on every manual axis.
    """
    every = _manual_axes()
    if not every:
        return None
    leaves = jax.tree.leaves(init)
    if _probing.get():
        return [every] * len(leaves)
    axes = [_axes(jax.typeof(leaf)) for leaf in leaves]
    carry = init
    while True:
        try:
            predicate = frozenset() if cond is None else _out_axes(cond, carry)[0]
            outputs = _out_axes(body, carry)
        except (TypeError, ValueError):
            return [every] * len(leaves)
        needed = [have | out | predicate for have, out in zip(axes, outputs, strict=True)]
        if needed == axes:
            return axes
        axes = needed
        carry = _cast_tree(init, axes)


def like_image(matvec: Any, b: Any) -> Any:
    """``b`` cast to the axes of ``matvec(b)``, as ``custom_linear_solve`` needs.

    A right-hand side that does not vary while the operator does would
    otherwise give ``matvec`` a different input and output type, which its
    transpose rejects.
    """
    if not _manual_axes():
        return b
    if _probing.get():
        return _cast_tree(b, [_manual_axes()] * len(jax.tree.leaves(b)))
    image = _out_axes(matvec, b)
    return _cast_tree(b, [have | out for have, out in zip(_axes_of(b), image, strict=True)])


def cond(pred: Any, true_fun: Any, false_fun: Any, operand: Any) -> Any:
    """:func:`jax.lax.cond` with both branches cast to their common axes and the predicate's."""
    every = _manual_axes()
    if not every:
        return lax.cond(pred, true_fun, false_fun, operand)
    if _probing.get():
        needs = [every] * len(_out_axes(true_fun, operand))
    else:
        extra = _axes(jax.typeof(pred))
        branches = zip(_out_axes(true_fun, operand), _out_axes(false_fun, operand), strict=True)
        needs = [a | b | extra for a, b in branches]
    return lax.cond(pred, _lift(true_fun, needs), _lift(false_fun, needs), operand)


def while_loop(cond_fun: Any, body_fun: Any, init_val: Any) -> Any:
    """:func:`jax.lax.while_loop` with one varying-axis type per carry leaf."""
    needs = _carry_axes(cond_fun, body_fun, init_val)
    if needs is None:
        return lax.while_loop(cond_fun, body_fun, init_val)
    return lax.while_loop(cond_fun, _lift(body_fun, needs), _cast_tree(init_val, needs))


def scan(f: Any, init: Any, xs: Any = None, length: int | None = None) -> Any:
    """:func:`jax.lax.scan` with one varying-axis type per carry leaf."""
    first = None if xs is None else jax.tree.map(lambda leaf: leaf[0], xs)
    needs = _carry_axes(None, lambda carry: f(carry, first)[0], init)
    if needs is None:
        return lax.scan(f, init, xs, length)

    def step(carry, x):
        carry, y = f(carry, x)
        return _cast_tree(carry, needs), y

    return lax.scan(step, _cast_tree(init, needs), xs, length)


def fori_loop(lower: int, upper: int, body_fun: Any, init_val: Any) -> Any:
    """:func:`jax.lax.fori_loop` with one varying-axis type per carry leaf."""
    start = jnp.asarray(lower, jnp.int32)
    needs = _carry_axes(None, lambda carry: body_fun(start, carry), init_val)
    if needs is None:
        return lax.fori_loop(lower, upper, body_fun, init_val)
    return lax.fori_loop(lower, upper, _lift(body_fun, needs), _cast_tree(init_val, needs))
