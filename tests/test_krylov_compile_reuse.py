"""Fresh closures with the same code and shapes share one compiled solve."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from solvax import _reuse, adaptive_continuation, gcrot, gmres, pseudo_arclength_corrector

jax.config.update("jax_enable_x64", True)


def _problem(seed, n=40):
    key = jax.random.PRNGKey(seed)
    a = jnp.eye(n) * 4 + 0.3 * jax.random.normal(key, (n, n)) / n**0.5
    return a, jnp.ones(n)


def _compiles(solver, n_solves, **kw):
    count = []
    with jax.log_compiles(), _capture(count):
        for i in range(n_solves):
            a, b = _problem(i)
            d = 1.0 / jnp.diag(a)
            sol = solver(lambda v, a=a: a @ v, b, precond=lambda v, d=d: d * v, rtol=1e-10, **kw)
            assert jnp.linalg.norm(a @ sol.x - b) < 1e-8
    return len(count)


class _capture:
    def __init__(self, sink):
        self.sink = sink

    def __enter__(self):
        import logging

        sink = self.sink

        class H(logging.Handler):
            def emit(self, record):
                msg = record.getMessage()
                if "Compiling" in msg and "_impl" in msg:
                    sink.append(msg)

        self.h, self.log = H(), logging.getLogger("jax")
        self.old = self.log.level
        self.log.setLevel(logging.DEBUG)
        self.log.addHandler(self.h)

    def __exit__(self, *exc):
        self.log.removeHandler(self.h)
        self.log.setLevel(self.old)


@pytest.mark.parametrize("solver", [gmres, gcrot])
def test_new_closures_compile_once(solver):
    assert _compiles(solver, 4) == 1



@pytest.mark.parametrize("scalar", [float, jnp.asarray])
def test_new_captured_scalar(scalar):
    """The answer follows the scalar. Only a JAX array keeps the compiled program."""
    count = []
    with jax.log_compiles(), _capture(count):
        for value in (2.0, 4.0, 5.0):
            s = scalar(value)
            assert jnp.allclose(gmres(lambda v, s=s: s * v, jnp.ones(3), rtol=1e-12).x, 1 / value)
    assert len(count) <= (3 if scalar is float else 1)


def test_operator_with_its_own_derivative_compiles_once():
    @jax.custom_vjp
    def scaled(s, v):
        return s * v

    scaled.defvjp(lambda s, v: (s * v, (s, v)), lambda r, g: (jnp.vdot(g, r[1]), r[0] * g))
    count = []
    with jax.log_compiles(), _capture(count):
        for value in (2.0, 4.0, 5.0):
            s = jnp.asarray(value)
            x = gmres(lambda v, s=s: scaled(s, v), jnp.ones(3), rtol=1e-12).x
            assert jnp.allclose(x, 1 / value)
    assert len(count) <= 1


def test_key_follows_the_program_and_its_settings():
    def key(power, partitionable):
        with jax.threefry_partitionable(partitionable):
            program = jax.make_jaxpr(lambda x: jax.lax.while_loop(
                lambda c: c[0] < 3, lambda c: (c[0] + 1, c[1] ** power), (0, x)))(jnp.ones(3))
        return _reuse._key(program.jaxpr, {})

    assert key(2, True) == key(2, True) and hash(key(2, True)) == hash(key(2, True))
    assert len({key(2, True), key(3, True), key(2, False)}) == 3


@pytest.mark.parametrize("impl", ["threefry2x32", "rbg"])
def test_jitted_operator_with_a_typed_random_key(impl):
    """The key is a constant of the inner program: another key is another operator."""
    b = jnp.ones(3)

    def solve(seed):
        key = jax.random.key(seed, impl=impl)
        matvec = jax.jit(lambda v: (2 + jax.random.uniform(key)) * v)
        expected = 1 / (2 + jax.random.uniform(key))
        assert jnp.allclose(gmres(matvec, b, rtol=1e-12).x, expected)
        # Under an outer jit with nothing traced, the key is still read as numbers.
        assert jnp.allclose(jax.jit(lambda: gmres(matvec, b, rtol=1e-12).x)(), expected)
        return expected

    assert solve(0) != solve(1)


def test_host_function_is_told_apart_by_identity():
    """One host function compiles once and is read as it is now; another one is another operator."""
    scale = [2.0]

    def host(v):
        return scale[0] * np.asarray(v)

    def solve(function):
        def matvec(v):
            return jax.pure_callback(function, v, v)
        return gmres(matvec, jnp.ones(3), rtol=1e-12).x

    count = []
    with jax.log_compiles(), _capture(count):
        for scale[0] in (2.0, 4.0, 5.0):
            assert jnp.allclose(solve(host), 1 / scale[0])
    assert len(count) == 1
    assert jnp.allclose(solve(lambda v: 8 * np.asarray(v)), 1 / 8)


def test_operator_parameter_named_like_a_derivative_rule_is_kept():
    """``bwd`` is ignored in JAX's own derivative wrappers only; here it changes the operator."""
    from jax.extend.core import Primitive
    from jax.interpreters import mlir

    def scale(v, *, bwd):
        return v * (4.0 if bwd else 2.0)

    op = Primitive("directed_scale")
    op.def_impl(scale)
    op.def_abstract_eval(lambda v, *, bwd: v)
    mlir.register_lowering(op, mlir.lower_fun(scale, multiple_results=False))
    for flag in (False, True, False):
        x = gmres(lambda v, flag=flag: op.bind(v, bwd=flag), jnp.ones(4), rtol=1e-12).x
        assert jnp.allclose(x, 0.25 if flag else 0.5)


def test_cache_of_programs_is_bounded(monkeypatch):
    monkeypatch.setattr(_reuse, "_LIMIT", 2)
    monkeypatch.setattr(_reuse, "_PROGRAMS", {})
    for n in (2, 3, 4, 2):
        assert jnp.allclose(gmres(lambda v: 2 * v, jnp.ones(n)).x, 0.5)
    assert len(_reuse._PROGRAMS) == 2


def test_arguments_follow_the_signature():
    with pytest.raises(TypeError):
        gmres(lambda v: v, jnp.ones(3), jnp.zeros(3))
    with pytest.raises(TypeError):
        gmres(lambda v: v, jnp.ones(3), b=jnp.zeros(3))


def test_gradient_through_captured_array():
    a, b = _problem(0)

    def loss(scale):
        return jnp.sum(gmres(lambda v: scale * (a @ v), b, rtol=1e-12, fixed_work=True).x)

    expected = -jnp.sum(jnp.linalg.solve(a, b)) / 2.0**2 * 1.0
    assert jnp.allclose(jax.grad(loss)(2.0), expected, rtol=1e-6)


def _replaced(where):
    """A matvec ``s v`` with ``s = 2``, and a call that replaces the array holding ``s`` by 4."""
    class Operator:
        scale = jnp.asarray(2.0)

        def apply(self, v):
            return self.scale * v

    operator = Operator()
    space = {"scale": jnp.asarray(2.0)}
    if where == "module global":
        exec("def matvec(v): return scale * v", space)
        return space["matvec"], lambda: space.update(scale=jnp.asarray(4.0))
    bound = operator.apply
    matvec = {"attribute": lambda v: operator.scale * v, "bound method": bound,
              "bound method in a closure": lambda v: bound(v)}[where]
    return matvec, lambda: setattr(operator, "scale", jnp.asarray(4.0))


_ONE, _ZERO = jnp.ones(2), jnp.asarray(0.0)
_SOLVES = {
    "gmres": lambda f: gmres(f, _ONE, rtol=1e-12).x,
    "gcrot": lambda f: gcrot(f, _ONE, rtol=1e-12).x,
}


@pytest.mark.parametrize(
    "where", ["module global", "attribute", "bound method", "bound method in a closure"])
@pytest.mark.parametrize("name", _SOLVES)
def test_replaced_array_is_read_again(name, where):
    matvec, replace = _replaced(where)
    assert jnp.allclose(_SOLVES[name](matvec), 1 / 2, atol=1e-10)
    replace()
    assert jnp.allclose(_SOLVES[name](matvec), 1 / 4, atol=1e-10)


def test_replaced_array_is_read_again_by_continuation_solves():
    """The residual ``s x - 1`` has the root ``1 / s``."""
    operator = type("Operator", (), {"scale": 2.0})()

    def residual(x, alpha=None):
        sign = 1.0 if operator.scale > 0 else -1.0  # Python control flow on a Python float
        return sign * (operator.scale * x - 1.0)

    def roots():
        zero = jnp.zeros(2)
        branch = pseudo_arclength_corrector(
            residual, (zero, _ZERO), tangent=(zero, _ZERO + 1), predictor=(zero, _ZERO))
        return adaptive_continuation(residual, zero).x, branch.x[0]

    assert all(jnp.allclose(x, 1 / 2, atol=1e-6) for x in roots())
    operator.scale = 4.0
    assert all(jnp.allclose(x, 1 / 4, atol=1e-6) for x in roots())
