"""Tests for solvax.native host-side sparse-direct bridges."""

import os
import sys
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from solvax import SpluFactorization, splu_solve
from solvax import native as native_module

jax.config.update("jax_enable_x64", True)

scipy_sparse = pytest.importorskip("scipy.sparse")

# A worker interpreter holding python-mumps, for environments whose NumPy the wheels do not match.
MUMPS_PYTHON = os.environ.get("SOLVAX_MUMPS_PYTHON")


@pytest.fixture(autouse=True)
def _no_worker_interpreter(monkeypatch):
    monkeypatch.delenv("SOLVAX_MUMPS_PYTHON", raising=False)


def make_sparse_system(n=80, density=0.05, seed=0):
    rng = np.random.default_rng(seed)
    a = scipy_sparse.random(
        n, n, density=density, random_state=rng, format="csr"
    ) + 10.0 * scipy_sparse.eye(n, format="csr")
    b = rng.standard_normal(n)
    return a.tocsr(), jnp.asarray(b)


def test_splu_solve_matches_dense():
    a, b = make_sparse_system()
    x = splu_solve(a, b)
    assert isinstance(x, jax.Array)
    x_dense = np.linalg.solve(a.toarray(), np.asarray(b))
    assert np.allclose(np.asarray(x), x_dense, atol=1e-10)


def test_splu_solve_accepts_csc_and_multiple_rhs():
    a, _ = make_sparse_system(seed=1)
    rng = np.random.default_rng(2)
    rhs = jnp.asarray(rng.standard_normal((a.shape[0], 3)))
    x = splu_solve(a.tocsc(), rhs)
    assert np.allclose(a.toarray() @ np.asarray(x), np.asarray(rhs), atol=1e-10)


def test_factorization_reuse_identical():
    a, b = make_sparse_system(seed=3)
    lu = SpluFactorization(a)
    x_once = splu_solve(a, b)
    x1 = lu.solve(b)
    x2 = lu.solve(b)
    assert np.array_equal(np.asarray(x1), np.asarray(x2))
    assert np.array_equal(np.asarray(x1), np.asarray(x_once))
    # A second right-hand side reuses the same factors.
    x3 = lu.solve(2.0 * b)
    assert np.allclose(np.asarray(x3), 2.0 * np.asarray(x1), atol=1e-10)
    xh = lu.solve(b, trans="H")
    assert np.allclose(a.toarray().conj().T @ np.asarray(xh), np.asarray(b), atol=1e-10)
    with pytest.raises(ValueError, match="trans"):
        lu.solve(b, trans="bad")


def test_splu_solve_raises_under_jit():
    a, b = make_sparse_system(seed=4)

    with pytest.raises(RuntimeError, match="must not be called under jit"):
        jax.jit(lambda v: splu_solve(a, v))(b)

    lu = SpluFactorization(a)
    with pytest.raises(RuntimeError, match="must not be called under jit"):
        jax.jit(lambda v: lu.solve(v))(b)


def test_rejects_dense_input():
    _, b = make_sparse_system(seed=5)
    with pytest.raises(TypeError, match=r"scipy sparse.*csc_matrix"):
        splu_solve(np.eye(b.shape[0]), b)


class FakeMumpsContext:
    """Small PyMUMPS protocol fake; numerical solves still use the supplied matrix."""

    instances = []
    symbolic_mb = 4
    effective_mb = 3
    fail_solve = False

    def __init__(self, *, par, sym, comm):
        assert (par, sym) == (1, 0)
        self.calls = []
        self.icntl = {}
        self.destroyed = False
        self.__class__.instances.append(self)

    def set_silent(self):
        self.calls.append(("silent",))

    def set_centralized_sparse(self, matrix):
        self.matrix = matrix.toarray()
        self.calls.append(("matrix",))

    def run(self, *, job):
        self.calls.append(("run", job))
        if job == 3:
            if self.fail_solve:
                raise RuntimeError("native solve failed")
            operator = self.matrix if self.icntl[9] == 1 else self.matrix.T
            self.rhs[...] = np.linalg.solve(operator, self.rhs)

    def get_infog(self, index):
        return {16: self.symbolic_mb, 21: self.effective_mb, 26: self.symbolic_mb // 2}[index]

    def set_icntl(self, index, value):
        self.icntl[index] = value
        self.calls.append(("icntl", index, value))

    def set_rhs(self, rhs):
        self.rhs = rhs
        self.calls.append(("rhs",))

    def destroy(self):
        self.destroyed = True
        self.calls.append(("destroy",))


@pytest.fixture
def fake_mumps(monkeypatch):
    FakeMumpsContext.instances = []
    FakeMumpsContext.symbolic_mb = 4
    FakeMumpsContext.effective_mb = 3
    FakeMumpsContext.fail_solve = False
    monkeypatch.setattr(
        native_module, "_import_mumps", lambda dtype: (FakeMumpsContext, "COMM_SELF")
    )
    return FakeMumpsContext


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
@pytest.mark.parametrize("trans", ["N", "T", "H"])
def test_mumps_transpose_modes_and_reuse(fake_mumps, dtype, trans):
    if np.issubdtype(dtype, np.complexfloating):
        matrix = np.array(
            [[4.0 + 0.5j, 1.0 - 0.25j], [2.0 + 0.75j, 3.0 - 0.5j]], dtype=dtype
        )
    else:
        matrix = np.array([[4.0, 1.0], [2.0, 3.0]], dtype=dtype)
    sparse_matrix = scipy_sparse.csr_matrix(matrix)
    rhs = np.array([[1.0 + 0.25j, 2.0], [-1.0j, 3.0 - 0.5j]], dtype=np.complex128)
    if not np.issubdtype(dtype, np.complexfloating):
        rhs = rhs.real.astype(dtype)

    factor = SpluFactorization(
        sparse_matrix, backend="mumps", memory_limit_bytes=8_000_000
    )
    solution = np.asarray(factor.solve(rhs, trans=trans))
    operator = {"N": matrix, "T": matrix.T, "H": matrix.conj().T}[trans]
    assert np.allclose(operator @ solution, rhs)
    assert factor.symbolic_memory_bytes == 4_000_000
    assert factor.effective_memory_bytes == 3_000_000

    context = fake_mumps.instances[-1]
    assert context.calls.count(("run", 1)) == 1
    assert context.calls.count(("run", 2)) == 1
    assert context.calls.count(("run", 3)) == rhs.shape[1]
    assert context.icntl[23] == 8
    factor.close()
    factor.close()
    assert context.calls.count(("destroy",)) == 1
    with pytest.raises(RuntimeError, match="closed"):
        factor.solve(rhs)


class FakeMumpsStructContext(FakeMumpsContext):
    """Also exposes PyMUMPS's ``id``/``_refs``/``cast_array`` surface for multi-RHS."""

    def __init__(self, *, par, sym, comm):
        super().__init__(par=par, sym=sym, comm=comm)
        self.id = SimpleNamespace(nrhs=1, lrhs=0, rhs=None)
        self._refs = {}
        self.block_shapes = []

    @staticmethod
    def cast_array(array):
        return array

    def set_rhs(self, rhs):
        super().set_rhs(rhs)
        self.id.rhs = rhs

    def run(self, *, job):
        if job == 3 and self.id.nrhs > 1:
            self.calls.append(("run", job))
            block = self.id.rhs
            assert block.flags.f_contiguous and self.id.lrhs == block.shape[0]
            self.block_shapes.append(block.shape)
            operator = self.matrix if self.icntl[9] == 1 else self.matrix.T
            block[...] = np.linalg.solve(operator, block)
            return
        super().run(job=job)


@pytest.mark.parametrize("trans", ["N", "T", "H"])
def test_mumps_multiple_rhs_is_one_solve_phase(monkeypatch, trans):
    FakeMumpsStructContext.instances = []
    monkeypatch.setattr(
        native_module,
        "_import_mumps",
        lambda dtype: (FakeMumpsStructContext, "COMM_SELF"),
    )
    matrix = np.array([[4.0 + 0.5j, 1.0 - 0.25j], [2.0 + 0.75j, 3.0 - 0.5j]])
    rhs = np.array([[1.0 + 0.25j, 2.0, 0.5j], [-1.0j, 3.0 - 0.5j, 1.0]])
    factor = SpluFactorization(
        scipy_sparse.csr_matrix(matrix), backend="mumps", memory_limit_bytes=8_000_000
    )
    solution = np.asarray(factor.solve(rhs, trans=trans))
    operator = {"N": matrix, "T": matrix.T, "H": matrix.conj().T}[trans]
    assert np.allclose(operator @ solution, rhs)
    context = FakeMumpsStructContext.instances[-1]
    assert context.calls.count(("run", 3)) == 1
    assert context.block_shapes == [rhs.shape]
    assert context.id.nrhs == 1  # reset, so a later single solve reads one column
    single = np.asarray(factor.solve(rhs[:, 0], trans=trans))
    assert np.allclose(operator @ single, rhs[:, 0])
    factor.close()


def test_mumps_symbolic_memory_refusal_destroys_context(fake_mumps):
    matrix = scipy_sparse.eye(3, dtype=np.float64, format="csr")
    with pytest.raises(MemoryError, match="safety factor 1.5"):
        SpluFactorization(
            matrix,
            backend="mumps",
            memory_limit_bytes=5_000_000,
            memory_safety_factor=1.5,
        )
    context = fake_mumps.instances[-1]
    assert ("run", 2) not in context.calls
    assert context.destroyed


def test_mumps_memory_controls_and_negative_infog(fake_mumps):
    matrix = scipy_sparse.eye(3, dtype=np.float64, format="csr")
    with pytest.raises(ValueError, match="memory_limit_bytes is required"):
        SpluFactorization(matrix, backend="mumps")
    with pytest.raises(ValueError, match="at least 1,000,000"):
        SpluFactorization(matrix, backend="mumps", memory_limit_bytes=999_999)
    with pytest.raises(ValueError, match=r"ICNTL\(23\) range"):
        SpluFactorization(
            matrix,
            backend="mumps",
            memory_limit_bytes=(np.iinfo(np.int32).max + 1) * 1_000_000,
        )
    with pytest.raises(ValueError, match="safety_factor"):
        SpluFactorization(
            matrix,
            backend="mumps",
            memory_limit_bytes=8_000_000,
            memory_safety_factor=0.9,
        )

    fake_mumps.symbolic_mb = -4
    with pytest.raises(RuntimeError, match=r"negative INFOG\(16\)"):
        SpluFactorization(matrix, backend="mumps", memory_limit_bytes=8_000_000)
    assert fake_mumps.instances[-1].destroyed

    fake_mumps.symbolic_mb = 4
    fake_mumps.effective_mb = -3
    with pytest.raises(RuntimeError, match=r"negative INFOG\(21\)"):
        SpluFactorization(matrix, backend="mumps", memory_limit_bytes=8_000_000)
    assert fake_mumps.instances[-1].destroyed


def test_mumps_context_manager_and_rhs_validation(fake_mumps):
    matrix = scipy_sparse.eye(3, dtype=np.float64, format="csr")
    with SpluFactorization(
        matrix, backend="mumps", memory_limit_bytes=8_000_000
    ) as factor:
        context = fake_mumps.instances[-1]
        solve_calls = list(context.calls)
        with pytest.raises(ValueError, match="shape"):
            factor.solve(np.ones(2))
        assert context.calls == solve_calls
        with pytest.raises(TypeError, match="complex right-hand side"):
            factor.solve(np.ones(3, dtype=np.complex128))
        assert context.calls == solve_calls
        empty = factor.solve(np.empty((3, 0)))
        assert empty.shape == (3, 0)
        assert context.calls == solve_calls
    assert fake_mumps.instances[-1].destroyed


def test_native_solve_validates_trans_and_superlu_memory_controls(fake_mumps):
    matrix = scipy_sparse.eye(3, dtype=np.float64, format="csr")
    factor = SpluFactorization(matrix, backend="mumps", memory_limit_bytes=8_000_000)
    context = fake_mumps.instances[-1]
    calls = list(context.calls)
    with pytest.raises(ValueError, match="trans"):
        factor._solve_numpy(np.ones(3), trans="bad")
    assert context.calls == calls
    factor.close()

    with pytest.raises(ValueError, match="only supported"):
        SpluFactorization(matrix, memory_limit_bytes=8_000_000)
    with pytest.raises(ValueError, match="only supported"):
        SpluFactorization(matrix, memory_safety_factor=1.2)

    superlu = SpluFactorization(matrix)
    superlu.close()
    with pytest.raises(RuntimeError, match="closed"):
        superlu._solve_numpy(np.ones(3))


def test_mumps_validation_and_native_failure_cleanup(fake_mumps):
    matrix = scipy_sparse.eye(3, dtype=np.float64, format="csr")
    with pytest.raises(ValueError, match="backend"):
        SpluFactorization(matrix, backend="unknown")
    with pytest.raises(ValueError, match="square"):
        SpluFactorization(
            scipy_sparse.csr_matrix(np.ones((2, 3))),
            backend="mumps",
            memory_limit_bytes=8_000_000,
        )
    with pytest.raises(TypeError, match="integer"):
        SpluFactorization(matrix, backend="mumps", memory_limit_bytes=True)

    factor = SpluFactorization(matrix, backend="mumps", memory_limit_bytes=8_000_000)
    context = fake_mumps.instances[-1]
    assert np.allclose(factor.solve(np.ones(3)), np.ones(3))
    fake_mumps.fail_solve = True
    with pytest.raises(RuntimeError, match="native solve failed"):
        factor.solve(np.ones(3))
    assert context.destroyed


def test_mumps_import_selects_only_requested_context(monkeypatch):
    contexts = {
        np.dtype(np.float32): "SMumpsContext",
        np.dtype(np.float64): "DMumpsContext",
        np.dtype(np.complex64): "CMumpsContext",
        np.dtype(np.complex128): "ZMumpsContext",
    }
    fake_module = SimpleNamespace(**{name: object() for name in contexts.values()})
    fake_mpi = SimpleNamespace(MPI=SimpleNamespace(COMM_SELF="self"))
    monkeypatch.setitem(sys.modules, "mumps", fake_module)
    monkeypatch.setitem(sys.modules, "mpi4py", fake_mpi)
    for dtype, name in contexts.items():
        context, communicator = native_module._import_mumps(dtype)
        assert context is getattr(fake_module, name)
        assert communicator == "self"

    with pytest.raises(TypeError, match="supports float32"):
        native_module._import_mumps(np.dtype(np.int64))
    del fake_module.DMumpsContext
    with pytest.raises(ImportError, match="does not provide DMumpsContext"):
        native_module._import_mumps(np.dtype(np.float64))


def test_mumps_import_error_is_actionable(monkeypatch):
    monkeypatch.setitem(sys.modules, "mumps", None)
    with pytest.raises(ImportError, match=r"pip install solvax\[mumps\]"):
        native_module._import_mumps(np.dtype(np.float64))
    monkeypatch.setitem(sys.modules, "mumps", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "mpi4py", None)
    with pytest.raises(ImportError, match="pip install mpi4py"):
        native_module._import_mumps(np.dtype(np.float64))


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
def test_mumps_real_binding_when_available(dtype, monkeypatch):
    if MUMPS_PYTHON:
        monkeypatch.setenv("SOLVAX_MUMPS_PYTHON", MUMPS_PYTHON)
    else:
        pytest.importorskip("mumps", exc_type=ImportError)
    matrix = np.array([[5.0 + 1.0j, 1.0], [2.0 - 0.5j, 4.0 + 2.0j]])
    rhs = np.array([[1.0 + 2.0j, 3.0], [-1.0j, 2.0 - 0.5j]])
    if not np.issubdtype(dtype, np.complexfloating):
        matrix, rhs = matrix.real, rhs.real
    matrix = scipy_sparse.csr_matrix(matrix.astype(dtype))
    rhs = rhs.astype(dtype)
    tolerance = 100 * np.finfo(dtype).eps
    with SpluFactorization(
        matrix, backend="mumps", memory_limit_bytes=128_000_000
    ) as factor, SpluFactorization(matrix) as reference:
        for trans, operator in (
            ("N", matrix.toarray()),
            ("T", matrix.toarray().T),
            ("H", matrix.toarray().conj().T),
        ):
            solution = np.asarray(factor.solve(rhs, trans=trans))
            np.testing.assert_allclose(operator @ solution, rhs, rtol=tolerance, atol=tolerance)
            np.testing.assert_allclose(
                solution, reference._solve_numpy(rhs, trans=trans), rtol=tolerance, atol=tolerance
            )
        assert factor.symbolic_memory_bytes is not None
        assert factor.effective_memory_bytes is not None


def test_mumps_out_of_core_sets_icntl22_and_admits_on_the_ooc_estimate(fake_mumps):
    matrix = scipy_sparse.eye(3, dtype=np.float64, format="csr")
    # INFOG(16) = 4 MB exceeds the 3 MB budget; the out-of-core estimate INFOG(26) = 2 MB fits.
    with pytest.raises(MemoryError):
        SpluFactorization(matrix, backend="mumps", memory_limit_bytes=3_000_000)
    with SpluFactorization(
        matrix, backend="mumps", memory_limit_bytes=3_000_000, out_of_core=True
    ) as factor:
        assert ("icntl", 22, 1) in fake_mumps.instances[-1].calls
        assert factor.symbolic_memory_bytes == 2_000_000
    with pytest.raises(ValueError, match="only supported"):
        SpluFactorization(matrix, out_of_core=True)


class _FakePythonMumpsInstance:
    def __init__(self):
        self.icntl, self.infog, self.job = {}, {16: 4, 26: 2, 21: 3}, 0


class _FakePythonMumpsContext:
    """python-mumps ``Context`` protocol; the numerics are SciPy's."""

    last = None

    def __init__(self):
        self.mumps_instance = _FakePythonMumpsInstance()
        self.ooc = None
        _FakePythonMumpsContext.last = self

    def set_matrix(self, matrix):
        self.matrix = scipy_sparse.csc_matrix(matrix)

    def analyze(self):
        pass

    def factor(self, *, reuse_analysis, ooc):
        assert reuse_analysis
        self.ooc = ooc
        self.lu = pytest.importorskip("scipy.sparse.linalg").splu(self.matrix)

    def solve(self, rhs):
        return self.lu.solve(rhs, trans="N" if self.mumps_instance.icntl[9] == 1 else "T")


@pytest.mark.parametrize("out_of_core", [False, True])
def test_python_mumps_wheel_backs_the_mumps_backend(monkeypatch, out_of_core):
    monkeypatch.setitem(sys.modules, "mumps", SimpleNamespace(Context=_FakePythonMumpsContext))
    matrix = scipy_sparse.csr_matrix(np.array([[4.0, 1.0, 0.0], [2.0, 5.0, 1.0], [0.0, 1.0, 3.0]]))
    rhs = np.array([1.0, 2.0, 3.0])
    with SpluFactorization(
        matrix, backend="mumps", memory_limit_bytes=8_000_000, out_of_core=out_of_core
    ) as factor:
        for trans, operator in (("N", matrix.toarray()), ("T", matrix.toarray().T)):
            np.testing.assert_allclose(operator @ factor._solve_numpy(rhs, trans=trans), rhs)
        assert factor.symbolic_memory_bytes == (2_000_000 if out_of_core else 4_000_000)
        context = _FakePythonMumpsContext.last
        assert context.ooc is out_of_core



_FAKE_WHEEL = """
import numpy as np
import scipy.sparse.linalg as spla

class _Instance:
    def __init__(self):
        self.icntl, self.infog = {}, {1: 0, 16: 4, 21: 3, 26: 2, 27: 2}

class Context:
    def set_matrix(self, matrix):
        self.matrix, self.mumps_instance = matrix.tocsc(), _Instance()
    def analyze(self):
        pass
    def factor(self, *, reuse_analysis, ooc):
        assert reuse_analysis
        self.mumps_instance.infog[21] = 7 if ooc else 3
        self.lu = spla.splu(self.matrix)
    def solve(self, rhs):
        return self.lu.solve(rhs, trans="N" if self.mumps_instance.icntl[9] == 1 else "T")
"""


@pytest.mark.parametrize("out_of_core", [False, True])
def test_worker_process_carries_the_wheel_across_a_numpy_boundary(
    tmp_path, monkeypatch, out_of_core
):
    """The worker protocol end to end, with a stand-in ``mumps`` module on its path."""
    (tmp_path / "mumps.py").write_text(_FAKE_WHEEL)
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    monkeypatch.setenv("SOLVAX_MUMPS_PYTHON", sys.executable)
    matrix = scipy_sparse.csr_matrix(np.array([[4.0, 1.0, 0.0], [2.0, 5.0, 1.0], [0.0, 1.0, 3.0]]))
    rhs = np.array([[1.0, 0.5], [2.0, 0.0], [3.0, 1.0]])
    with SpluFactorization(
        matrix, backend="mumps", memory_limit_bytes=8_000_000, out_of_core=out_of_core
    ) as factor:
        for trans, operator in (("N", matrix.toarray()), ("T", matrix.toarray().T)):
            np.testing.assert_allclose(
                operator @ factor._solve_numpy(rhs, trans=trans), rhs, atol=1e-12
            )
        assert factor.symbolic_memory_bytes == (2_000_000 if out_of_core else 4_000_000)
        assert factor.effective_memory_bytes == (7_000_000 if out_of_core else 3_000_000)


def test_worker_process_reports_its_errors_and_death(tmp_path, monkeypatch):
    failing = _FAKE_WHEEL.replace("assert reuse_analysis", "raise ValueError('boom')")
    (tmp_path / "mumps.py").write_text(failing)
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    monkeypatch.setenv("SOLVAX_MUMPS_PYTHON", sys.executable)
    matrix = scipy_sparse.eye(3, format="csr")
    with pytest.raises(RuntimeError, match="MUMPS worker: ValueError: boom"):
        SpluFactorization(matrix, backend="mumps", memory_limit_bytes=8_000_000)
    context = native_module._PythonMumpsContext(par=1, sym=0, comm=None)._context
    context._worker.kill()
    context._worker.wait()
    with pytest.raises(RuntimeError, match="died"):
        context._call("factor", {})
