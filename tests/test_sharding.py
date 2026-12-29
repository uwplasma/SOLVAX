"""Sharding preservation and communication accounting.

Runs on eight emulated CPU devices (see ``conftest.py``). Three claims are
pinned here rather than asserted in prose:

1. **Correctness under sharding** — sharded solves match their single-device
   references.
2. **Sharding preservation** — solver outputs keep the input leaves' named
   sharding; nothing is gathered to one device.
3. **Communication invariance of adjoints** — counting collective operations in
   the compiled HLO, the reverse-mode solve stays in the primal's communication
   class: embarrassingly parallel solves stay collective-free under ``grad``,
   and implicit-adjoint Krylov solves cost at most one extra solve's worth of
   collectives.
"""

import math
import multiprocessing
import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

import solvax.parallel
from solvax import (
    available_cpus,
    chunk_map,
    flux_form_operator,
    gcrot,
    gmres,
    linear_solve,
    map_independent,
    newton_krylov,
    pcg,
    pcg_linear_solve,
    shard_batch,
    tridiagonal_solve,
    tridiagonal_solve_checked,
)

jax.config.update("jax_enable_x64", True)

pytestmark = pytest.mark.skipif(
    len(jax.devices()) < 8, reason="needs 8 (emulated) devices; see conftest.py"
)


def count_collectives(fn, *args):
    return solvax.parallel.count_collectives(fn, *args)["total"]


def test_count_collectives_sees_an_all_gather_on_two_devices():
    mesh = Mesh(np.array(jax.devices()[:2]), axis_names=("i",))
    x = jax.device_put(jnp.arange(8.0), NamedSharding(mesh, P("i")))
    counts = solvax.parallel.count_collectives(jnp.sort, x)
    assert counts["all-gather"] == 1 and counts["total"] == 1
    assert solvax.parallel.count_collectives(lambda v: 2 * v, x)["total"] == 0


@pytest.mark.parametrize("text", [None, " \n"])
def test_count_collectives_rejects_missing_hlo_text(monkeypatch, text):
    class Compiled:
        def lower(self, *args):
            return self

        def compile(self):
            return self

        def as_text(self):
            return text

    monkeypatch.setattr(solvax.parallel.jax, "jit", lambda fn: Compiled())
    with pytest.raises(RuntimeError, match="HLO text is unavailable"):
        solvax.parallel.count_collectives(lambda v: v, 1.0)


def _mesh():
    return Mesh(np.array(jax.devices()[:8]), axis_names=("i",))


def _shard(mesh, value, spec):
    return jax.device_put(value, NamedSharding(mesh, spec))


def test_shard_batch_runs_only_each_devices_local_items():
    mesh = _mesh()
    values = _shard(mesh, jnp.arange(48.0).reshape(16, 3), P("i", None))

    def local_transpose(local_values):
        local_batch_size = local_values.shape[0]
        return local_values.T + 100.0 * local_batch_size

    mapped = shard_batch(
        local_transpose,
        mesh=mesh,
        input_rank=2,
        output_rank=2,
        output_batch_axis=1,
        axis_name="i",
    )
    result = jax.jit(mapped)(values)

    assert result.sharding.spec == P(None, "i")
    assert np.allclose(np.asarray(result), np.asarray(values).T + 200.0)
    assert count_collectives(mapped, values) == 0


def test_shard_batch_validates_layout():
    mesh = _mesh()

    def identity(value):
        return value

    with pytest.raises(ValueError, match="input_rank"):
        shard_batch(identity, mesh=mesh, input_rank=0, output_rank=1, axis_name="i")
    with pytest.raises(ValueError, match="output_rank"):
        shard_batch(identity, mesh=mesh, input_rank=1, output_rank=0, axis_name="i")
    with pytest.raises(ValueError, match="output_batch_axis"):
        shard_batch(
            identity,
            mesh=mesh,
            input_rank=1,
            output_rank=1,
            output_batch_axis=1,
            axis_name="i",
        )
    with pytest.raises(ValueError, match="no axis"):
        shard_batch(identity, mesh=mesh, input_rank=1, output_rank=1, axis_name="missing")


def test_shard_batch_check_vma_admits_custom_linear_solve():
    mesh = _mesh()
    values = jnp.arange(1.0, 17.0)

    def solve_one(value):
        return jax.lax.custom_linear_solve(lambda x: value * x, value**2, lambda _, b: b / value)

    def local(batch):
        return jax.lax.map(solve_one, batch)

    mapped = shard_batch(
        local, mesh=mesh, input_rank=1, output_rank=1, axis_name="i", check_vma=False
    )
    assert np.allclose(mapped(values), values)


def _ensemble():
    n = 6
    operator = 4.0 * jnp.eye(n) + jnp.eye(n, k=1) + jnp.eye(n, k=-1)
    batch = jnp.arange(1.0, 16 * n + 1).reshape(16, n) / 10

    def matvec(x):
        return operator @ x

    solves = {
        "pcg_linear_solve": lambda b: pcg_linear_solve(matvec, b).x,
        "gmres": lambda b: gmres(matvec, b).x,
        "gcrot": lambda b: gcrot(matvec, b).x,
        "newton_krylov": lambda b: newton_krylov(lambda x: matvec(x) + 0.1 * x**3 - b, b).x,
    }
    return matvec, batch, solves


def _gap(mapped, reference, batch):
    return float(np.max(np.abs(np.asarray(jax.jit(mapped)(batch) - reference(batch)))))


def test_shard_batch_default_matches_vmap_for_iterative_solvers():
    """Ensembles of solves over a closed-over operator, with the default check off."""
    matvec, batch, solves = _ensemble()
    n = batch.shape[1]
    solves["fixed_rhs"] = lambda s: pcg_linear_solve(lambda x: matvec(x) + s[0] * x, jnp.ones(n)).x
    solves["gmres_fixed_work"] = lambda b: gmres(matvec, b, fixed_work=True, max_restarts=3).x
    meshes = [_mesh(), Mesh(np.array(jax.devices()[:8]).reshape(4, 2), ("i", "j"))]
    for mesh in meshes:  # the second mesh maps only one of its two axes
        for name, solve in solves.items():
            mapped = shard_batch(
                jax.vmap(solve), mesh=mesh, input_rank=2, output_rank=2, axis_name="i"
            )
            assert _gap(mapped, jax.vmap(solve), batch) < 1e-13, (mesh.axis_names, name)

    def local(theta):  # theta is a replicated operator coefficient shared by every case
        return jax.vmap(lambda b: pcg_linear_solve(lambda x: theta * matvec(x), b).x)

    def loss(theta, values, mapped):
        solve = local(theta)
        if mapped:
            solve = shard_batch(solve, mesh=meshes[0], input_rank=2, output_rank=2, axis_name="i")
        return jnp.sum(solve(values) ** 2)

    for argnum in (0, 1):  # the closed-over coefficient, then the mapped input
        gradient = jax.jit(jax.grad(loss, argnum), static_argnums=2)
        grads = [gradient(1.3, batch, mapped) for mapped in (True, False)]
        assert np.max(np.abs(np.asarray(grads[0] - grads[1]))) < 1e-13
    tangents = [jax.jvp(lambda t, m=m: loss(t, batch, m), (1.3,), (1.0,))[1] for m in (True, False)]
    assert abs(float(tangents[0] - tangents[1])) < 1e-13


@pytest.mark.skipif(
    tuple(int(part) for part in jax.__version__.split(".")[:2]) < (0, 7),
    reason="JAX 0.6 does not type zeros_like by its operand; JAX 0.4 has no while_loop rule",
)
def test_shard_batch_explicit_check_admits_iterative_solvers():
    """With ``check_vma=True`` the solvers pass when every case maps its own right-hand side.

    Still rejected with the check on, so not tested here: ``fixed_work=True``,
    a right-hand side that does not depend on the mapped input, and derivatives
    with respect to a replicated value the local program closes over.
    """
    _, batch, solves = _ensemble()
    for name, solve in solves.items():
        mapped = shard_batch(
            jax.vmap(solve), mesh=_mesh(), input_rank=2, output_rank=2, axis_name="i",
            check_vma=True,
        )
        assert _gap(mapped, jax.vmap(solve), batch) < 1e-13, name


@pytest.mark.parametrize("chunk_size", [None, 2])
@pytest.mark.parametrize("size", [3, 8, 13])
def test_chunk_map_on_a_mesh_pads_shards_and_trims(chunk_size, size):
    mesh = _mesh()
    xs = {"a": jnp.arange(float(size)), "b": jnp.arange(2.0 * size).reshape(size, 2)}

    def fun(item):
        return {"sum": item["a"] + item["b"].sum(), "pair": item["b"] * item["a"]}

    got = jax.jit(lambda v: chunk_map(fun, v, chunk_size=chunk_size, mesh=mesh))(xs)
    expected = jax.vmap(fun)(xs)
    for key in expected:
        assert got[key].shape == expected[key].shape
        assert np.allclose(got[key], expected[key])


def test_chunk_map_on_a_mesh_differentiates_and_handles_edges():
    mesh = _mesh()
    xs = jnp.arange(1.0, 12.0)
    grad = jax.grad(lambda v: jnp.sum(chunk_map(lambda x: x**2, v, chunk_size=2, mesh=mesh)))(xs)
    assert np.allclose(grad, 2 * xs)
    assert chunk_map(lambda x: x, jnp.zeros((0, 2)), mesh=mesh).shape == (0, 2)
    with pytest.raises(ValueError, match="native backend"):
        chunk_map(lambda x: x, xs, backend="adv", mesh=mesh)
    with pytest.raises(TypeError, match="unsupported keyword"):
        chunk_map(lambda x: x, xs, mesh=mesh, in_axes=0)
    square = Mesh(np.array(jax.devices()[:8]).reshape(2, 4), axis_names=("i", "j"))
    with pytest.raises(ValueError, match="one axis"):
        chunk_map(lambda x: x, xs, mesh=square)


@pytest.mark.parametrize(
    ("variables", "cgroup", "expected"),
    [
        ({"SLURM_CPUS_PER_TASK": "3"}, {}, 3),
        ({"PBS_NP": "4", "LSB_DJOB_NUMPROC": "2"}, {}, 2),
        ({"NSLOTS": "bad", "PBS_NP": "0"}, {}, 16),
        ({}, {"cpu.max": "250000 100000\n"}, 3),
        ({}, {"cpu.max": "max 100000\n"}, 16),
        ({}, {"cpu.max": "broken\n"}, 16),
        ({}, {"cpu/cpu.cfs_quota_us": "500000\n", "cpu/cpu.cfs_period_us": "100000\n"}, 5),
        ({}, {"cpu/cpu.cfs_quota_us": "-1\n", "cpu/cpu.cfs_period_us": "100000\n"}, 16),
        ({"SLURM_CPUS_PER_TASK": "9"}, {"cpu.max": "400000 100000\n"}, 4),
    ],
)
def test_available_cpus_takes_smallest_limit(monkeypatch, tmp_path, variables, cgroup, expected):
    for name in solvax.parallel._SCHEDULER_CPU_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    for name, value in variables.items():
        monkeypatch.setenv(name, value)
    for name, text in cgroup.items():
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_text(text)
    monkeypatch.setattr(solvax.parallel, "_CGROUP_ROOT", str(tmp_path))
    monkeypatch.setattr(os, "cpu_count", lambda: 16)
    monkeypatch.setattr(os, "sched_getaffinity", lambda _: set(range(32)), raising=False)
    assert available_cpus() == expected
    monkeypatch.setattr(os, "sched_getaffinity", lambda _: {0, 1})
    assert available_cpus() == min(expected, 2)
    monkeypatch.delattr(os, "sched_getaffinity")
    assert available_cpus() == expected


def _child_process(_):
    return multiprocessing.get_start_method(allow_none=True), os.getpid()


@pytest.mark.parametrize("workers", [None, 1, 3, 100])
def test_map_independent_threads_match_a_serial_loop(workers):
    assert map_independent(lambda x: x**2, range(7), workers=workers) == [x**2 for x in range(7)]


@pytest.mark.parametrize("workers", [1, 2])
def test_map_independent_reports_failures_in_input_order(workers):
    def fail_on_odd(x):
        if x % 2:
            raise ValueError(f"item {x}")
        return x

    results = map_independent(fail_on_odd, range(4), workers=workers, return_exceptions=True)
    assert [results[0], results[2]] == [0, 2]
    assert [str(results[1]), str(results[3])] == ["item 1", "item 3"]
    with pytest.raises(ValueError, match="item 1"):
        map_independent(fail_on_odd, range(4), workers=workers)


def test_map_independent_edges_and_spawned_processes():
    assert map_independent(abs, [], executor="process") == []
    with pytest.raises(ValueError, match="executor"):
        map_independent(abs, [1], executor="fork")
    assert map_independent(math.sqrt, [4.0, 9.0], workers=2, executor="process") == [2.0, 3.0]
    results = map_independent(
        math.sqrt, [4.0, -1.0], workers=2, executor="process", return_exceptions=True
    )
    assert results[0] == 2.0 and isinstance(results[1], ValueError)
    # One worker still gets a child: callers rely on it to set its own device environment.
    [(method, pid)] = map_independent(_child_process, [0], workers=1, executor="process")
    assert method == "spawn" and pid != os.getpid()


@pytest.mark.parametrize("checked", [False, True])
def test_sharded_batched_tridiagonal_is_collective_free_forward_and_reverse(checked):
    # Columns are independent systems: sharding the batch axis must produce a
    # solve with zero collectives -- and the same must hold for its gradient.
    n, cols = 32, 64
    rng = np.random.default_rng(0)
    mesh = _mesh()
    lower = _shard(mesh, jnp.asarray(rng.standard_normal((n, cols))), P(None, "i"))
    upper = _shard(mesh, jnp.asarray(rng.standard_normal((n, cols))), P(None, "i"))
    diag = _shard(mesh, jnp.asarray(6.0 + rng.random((n, cols))), P(None, "i"))
    rhs = _shard(mesh, jnp.asarray(rng.standard_normal((n, cols))), P(None, "i"))

    def solve(d):
        if checked:
            return tridiagonal_solve_checked(
                lower, d, upper, rhs, method="thomas"
            ).solution
        return tridiagonal_solve(lower, d, upper, rhs, method="thomas")

    solution = jax.jit(solve)(diag)
    reference = tridiagonal_solve(
        jax.device_get(lower), jax.device_get(diag), jax.device_get(upper),
        jax.device_get(rhs), method="thomas",
    )
    assert np.allclose(np.asarray(solution), np.asarray(reference), atol=1e-11)
    assert solution.sharding.spec == P(None, "i")  # batch stays sharded

    def loss(d):
        return jnp.sum(solve(d) ** 2)

    assert count_collectives(solve, diag) == 0
    grad_collectives = count_collectives(jax.grad(loss), diag)
    assert grad_collectives == 0  # the adjoint solve is columnwise too


def test_sharded_pytree_gmres_matches_reference_and_preserves_sharding():
    n1, n2 = 128, 64
    rng = np.random.default_rng(1)
    mesh = _mesh()
    d1 = jnp.asarray(2.0 + rng.random(n1))
    d2 = jnp.asarray(3.0 + rng.random(n2))
    b = {
        "distribution": _shard(mesh, jnp.asarray(rng.standard_normal(n1)), P("i")),
        "field": _shard(mesh, jnp.asarray(rng.standard_normal(n2)), P("i")),
    }

    def matvec(value):
        return {
            "distribution": d1 * value["distribution"],
            "field": d2 * value["field"],
        }

    solution = jax.jit(
        lambda rhs: gmres(matvec, rhs, restart=8, rtol=1e-12, max_restarts=3)
    )(b)
    assert bool(solution.converged)
    assert np.allclose(
        np.asarray(solution.x["distribution"]), np.asarray(b["distribution"] / d1), atol=1e-10
    )
    assert np.allclose(np.asarray(solution.x["field"]), np.asarray(b["field"] / d2), atol=1e-10)
    # Leaf-wise Arnoldi never concatenates leaves: each keeps its sharding.
    assert solution.x["distribution"].sharding.spec == P("i")
    assert solution.x["field"].sharding.spec == P("i")


def test_single_reduction_pcg_reduces_collectives():
    n = 256
    rng = np.random.default_rng(2)
    mesh = _mesh()
    d = jnp.asarray(2.0 + rng.random(n))
    b = _shard(mesh, jnp.asarray(rng.standard_normal(n)), P("i"))

    def solve(rhs, single_reduction):
        return pcg(
            lambda v: d * v, rhs, rtol=1e-10, max_steps=64,
            single_reduction=single_reduction,
        ).x

    x_std = jax.jit(lambda rhs: solve(rhs, False))(b)
    x_one = jax.jit(lambda rhs: solve(rhs, True))(b)
    assert np.allclose(np.asarray(x_std), np.asarray(b / d), atol=1e-9)
    assert np.allclose(np.asarray(x_one), np.asarray(b / d), atol=1e-9)

    standard = count_collectives(lambda rhs: solve(rhs, False), b)
    fused = count_collectives(lambda rhs: solve(rhs, True), b)
    # The single-reduction recurrence is algebraically one fused reduction per
    # iteration; whether the compiled module realizes that depends on the XLA
    # partitioner. JAX 0.7.2, 0.8.3 and 0.12.1 fuse (measured 2 vs 3); 0.4.38,
    # 0.5.3 and 0.6.2 do not (7 vs 6), so there the assertion is only that the
    # rewrite does not blow up the communication.
    jax_version = tuple(int(part) for part in jax.__version__.split(".")[:2])
    if jax_version >= (0, 7):
        assert fused < standard
    else:
        assert fused <= standard + 1


@pytest.mark.parametrize("solver", ["pcg", "gmres"])
def test_adjoint_stays_in_the_primal_communication_class(solver):
    # The implicit adjoint is one extra (transposed) solve: its compiled
    # collective count must stay within a small multiple of the primal's.
    n = 256
    rng = np.random.default_rng(3)
    mesh = _mesh()
    d = jnp.asarray(2.0 + rng.random(n))
    b = _shard(mesh, jnp.asarray(rng.standard_normal(n)), P("i"))

    if solver == "pcg":
        def primal(rhs):
            return pcg_linear_solve(lambda v: d * v, rhs, rtol=1e-10, max_steps=64).x
    else:
        def primal(rhs):
            return linear_solve(
                lambda v: d * v, rhs,
                solver=lambda mv, rhs_: gmres(mv, rhs_, restart=16, rtol=1e-10).x,
            )

    def loss(rhs):
        # Nonlinear on purpose: a linear loss has a constant cotangent, which
        # XLA folds so the adjoint solve vanishes from the compiled module.
        return jnp.sum(primal(rhs) ** 2)

    forward = count_collectives(primal, b)
    reverse = count_collectives(jax.grad(loss), b)
    assert forward > 0  # global inner products do communicate
    assert reverse > 0  # the adjoint really is compiled, not folded away
    assert reverse <= 3 * forward  # primal + one transposed solve, same class


def test_available_memory_reads_the_device_or_the_host():
    class Gpu:
        platform = "gpu"

        def memory_stats(self):
            return {"bytes_limit": 10, "bytes_in_use": 4}

    assert solvax.parallel.available_memory(Gpu()) == 6
    assert solvax.parallel.available_memory(Gpu(), local_tasks=4) == 6
    Gpu.memory_stats = lambda self: {}
    assert solvax.parallel.available_memory(Gpu()) is None
    Gpu.memory_stats = lambda self: 1 / 0
    assert solvax.parallel.available_memory(Gpu()) is None
    memory = solvax.parallel.available_memory()
    assert memory is None or memory >= 0


def test_host_memory_takes_the_smallest_limit(monkeypatch, tmp_path):
    import resource

    mib = 2**20
    proc, root = tmp_path / "proc", tmp_path / "cgroup"
    (proc / "self").mkdir(parents=True)
    meminfo = proc / "meminfo"
    meminfo.write_text("MemTotal: 1 kB\n")
    (proc / "self" / "statm").write_text(f"0 {mib // os.sysconf('SC_PAGE_SIZE')} 0\n")
    monkeypatch.setattr(solvax.parallel, "_PROC", str(proc))
    monkeypatch.setattr(solvax.parallel, "_CGROUP_ROOT", str(root))
    monkeypatch.setattr(resource, "getrlimit", lambda _: (resource.RLIM_INFINITY,) * 2)
    for name in (
        "SLURM_MEM_PER_NODE", "SLURM_MEM_PER_CPU", "SLURM_CPUS_ON_NODE", "SLURM_CPUS_PER_TASK"
    ):
        monkeypatch.delenv(name, raising=False)
    host = solvax.parallel.available_memory
    assert host(local_tasks=3) is None
    with pytest.raises(ValueError, match="local_tasks must be positive"):
        host(local_tasks=0)
    meminfo.write_text(f"MemAvailable: {4000 * 1024} kB\n")
    assert host() == 4000 * mib  # MemAvailable alone
    assert host(local_tasks=3) == 4000 * mib // 3
    (proc / "self" / "cgroup").write_text("0::/job/step\n")
    (root / "job" / "step").mkdir(parents=True)
    (root / "job" / "step" / "memory.max").write_text("max\n")  # unlimited leaf
    (root / "job" / "memory.max").write_text(f"{3000 * mib}\n")
    (root / "job" / "memory.current").write_text(f"{500 * mib}\n")
    assert host() == 2500 * mib  # the job's cgroup v2 room
    assert host(local_tasks=2) == 1250 * mib
    task = root / "job" / "step_0" / "user" / "task_1"
    task.mkdir(parents=True)
    (proc / "self" / "cgroup").write_text("0::/job/step_0/user/task_1\n")
    (task / "memory.max").write_text(f"{1100 * mib}\n")
    (task / "memory.current").write_text(f"{100 * mib}\n")
    assert host(local_tasks=2) == 1000 * mib  # task headroom already belongs to one rank
    assert host(local_tasks=4) == 625 * mib  # the shared parent now binds
    (proc / "self" / "cgroup").write_text("4:cpu,memory:/job\n")
    (root / "memory" / "job").mkdir(parents=True)
    (root / "memory" / "job" / "memory.limit_in_bytes").write_text(f"{2000 * mib}\n")
    usage = root / "memory" / "job" / "memory.usage_in_bytes"
    usage.write_text(f"{100 * mib}\n")
    assert host() == 1900 * mib  # cgroup v1
    assert host(local_tasks=2) == 950 * mib
    monkeypatch.setattr(solvax.parallel, "available_cpus", lambda: 4)
    monkeypatch.setenv("SLURM_MEM_PER_CPU", "400")
    assert host() == 1599 * mib  # 4 x 400 MiB less this process's 1 MiB
    assert host(local_tasks=2) == 799 * mib  # two CPUs per task when unbound
    monkeypatch.setenv("SLURM_CPUS_ON_NODE", "2")
    assert host(local_tasks=2) == 399 * mib
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "4")
    monkeypatch.setenv("SLURM_MEM_PER_CPU", "200")
    assert host(local_tasks=2) == 799 * mib  # per-task allocation is already scoped
    monkeypatch.setenv("SLURM_MEM_PER_NODE", "1000")
    assert host() == 999 * mib
    assert host(local_tasks=2) == 999 * mib // 2
    # Use distinct identifiers even where the system aliases AS and RSS.
    monkeypatch.setattr(resource, "RLIMIT_AS", 100)
    monkeypatch.setattr(resource, "RLIMIT_RSS", 101)
    pages = mib // os.sysconf("SC_PAGE_SIZE")
    statm = proc / "self" / "statm"
    statm.write_text(f"{390 * pages} {pages} 0\n")
    limits = {100: 401 * mib, 101: 401 * mib}
    monkeypatch.setattr(resource, "getrlimit", lambda key: (limits[key], resource.RLIM_INFINITY))
    assert host(local_tasks=2) == 11 * mib
    limits[100] = 389 * mib
    assert host() == 0
    limits[100] = resource.RLIM_INFINITY
    assert host() == 400 * mib
    assert host(local_tasks=2) == 400 * mib
    usage.write_text(f"{2000 * mib}\n")
    assert host(local_tasks=2) == 0


@pytest.mark.parametrize("width", [1, 3, 4])
def test_slab_lines_and_transpose(width):
    import solvax
    from solvax.parallel import shard_map

    mesh = Mesh(np.array(jax.devices()[:8]), ("x",))
    x = jnp.arange(8 * width * 3, dtype=jnp.float32).reshape(8, width, 3) / 100
    weights = jnp.cos(x)

    def shift(lines, index, valid):
        return jnp.roll(lines, 1, axis=0) * jnp.where(valid, index + 1, 0)

    mapped = shard_map(
        lambda v: solvax.map_slab_lines(shift, v, mesh),
        mesh=mesh, in_specs=P("x"), out_specs=P("x"), check_vma=False,
    )
    scale = 1 + jnp.arange(width * 3).reshape(width, 3)
    result, pullback = jax.vjp(jax.jit(mapped), x)
    np.testing.assert_allclose(result, jnp.roll(x, 1, 0) * scale, atol=1e-6)
    np.testing.assert_allclose(pullback(weights)[0], jnp.roll(weights * scale, -1, 0), atol=1e-6)
    assert all(s.data.shape[0] == 8 // mesh.size for s in result.addressable_shards)


def test_slab_prefix_sum_preserves_owners_and_rejects_wrong_committed_layouts():
    """A prefix sum depends on all preceding slabs, including across rank boundaries."""
    from solvax.parallel import map_slab_lines, shard_map

    mesh = Mesh(np.array(jax.devices()[:8][::-1]), ("x",))
    layout = NamedSharding(mesh, P("x"))
    x = np.arange(16 * 8 * 3, dtype=np.float32).reshape(16, 8, 3)
    weights = (x % 7) - 3

    def prefix(lines, index, valid):
        return jnp.cumsum(lines, axis=0) * jnp.where(valid, index + 1, 0)

    mapped = shard_map(
        lambda v: map_slab_lines(prefix, v, mesh),
        mesh=mesh, in_specs=P("x"), out_specs=P("x"), check_vma=False,
    )
    run = jax.jit(mapped, in_shardings=layout, out_shardings=layout)
    primal = jax.device_put(x, layout)
    cotangent = jax.device_put(weights, layout)
    output, pullback = jax.vjp(run, primal)
    gradient, = pullback(cotangent)
    scale = 1 + np.arange(24).reshape(8, 3)
    expected = np.cumsum(x, axis=0) * scale
    transpose = np.cumsum((weights * scale)[::-1], axis=0)[::-1]
    for result, reference in ((output, expected), (gradient, transpose)):
        assert result.sharding.devices_indices_map(x.shape) == layout.devices_indices_map(x.shape)
        for shard in result.addressable_shards:
            np.testing.assert_array_equal(shard.data, reference[shard.index])

    for wrong in (P(), P(None, "x")):
        with pytest.raises(ValueError):
            run(_shard(mesh, x, wrong))


def test_place_by_spec_preserves_reversed_slab_ownership_and_adjoint():
    devices = jax.devices()[:4][::-1]
    mesh = Mesh(np.array(devices), ("z",))
    field = np.arange(48.0).reshape(2, 3, 8)
    blocks = np.arange(48.0).reshape(8, 6) + 1
    specs = (P(None, None, "z"), P("z"), P())
    x, b, scale = solvax.place_by_spec((field, blocks, 2.0), mesh, specs)
    assert scale.sharding.is_fully_replicated

    def action(u, weights):
        planes = jnp.moveaxis(u, 2, 0).reshape(weights.shape)
        return scale * jnp.sum(planes * weights)

    step = jax.jit(jax.value_and_grad(action), out_shardings=(scale.sharding, x.sharding))
    value, grad = step(x, b)
    expected = 2 * blocks.T.reshape(field.shape)
    np.testing.assert_allclose(value, np.sum(field * expected))
    np.testing.assert_array_equal(grad, expected)
    for array, axis in ((x, 2), (b, 0), (grad, 2)):
        ownership = array.sharding.devices_indices_map(array.shape)
        for i, device in enumerate(devices):
            assert ownership[device][axis] == slice(2 * i, 2 * i + 2)


def test_place_by_spec_validates_the_whole_tree_before_transfer(monkeypatch):
    mesh = Mesh(np.array(jax.devices()[:2]), ("z",))
    data = {"a": np.ones(4), "b": np.ones((3, 2))}
    monkeypatch.setattr(jax, "device_put", lambda *args, **kwargs: pytest.fail("early transfer"))
    for specs in (P("z"), {"a": P()}, {"a": P(), "b": None}):
        with pytest.raises(ValueError, match="tree"):
            solvax.place_by_spec(data, mesh, specs)
    for bad in (P("z"), P("missing"), P("z", "z"), P(None, None, "z"), "z"):
        with pytest.raises(ValueError, match=r"\['b'\]"):
            solvax.place_by_spec(data, mesh, {"a": P("z"), "b": bad})
    with pytest.raises(ValueError, match="mesh"):
        solvax.place_by_spec(data, None, {"a": P(), "b": P()})
    repeated = Mesh(np.array([jax.devices()[0]] * 2), ("z",))
    with pytest.raises(ValueError, match="distinct"):
        solvax.place_by_spec(data, repeated, {"a": P("z"), "b": P()})


def test_place_by_spec_checks_combined_mesh_axis_size():
    mesh = Mesh(np.array(jax.devices()[:4]).reshape(2, 2), ("x", "y"))
    spec = P(("x", "y"))
    with pytest.raises(ValueError, match="invalid partition"):
        solvax.place_by_spec(np.arange(6), mesh, spec)
    out = solvax.place_by_spec(np.arange(8), mesh, spec)
    assert all(s.data.shape == (2,) for s in out.addressable_shards)
    np.testing.assert_array_equal(out, np.arange(8))


def test_slab_lines_reject_invalid_layout_and_shape_changes():
    from solvax.parallel import map_slab_lines, shard_map

    devices = np.array(jax.devices()[:8])
    mesh = Mesh(devices, ("x",))
    grid = Mesh(devices.reshape(2, 4), ("x", "y"))

    def shorten(lines, index, valid):
        return lines[:-1]

    for layout, shape in ((grid, (8, 3)), (mesh, (8,)), (mesh, (8, 0))):
        with pytest.raises(ValueError, match="one-axis mesh and nonempty slabs"):
            map_slab_lines(shorten, jnp.zeros(shape), layout)

    mapped = shard_map(
        lambda v: map_slab_lines(shorten, v, mesh),
        mesh=mesh, in_specs=P("x"), out_specs=P("x"), check_vma=False,
    )
    with pytest.raises(ValueError, match="preserve the shape"):
        jax.eval_shape(mapped, jax.ShapeDtypeStruct((16, 3), jnp.float32))


_KINDS = {
    "walls": (("dirichlet", "neumann"), "neumann"),
    "held": (("neumann", "dirichlet"), "periodic"),
    "periodic": ("periodic", "dirichlet"),
}


def _flux_operators(planes, kinds, devices):
    rng = np.random.default_rng(planes)
    widths = [rng.uniform(0.5, 1.5, planes), rng.uniform(0.5, 1.5, 3)]
    k, s = rng.uniform(1.0, 4.0, (planes, 3)), rng.uniform(0.1, 1.0, (planes, 3))
    mesh = Mesh(np.array(jax.devices()[:devices]), ("x",))
    whole = flux_form_operator(widths, _KINDS[kinds], k, s, 0.7)
    split = flux_form_operator(widths, _KINDS[kinds], k, s, 0.7, slab_mesh=mesh)
    return whole, split, jnp.asarray(rng.standard_normal((4, planes, 3)))


@pytest.mark.parametrize(
    ("planes", "devices", "kinds"),
    [(12, 4, "walls"), (13, 2, "periodic"), (13, 4, "held"), (5, 4, "periodic"), (5, 4, "walls")],
)
def test_split_flux_operator_matches_one_device(planes, devices, kinds):
    # 13 planes leave the last block short; 5 on 4 devices leave the last device without a plane.
    whole, split, v = _flux_operators(planes, kinds, devices)

    def outputs(op, k, x):
        op = op.with_coefficients(conductivity=k)
        g = op.conductances()
        return g, op.apply(x), op.apply(x, conductances=g), op.solve(x, rtol=1e-13)[0]

    def run(op):
        def loss(k, x):
            return sum(jnp.sum(jnp.sin(a)) for a in jax.tree.leaves(outputs(op, k, x)))

        k = op.conductivity
        return (
            outputs(op, k, v[0]),
            jax.grad(loss, (0, 1))(k, v[0]),
            jax.jvp(lambda k, x: outputs(op, k, x), (k, v[0]), (v[1], v[2])),
            jax.vmap(op.apply)(v),
            jax.vmap(jax.grad(lambda x: jnp.sum(jnp.sin(op.apply(x)))))(v),
        )

    expected, got = jax.jit(lambda: run(whole))(), jax.jit(lambda: run(split))()
    for a, b in zip(jax.tree.leaves(expected), jax.tree.leaves(got), strict=True):
        np.testing.assert_allclose(b, a, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("planes", [32, 31])
def test_split_flux_operator_moves_two_planes_per_application(planes):
    _, op, v = _flux_operators(planes, "walls", 4)

    def moves(times):
        def apply(x, g):
            x = jax.lax.with_sharding_constraint(x, NamedSharding(op.slab_mesh, P("x")))
            for _ in range(times):
                x = jnp.sin(op.apply(x, conductances=g))
            return jnp.sum(x)

        return solvax.parallel.count_collectives(apply, v[0], op.conductances())

    # The difference leaves out what lines up the face arrays (one more plane than cells) once.
    once, twice = moves(1), moves(2)
    assert twice["collective-permute"] - once["collective-permute"] == 2
    assert twice["total"] - once["total"] == 2
    assert twice["all-gather"] == twice["all-to-all"] == 0
    assert _flux_operators(planes, "walls", 1)[1].slab_mesh is None  # one device: the usual path


def test_flux_operator_rejects_a_mesh_with_two_axes():
    mesh = Mesh(np.array(jax.devices()[:4]).reshape(2, 2), ("x", "y"))
    with pytest.raises(ValueError, match="exactly one axis"):
        flux_form_operator([np.ones(4)], ("neumann",), 1.0, 1.0, 1.0, slab_mesh=mesh)


def test_shard_map_jax04_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    import solvax.parallel as parallel_mod

    seen: dict[str, object] = {}

    def fake04(f, *, mesh, in_specs, out_specs, check_rep=True):
        seen.update(mesh=mesh, in_specs=in_specs, out_specs=out_specs, check_rep=check_rep)
        return f

    monkeypatch.setattr(parallel_mod, "_raw_shard_map", fake04)
    fake_mesh = type("M", (), {"axis_names": ("x", "y")})()
    parallel_mod.shard_map(
        lambda x: x,
        mesh=fake_mesh,
        in_specs=P("x"),
        out_specs=P("x"),
        check_vma=False,
        axis_names=("x", "y"),
    )
    assert seen["check_rep"] is False
    with pytest.raises(ValueError, match="axis_names"):
        parallel_mod.shard_map(
            lambda x: x, mesh=fake_mesh, in_specs=P("x"), out_specs=P("x"), axis_names=("x",)
        )


def test_shard_map_live_multidevice_axis_names_check_vma_and_ad() -> None:
    import subprocess
    import sys

    script = """
import inspect, jax, jax.numpy as jnp, numpy as np
from jax.sharding import Mesh, PartitionSpec as P
import solvax, solvax.parallel as parallel_mod
jax.config.update("jax_enable_x64", True)
devs = np.array(jax.devices()[:4])

# 1. Real 2x2 mesh: strict axis_names subset on JAX 0.6+, ValueError + full mesh on JAX 0.4
mesh2d = Mesh(devs.reshape(2, 2), ("x", "y"))
arr = jnp.arange(16.0).reshape(4, 4)
supports_axis_names = "axis_names" in inspect.signature(parallel_mod._raw_shard_map).parameters
if supports_axis_names:
    by_x = jax.jit(solvax.shard_map(
        lambda z: z + jax.lax.psum(z, "x"),
        mesh=mesh2d, in_specs=P("x", None), out_specs=P("x", None), axis_names=("x",),
    ))
    expected_x = arr + jnp.concatenate([arr[:2] + arr[2:], arr[:2] + arr[2:]], axis=0)
    assert jnp.allclose(by_x(arr), expected_x)
else:
    try:
        solvax.shard_map(
            lambda z: z,
            mesh=mesh2d, in_specs=P("x", None), out_specs=P("x", None), axis_names=("x",),
        )
    except ValueError as exc:
        assert "axis_names" in str(exc)
    else:
        raise AssertionError("JAX 0.4 should reject strict axis_names subset")
    full_fn = jax.jit(solvax.shard_map(
        lambda z: z + jax.lax.psum(z, "x"),
        mesh=mesh2d, in_specs=P("x", "y"), out_specs=P("x", "y"), axis_names=("x", "y"),
    ))
    expected_full = arr + jnp.concatenate([arr[:2] + arr[2:], arr[:2] + arr[2:]], axis=0)
    assert jnp.allclose(full_fn(arr), expected_full)

# 2. Public default check_vma=True catches invalid replication
mesh1d = Mesh(devs, ("x",))
bad = solvax.shard_map(lambda z: z, mesh=mesh1d, in_specs=P("x"), out_specs=P())
try:
    bad(jnp.arange(4.0))
except ValueError as exc:
    msg = str(exc).lower()
    keys = ("replicated", "replication", "vma", "check_rep", "varying")
    assert any(tok in msg for tok in keys), msg
else:
    raise AssertionError("check_vma=True should reject unreduced shard-varying output")

# 3. 4-device primal, JVP, and VJP parity with explicit check_vma=False
x = jnp.linspace(0.2, 1.5, 64)
v = jnp.sin(x)
def local(z):
    left = jax.lax.ppermute(z, "x", [(i, (i + 1) % 4) for i in range(4)])
    mean = jax.lax.psum(jnp.sum(z), "x") / 64.0
    return z * z + 0.25 * left + mean
fn = jax.jit(
    solvax.shard_map(local, mesh=mesh1d, in_specs=P("x"), out_specs=P("x"), check_vma=False)
)
ref = lambda z: z * z + 0.25 * jnp.roll(z, 16) + jnp.mean(z)
y_got, dy_got = jax.jvp(fn, (x,), (v,))
y_ref, dy_ref = jax.jvp(ref, (x,), (v,))
_, vjp_got = jax.vjp(fn, x)
_, vjp_ref = jax.vjp(ref, x)
assert float(jnp.max(jnp.abs(y_got - y_ref))) < 1e-13
assert float(jnp.max(jnp.abs(dy_got - dy_ref))) < 1e-13
assert float(jnp.max(jnp.abs(vjp_got(v)[0] - vjp_ref(v)[0]))) < 1e-12
print("LIVE-OK")
"""
    env = dict(
        os.environ, XLA_FLAGS="--xla_force_host_platform_device_count=4", JAX_PLATFORM_NAME="cpu"
    )
    res = subprocess.run(
        [sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=180
    )
    assert res.returncode == 0, res.stderr[-2000:]
    assert "LIVE-OK" in res.stdout
