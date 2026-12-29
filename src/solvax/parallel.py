"""Explicit sharding helpers for independent numerical batches."""

from __future__ import annotations

import inspect
import math
import multiprocessing
import os
from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial
from operator import index
from pathlib import Path
from typing import Any, TypeVar

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

try:
    from jax import shard_map as _raw_shard_map
except ImportError:  # JAX 0.4
    # A conditional import of the same name is a redefinition to a static
    # checker, which cannot know only one branch runs.
    from jax.experimental.shard_map import (  # type: ignore[no-redef]
        shard_map as _raw_shard_map,
    )


def shard_map(
    f: Callable[..., Any],
    *,
    mesh: Mesh,
    in_specs: Any,
    out_specs: Any,
    check_vma: bool = True,
    axis_names: Iterable[str] | None = None,
) -> Callable[..., Any]:
    """Wrap JAX's ``shard_map`` across JAX 0.4, 0.6, and 0.12 releases.

    Args:
        f: Local per-shard callable.
        mesh: Device mesh.
        in_specs: Input partition specs.
        out_specs: Output partition specs.
        check_vma: Enable varying-axis check (default True, mapped to ``check_rep`` on JAX 0.4).
        axis_names: Mesh axes to map (converted to ``frozenset``, supported on JAX 0.6+).

    Returns:
        Global callable executing ``f`` per shard.
    """
    params = inspect.signature(_raw_shard_map).parameters
    kwargs: dict[str, Any] = {"mesh": mesh, "in_specs": in_specs, "out_specs": out_specs}
    if "check_vma" in params:
        kwargs["check_vma"] = check_vma
    elif "check_rep" in params:
        kwargs["check_rep"] = check_vma
    if axis_names is not None:
        names = frozenset(axis_names)
        if "axis_names" in params:
            kwargs["axis_names"] = names
        elif names != frozenset(mesh.axis_names):
            raise ValueError("Installed JAX does not support axis_names subsetting in shard_map")
    return _raw_shard_map(f, **kwargs)

InputT = TypeVar("InputT")
OutputT = TypeVar("OutputT")

_CGROUP_ROOT = "/sys/fs/cgroup"
_PROC = "/proc"
_SCHEDULER_CPU_VARIABLES = ("SLURM_CPUS_PER_TASK", "PBS_NP", "NSLOTS", "LSB_DJOB_NUMPROC")


def _cgroup_cpus() -> int | None:
    """CPU quota of this cgroup rounded up, or ``None`` when there is none."""
    root = Path(_CGROUP_ROOT)
    try:
        quota, period = (root / "cpu.max").read_text().split()
    except (OSError, ValueError):
        try:
            quota = (root / "cpu" / "cpu.cfs_quota_us").read_text()
            period = (root / "cpu" / "cpu.cfs_period_us").read_text()
        except OSError:
            return None
    try:  # An unlimited quota reads "max" on v2 and -1 on v1.
        quota_us, period_us = int(quota), int(period)
    except ValueError:
        return None
    return math.ceil(quota_us / period_us) if quota_us > 0 and period_us > 0 else None


def available_cpus() -> int:
    """CPUs this process may use: the smallest limit that applies to it.

    Takes the minimum of ``os.cpu_count()``, the scheduler affinity mask, the
    cgroup CPU quota, and the Slurm, PBS, SGE and LSF allocation variables.
    Unset or malformed limits are ignored. The result is at least 1.

    Returns:
        The CPU count as a positive ``int``.
    """
    affinity = getattr(os, "sched_getaffinity", None)
    values = (os.environ.get(name, "") for name in _SCHEDULER_CPU_VARIABLES)
    limits = [
        os.cpu_count() or 1,
        len(affinity(0)) if affinity else None,
        _cgroup_cpus(),
        *(int(value) for value in values if value.isdecimal() and int(value) > 0),
    ]
    return max(min(limit for limit in limits if limit is not None), 1)


def _cgroup_memory_room(local_tasks: int) -> int | None:
    """Smallest per-task headroom across this process's cgroup and its parents."""
    try:
        lines = Path(_PROC, "self", "cgroup").read_text().splitlines()
    except OSError:
        return None
    rooms = []
    for line in lines:
        _, controllers, path = line.split(":", 2)
        if controllers == "":  # cgroup v2
            base, names = Path(_CGROUP_ROOT), ("memory.max", "memory.current")
        elif "memory" in controllers.split(","):
            base = Path(_CGROUP_ROOT) / "memory"
            names = ("memory.limit_in_bytes", "memory.usage_in_bytes")
        else:
            continue
        parts = Path(path).parts[1:]
        for depth in range(len(parts), -1, -1):
            try:  # an unlimited v2 group reads "max"
                limit, used = (int((base.joinpath(*parts[:depth]) / f).read_text()) for f in names)
            except (OSError, ValueError):
                continue
            # Slurm places task_N below step_N (sometimes with an intervening user group).
            name = parts[depth - 1] if depth else ""
            own = (
                name.startswith("task_")
                and name[5:].isdecimal()
                and any(part.startswith("step_") for part in parts[:depth])
            )
            rooms.append((limit - used) // (1 if own else local_tasks))
    return max(min(rooms), 0) if rooms else None


def _host_memory(local_tasks: int) -> int | None:
    """Free host bytes after sharing node-wide limits among local tasks."""
    free = None
    try:
        for line in Path(_PROC, "meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                free = int(line.split()[1]) * 1024
    except OSError:
        try:
            import psutil

            free = int(psutil.virtual_memory().available)
        except ImportError:
            pass
    try:
        pages = Path(_PROC, "self", "statm").read_text().split()
        page_size = os.sysconf("SC_PAGE_SIZE")
        virtual, resident = (int(count) * page_size for count in pages[:2])
    except (OSError, ValueError):
        virtual = resident = 0
    shared_rooms = [free]
    totals = []
    try:
        import resource

        for name, used in (("RLIMIT_AS", virtual), ("RLIMIT_RSS", resident)):
            limit = resource.getrlimit(getattr(resource, name))[0]
            if limit != resource.RLIM_INFINITY:
                totals.append((limit, used))
    except (ImportError, AttributeError, ValueError):
        pass
    node = os.environ.get("SLURM_MEM_PER_NODE", "")
    per_cpu = os.environ.get("SLURM_MEM_PER_CPU", "")
    if node.isdecimal() and int(node) > 0:  # megabytes
        shared_rooms.append(max(int(node) * 2**20 - resident, 0))
    elif per_cpu.isdecimal() and int(per_cpu) > 0:
        cpus = available_cpus()
        per_task = os.environ.get("SLURM_CPUS_PER_TASK", "")
        if local_tasks > 1 and not (per_task.isdecimal() and int(per_task) > 0):
            # Affinity and the cgroup quota can cover the whole allocation.
            node_cpus = os.environ.get("SLURM_CPUS_ON_NODE", "")
            shared_cpus = int(node_cpus) if node_cpus.isdecimal() and int(node_cpus) > 0 else cpus
            cpus = min(cpus, max(shared_cpus // local_tasks, 1))
        totals.append((int(per_cpu) * 2**20 * cpus, resident))
    rooms = [room // local_tasks for room in shared_rooms if room is not None]
    if (cgroup := _cgroup_memory_room(local_tasks)) is not None:
        rooms.append(cgroup)
    rooms.extend(max(total - used, 0) for total, used in totals)
    return min(rooms) if rooms else None


def available_memory(device: Any = None, *, local_tasks: int = 1) -> int | None:
    """Free bytes on ``device``, or ``None`` when nothing trustworthy is measurable.

    An accelerator reports ``bytes_limit - bytes_in_use`` from ``memory_stats()``,
    and ``None`` if that fails. These stats cover the current process's allocator.
    The host (``device`` ``None`` or a CPU) divides shared headroom by ``local_tasks``.
    This includes ``MemAvailable`` (with ``psutil`` as a fallback), shared cgroup limits
    (excluding Slurm task groups), and ``SLURM_MEM_PER_NODE`` less this process's resident size.
    The host returns the smallest of those shares and the remaining per-process
    budgets. It subtracts virtual memory size from a finite ``RLIMIT_AS`` and
    resident size from a finite ``RLIMIT_RSS``. Without a Slurm per-node limit,
    it also subtracts resident size from ``SLURM_MEM_PER_CPU`` times :func:`available_cpus`.
    If process sizes are unavailable, both deductions default to zero.
    With multiple local tasks and no ``SLURM_CPUS_PER_TASK``, the CPU count is
    capped at a share of ``SLURM_CPUS_ON_NODE`` (or the visible CPUs), at least one.

    Pass the result to :func:`solvax.auto_chunk_size` as ``max_memory_bytes``.

    Args:
        device: a ``jax.Device``, or ``None`` for the host regardless of JAX's
            default device.
        local_tasks: number of cooperating processes on this host, including
            this one. Only used for host memory.

    Returns:
        Free bytes, or ``None``.

    Raises:
        ValueError: If ``local_tasks`` is less than one for host memory.
    """
    if device is None or getattr(device, "platform", "cpu") == "cpu":
        local_tasks = index(local_tasks)
        if local_tasks < 1:
            raise ValueError("local_tasks must be positive")
        return _host_memory(local_tasks)
    try:
        stats = device.memory_stats() or {}
    except Exception:  # a backend without memory statistics
        return None
    limit = stats.get("bytes_limit")
    return max(int(limit) - int(stats.get("bytes_in_use", 0)), 0) if limit else None


def map_independent(
    fn: Callable[[InputT], OutputT],
    items: Iterable[InputT],
    *,
    workers: int | None = None,
    executor: str = "thread",
    return_exceptions: bool = False,
) -> list[Any]:
    """Apply ``fn`` to independent Python tasks, keeping the input order.

    Use it for work that cannot share one compiled program, such as whole
    solves or file-backed cases. For array batches use :func:`shard_batch` or
    :func:`~solvax.autodiff.chunk_map`.

    Args:
        fn: Per-item computation sharing no mutable state with the others.
        items: Tasks; consumed once.
        workers: Pool size, clamped to ``[1, len(items)]``. ``None`` uses
            :func:`available_cpus`.
        executor: ``"thread"`` overlaps GIL-releasing work such as XLA
            execution; one worker runs inline. JAX context managers such as
            ``enable_x64`` are thread-local and do not reach pool threads.
            ``"process"`` always starts ``spawn`` children, even for one
            worker, because forking an initialized JAX is unsafe and a child
            may then change its own device environment. ``fn`` and the items
            must be picklable, and ``fn`` should return host data.
        return_exceptions: Put a raised ``Exception`` in that item's slot
            instead of raising the first one in input order and cancelling
            tasks that have not started.

    Returns:
        One result per item, in input order.

    Raises:
        ValueError: If ``executor`` is unknown.
    """
    if executor not in ("thread", "process"):
        raise ValueError(f"executor must be 'thread' or 'process', got {executor!r}")
    tasks = list(items)
    if not tasks:
        return []
    count = max(1, min(available_cpus() if workers is None else int(workers), len(tasks)))

    def collect(calls: Iterable[Callable[[], Any]]) -> list[Any]:
        results: list[Any] = []
        for call in calls:
            try:
                results.append(call())
            except Exception as error:
                if not return_exceptions:
                    raise
                results.append(error)
        return results

    if executor == "thread" and count == 1:
        return collect(partial(fn, task) for task in tasks)
    with (
        ThreadPoolExecutor(count)
        if executor == "thread"
        else ProcessPoolExecutor(count, mp_context=multiprocessing.get_context("spawn"))
    ) as pool:
        try:
            return collect([pool.submit(fn, task).result for task in tasks])
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            raise


def shard_batch(
    local_function: Callable[[InputT], OutputT],
    *,
    mesh: Mesh,
    input_rank: int,
    output_rank: int,
    output_batch_axis: int = 0,
    axis_name: str = "device",
    check_vma: bool = False,
) -> Callable[[InputT], OutputT]:
    """Run independent batch shards without compiler-inserted replication.

    ``local_function`` receives only the batch items owned by one device. Its
    input batch axis is axis 0. The returned global function accepts an array
    whose batch axis is sharded over ``mesh`` and returns an array with the
    corresponding output batch axis sharded over the same mesh.

    This small wrapper is useful when ordinary ``jax.jit`` sharding propagates
    through a program but still replicates expensive batched work. It uses
    :func:`jax.shard_map` to make the per-device execution contract explicit.

    Args:
        local_function: Numerical program for one device's local batch.
        mesh: JAX device mesh containing ``axis_name``.
        input_rank: Rank of the global input array.
        output_rank: Rank of the global output array.
        output_batch_axis: Batch-axis position in the output.
        axis_name: Mesh axis that partitions the batch.
        check_vma: Turn on JAX's varying-axis type check (``check_rep`` on
            JAX 0.4). Off by default: the check rejects correct batch programs
            (a right-hand side that is not mapped while the operator is,
            ``fixed_work`` loops, loop carries started from constants on JAX
            0.6, derivatives with respect to replicated values the local
            program closes over, ``while_loop`` on JAX 0.4). Turning it off
            changes no result and inserts no collective.

    Returns:
        A global function with the same call signature as ``local_function``.

    Raises:
        ValueError: If a rank, axis, or mesh setting is invalid.
    """
    if input_rank < 1:
        raise ValueError("input_rank must be at least 1")
    if output_rank < 1:
        raise ValueError("output_rank must be at least 1")
    if not -output_rank <= output_batch_axis < output_rank:
        raise ValueError(f"output_batch_axis must index an output with rank {output_rank}")
    normalized_output_axis = output_batch_axis % output_rank
    if axis_name not in mesh.axis_names:
        raise ValueError(f"mesh has no axis named {axis_name!r}")

    input_spec = P(axis_name, *([None] * (input_rank - 1)))
    output_axes: list[str | None] = [None] * output_rank
    output_axes[normalized_output_axis] = axis_name
    output_spec = P(*output_axes)
    return shard_map(
        local_function,
        mesh=mesh,
        in_specs=input_spec,
        out_specs=output_spec,
        check_vma=check_vma,
    )


def _sharded_map(local_function: Callable, xs: Any, mesh: Mesh) -> Any:
    """Run ``local_function`` per device over ``xs``, whose axis 0 is the batch.

    The tail repeats the last item so that every shard has one shape, which
    keeps the padded items valid inputs; their results are dropped.
    """
    if len(mesh.axis_names) != 1:
        raise ValueError(f"mesh must have one axis, got {mesh.axis_names}")
    axis_name = mesh.axis_names[0]
    leaves = jax.tree.leaves(xs)
    size = jnp.shape(leaves[0])[0]
    padding = -size % mesh.shape[axis_name]

    def pad(leaf):
        leaf = jnp.asarray(leaf)
        return jnp.concatenate([leaf, jnp.repeat(leaf[-1:], padding, axis=0)], axis=0)

    mapped = shard_batch(
        local_function,
        mesh=mesh,
        input_rank=1,
        output_rank=1,
        axis_name=axis_name,
        check_vma=False,
    )
    return jax.tree.map(lambda leaf: leaf[:size], mapped(jax.tree.map(pad, xs)))


def slab_mesh(size: int, *, devices: Any = None, axis_name: str = "slab") -> Mesh | None:
    """One-axis device mesh that splits ``size`` equal slabs.

    Args:
        size: Number of slabs along the array axis to be split.
        devices: Devices to use; ``None`` means ``jax.devices()``.
        axis_name: Name of the mesh axis.

    Returns:
        A 1-D :class:`jax.sharding.Mesh`, or ``None`` for a single device.

    Raises:
        ValueError: If ``size`` is not divisible by the device count.
    """
    devices = list(jax.devices() if devices is None else devices)
    if size < 1 or not devices:
        raise ValueError("slab_mesh requires a positive size and at least one device")
    if len(devices) == 1:
        return None
    if size % len(devices):
        raise ValueError(f"size {size} is not divisible by the {len(devices)} devices")
    return Mesh(devices, (axis_name,))


def place(tree: Any, mesh: Mesh | None, axis: int) -> Any:
    """Place the leaves of ``tree`` on ``mesh``, split along array axis ``axis``.

    A leaf is split when it has more than ``axis`` dimensions and its size on
    that axis divides by the mesh size; every other leaf is replicated.
    For mandatory splits or mixed axes use :func:`place_by_spec`.

    Args:
        tree: Pytree of arrays.
        mesh: One-axis mesh from :func:`slab_mesh`; ``None`` returns ``tree``.
        axis: Array axis split over the mesh.

    Returns:
        The tree with each leaf committed to its sharding.
    """
    if mesh is None:
        return tree
    name, size = mesh.axis_names[0], mesh.devices.size

    def put(leaf):
        shape = jnp.shape(leaf)
        dim = axis if axis >= 0 else len(shape) + axis
        split = 0 <= dim < len(shape) and shape[dim] % size == 0
        spec = P(*([None] * dim), name) if split else P()
        return jax.device_put(leaf, NamedSharding(mesh, spec))

    return jax.tree.map(put, tree)


def place_by_spec(tree: Any, mesh: Mesh, specs: Any) -> Any:
    """Commit each array to its requested partition or raise before transfer.

    Supply a concrete mesh, even for one device, and one PartitionSpec per
    array. Use an empty PartitionSpec for intentional replication. For example,
    a field shaped (nx, ny, nz) and blocks shaped (nz, m, m) share z owners::

        from jax.sharding import PartitionSpec as P

        field, blocks, scale = place_by_spec(
            (field, blocks, scale), mesh, (P(None, None, "z"), P("z"), P())
        )

    This controls placement at the call site. For a later compiled step,
    specify ``out_shardings`` on ``jax.jit`` to require an output layout.
    Place the full batch outside ``jax.vmap``. Inside a mapped function
    validation sees an example shape, but placement can split the batch.
    Inspect each result's ``sharding.devices_indices_map(shape)`` for ownership.

    Args:
        tree: Pytree of arrays to place.
        mesh: Concrete mesh of distinct devices.
        specs: Matching pytree with one PartitionSpec per leaf.

    Returns:
        Arrays with the requested sharding in the original tree structure.
    """
    if not isinstance(mesh, Mesh):
        raise ValueError("mesh must be a concrete JAX Mesh")
    if len(set(mesh.devices.flat)) != mesh.devices.size:
        raise ValueError("mesh devices must be distinct")
    structure: object = jax.tree.structure(tree)
    if structure != jax.tree.structure(specs):
        raise ValueError("specs must match the array tree exactly")

    def checked(path, leaf, spec):
        shape = jnp.shape(leaf)
        where = jax.tree_util.keystr(path) or "<root>"
        if not isinstance(spec, P) or len(spec) > len(shape):
            raise ValueError(f"expected a compatible PartitionSpec at {where} for shape {shape}")
        try:
            sharding = NamedSharding(mesh, spec)
            sharding.shard_shape(shape)
        # Some JAX versions raise a private DuplicateSpecError directly from Exception.
        except Exception as exc:
            raise ValueError(f"invalid partition at {where} for shape {shape}: {exc}") from exc
        return sharding

    shardings = jax.tree_util.tree_map_with_path(checked, tree, specs)
    return jax.device_put(tree, shardings)


def axis_inner_product(axis_name: str | tuple[str, ...], weights: Any = None):
    """Inner product for Krylov solves running inside ``shard_map``.

    Inside a ``shard_map`` region every operand leaf is a local shard, so
    the default inner product would return a partial sum. This helper
    computes the local Hermitian product and completes it with
    ``lax.psum`` over ``axis_name``, which makes :func:`solvax.gmres`,
    :func:`solvax.gcrot`, and :func:`solvax.newton_krylov` correct
    per-shard: pass it as ``inner_product=``.

    Args:
        axis_name: The mesh axis, or tuple of axes, the caller's ``shard_map``
            binds; a field sharded over several axes reduces over all of them.
        weights: Optional real weights with the structure of the operands,
            given as local shards (build the inner product inside the mapped
            function). The product is ``sum conj(left) * weights * right``:
            cell volumes for a finite-volume norm, zeros to mask inactive cells.

    Note:
        Call ``shard_map`` with ``check_vma=False`` around a solver using
        this inner product (the flag is spelled ``check_rep`` on JAX
        0.4): the Krylov basis carry starts replicated and becomes
        shard-varying inside the iteration, which the varying-axis type
        checker rejects even though the computation is correct.

    Returns:
        A callable ``inner(left, right) -> scalar`` with the global value
        on every shard.
    """

    def inner(left, right):
        if weights is not None:
            right = jax.tree.map(jnp.multiply, weights, right)
        products = jax.tree.leaves(jax.tree.map(jnp.vdot, left, right))
        local = sum(products[1:], products[0])
        return jax.lax.psum(local, axis_name)

    return inner


def map_slab_lines(
    transform: Callable, slab: jax.Array, mesh: Mesh,
) -> jax.Array:
    """Apply a local transform to complete lines along a distributed first axis.

    Call inside a shard map over a one-dimensional mesh. One all-to-all
    assembles complete lines, and a second restores the original partition.
    No collective is needed inside the transform.

    The enclosing shard map must use the mesh axis on dimension zero in
    both input and output specs, for example ``P("x")`` on a mesh named
    ``x``. The local slab carries no global layout information. Splitting
    a transverse dimension joins unrelated lines. Replication duplicates
    the line along its length and can produce different values on replicas
    if replication checks are disabled.

    For a strict call boundary, use the same ``NamedSharding(mesh, P("x"))``
    for ``jax.jit`` input and output shardings around that map. This rejects
    committed arrays with incompatible layouts. Host arrays may still be
    placed automatically.

    Args:
        transform: Function of (lines, indices, valid) returning the same shape
            as lines. Columns index flattened transverse coordinates in C order.
            Padded columns are zero with index zero and valid=False. Keep the
            arithmetic finite there, including in the derivative.
        slab: Local array of shape ``(local_length, *transverse)``.
        mesh: The one-axis mesh used by the enclosing shard map.

    Returns:
        Local transformed slab in the input layout.
    """
    if len(mesh.axis_names) != 1 or slab.ndim < 2 or not all(slab.shape):
        raise ValueError("expected a one-axis mesh and nonempty slabs with transverse axes")
    axis = mesh.axis_names[0]
    size = math.prod(slab.shape[1:])
    flat = slab.reshape(slab.shape[0], size)
    flat = jnp.pad(flat, ((0, 0), (0, -size % mesh.size)))
    lines = jax.lax.all_to_all(flat, axis, split_axis=1, concat_axis=0, tiled=True)
    index = jax.lax.axis_index(axis) * lines.shape[1] + jnp.arange(lines.shape[1])
    valid = index < size
    result = transform(lines, jnp.where(valid, index, 0), valid)
    if result.shape != lines.shape:
        raise ValueError("line transform must preserve the shape of the lines")
    back = jax.lax.all_to_all(result, axis, split_axis=0, concat_axis=1, tiled=True)
    return back[:, :size].reshape(slab.shape)


_COLLECTIVES = ("all-gather", "all-to-all", "all-reduce", "reduce-scatter", "collective-permute")


def count_collectives(fn: Callable, *args: Any) -> dict[str, int]:
    """Count cross-device collectives in the compiled HLO of ``jax.jit(fn)(*args)``.

    Use it in tests to bound communication. The counts are static instructions
    in the HLO text: a collective inside a loop counts once, and message sizes
    are not measured. The text form depends on the backend.

    Args:
        fn: The function to compile.
        args: Example arguments, placed as the function will be called.

    Returns:
        A count for each of ``all-gather``, ``all-to-all``, ``all-reduce``,
        ``reduce-scatter`` and ``collective-permute``, plus ``"total"``. Async
        pairs (``-start``/``-done``) count once.

    Raises:
        RuntimeError: If the backend exposes no HLO text.
    """
    text = jax.jit(fn).lower(*args).compile().as_text()
    if not text or not text.strip():
        raise RuntimeError("Compiled HLO text is unavailable on this backend")
    counts = dict.fromkeys(_COLLECTIVES, 0)
    for line in text.splitlines():
        for op in _COLLECTIVES:
            if f" {op}(" in line or f" {op}-start(" in line:
                counts[op] += 1
                break
    counts["total"] = sum(counts.values())
    return counts
