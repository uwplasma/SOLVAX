# Native integrators by eduardolneto, adapted from uwplasma/ESSOS #187, #189 and #191 (MIT).
"""Independent Pallas orbit and split kernels. Callers supply the RHS and kick."""

from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax._src import random as jax_random

from .orbit import _A, _A8, _DENSE8, _ERROR, _ERROR8, _MID, RKSolution, RKStats


def _select_one(value, index, axis):
    """Bit-preserving scalar/slice selection on a kernel-local array."""
    shape = [1] * value.ndim
    shape[axis] = value.shape[axis]
    mask = jnp.arange(value.shape[axis]).reshape(shape) == index
    dtype = {8: jnp.uint64, 4: jnp.uint32, 2: jnp.uint16, 1: jnp.uint8}[value.dtype.itemsize]
    bits = jax.lax.bitcast_convert_type(value, dtype)
    selected = jnp.max(jnp.where(mask, bits, jnp.zeros_like(bits)), axis=axis, keepdims=True)
    return jax.lax.bitcast_convert_type(selected, value.dtype)


def _kernel_is_finite(value):
    """Exact IEEE finite test using primitives supported by older Pallas.

    JAX 0.7.2's Triton backend cannot lower lax.is_finite. Inspecting the
    exponent preserves NaN/infinity rejection without changing the RHS guard.
    Integer bit operations also avoid assumptions about fast float comparisons.
    """
    if value.dtype == jnp.float64:
        unsigned, exponent = jnp.uint64, 0x7FF0000000000000
    elif value.dtype == jnp.float32:
        unsigned, exponent = jnp.uint32, 0x7F800000
    else:
        raise TypeError("The fused trial finite guard supports float32/float64")
    bits = jax.lax.bitcast_convert_type(value, unsigned)
    mask = jnp.asarray(exponent, dtype=unsigned)
    return jax.lax.bitwise_and(bits, mask) != mask


def _pack(values):
    result = jnp.zeros((len(values),), values[0].dtype)
    index = jnp.arange(len(values))
    for i, value in enumerate(values):
        result = jnp.where(index == i, value, result)
    return result


def prepare_orbit_kernel(
    arrays,
    factory,
    speed,
    times,
    dt0,
    rtol,
    atol,
    max_steps,
    *,
    state_size=4,
    method="dopri8",
    adaptive=True,
    num_warps=1,
    interpret=False,
):
    """Prepare a CUDA solver outside jit; return solve(y0, invariant).

    Fixed and adaptive Dopri5/8 share FSAL stages and standard dense output.
    Adaptive acceptance uses the adapter's error blocks and I control. Save
    times do not constrain steps. Each particle stops independently; there is
    no particle chunking or compaction. Numerical equivalence is subject to
    ordinary floating-point changes from a different compiler execution path.
    """
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as plt

    if method not in ("dopri5", "dopri8"):
        raise ValueError("The fused orbit method must be dopri5 or dopri8")
    if not interpret and (
        jax.default_backend() != "gpu"
        or "cuda" not in jax.devices()[0].client.platform_version.lower()
    ):
        raise ValueError("The experimental fused orbit solver requires CUDA")
    if not interpret:
        _register_kernel_placement()
    times = np.asarray(times, dtype=np.float64)
    if (
        times.ndim != 1
        or len(times) < 2
        or not np.isfinite(times).all()
        or times[0] != 0
        or times[-1] <= 0
        or np.any(np.diff(times) < 0)
    ):
        raise ValueError("Save times must be ordered, start at zero and end at a positive time")
    if not (
        np.isfinite(dt0)
        and dt0 > 0
        and np.isfinite(speed)
        and speed > 0
        and np.isfinite(rtol)
        and rtol >= 0
        and np.isfinite(atol)
        and atol > 0
    ):
        raise ValueError("Require positive finite dt0, speed, atol and finite rtol >= 0")
    if (
        isinstance(max_steps, (bool, np.bool_))
        or not isinstance(max_steps, (int, np.integer))
        or not 0 < max_steps <= np.iinfo(np.int32).max
    ):
        raise ValueError("max_steps must be a positive int32 work bound")
    rows, weights, order = (_A, _ERROR, 5) if method == "dopri5" else (_A8, _ERROR8, 8)
    stages = len(weights)
    bank_size = 1 << (stages - 1).bit_length()
    matrix = np.zeros((bank_size, bank_size))
    for i, row in enumerate(rows, 1):
        matrix[i, : len(row)] = row
    coefficients = jnp.asarray(matrix)
    error_weights = jnp.asarray(tuple(weights) + (0.0,) * (bank_size - stages))
    if method == "dopri5":
        dense_matrix = np.zeros((1, bank_size))
        dense_matrix[0, :stages] = np.asarray(_MID)
    else:
        dense_matrix = np.zeros((len(_DENSE8[0]), bank_size))
        dense_matrix[:, :stages] = np.asarray(_DENSE8).T
    dense_coefficients = jnp.asarray(dense_matrix)
    tmax = float(times[-1])
    # Load float64 scalars explicitly. Nested Pallas loops must not infer
    # their device scalar precision from weak Python constant initializers.
    scalars = jnp.asarray(
        [0.0, dt0, tmax, 8 * np.finfo(np.float64).eps * tmax, speed, rtol + atol], jnp.float64
    )
    inputs = tuple(arrays) + (
        coefficients,
        error_weights,
        dense_coefficients,
        jnp.asarray(times),
        scalars,
    )
    nsave = len(times)

    def solve(y0, moment):
        if y0.shape != (state_size,) or y0.dtype != jnp.float64:
            raise ValueError("The fused orbit solver requires a float64 power-of-two state")
        # Validate the birth once with ordinary JAX, outside the persistent
        # loop. Invalid inputs must not spend max_steps rejecting NaN trials.
        initial_level = jnp.asarray(1.0, y0.dtype)
        initial_status = jnp.where(
            jnp.isfinite(y0).all() & jnp.isfinite(moment).all() & jnp.isfinite(initial_level),
            jnp.where(initial_level == 0, 1, 0),
            4,
        ).astype(jnp.int32)

        def kernel(yref, mref, initial_status_ref, *refs):
            (
                *field_refs,
                aref,
                eref,
                dref,
                tsref,
                paramsref,
                ysout,
                tsout,
                yout,
                tout,
                hout,
                statsout,
                statusout,
            ) = refs
            point = yref[...]
            zero, initial_h, final_t, roundoff, particle_speed, budget = (
                paramsref[i] for i in range(6)
            )
            evaluate, estimate, level = factory(field_refs, point, mref[...])

            def finite(value):
                return jnp.min(_kernel_is_finite(value).astype(jnp.int32)) > 0

            def save_loop(condition, write, index):
                # JAX 0.6 cannot discharge Pallas ref reads in while conditions.
                def advance(carry):
                    index = write(carry[0])
                    return index, condition(index)

                return jax.lax.while_loop(lambda c: c[1], advance, (index, condition(index)))[0]

            def dense(y, endpoint, bank, fraction):
                if method == "dopri5":
                    # Same quartic extension as rk._rk45_dense; the padded
                    # bank's last row is not the final FSAL stage.
                    first = _select_one(bank, 0, 0).reshape(state_size)
                    last = _select_one(bank, stages - 1, 0).reshape(state_size)
                    midpoint = jnp.sum(dref[0, :][:, None] * bank, axis=0)
                    delta = endpoint - y
                    a = 2 * (last - first) - 8 * delta + 16 * midpoint
                    b = 5 * first - 3 * last + 14 * delta - 32 * midpoint
                    c = last - 4 * first - 5 * delta + 16 * midpoint
                    value = y + fraction * (first + fraction * (c + fraction * (b + fraction * a)))
                    return jnp.where(fraction == 0, y, jnp.where(fraction == 1, endpoint, value))
                weights = jnp.zeros((bank_size,), point.dtype)
                for power in range(dense_matrix.shape[0]):
                    weights = weights * fraction + dref[power, :]
                value = y + jnp.sum((weights * fraction)[:, None] * bank, axis=0)
                return jnp.where(fraction == 0, y, jnp.where(fraction == 1, endpoint, value))

            def clear(i, _):
                ysout[i, :] = jnp.full((state_size,), jnp.inf, point.dtype)
                tsout[i] = tsref[0] + jnp.inf
                return ()

            jax.lax.fori_loop(0, nsave, clear, ())
            initial_level = zero + 1.0 if level is None else level(point)
            status = jnp.where(
                _kernel_is_finite(initial_level),
                jnp.where(
                    (initial_level == 0) & (initial_status_ref[...] == 0),
                    1,
                    initial_status_ref[...],
                ),
                4,
            ).astype(jnp.int32)

            def initial_save(i):
                ysout[i, :] = point
                tsout[i] = zero
                return i + 1

            index = save_loop(
                lambda i: (status == 0) & (i < nsave) & (tsref[jnp.minimum(i, nsave - 1)] == 0),
                initial_save,
                jnp.asarray(0, jnp.int32),
            )
            indexbank = jnp.arange(bank_size)[:, None]
            # Time, state, FSAL derivative, proposal, event value, status,
            # next save index, trials, accepted trials, rejected trials.
            # Evaluate the first derivative in the stage loop so the compiler
            # sees one RHS body. Cache it even when the first trial is rejected.
            initial = (
                zero,
                point,
                jnp.zeros_like(point),
                initial_h,
                initial_level,
                status,
                index,
                jnp.asarray(0, jnp.int32),
                jnp.asarray(0, jnp.int32),
                jnp.asarray(0, jnp.int32),
            )

            def advance(carry):
                t, y, f0, next_h, old_value, status, index, trials, accepted, rejected = carry
                remaining = final_t - t
                h = jnp.minimum(next_h if adaptive else initial_h, remaining)
                # 0 <= t <= final_t, so max(abs(t), abs(final_t)) is final_t.
                h = jnp.where(remaining - h <= roundoff, remaining, h)
                end_t = jnp.where(h == remaining, final_t, t + h)
                if not adaptive:
                    end_t = jnp.minimum((accepted + 1) * initial_h, final_t)
                    h = end_t - t
                bank = jnp.where(
                    indexbank == 0, h * f0[None, :], jnp.zeros((bank_size, state_size), point.dtype)
                )

                def stage(i, stage_carry):
                    bank, _, first = stage_carry
                    yi = y + jnp.sum(aref[i, :][:, None] * bank, axis=0)
                    fi = evaluate(yi)
                    return (
                        jnp.where(indexbank == i, h * fi[None, :], bank),
                        fi,
                        jnp.where(i == 0, fi, first),
                    )

                bank, f1, f0 = jax.lax.fori_loop(
                    (trials != 0).astype(jnp.int32), np.int32(stages), stage, (bank, f0, f0)
                )
                endpoint = y + jnp.sum(aref[stages - 1, :][:, None] * bank, axis=0)
                embedded = jnp.sum(eref[...][:, None] * bank, axis=0)
                error = estimate(endpoint, embedded, particle_speed) / budget if adaptive else zero
                new_value = old_value if level is None else level(endpoint)
                valid = (
                    finite(endpoint)
                    & finite(bank)
                    & finite(f1)
                    & finite(embedded)
                    & _kernel_is_finite(error)
                    & (error >= 0)
                    & _kernel_is_finite(new_value)
                )
                accept = valid & ((error <= 1) | (not adaptive)) & (end_t > t)
                crossing = accept & (((old_value > 0) != (new_value > 0)) | (new_value == 0))
                factor = jnp.where(
                    valid, jnp.clip(0.9 * jnp.maximum(error, 1e-16) ** (-1 / order), 0.2, 5.0), 0.2
                )
                proposed = h * jnp.where(accept, factor, jnp.minimum(factor, 0.9))
                stuck = (end_t <= t) | (~accept & ((h <= 0) | (t + proposed <= t)))
                if not adaptive:
                    stuck = stuck | ~valid
                # Use explicit int32 arithmetic. On CUDA, nesting the
                # selects for 3/4 under a Boolean select can return 1
                # (event) for a finite step that cannot advance time.
                new_status = stuck.astype(jnp.int32) * (jnp.int32(4) - valid.astype(jnp.int32))

                if level is None:
                    # No event function means no possible root, even for a
                    # rejected step whose trial state is nonfinite.
                    stop_t, stop_y = end_t, endpoint
                else:

                    def bisect(root_carry):
                        lo, hi, i, valid_root = root_carry
                        mid = (lo + hi) / 2
                        value = level(dense(y, endpoint, bank, mid))
                        same = (value > 0) == (old_value > 0)
                        return (
                            jnp.where(same, mid, lo),
                            jnp.where(same, hi, mid),
                            i + 1,
                            valid_root & _kernel_is_finite(value),
                        )

                    lo, hi, _, valid_root = jax.lax.while_loop(
                        lambda c: crossing & c[3] & (c[2] < 52),
                        bisect,
                        (zero, zero + 1.0, jnp.asarray(0, jnp.int32), jnp.asarray(True)),
                    )
                    fraction = (lo + hi) / 2
                    stop_t = jnp.where(crossing, t + fraction * h, end_t)
                    stop_y = jax.lax.cond(
                        crossing,
                        lambda _: dense(y, endpoint, bank, fraction),
                        lambda _: endpoint,
                        None,
                    )
                    # A nonfinite interpolant rejects the crossing and retries from
                    # the previous state with .2*h, matching the deferred root path.
                    root_invalid = crossing & ~valid_root
                    accept = accept & ~root_invalid
                    proposed = jnp.where(root_invalid, 0.2 * h, proposed)
                    root_stuck = (h <= 0) | (t + proposed <= t)
                    new_status = jnp.where(
                        crossing & valid_root,
                        1,
                        jnp.where(root_invalid, jnp.where(root_stuck, 4, 0), new_status),
                    ).astype(jnp.int32)

                def save(i):
                    ysout[i, :] = jnp.where(
                        tsref[i] == end_t, endpoint, dense(y, endpoint, bank, (tsref[i] - t) / h)
                    )
                    tsout[i] = tsref[i]
                    return i + 1

                index = save_loop(
                    lambda i: accept & (i < nsave) & (tsref[jnp.minimum(i, nsave - 1)] <= stop_t),
                    save,
                    index,
                )
                return (
                    jnp.where(accept, stop_t, t),
                    jnp.where(accept, stop_y, y),
                    jnp.where(accept, f1, f0),
                    proposed,
                    jnp.where(accept, new_value, old_value),
                    new_status,
                    index,
                    trials + 1,
                    accepted + accept.astype(jnp.int32),
                    rejected + (~accept).astype(jnp.int32),
                )

            result = jax.lax.while_loop(
                lambda c: (c[0] < final_t) & (c[5] == 0) & (c[7] < max_steps), advance, initial
            )
            t, y, _, h, _, status, _, trials, accepted, rejected = result
            status = jnp.where((t < final_t) & (status == 0), 2, status)
            yout[...], tout[...], hout[...] = y, t, h
            statsout[0], statsout[1], statsout[2] = trials, accepted, rejected
            statusout[...] = status

        shapes = (
            jax.ShapeDtypeStruct((nsave, state_size), y0.dtype),
            jax.ShapeDtypeStruct((nsave,), y0.dtype),
            jax.ShapeDtypeStruct((state_size,), y0.dtype),
            jax.ShapeDtypeStruct((), y0.dtype),
            jax.ShapeDtypeStruct((), y0.dtype),
            jax.ShapeDtypeStruct((3,), jnp.int32),
            jax.ShapeDtypeStruct((), jnp.int32),
        )
        ys, saved, y, t, h, counts, status = pl.pallas_call(
            kernel,
            out_shape=shapes,
            grid=(),
            interpret=interpret,
            compiler_params=plt.CompilerParams(num_warps=num_warps),
        )(y0, moment, initial_status, *inputs)
        return RKSolution(
            saved,
            ys,
            t,
            y,
            status,
            status == 1,
            RKStats(counts[0], counts[1], counts[2]),
            jnp.zeros((0,), y0.dtype),
            h,
        )

    solve.method = method
    return solve


threefry = getattr(jax_random, "threefry2x32", None) or jax_random.prng


def scalar(value, i):
    return _select_one(value, i, 0).reshape(())


pack = _pack


def _draw_normal(key, dim):
    if not jax.config.jax_threefry_partitionable:
        raise ValueError("The exact adapter currently requires partitionable Threefry")

    def word(a, i):
        return _select_one(a, i, 0).reshape(())

    k0, k1 = (word(key, 0), word(key, 1))
    a, b = threefry._threefry2x32_lowering(
        k0, k1, jnp.asarray(0, jnp.uint32), jnp.arange(2, dtype=jnp.uint32), use_rolled_loops=False
    )
    next_key = jnp.where(jnp.arange(2) == 0, word(a, 0), word(b, 0))
    d0, d1 = (word(a, 1), word(b, 1))
    padded = 1 << (dim - 1).bit_length()
    hi, lo = threefry._threefry2x32_lowering(
        d0,
        d1,
        jnp.asarray(0, jnp.uint32),
        jnp.arange(padded, dtype=jnp.uint32),
        use_rolled_loops=False,
    )
    bits = hi.astype(jnp.uint64) << jnp.uint64(32) | lo.astype(jnp.uint64)
    unit = (
        jax.lax.bitcast_convert_type(
            bits >> jnp.uint64(12) | jnp.uint64(4607182418800017408), jnp.float64
        )
        - 1.0
    )
    lower = np.nextafter(np.float64(-1.0), np.float64(0.0))
    uniform = jnp.maximum(lower, unit * (1.0 - lower) + lower)
    return (next_key, jnp.sqrt(jnp.asarray(2.0, jnp.float64)) * jax.lax.erf_inv(uniform))


@lru_cache(None)
def _register_kernel_placement():
    """Lower unspecified JAX placement as identity on already resident values."""
    from jax._src.dispatch import device_put_p
    from jax._src.pallas.triton import lowering

    # JAX 0.12 can emit fmuladd inside a nested polynomial lowering.
    # Register the missing CUDA operation only on backends that lack it.
    fma = getattr(lax, "fmuladd_p", None)
    if fma is not None and fma not in lowering.triton_lowering_rules:
        lowering.register_lowering(fma)(
            lowering._make_dispatch_table(
                "fmuladd",
                cuda=[
                    lowering._Extern([jnp.float64] * 3, "__nv_fma", jnp.float64),
                    lowering._Extern([jnp.float32] * 3, "__nv_fmaf", jnp.float32),
                ],
            )
        )
    if device_put_p in lowering.triton_lowering_rules:
        return lowering.triton_lowering_rules[device_put_p]

    @lowering.register_lowering(device_put_p)
    def placement(ctx, *values, **parameters):
        if any(v is not None for name in ("devices", "srcs") for v in parameters.get(name, ())):
            raise NotImplementedError(
                "explicit device transfers are unsupported inside native GPU kernels"
            )
        return values

    return placement


def prepare_split_kernel(
    arrays,
    factory,
    times,
    *,
    adaptive,
    dt0,
    dtmax,
    speed,
    tolerance=1e-09,
    noise_dim=2,
    max_steps=100000,
    max_orbit_steps=10000,
    max_pending=64,
    warps=1,
    state_size=8,
    bank_components=8,
    orbit_dt0=None,
    final_time=None,
    align_orbit=False,
    interpret=False,
    record=False,
    adjoint_checkpoint_steps=16,
    adjoint_orbit_checkpoint_steps=16,
    adjoint_max_accepted_steps=None,
    adjoint_max_orbit_steps=None,
    collision_indices=None,
):
    """Persistent particle loop; factory also supplies the optional predictor."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as plt

    if not interpret:
        _register_kernel_placement()
    times = jnp.asarray(times, jnp.float64)
    nsave, stages, bank_size = (len(times), len(_ERROR8), 16)
    matrix = np.zeros((bank_size, bank_size))
    for i, row in enumerate(_A8, 1):
        matrix[i, : len(row)] = row
    dense = np.zeros((len(_DENSE8[0]), bank_size))
    dense[:, :stages] = np.asarray(_DENSE8).T
    inputs = tuple(arrays) + (
        jnp.asarray(matrix),
        jnp.asarray(dense),
        jnp.asarray(tuple(_ERROR8) + (0.0,) * (bank_size - stages)),
        jnp.asarray(times),
        jnp.asarray(
            [
                0.0,
                dt0,
                dtmax,
                times[-1] if final_time is None else final_time,
                speed,
                2 * tolerance,
                dt0 if orbit_dt0 is None else orbit_dt0,
            ],
            jnp.float64,
        ),
    )
    capacity = max_pending if adaptive else 1
    noise_size = 1 << (noise_dim - 1).bit_length()

    if record:
        from .native_ad import _SplitCheckpointTape, _TapeView

        outer_capacity = min(max_steps, adjoint_max_accepted_steps or max_steps)
        inner_capacity = adjoint_max_orbit_steps or max_steps
        inner_segment = adjoint_orbit_checkpoint_steps
        outer_segment = adjoint_checkpoint_steps
        if collision_indices is None:
            node_capacity = (
                (inner_capacity + inner_segment - 1) // inner_segment + outer_capacity - 1
            )
            derivative_capacity = node_capacity
        else:
            nonempty_maps = min(outer_capacity, inner_capacity)
            node_capacity = nonempty_maps + (inner_capacity - nonempty_maps) // inner_segment
            derivative_capacity = (inner_capacity - 1) // inner_segment
        endpoint_size = 8 if collision_indices is None else len(collision_indices)

        def shape(dims, dtype=jnp.float64):
            return jax.ShapeDtypeStruct(dims, dtype)

        tape_shapes = _SplitCheckpointTape(
            shape((outer_capacity, 2)),
            shape((outer_capacity, noise_dim)),
            shape((outer_capacity,), jnp.bool_),
            shape((outer_capacity + 1,), jnp.int32),
            shape((inner_capacity, 2)),
            shape((outer_capacity,)),
            shape(((outer_capacity + outer_segment - 1) // outer_segment, 8)),
            shape((), jnp.int32),
            shape((), jnp.int32),
            shape((), jnp.int32),
            shape((), jnp.int32),
            shape((), jnp.int32),
            shape((outer_capacity + 1,), jnp.int32),
            shape((node_capacity, 8)),
            shape((derivative_capacity, 8)),
            shape((outer_capacity, endpoint_size)),
            shape((), jnp.int32),
        )
        padded_tape_shapes = tuple(
            shape(tuple(1 << max(size - 1, 0).bit_length() for size in value.shape), value.dtype)
            for value in tape_shapes
        )
        tape_layout = []
        bank_sizes = [0, 0]
        for spec in padded_tape_shapes:
            bank = 0 if jnp.issubdtype(spec.dtype, jnp.floating) else 1
            tape_layout.append((bank, bank_sizes[bank], spec.shape))
            bank_sizes[bank] += int(np.prod(spec.shape))
        bank_sizes = [((size + 127) // 128) * 128 for size in bank_sizes]
        tape_bank_shapes = (shape((bank_sizes[0],)), shape((bank_sizes[1],), jnp.int32))

    def solve(initial, key):

        def kernel(yref, kref, *refs):
            if record:
                banks = refs[-2:]
                refs = refs[:-2]
                tape_refs = {
                    name: _TapeView(banks[bank], offset, shape_)
                    for name, (bank, offset, shape_) in zip(
                        _SplitCheckpointTape._fields, tape_layout, strict=False
                    )
                }
                for ref, size in zip(banks, bank_sizes, strict=False):

                    def clear(i, _, ref=ref):
                        ref[i * 128 + jnp.arange(128)] = jnp.zeros((128,), ref.dtype)

                    jax.lax.fori_loop(0, size // 128, clear, None)
                tape_refs["fractions"][...] = jnp.ones(tape_refs["fractions"].shape, jnp.float64)
            (
                *data,
                aref,
                dref,
                eref,
                tsref,
                pref,
                ysout,
                yout,
                tout,
                statsout,
                statusout,
                ends,
                increments,
            ) = refs
            y0 = yref[...]
            zero, first_h, ceiling, final_t, birth_speed, budget, first_orbit_h = (
                pref[i] for i in range(7)
            )
            operations = factory(data, y0)
            rhs, kick, norm, level = operations[:4]
            step_limit = operations[4] if len(operations) == 5 else None

            def dynamic_rhs(y):
                value = rhs(y)
                return (
                    pack(tuple(scalar(value, i) for i in range(4)))
                    if bank_components == 4
                    else value
                )

            def expand(value):
                return (
                    pack(tuple(scalar(value, i) for i in range(4)) + (zero, zero, zero, zero))
                    if bank_components == 4
                    else value
                )

            def integer(x):
                return jnp.asarray(x, jnp.int32)

            def finite(x):
                return (
                    jnp.min(_kernel_is_finite(x + zero).astype(jnp.int32)) > 0
                    if isinstance(x, jax.core.Tracer)
                    else jnp.asarray(np.isfinite(x).all())
                )

            bi = jnp.arange(bank_size)[:, None]

            def polynomial(y, endpoint, bank, fraction):
                weights = jnp.zeros((bank_size,), y.dtype)
                for power in range(dense.shape[0]):
                    weights = weights * fraction + dref[power, :]
                result = y + expand(jnp.sum((weights * fraction)[:, None] * bank, axis=0))
                return jnp.where(fraction == 0, y, jnp.where(fraction == 1, endpoint, result))

            def orbit(y, t, end, guess, outer_index, inner_index, node_index):
                old = level(y)
                start = (
                    t,
                    y,
                    dynamic_rhs(y),
                    jnp.minimum(guess, end - t),
                    old,
                    integer(0),
                    integer(0),
                    integer(0),
                ) + ((zero + 1,) if record else ())

                def step(c):
                    t, y, f0, guess, old, status, trials, rejected = c[:8]
                    last_fraction = c[8] if record else zero + 1
                    remaining = end - t
                    h = jnp.minimum(guess, remaining)
                    close = remaining - h <= 8 * jnp.finfo(y.dtype).eps * jnp.maximum(
                        jnp.abs(t), jnp.abs(end)
                    )
                    h = jnp.where(close, remaining, h)
                    stop = jnp.where(h == remaining, end, t + h)
                    bank = jnp.where(
                        bi == 0, h * f0[None, :], jnp.zeros((bank_size, bank_components), y.dtype)
                    )

                    def stage(i, carry):
                        bank, _, checked = carry
                        contribution = jnp.where(bi < i, aref[i, :][:, None] * bank, 0.0)
                        yi = y + expand(jnp.sum(contribution, axis=0))
                        fi = dynamic_rhs(yi)
                        increment = h * fi
                        return (
                            jnp.where(bi == i, increment[None, :], bank),
                            fi,
                            checked & finite(increment) & finite(fi),
                        )

                    bank, f1, stage_finite = jax.lax.fori_loop(
                        1, stages, stage, (bank, f0, finite(h * f0) & finite(f0))
                    )
                    endpoint = y + expand(
                        jnp.sum(
                            jnp.where(bi < stages - 1, aref[stages - 1, :][:, None] * bank, 0.0),
                            axis=0,
                        )
                    )
                    embedded = expand(
                        jnp.sum(jnp.where(bi < stages, eref[...][:, None] * bank, 0.0), axis=0)
                    )
                    error = norm(endpoint, embedded, birth_speed, budget) if adaptive else zero
                    new = level(endpoint)
                    valid = (
                        finite(endpoint)
                        & stage_finite
                        & finite(f1)
                        & finite(embedded)
                        & finite(error)
                        & finite(new)
                        & (error >= 0)
                    )
                    accept = valid & ((error <= 1) | (not adaptive)) & (stop > t)
                    crossing = accept & (((old > 0) != (new > 0)) | (new == 0))
                    factor = jnp.where(
                        valid, jnp.clip(0.9 * jnp.maximum(error, 1e-16) ** (-1 / 8), 0.2, 5.0), 0.2
                    )
                    proposal = (
                        h * jnp.where(accept, factor, jnp.minimum(factor, 0.9))
                        if adaptive
                        else first_orbit_h
                    )

                    def bisect(c):
                        lo, hi, i, ok = c
                        mid = (lo + hi) / 2
                        value = level(polynomial(y, endpoint, bank, mid))
                        same = (value > 0) == (old > 0)
                        return (
                            jnp.where(same, mid, lo),
                            jnp.where(same, hi, mid),
                            i + 1,
                            ok & finite(value),
                        )

                    lo, hi, _, ok = jax.lax.while_loop(
                        lambda c: crossing & c[3] & (c[2] < 52),
                        bisect,
                        (zero, zero + 1, integer(0), jnp.asarray(True)),
                    )
                    root = (lo + hi) / 2
                    failed_root = crossing & ~ok
                    accept &= ~failed_root
                    proposal = jnp.where(failed_root, 0.2 * h, proposal)
                    stop_y = jax.lax.cond(
                        crossing,
                        lambda _: polynomial(y, endpoint, bank, root),
                        lambda _: endpoint,
                        None,
                    )
                    stuck = (stop <= t) | ~accept & ((h <= 0) | (t + proposal <= t))
                    failure = stuck.astype(jnp.int32) * (jnp.int32(4) - valid.astype(jnp.int32))
                    status = jnp.where(crossing & ok, jnp.int32(1), failure)
                    if not adaptive:
                        status = jnp.where(~valid, 4, status)
                    if record:
                        local_index = trials - rejected
                        slot = inner_index + local_index
                        node = node_index + local_index // inner_segment

                        def save_step(_):
                            tape_refs["orbit_times"][slot, 0] = t
                            tape_refs["orbit_times"][slot, 1] = h

                            def checkpoint(_):
                                tape_refs["orbit_states"][node, :] = y
                                if collision_indices is None:
                                    tape_refs["orbit_derivatives"][node, :] = expand(f0)
                                elif derivative_capacity:

                                    def derivative(_):
                                        tape_refs["orbit_derivatives"][
                                            node - outer_index - 1, :
                                        ] = expand(f0)

                                    jax.lax.cond(local_index > 0, derivative, lambda _: None, None)

                            jax.lax.cond(
                                local_index % inner_segment == 0, checkpoint, lambda _: None, None
                            )

                        jax.lax.cond(
                            accept
                            & (outer_index < outer_capacity)
                            & (slot < inner_capacity)
                            & (node < node_capacity),
                            save_step,
                            lambda _: None,
                            None,
                        )
                    return (
                        jnp.where(accept, jnp.where(crossing, t + root * h, stop), t),
                        jnp.where(accept, stop_y, y),
                        jnp.where(accept, f1, f0),
                        proposal,
                        jnp.where(accept, new, old),
                        status,
                        trials + 1,
                        rejected + (~accept).astype(jnp.int32),
                    ) + (
                        (jnp.where(accept, jnp.where(crossing, root, zero + 1), last_fraction),)
                        if record
                        else ()
                    )

                out = jax.lax.while_loop(
                    lambda c: (c[0] < end) & (c[5] == 0) & (c[6] < max_orbit_steps), step, start
                )
                t, y, _, guess, _, status, trials, rejected = out[:8]
                fraction = out[8] if record else zero + 1
                status = jnp.where((t < end) & (status == 0), 2, status).astype(jnp.int32)
                return (t, y, guess, status, trials, rejected, fraction)

            def save(y, t, index):

                def store(state):
                    i = state[0]
                    ysout[i, :] = y
                    return i + 1, tsref[jnp.minimum(i + 1, nsave - 1)]

                return jax.lax.while_loop(
                    lambda state: (state[0] < nsave) & (state[1] <= t),
                    store,
                    (index, tsref[jnp.minimum(index, nsave - 1)]),
                )[0]

            valid_inputs = (
                (first_h > 0)
                & finite(first_h)
                & (ceiling > 0)
                & ~jnp.isnan(ceiling)
                & (first_orbit_h > 0)
                & finite(first_orbit_h)
                & (birth_speed > 0)
                & finite(birth_speed)
                & (budget > 0)
                & finite(budget)
                & (final_t >= 0)
                & finite(final_t)
            )
            previous = zero
            for i in range(nsave):
                stamp = tsref[i]
                valid_inputs &= finite(stamp) & (stamp >= previous) & (stamp <= final_t)
                previous = stamp
            initial_status = jnp.where(
                valid_inputs,
                jnp.where(
                    finite(y0) & finite(level(y0)),
                    jnp.where(level(y0) <= 0, integer(1), integer(0)),
                    integer(4),
                ),
                integer(5),
            )
            index = save(y0, zero, integer(0))
            if record:
                tape_refs["initial_saves"][...] = index
            start = (
                zero,
                y0,
                jnp.minimum(first_h, ceiling),
                first_orbit_h,
                kref[...],
                integer(0),
                integer(0),
                index,
                integer(0),
                initial_status,
                integer(0),
                integer(0),
                integer(0),
                integer(0),
                integer(0),
                zero,
                integer(0),
                integer(0),
            ) + ((integer(0),) * 3 if record else ())

            def advance(c):
                (
                    t,
                    y,
                    h,
                    oh,
                    key,
                    size,
                    peak,
                    index,
                    grid,
                    status,
                    trials,
                    accepted,
                    rejected,
                    ot,
                    orr,
                    maxerr,
                    path_steps,
                    path_max,
                ) = c[:18]
                ad_count, ad_inner, ad_nodes = c[18:] if record else (integer(0),) * 3
                barrier = jnp.where(index < nsave, tsref[jnp.minimum(index, nsave - 1)], final_t)
                limit = step_limit(t, y) if adaptive and step_limit is not None else zero + jnp.inf
                valid_limit = (limit > 0) & ~jnp.isnan(limit)
                if adaptive:
                    wanted = jnp.minimum(t + jnp.minimum(h, limit), barrier)
                    if align_orbit:
                        length = wanted - t
                        near = (
                            finite(oh)
                            & (oh > 0)
                            & (wanted < barrier)
                            & (oh >= 0.9 * length)
                            & (oh < length * (1 - 1e-12))
                        )
                        wanted = jnp.where(near, t + oh, wanted)
                    grid_end = wanted
                else:
                    grid_end = (grid + 1) * jnp.minimum(first_h, ceiling)
                    close = jnp.abs(grid_end - barrier) <= 8 * jnp.finfo(y.dtype).eps * jnp.maximum(
                        jnp.abs(grid_end), jnp.abs(barrier)
                    )
                    grid_end = jnp.where(close, barrier, grid_end)
                    wanted = jnp.minimum(grid_end, barrier)

                pending_end = jax.lax.cond(
                    size > 0, lambda _: ends[size - 1], lambda _: wanted, None
                )
                draw = (size == 0) | ((wanted < pending_end) & (size < capacity))
                key, z = jax.lax.cond(
                    draw,
                    lambda key: _draw_normal(key, noise_dim),
                    lambda key: (key, jnp.zeros((noise_size,), y.dtype)),
                    key,
                )

                def fresh(c):
                    size, peak = c
                    ends[0], increments[0, :] = (wanted, jnp.sqrt(wanted - t) * z)
                    return (size + 1, jnp.maximum(peak, 1))

                size, peak = jax.lax.cond(size == 0, fresh, lambda c: c, (size, peak))
                parent_end, parent = (ends[size - 1], increments[size - 1, :])
                end = jnp.minimum(wanted, parent_end)
                duration, h = (parent_end - t, end - t)
                split = end < parent_end
                overflow = split & (size == capacity)

                def bridge(c):
                    size, peak = c
                    alpha = h / duration
                    left = alpha * parent + jnp.sqrt(h * (1 - alpha)) * z
                    increments[size - 1, :], increments[size, :], ends[size] = (
                        parent - left,
                        left,
                        end,
                    )
                    return (size + 1, jnp.maximum(peak, size + 1))

                size, peak = jax.lax.cond(split & ~overflow, bridge, lambda c: c, (size, peak))
                usable = valid_limit & ~overflow & (h > 0) & (end > t)

                def attempt(_):
                    stop, endpoint, next_oh, os, orbit_trials, orbit_rejected, fraction = orbit(
                        y,
                        t,
                        end,
                        jnp.minimum(oh, h) if adaptive else jnp.minimum(first_orbit_h, h),
                        ad_count,
                        ad_inner,
                        ad_nodes,
                    )

                    def collide(_):
                        return kick(endpoint, h, increments[size - 1, :])

                    trial, ed, es = jax.lax.cond(
                        os == 0, collide, lambda _: (endpoint, zero, zero), None
                    )
                    valid = (
                        finite(trial)
                        & finite(level(trial))
                        & finite(ed)
                        & finite(es)
                        & (ed >= 0)
                        & (es >= 0)
                    )
                    error = jnp.maximum(ed, es)
                    accept = (os == 0) & valid & ((error <= 1) | (not adaptive))
                    reject = (os == 0) & valid & ~accept
                    event = os == 1
                    ns = jnp.where(
                        os != 0,
                        os,
                        jnp.where(
                            ~valid,
                            integer(4),
                            jnp.where(accept & (level(trial) <= 0), integer(1), integer(0)),
                        ),
                    )
                    if adaptive:
                        factor = 0.9 * jnp.minimum(
                            jnp.maximum(ed, 1e-30) ** (-0.5), jnp.maximum(es, 1e-30) ** (-2 / 3)
                        )
                        upper = jnp.where(accept, zero + 1.5, zero + 0.9)
                        factor = jnp.maximum(zero + 0.1, jnp.minimum(factor, upper))
                        nh = jnp.minimum(h * factor, ceiling)
                    else:
                        nh = first_h
                    nt = jnp.where(event, stop, jnp.where(accept, end, t))
                    ny = jnp.where(event, endpoint, jnp.where(accept, trial, y))
                    ni = save(ny, nt, index)
                    committed = accept | event
                    inner_count = orbit_trials - orbit_rejected
                    if record:
                        nodes = (inner_count + inner_segment - 1) // inner_segment

                        def commit(_):
                            tape_refs["times"][ad_count, 0], tape_refs["times"][ad_count, 1] = t, nt
                            for component in range(noise_dim):
                                tape_refs["increments"][ad_count, component] = increments[
                                    size - 1, component
                                ]
                            tape_refs["kicks"][ad_count] = accept
                            tape_refs["offsets"][ad_count + 1] = ad_inner + inner_count
                            tape_refs["checkpoint_offsets"][ad_count + 1] = ad_nodes + nodes
                            tape_refs["fractions"][ad_count] = fraction
                            endpoint_components = (
                                range(8) if collision_indices is None else collision_indices
                            )
                            for component, index_ in enumerate(endpoint_components):
                                tape_refs["orbit_endpoints"][ad_count, component] = scalar(
                                    endpoint, index_
                                )

                            def outer_checkpoint(_):
                                tape_refs["states"][ad_count // outer_segment, :] = y

                            jax.lax.cond(
                                ad_count % outer_segment == 0,
                                outer_checkpoint,
                                lambda _: None,
                                None,
                            )

                        jax.lax.cond(
                            committed
                            & (ad_count < outer_capacity)
                            & (ad_inner + inner_count <= inner_capacity),
                            commit,
                            lambda _: None,
                            None,
                        )
                        next_nodes = ad_nodes + jnp.where(committed, nodes, 0)
                    else:
                        next_nodes = ad_nodes
                    kept = jnp.where(accept | event, orbit_trials - orbit_rejected, 0)
                    return (
                        nt,
                        ny,
                        nh,
                        next_oh,
                        key,
                        size - accept.astype(jnp.int32),
                        peak,
                        ni,
                        grid + (accept & (end == grid_end)).astype(jnp.int32),
                        ns,
                        trials + 1,
                        accepted + accept.astype(jnp.int32),
                        rejected + reject.astype(jnp.int32),
                        ot + orbit_trials,
                        orr + orbit_rejected,
                        jnp.maximum(maxerr, jnp.where(accept, error, zero)),
                        path_steps + kept,
                        jnp.maximum(path_max, kept),
                    ) + (
                        (
                            ad_count + committed.astype(jnp.int32),
                            ad_inner + jnp.where(committed, inner_count, 0),
                            next_nodes,
                        )
                        if record
                        else ()
                    )

                return jax.lax.cond(
                    usable,
                    attempt,
                    lambda _: (
                        c[:4]
                        + (
                            key,
                            size,
                            peak,
                            index,
                            grid,
                            # Keep each branch int32. Triton can narrow a select
                            # of weak literals to i1 before a trailing cast.
                            jnp.where(
                                ~valid_limit,
                                integer(5),
                                jnp.where(overflow, integer(6), integer(3)),
                            ),
                        )
                        + c[10:]
                    ),
                    None,
                )

            out = jax.lax.while_loop(
                lambda c: (c[0] < final_t) & (c[9] == 0) & (c[10] < max_steps), advance, start
            )
            (
                t,
                y,
                _,
                _,
                _,
                _,
                peak,
                index,
                _,
                status,
                trials,
                accepted,
                rejected,
                ot,
                orr,
                maxerr,
                path_steps,
                path_max,
            ) = out[:18]
            ad_count, ad_inner, ad_nodes = out[18:] if record else (integer(0),) * 3
            status = jnp.where((t < final_t) & (status == 0), 2, status)

            def tail(i, _):
                ysout[i, :] = y
                return ()

            jax.lax.fori_loop(index, nsave, tail, ())
            yout[...], tout[...], statusout[...] = (y, t, status)
            statsout[...] = pack(
                tuple(v.astype(y.dtype) for v in (trials, accepted, rejected, ot, orr, peak))
                + (maxerr, path_steps.astype(y.dtype), path_max.astype(y.dtype))
                + (zero,) * 7
            )
            if record:
                tape_refs["count"][...], tape_refs["orbit_count"][...] = ad_count, ad_inner
                tape_refs["checkpoint_count"][...] = ad_nodes
                tape_refs["saved_count"][...], tape_refs["status"][...] = (
                    index,
                    status.astype(jnp.int32),
                )

        shapes = (
            jax.ShapeDtypeStruct((nsave, 8), jnp.float64),
            jax.ShapeDtypeStruct((8,), jnp.float64),
            jax.ShapeDtypeStruct((), jnp.float64),
            jax.ShapeDtypeStruct((16,), jnp.float64),
            jax.ShapeDtypeStruct((), jnp.int32),
            jax.ShapeDtypeStruct((capacity,), jnp.float64),
            jax.ShapeDtypeStruct((capacity, noise_size), jnp.float64),
        )
        outputs = pl.pallas_call(
            kernel,
            out_shape=shapes + (tape_bank_shapes if record else ()),
            grid=(),
            compiler_params=plt.CompilerParams(num_warps=warps),
            interpret=interpret,
        )(initial, key, *inputs)
        ys, y, t, stats, status = outputs[:5]
        if record:
            banks = outputs[len(shapes) :]
            values = (
                banks[bank][offset : offset + int(np.prod(shape_))]
                .reshape(shape_)
                .astype(spec.dtype)
                for (bank, offset, shape_), spec in zip(tape_layout, tape_shapes, strict=False)
            )
            tape = _SplitCheckpointTape(
                *(
                    value[tuple(slice(size) for size in spec.shape)]
                    for value, spec in zip(values, tape_shapes, strict=False)
                )
            )
            return (ys, y, t, stats, status), tape
        return (ys, y, t, stats, status)

    return solve
