"""Structured direct solvers: block-tridiagonal Schur elimination (block Thomas).

For a system with blocks ``L_k x_{k-1} + D_k x_k + U_k x_{k+1} = b_k``
(k = 0..N-1), a Schur-complement sweep from the last block down to the first,

    Delta_{N-1} = D_{N-1}
    Delta_k     = D_k - U_k Delta_{k+1}^{-1} L_{k+1}
    sigma_k     = b_k - U_k Delta_{k+1}^{-1} sigma_{k+1}

followed by substitution upward from block 0:

    x_0 = Delta_0^{-1} sigma_0
    x_k = Delta_k^{-1} (sigma_k - L_k x_{k-1})

Each step costs one dense LU solve plus one matrix product, never an explicit
inverse. Cost is O(N m^3) time; the factor/solve split lets several right-hand
sides share one elimination. ``block_thomas_truncated`` exploits a
common kinetic-equation structure: when the right-hand side vanishes for
k >= K and only the lowest K blocks of the solution are needed (e.g. velocity
moments touching only the first few spectral modes), the upward substitution
can stop at block K and the downward sweep needs no storage above it, so peak
memory is O(K m^2), *independent of N*. This is a **selected-head** solve, not
a principal-submatrix approximation: every one of the N rows is still visited
and eliminated into the running Schur complement, so the returned blocks are
exact blocks of the full solution and the arithmetic remains O(N m^3). Only
storage and the final substitution are restricted to the head.

Differentiating that solve with respect to generated block parameters uses the
exact-window adjoint: with W = min(K+w, N) retained rows, the source cotangent
and every retained row cotangent are exact at any window, and the only
approximation is the omission of rows j >= W (see
``_block_thomas_selected_fn_state`` and ``_retained_row_cotangents``).

When the whole solution is needed and the same matrix is solved many times, the
factors themselves are what has to fit in memory. Reusable factors nominally
hold three (N, m, m) arrays: the Schur LU factors and the two off-diagonal
bands the substitution reads. Only the first cannot be recovered.
``block_thomas_factor_fn(..., store_offdiagonals=False)`` therefore keeps the
Schur LU alone and has ``block_thomas_solve`` regenerate L_k and U_k from the
same block generator, a third of the state (a sixth against float64 bands when
the LU is float32) for two extra generator evaluations per row per solve. The
elimination still runs exactly once, so this stays a factor/solve split and not
a one-shot solver like ``block_thomas_checkpointed_fn``.

Stability note: block LU without pivoting is guaranteed stable only for
block-diagonally-dominant systems (Demmel, Higham & Schreiber, Numer. Linear
Algebra Appl. 2, 173 (1995)); each block here is factored with partial
pivoting, and callers should monitor conditioning in weakly-dominant regimes
(see ``solvax.refine`` for iterative-refinement fallbacks).

References
----------
- G. H. Golub & C. F. Van Loan, *Matrix Computations*, 4th ed., section 4.5.
- F. J. Escoto, PhD thesis (2025), https://arxiv.org/abs/2510.27513.
  Block-tridiagonal elimination over Legendre modes for kinetic equations,
  including the truncated-storage observation.
"""

from __future__ import annotations

import dataclasses
import operator
import warnings
from collections.abc import Callable
from functools import partial
from math import isqrt
from typing import NamedTuple, cast

import jax
import jax.flatten_util
import jax.numpy as jnp
import numpy as np
from jax.scipy.linalg import lu_factor, lu_solve

from solvax.refine import _same_kind, iterative_refinement

# Older supported JAX versions lack AD through optimization_barrier.
_schur_barrier = jax.lax.optimization_barrier if jax.__version_info__ >= (0, 6) else lambda x: x
# XLA may evaluate an unpinned matrix product on Ampere and later GPUs in TF32
# (10 mantissa bits), so every block product here is pinned to full precision.
_matmul = partial(jnp.matmul, precision=jax.lax.Precision.HIGHEST)
_einsum = partial(jnp.einsum, precision=jax.lax.Precision.HIGHEST)


class BlockTridiagFactors(NamedTuple):
    """Reusable elimination state from :func:`block_thomas_factor`.

    Attributes:
        delta_lu: LU factors of every Schur complement ``Delta_k``,
            shape ``(n_blocks, m, m)``.
        delta_piv: matching pivot indices, shape ``(n_blocks, m)``.
        lower: sub-diagonal blocks ``L_k`` (``lower[0]`` unused).
        upper: super-diagonal blocks ``U_k`` (``upper[-1]`` unused).
    """

    delta_lu: jax.Array
    delta_piv: jax.Array
    lower: jax.Array
    upper: jax.Array


class NormalizedBlockTridiagFactors(NamedTuple):
    """Reusable factors that keep the normalized lower couplings.

    Returned by :func:`block_thomas_factor` with ``normalized=True``. They
    represent ``A = U_hat L_hat``: ``U_hat`` is block upper bidiagonal with
    diagonal ``Delta_k`` and upper band ``U_k``; ``L_hat`` is unit lower
    bidiagonal with lower band ``C_k = Delta_k^{-1} L_k``. A solve then applies
    each Schur LU once (``n_blocks`` triangular-solve pairs) instead of twice.

    Attributes:
        delta_lu: LU factors of every Schur complement ``Delta_k``,
            shape ``(n_blocks, m, m)``.
        delta_piv: matching pivot indices, shape ``(n_blocks, m)``.
        coupling: ``C_k`` in the working precision, shape ``(n_blocks, m, m)``;
            ``coupling[0]`` is zero.
        upper: super-diagonal blocks ``U_k`` (``upper[-1]`` unused).
    """

    delta_lu: jax.Array
    delta_piv: jax.Array
    coupling: jax.Array
    upper: jax.Array


@jax.tree_util.register_pytree_node_class
@dataclasses.dataclass(frozen=True, eq=False)
class GeneratedBlockTridiagFactors:
    """Reusable elimination state that keeps *only* the Schur LU factors.

    Returned by :func:`block_thomas_factor_fn` with ``store_offdiagonals=False``
    and accepted by :func:`block_thomas_solve` exactly like
    :class:`BlockTridiagFactors`. The two off-diagonal bands are not stored;
    the substitution sweeps call ``block_fn`` again to rebuild ``L_k`` and
    ``U_k`` one block at a time.

    That is a factor-three cut in retained state --- three ``(n_blocks, m, m)``
    arrays become one --- and a factor six when the LU factors are float32 and
    the bands would have been float64. For a family of chains preconditioned
    together it is often the difference between fitting on a device and not;
    see :func:`block_thomas_factor_fn` for the cost that buys it.

    Attributes:
        delta_lu: LU factors of every Schur complement ``Delta_k``,
            shape ``(n_blocks, m, m)``.
        delta_piv: matching pivot indices, shape ``(n_blocks, m)``.
        block_fn: the row generator the factors were built from. It is carried
            here rather than passed at solve time so that factors and generator
            cannot be paired up wrongly, which would be silently wrong rather
            than an error.
        n_blocks: number of block rows.
        work_dtype: working precision of the generated blocks, recorded at
            factorization so that a low ``factor_dtype`` does not change the
            precision the substitution accumulates in.

    As a pytree, ``delta_lu`` and ``delta_piv`` are the children and the other
    three fields are static, so the state can cross a ``jit`` boundary. A
    ``block_fn`` that closes over arrays makes them compile-time constants of
    the consuming trace, and a freshly created closure is a fresh static value:
    build the generator once if the factors are passed as an argument.
    """

    delta_lu: jax.Array
    delta_piv: jax.Array
    block_fn: Callable[[jax.Array], tuple[jax.Array, jax.Array, jax.Array]]
    n_blocks: int
    work_dtype: object

    def tree_flatten(self):
        return (
            (self.delta_lu, self.delta_piv),
            (self.block_fn, self.n_blocks, self.work_dtype),
        )

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        return cls(*children, *aux_data)


def block_thomas_factor(
    lower: jax.Array,
    diag: jax.Array,
    upper: jax.Array,
    factor_dtype=None,
    shift=None,
    *,
    normalized: bool = False,
) -> BlockTridiagFactors | NormalizedBlockTridiagFactors:
    """Run the downward Schur sweep once, for reuse across right-hand sides.

    Args:
        lower: sub-diagonal blocks ``L_k``, shape ``(n_blocks, m, m)``;
            ``lower[0]`` is ignored.
        diag: diagonal blocks ``D_k``, shape ``(n_blocks, m, m)``.
        upper: super-diagonal blocks ``U_k``, shape ``(n_blocks, m, m)``;
            ``upper[-1]`` is ignored.
        factor_dtype: if given, the Schur-complement LU factorizations and
            their triangular solves run in this lower precision, while the
            block products ``U_k Delta^{-1} L_k`` and the stored off-diagonal
            bands stay in the working precision of ``diag``. The returned
            ``delta_lu`` is then low precision; pair with
            :func:`block_thomas_solve` under :func:`iterative_refinement` (see
            :func:`mixed_precision_block_thomas`) to recover working-precision
            accuracy on fast low-precision hardware. Practically this is
            ``jnp.float32``: ``lu_factor`` dispatches to LAPACK/cuSOLVER
            ``getrf``, which has float32 and float64 kernels but no half
            precision, so bfloat16/float16 fail at tracing or execution. For
            complex bands a real ``factor_dtype`` selects the complex dtype of
            that width (``float32`` gives ``complex64``).
        shift: if given, factor ``A - shift I`` (subtracted from ``diag`` in
            its precision; a complex shift on real bands factors in the complex
            dtype of that width), the operator of a shift-invert eigensolve. The solves
            then apply ``(A - shift I)^{-1}`` and, with ``transpose=True``,
            its transpose.
        normalized: return :class:`NormalizedBlockTridiagFactors`, which keep
            ``C_k = Delta_k^{-1} L_k`` (computed by the sweep in any case) in
            place of ``L_k``. Each later solve, primal or transposed, then
            applies the Schur LU factors once per block instead of twice. The
            couplings are new storage, ``n_blocks * m * m`` working-precision
            scalars, where the default record aliases ``lower``.

    Returns:
        Factors for :func:`block_thomas_solve`.
    """
    if shift is not None:
        if jnp.iscomplexobj(shift):  # a complex shift adds the complex part, not precision
            diag = diag.astype(jnp.result_type(diag, jnp.complex64))
        diag = diag - jnp.asarray(shift, diag.dtype) * jnp.eye(diag.shape[-1], dtype=diag.dtype)
    work = jnp.result_type(diag)
    lower, upper = lower.astype(work), upper.astype(work)
    fdt = work if factor_dtype is None else _same_kind(factor_dtype, work)
    first_row = jnp.arange(diag.shape[0]) == 0
    last_row = jnp.arange(diag.shape[0]) == diag.shape[0] - 1

    if normalized:
        # Row k factors Delta_k = D_k - U_k C_{k+1} and emits C_k with it. The
        # ignored lower[0] is replaced by zeros before the solve, so coupling[0]
        # is exactly zero whatever the caller stored there.
        def normalized_step(coupling_next, inputs):
            d_k, u_k, l_k, first, last = inputs
            delta_k = lu_factor((d_k - _matmul(jnp.where(last, 0, u_k), coupling_next)).astype(fdt))
            coupling_k = lu_solve(delta_k, jnp.where(first, 0, l_k).astype(fdt)).astype(work)
            return coupling_k, (delta_k, coupling_k)

        _, ((delta_lu, delta_piv), coupling) = jax.lax.scan(
            normalized_step,
            jnp.zeros_like(diag[0]),
            (diag, upper, lower, first_row, last_row),
            reverse=True,
        )
        return NormalizedBlockTridiagFactors(delta_lu, delta_piv, coupling, upper)

    m = diag.shape[-1]
    identity = lu_factor(jnp.eye(m, dtype=fdt))
    # One scan over all rows, written straight into its stacked outputs: the
    # bottom row sees an identity carry and a masked coupling, so no
    # concatenate copies the whole factor band after the sweep.
    def down_step(carry, inputs):
        delta_next, l_next = carry
        d_k, u_k, l_k, last_row = inputs
        x = lu_solve(delta_next, l_next.astype(fdt)).astype(work)
        delta_k = lu_factor((d_k - jnp.where(last_row, 0, _matmul(u_k, x))).astype(fdt))
        return (delta_k, l_k), delta_k

    _, (delta_lu, delta_piv) = jax.lax.scan(
        down_step,
        (identity, jnp.zeros_like(diag[0])),
        (diag, upper, lower, last_row),
        reverse=True,
    )
    return BlockTridiagFactors(delta_lu, delta_piv, lower, upper)


def block_thomas_factor_fn(
    block_fn: Callable[[jax.Array], tuple[jax.Array, jax.Array, jax.Array]],
    n_blocks: int,
    factor_dtype=None,
    *,
    store_offdiagonals: bool = True,
) -> BlockTridiagFactors | GeneratedBlockTridiagFactors:
    """Factor generated block rows once for reusable primal/transpose solves.

    Unlike :func:`block_thomas_factor`, this entry point never materializes the
    diagonal band. ``block_fn`` is evaluated exactly once per block index.

    With ``store_offdiagonals=False`` the returned state keeps *only* the Schur
    LU factors and pivots; :func:`block_thomas_solve` then regenerates ``L_k``
    and ``U_k`` from the same ``block_fn`` during its two substitution sweeps.
    Retained state falls from three ``(n_blocks, m, m)`` arrays to one --- a
    third, or a sixth against float64 bands when ``factor_dtype`` is
    ``jnp.float32`` --- which is what makes a chain family fit in device memory
    when the full band state does not.

    The cost is generator evaluations, not arithmetic: ``block_fn`` is called
    once per index to factor, and then **twice per index per solve**, once in
    the downward sweep and once in the upward one. Triangular-solve and
    matrix-product counts are unchanged. The factors stay reusable --- this is
    not :func:`block_thomas_checkpointed_fn`, which re-eliminates on every
    application; here the elimination happens exactly once, so a solve costs
    two block regenerations per row and no factorization at all.

    Args:
        block_fn: maps a traced int32 index to ``(lower, diagonal, upper)``
            blocks of identical square shape. It must be a pure function of its
            index: the substitution assumes a regenerated block equals the one
            the factorization saw.
        n_blocks: static positive number of block rows.
        factor_dtype: optional lower precision for Schur LU factorizations, with
            the same contract as :func:`block_thomas_factor`. It composes with
            ``store_offdiagonals=False``.
        store_offdiagonals: keep the two off-diagonal bands (default) and return
            :class:`BlockTridiagFactors`, or drop them and return
            :class:`GeneratedBlockTridiagFactors`.

    Returns:
        Reusable factors accepted by :func:`block_thomas_solve`, including its
        exact ``transpose=True`` path, under either storage policy.
    """
    if n_blocks < 1:
        raise ValueError("n_blocks must be positive")

    _, d_probe, _ = jax.eval_shape(block_fn, jnp.int32(0))
    work = d_probe.dtype
    fdt = work if factor_dtype is None else _same_kind(factor_dtype, work)
    m = d_probe.shape[-1]
    identity = lu_factor(jnp.eye(m, dtype=fdt))

    # A single scan over every row writes the factors straight into its
    # stacked outputs. The bottom row starts from an identity carry and a
    # masked coupling, so no concatenate copies the band after the sweep.
    def down_step(carry, index):
        delta_next, l_next = carry
        lower, diagonal, upper = block_fn(index)
        solved_lower = lu_solve(delta_next, l_next.astype(fdt)).astype(work)
        coupling = jnp.where(index == n_blocks - 1, 0, _matmul(upper, solved_lower))
        delta = lu_factor((diagonal - coupling).astype(fdt))
        emitted = (delta[0], delta[1])
        if store_offdiagonals:
            emitted += (lower, upper)
        return (delta, lower), emitted

    zero = jnp.zeros((m, m), work)
    _, emitted = jax.lax.scan(
        down_step,
        (identity, zero),
        jnp.arange(n_blocks, dtype=jnp.int32),
        reverse=True,
    )
    delta_lu, delta_piv = emitted[0], emitted[1]
    if not store_offdiagonals:
        return GeneratedBlockTridiagFactors(
            delta_lu=delta_lu,
            delta_piv=delta_piv,
            block_fn=block_fn,
            n_blocks=n_blocks,
            work_dtype=work,
        )
    return BlockTridiagFactors(
        delta_lu=delta_lu, delta_piv=delta_piv, lower=emitted[2], upper=emitted[3]
    )


def _block_thomas_checkpointed_impl(
    block_fn: Callable[[jax.Array], tuple[jax.Array, jax.Array, jax.Array]],
    n_blocks: int,
    rhs: jax.Array,
    checkpoint_size: int,
    *,
    transpose: bool,
) -> jax.Array:
    """Generated one-shot solve retaining one segment plus radial checkpoints."""
    lower_last, diag_last, upper_last = block_fn(jnp.int32(n_blocks - 1))
    band_dtype = jnp.result_type(lower_last, diag_last, upper_last)
    work = jnp.result_type(band_dtype, rhs)
    rhs = jnp.asarray(rhs, work)
    last = lu_factor(diag_last.astype(band_dtype))
    lower_last = lower_last.astype(band_dtype)
    upper_last = upper_last.astype(band_dtype)
    sigma_last = rhs[-1]
    n_segments = (n_blocks + checkpoint_size - 1) // checkpoint_size

    def eliminate(carry, index):
        delta_next, lower_next, sigma_next = carry
        lower, diagonal, upper = block_fn(index)
        lower = lower.astype(band_dtype)
        upper = upper.astype(band_dtype)
        solved_lower = lu_solve(delta_next, lower_next)
        delta = lu_factor((diagonal - _matmul(upper, solved_lower)).astype(band_dtype))
        down = jnp.swapaxes(lower_next, -1, -2) if transpose else upper
        solved_sigma = _lu_solve_mixed(delta_next, sigma_next, trans=1 if transpose else 0)
        sigma = (rhs[index] - _matmul(down, solved_sigma)).astype(work)
        return (delta, lower, sigma), upper

    checkpoint_lu = jnp.zeros((n_segments,) + last[0].shape, last[0].dtype)
    checkpoint_piv = jnp.zeros((n_segments,) + last[1].shape, last[1].dtype)
    checkpoint_sigma = jnp.zeros((n_segments,) + sigma_last.shape, sigma_last.dtype)
    checkpoint_lu = checkpoint_lu.at[-1].set(last[0])
    checkpoint_piv = checkpoint_piv.at[-1].set(last[1])
    checkpoint_sigma = checkpoint_sigma.at[-1].set(sigma_last)

    def downward(step, carry):
        delta, lower_next, sigma, lus, pivs, sigmas = carry
        index = jnp.int32(n_blocks - 2 - step)
        (delta, lower_next, sigma), _ = eliminate((delta, lower_next, sigma), index)

        def save(checkpoints):
            lu_values, piv_values, sigma_values = checkpoints
            segment = index // checkpoint_size
            return (
                lu_values.at[segment].set(delta[0]),
                piv_values.at[segment].set(delta[1]),
                sigma_values.at[segment].set(sigma),
            )

        lus, pivs, sigmas = jax.lax.cond(
            (index + 1) % checkpoint_size == 0,
            save,
            lambda values: values,
            (lus, pivs, sigmas),
        )
        return delta, lower_next, sigma, lus, pivs, sigmas

    *_, checkpoint_lu, checkpoint_piv, checkpoint_sigma = jax.lax.fori_loop(
        0,
        n_blocks - 1,
        downward,
        (
            last,
            lower_last,
            sigma_last,
            checkpoint_lu,
            checkpoint_piv,
            checkpoint_sigma,
        ),
    )

    def solve_segment(segment, carry):
        x_previous, upper_previous, solution = carry
        start = segment * checkpoint_size
        end = jnp.minimum(start + checkpoint_size - 1, n_blocks - 1)
        length = end - start + 1
        lower_end, _, upper_end = block_fn(end)
        delta_end = (checkpoint_lu[segment], checkpoint_piv[segment])
        sigma_end = checkpoint_sigma[segment]
        lus = jnp.zeros((checkpoint_size,) + last[0].shape, last[0].dtype)
        pivs = jnp.zeros((checkpoint_size,) + last[1].shape, last[1].dtype)
        sigmas = jnp.zeros((checkpoint_size,) + sigma_last.shape, sigma_last.dtype)
        lowers = jnp.zeros((checkpoint_size,) + lower_last.shape, lower_last.dtype)
        uppers = jnp.zeros((checkpoint_size,) + upper_last.shape, upper_last.dtype)
        final = length - 1
        lus = lus.at[final].set(delta_end[0])
        pivs = pivs.at[final].set(delta_end[1])
        sigmas = sigmas.at[final].set(sigma_end)
        lowers = lowers.at[final].set(lower_end.astype(band_dtype))
        uppers = uppers.at[final].set(upper_end.astype(band_dtype))

        def recompute(step, state):
            delta, lower_next, sigma, lu_values, piv_values, sigma_values, lo, up = state

            def active(values):
                delta_next, lower_next, sigma_next, lu_values, piv_values, sigma_values, lo, up = (
                    values
                )
                index = end - 1 - step
                (delta, lower, sigma), upper = eliminate(
                    (delta_next, lower_next, sigma_next), index
                )
                local = index - start
                return (
                    delta,
                    lower,
                    sigma,
                    lu_values.at[local].set(delta[0]),
                    piv_values.at[local].set(delta[1]),
                    sigma_values.at[local].set(sigma),
                    lo.at[local].set(lower),
                    up.at[local].set(upper),
                )

            return jax.lax.cond(step < length - 1, active, lambda values: values, state)

        _, _, _, lus, pivs, sigmas, lowers, uppers = jax.lax.fori_loop(
            0,
            checkpoint_size - 1,
            recompute,
            (delta_end, lower_end, sigma_end, lus, pivs, sigmas, lowers, uppers),
        )

        def substitute(local, state):
            x_prev, upper_prev, values = state

            def active(carry_up):
                x_prev, upper_prev, values = carry_up
                index = start + local
                sigma = sigmas[local]
                lower = lowers[local]
                upper = uppers[local]
                delta = (lus[local], pivs[local])
                up = jnp.swapaxes(upper_prev, -1, -2) if transpose else lower
                correction = jax.lax.cond(
                    index == 0,
                    lambda _: jnp.zeros_like(sigma),
                    lambda _: _matmul(up, x_prev).astype(work),
                    operand=None,
                )
                x = _lu_solve_mixed(delta, sigma - correction, trans=1 if transpose else 0)
                return x, upper, values.at[index].set(x)

            return jax.lax.cond(local < length, active, lambda value: value, state)

        return jax.lax.fori_loop(
            0,
            checkpoint_size,
            substitute,
            (x_previous, upper_previous, solution),
        )

    return jax.lax.fori_loop(
        0,
        n_segments,
        solve_segment,
        (jnp.zeros_like(rhs[0]), jnp.zeros_like(upper_last), jnp.zeros_like(rhs)),
    )[2]


def block_thomas_checkpointed_fn(
    block_fn: Callable[[jax.Array], tuple[jax.Array, jax.Array, jax.Array]],
    n_blocks: int,
    rhs: jax.Array,
    checkpoint_size: int | None = None,
    *,
    transpose: bool = False,
) -> jax.Array:
    """Solve generated full block rows with exact radial checkpointing.

    The downward elimination retains one Schur/RHS checkpoint per
    ``checkpoint_size`` rows. Upward substitution recomputes and discards one
    segment at a time. Peak dense-factor storage is therefore
    ``O((n_blocks / checkpoint_size + checkpoint_size) * m**2)`` instead of
    ``O(n_blocks * m**2)``; ``checkpoint_size ~= sqrt(n_blocks)`` minimizes
    it. Every block row is generated twice and no band is materialized.

    :func:`jax.lax.custom_linear_solve` supplies implicit JVP/VJP rules: the
    reverse pass uses the same checkpointed algorithm on the transposed block
    system instead of differentiating through and taping the elimination.

    Args:
        block_fn: traced row generator returning ``(lower, diagonal, upper)``.
        n_blocks: static positive number of block rows.
        rhs: ``(n_blocks, m)`` or ``(n_blocks, m, n_rhs)``.
        checkpoint_size: static positive segment width. The default
            ``ceil(sqrt(n_blocks))`` minimizes the factor-storage bound.
        transpose: solve ``A.T x = rhs`` when true.

    Returns:
        Solution with the same shape as ``rhs``.
    """
    if n_blocks < 1:
        raise ValueError("n_blocks must be positive")
    checkpoint_size = isqrt(n_blocks - 1) + 1 if checkpoint_size is None else checkpoint_size
    if checkpoint_size < 1:
        raise ValueError("checkpoint_size must be positive")
    checkpoint_size = min(checkpoint_size, n_blocks)
    if int(rhs.shape[0]) != n_blocks:
        raise ValueError("rhs leading dimension must equal n_blocks")

    l0, d0, u0 = jax.eval_shape(block_fn, jnp.int32(0))
    work = jnp.result_type(l0.dtype, d0.dtype, u0.dtype, rhs)
    rhs = jnp.asarray(rhs, work)

    def matvec(x, *, transposed):
        values = [jnp.zeros_like(x[0], work) for _ in range(n_blocks)]
        for index in range(n_blocks):
            lower, diagonal, upper = block_fn(jnp.int32(index))
            if transposed:
                values[index] += _matmul(jnp.swapaxes(diagonal, -1, -2), x[index])
                if index > 0:
                    values[index - 1] += _matmul(jnp.swapaxes(lower, -1, -2), x[index])
                if index < n_blocks - 1:
                    values[index + 1] += _matmul(jnp.swapaxes(upper, -1, -2), x[index])
            else:
                values[index] = _matmul(diagonal, x[index])
                if index > 0:
                    values[index] += _matmul(lower, x[index - 1])
                if index < n_blocks - 1:
                    values[index] += _matmul(upper, x[index + 1])
        return jnp.stack(values)

    def operator(x):
        return matvec(x, transposed=transpose)

    return jax.lax.custom_linear_solve(
        operator,
        rhs,
        solve=lambda _, b: _block_thomas_checkpointed_impl(
            block_fn, n_blocks, b, checkpoint_size, transpose=transpose
        ),
        transpose_solve=lambda _, b: _block_thomas_checkpointed_impl(
            block_fn, n_blocks, b, checkpoint_size, transpose=not transpose
        ),
        symmetric=False,
    )


def _block_thomas_solve_regenerated(
    factors: GeneratedBlockTridiagFactors, rhs: jax.Array, transpose: bool
) -> jax.Array:
    """Substitution that rebuilds the off-diagonal blocks instead of reading them.

    The recurrences are the ones in :func:`block_thomas_solve`, re-associated so
    that step ``k`` of each sweep touches only ``Delta_k`` and one block of row
    ``k`` --- never row ``k+1``'s Schur factor. Writing
    ``z_k = Delta_k^{-1} sigma_k``, the downward sweep carries ``z`` rather than
    ``sigma``,

        sigma_k = b_k - C_k z_{k+1},   z_k = Delta_k^{-1} sigma_k,

    with ``z_N = 0`` and ``C_k`` the regenerated coupling (``U_k`` for the primal
    system, ``L_{k+1}^T`` for the transposed one). The upward sweep is the usual
    one apart from where its blocks come from. That re-association lets both
    sweeps take the *whole* ``delta_lu`` band as scan inputs instead of a shifted
    slice of it; a slice would materialize a second ``(n_blocks, m, m)`` array
    during the solve and hand back most of the memory this storage policy exists
    to save.

    **The right-hand side travels in the scan carry, not in ``xs``.** That is
    not a stylistic choice. ``lax.scan`` cannot be transposed when a value
    linear in the differentiated input arrives as a scan input: JAX's transpose
    rule splits ``xs`` into linear and residual parts using the scan's static
    ``linear`` flags, which a plainly traced scan leaves all false, so every
    ``xs`` is treated as a residual and the rule then asserts that no residual
    is an undefined primal. Any linear ``xs`` trips that assertion --- a two-line
    cumulative-sum scan is enough --- and it is why :func:`block_thomas_solve`
    unrolls its own sweeps. It was fixed in JAX 0.10.0; every earlier release
    this library supports raises. Reverse mode is unaffected either way, because
    partial evaluation sets the flags honestly there, so the symptom is confined
    to :func:`jax.linear_transpose` and is easy to miss.

    A linear *carry* has always been transposable. So one ``(n_blocks, m, ...)``
    buffer is threaded through both scans, holding ``rhs``, then ``sigma``, then
    the solution: each step reads slot ``k`` and writes slot ``k`` back, and no
    step reads a slot it has already written. XLA fuses the read and the update
    into an in-place slice update, so neither sweep does work proportional to
    ``n_blocks`` per step, and the solve allocates one such buffer rather than
    the three that separate ``xs`` and stacked outputs would need.

    These are the stored-band operations in the stored-band order, so the two
    paths agree at round-off rather than at a solver tolerance --- what little
    they differ by is how XLA fuses a scan against an unrolled loop. The one
    extra triangular solve is ``z_0``, which the upward sweep recomputes as
    ``x_0`` so that its inputs stay unsliced too.
    """
    delta_lu, delta_piv = factors.delta_lu, factors.delta_piv
    block_fn, n_blocks = factors.block_fn, factors.n_blocks
    if int(rhs.shape[0]) != n_blocks:
        raise ValueError("rhs leading dimension must equal n_blocks")

    work = jnp.result_type(rhs, factors.work_dtype)
    fdt = _same_kind(delta_lu.dtype, work)
    trans = 1 if transpose else 0
    swap = lambda block: jnp.swapaxes(block, -1, -2)  # noqa: E731
    read = lambda values, index: jax.lax.dynamic_index_in_dim(  # noqa: E731
        values, index, axis=0, keepdims=False
    )
    write = lambda values, block, index: jax.lax.dynamic_update_index_in_dim(  # noqa: E731
        values, block, index, axis=0
    )

    def tsolve(lu, piv, v):
        return lu_solve((lu.astype(fdt), piv), v.astype(fdt), trans=trans).astype(work)

    def down_step(carry, inputs):
        z_next, values = carry
        index, lu, piv = inputs
        if transpose:
            # Row ``k+1``'s sub-diagonal block; at the top row it multiplies the
            # zero carry, and the clamp keeps the generator index in range.
            lower_next, _, _ = block_fn(jnp.minimum(index + 1, n_blocks - 1))
            coupling = swap(lower_next)
        else:
            _, _, upper_k = block_fn(index)
            coupling = upper_k
        # ``select`` rather than relying on a zero carry: ``upper[-1]`` is
        # documented as unused, so a generator may return anything there.
        b_k = read(values, index)
        sigma_k = jnp.where(index == n_blocks - 1, b_k, b_k - _matmul(coupling, z_next))
        return (tsolve(lu, piv, sigma_k), write(values, sigma_k, index)), None

    indices = jnp.arange(n_blocks, dtype=jnp.int32)
    zero = jnp.zeros(rhs.shape[1:], work)
    (_, sigma), _ = jax.lax.scan(
        down_step,
        (zero, rhs.astype(work)),
        (indices, delta_lu, delta_piv),
        reverse=True,
    )

    def up_step(carry, inputs):
        x_previous, values = carry
        index, lu, piv = inputs
        if transpose:
            _, _, upper_previous = block_fn(jnp.maximum(index - 1, 0))
            coupling = swap(upper_previous)
        else:
            lower_k, _, _ = block_fn(index)
            coupling = lower_k
        sigma_k = read(values, index)
        value = jnp.where(index == 0, sigma_k, sigma_k - _matmul(coupling, x_previous))
        x_k = tsolve(lu, piv, value)
        return (x_k, write(values, x_k, index)), None

    (_, solution), _ = jax.lax.scan(
        up_step, (zero, sigma), (indices, delta_lu, delta_piv)
    )
    return solution


def _block_thomas_solve_normalized(
    factors: NormalizedBlockTridiagFactors, rhs: jax.Array, transpose: bool
) -> jax.Array:
    """Substitution through ``A = U_hat L_hat``, one Schur LU solve per block.

    Primal: ``U_hat y = b`` upward, ``y_k = Delta_k^{-1}(b_k - U_k y_{k+1})``,
    then ``x_k = y_k - C_k x_{k-1}`` downward. Transposed, ``A^T = L_hat^T
    U_hat^T``: ``y_k = b_k - C_{k+1}^T y_{k+1}`` upward, then
    ``x_k = Delta_k^{-T}(y_k - U_{k-1}^T x_{k-1})`` downward. Both sweeps are
    scans that thread one ``(n_blocks, m, ...)`` buffer through the carry, for
    the transpose reasons given in :func:`_block_thomas_solve_regenerated`, so
    compile time does not grow with the number of blocks.
    """
    delta_lu, delta_piv, coupling, upper = factors
    coupling, upper = jnp.asarray(coupling), jnp.asarray(upper)
    work = jnp.result_type(rhs, coupling)
    fdt = _same_kind(delta_lu.dtype, work)
    n = rhs.shape[0]
    trans = 1 if transpose else 0
    swap = lambda a: jnp.swapaxes(a, -1, -2)  # noqa: E731
    read = lambda values, index: jax.lax.dynamic_index_in_dim(  # noqa: E731
        values, index, axis=0, keepdims=False
    )
    write = lambda values, block, index: jax.lax.dynamic_update_index_in_dim(  # noqa: E731
        values, block, index, axis=0
    )

    def tsolve(lu, piv, v):
        return lu_solve((lu.astype(fdt), piv), v.astype(fdt), trans=trans).astype(work)

    def up_step(carry, inputs):
        y_next, values = carry
        index, lu, piv = inputs
        b_k = read(values, index)
        if transpose:
            y_k = jnp.where(
                index == n - 1, b_k,
                b_k - _matmul(swap(read(coupling, jnp.minimum(index + 1, n - 1))), y_next),
            )
        else:
            y_k = tsolve(lu, piv, jnp.where(
                index == n - 1, b_k, b_k - _matmul(read(upper, index), y_next)))
        return (y_k, write(values, y_k, index)), None

    def down_step(carry, inputs):
        x_previous, values = carry
        index, lu, piv = inputs
        y_k = read(values, index)
        if transpose:
            x_k = tsolve(lu, piv, jnp.where(
                index == 0, y_k,
                y_k - _matmul(swap(read(upper, jnp.maximum(index - 1, 0))), x_previous)))
        else:
            x_k = jnp.where(index == 0, y_k, y_k - _matmul(read(coupling, index), x_previous))
        return (x_k, write(values, x_k, index)), None

    indices = jnp.arange(n, dtype=jnp.int32)
    zero = jnp.zeros(rhs.shape[1:], work)
    (_, y), _ = jax.lax.scan(
        up_step, (zero, rhs.astype(work)), (indices, delta_lu, delta_piv), reverse=True
    )
    (_, solution), _ = jax.lax.scan(down_step, (zero, y), (indices, delta_lu, delta_piv))
    return solution


class CyclicReductionLevel(NamedTuple):
    """One odd-row elimination of :func:`block_cyclic_reduction_factor`.

    Attributes:
        odd_lu, odd_piv: LU factors of the eliminated diagonal blocks ``D_j``.
        lower_transfer, upper_transfer: ``P_j = D_j^{-1} L_j`` and
            ``Q_j = D_j^{-1} U_j``, in the working precision.
        even_lower, even_upper: the retained rows' couplings ``L_i``, ``U_i``
            to the eliminated rows, needed by both substitution directions.
    """

    odd_lu: jax.Array
    odd_piv: jax.Array
    lower_transfer: jax.Array
    upper_transfer: jax.Array
    even_lower: jax.Array
    even_upper: jax.Array


class CyclicReductionFactors(NamedTuple):
    """Reusable cyclic-reduction tree: reduction levels, then a Thomas leaf.

    Returned by :func:`block_cyclic_reduction_factor` and accepted by
    :func:`block_thomas_solve`, primal, transposed and adjoint.

    Attributes:
        levels: one :class:`CyclicReductionLevel` per reduction level, finest
            first (empty when ``cutoff >= n_blocks``).
        leaf: :class:`NormalizedBlockTridiagFactors` of the final reduced
            system of at most ``cutoff`` block rows.
    """

    levels: tuple[CyclicReductionLevel, ...]
    leaf: NormalizedBlockTridiagFactors


def _blocks_times(blocks, x, transpose=False):
    """``blocks[k] @ x[k]`` (or ``blocks[k].T @ x[k]``) for vector or matrix ``x[k]``."""
    return _einsum("kji,kj...->ki..." if transpose else "kij,kj...->ki...", blocks, x)


def _block_thomas_implicit_normalized(
    factors: NormalizedBlockTridiagFactors, rhs: jax.Array, transpose: bool
) -> jax.Array:
    """:func:`_block_thomas_solve_normalized`, differentiated through ``A x = b``, not its scans.

    A cotangent of ``rhs`` is one solve in the other direction, so no block read
    is saved. Factor derivatives come from ``A x = U_hat (L_hat x)``.
    """
    delta_lu, delta_piv, coupling, upper = factors = NormalizedBlockTridiagFactors(
        *map(jnp.asarray, factors)
    )
    work = jnp.result_type(rhs, coupling)

    def diagonal(v):  # Delta_k v_k or Delta_k^T v_k
        order = jax.lax.linalg.lu_pivots_to_permutation(delta_piv, delta_piv.shape[-1])
        order = order.reshape(order.shape + (1,) * (v.ndim - 2))
        unit_lower, triangular = jnp.tril(delta_lu, -1), jnp.triu(delta_lu)
        if transpose:
            v = jnp.take_along_axis(v, order, 1)
            return _blocks_times(triangular, v + _blocks_times(unit_lower, v, True), True)
        v = _blocks_times(triangular, v)
        v = v + _blocks_times(unit_lower, v)
        return jnp.take_along_axis(v, jnp.argsort(order, 1), 1)

    # Rematerialized so that building the transposed operator computes nothing.
    @partial(jax.checkpoint, prevent_cse=False)
    def matvec(x):
        if transpose:
            y = diagonal(x).at[1:].add(_blocks_times(upper[:-1], x[:-1], True))
            return y.at[:-1].add(_blocks_times(coupling[1:], y[1:], True)).astype(work)
        y = x.at[1:].add(_blocks_times(coupling[1:], x[:-1]))
        return diagonal(y).at[:-1].add(_blocks_times(upper[:-1], y[1:])).astype(work)

    return jax.lax.custom_linear_solve(
        matvec,
        rhs.astype(work),
        solve=lambda _, b: _block_thomas_solve_normalized(factors, b, transpose),
        transpose_solve=lambda _, b: _block_thomas_solve_normalized(factors, b, not transpose),
    )


def block_cyclic_reduction_factor(
    lower: jax.Array,
    diag: jax.Array,
    upper: jax.Array,
    *,
    cutoff: int = 8,
    factor_dtype=None,
) -> CyclicReductionFactors:
    """Factor by block cyclic reduction down to ``cutoff`` rows, then Thomas.

    Each level eliminates the odd rows ``j``, all at once: with
    ``P_j = D_j^{-1} L_j`` and ``Q_j = D_j^{-1} U_j`` from one batched LU, the
    even rows ``i`` form the half-size block-tridiagonal system

        ``L'_i = -L_i P_{i-1}``, ``D'_i = D_i - L_i Q_{i-1} - U_i P_{i+1}``,
        ``U'_i = -U_i Q_{i+1}``,

    which is reduced again until at most ``cutoff`` rows remain and is then
    factored by :func:`block_thomas_factor` with ``normalized=True``. Total
    work stays ``O(n_blocks m^3)`` with a larger constant than Thomas; the
    dependency chain shortens from ``n_blocks`` to about
    ``log2(n_blocks / cutoff) + cutoff`` batched steps. Partial pivoting is
    within blocks only, and the elimination order differs from Thomas, so it
    can meet a different (possibly singular) diagonal block on the same
    invertible matrix. Arguments and the ignored ``lower[0]``/``upper[-1]``
    follow :func:`block_thomas_factor`; ``cutoff >= n_blocks`` is plain
    Thomas.

    Args:
        lower: sub-diagonal blocks, shape ``(n_blocks, m, m)``; ``lower[0]``
            is ignored.
        diag: diagonal blocks, shape ``(n_blocks, m, m)``.
        upper: super-diagonal blocks, shape ``(n_blocks, m, m)``;
            ``upper[-1]`` is ignored.
        cutoff: positive static row count at which reduction stops and the
            remaining system is factored by Thomas.
        factor_dtype: optional lower precision for the odd-row LU factors and
            the leaf, as in :func:`block_thomas_factor`.

    Returns:
        :class:`CyclicReductionFactors` for :func:`block_thomas_solve`.
    """
    if cutoff < 1:
        raise ValueError("cutoff must be positive")
    lower, diag, upper = map(jnp.asarray, (lower, diag, upper))
    work = jnp.result_type(diag)
    fdt = work if factor_dtype is None else _same_kind(factor_dtype, work)
    levels = []
    while diag.shape[0] > cutoff:
        n = diag.shape[0]
        n_odd, n_even = n // 2, (n + 1) // 2
        odd_upper = upper[1::2]
        if n % 2 == 0:  # the last odd row is the last row: its upper block is ignored
            odd_upper = odd_upper.at[-1].set(0)
        odd_lu, odd_piv = jax.vmap(lu_factor)(diag[1::2].astype(fdt))
        transfers = jax.vmap(lambda a, b, r: lu_solve((a, b), r))(
            odd_lu, odd_piv, jnp.concatenate((lower[1::2], odd_upper), -1).astype(fdt)
        ).astype(work)
        p_odd, q_odd = transfers[..., : diag.shape[-1]], transfers[..., diag.shape[-1] :]
        even_lower, even_diag, even_upper = lower[0::2], diag[0::2], upper[0::2]
        zero = jnp.zeros_like(even_diag[:1])
        new_diag = even_diag.at[1:].add(-_matmul(even_lower[1:], q_odd[: n_even - 1]))
        new_diag = new_diag.at[:n_odd].add(-_matmul(even_upper[:n_odd], p_odd))
        new_lower = jnp.concatenate((zero, -_matmul(even_lower[1:], p_odd[: n_even - 1])))
        new_upper = -_matmul(even_upper[:n_odd], q_odd)
        if n_odd < n_even:
            new_upper = jnp.concatenate((new_upper, zero))
        levels.append(
            CyclicReductionLevel(odd_lu, odd_piv, p_odd, q_odd, even_lower, even_upper)
        )
        lower, diag, upper = new_lower, new_diag, new_upper
    leaf = cast(
        NormalizedBlockTridiagFactors,
        block_thomas_factor(lower, diag, upper, factor_dtype=factor_dtype, normalized=True),
    )
    return CyclicReductionFactors(tuple(levels), leaf)


def _cyclic_reduction_solve(
    factors: CyclicReductionFactors, rhs: jax.Array, transpose: bool
) -> jax.Array:
    """Primal or transposed substitution through a cyclic-reduction tree.

    With odd rows ordered first, a level is ``[[E, F], [G, H]]``, ``T =
    E^{-1} F`` and the reduced matrix ``S = H - G T``. Primal: ``g = E^{-1}
    b_o``, ``x_e = S^{-1}(b_e - G g)``, ``x_o = g - T x_e``. Transposed, from
    the same tree: ``x_e = S^{-T}(b_e - T^T b_o)``, ``x_o = E^{-T}(b_o - G^T
    x_e)``.
    """
    work = jnp.result_type(rhs, factors.leaf.coupling)
    rhs = jnp.asarray(rhs, work)
    fdt = _same_kind(factors.leaf.delta_lu.dtype, work)
    trans = int(transpose)

    def odd_solve(level, v):
        return jax.vmap(lambda a, b, r: lu_solve((a, b), r.astype(fdt), trans=trans))(
            level.odd_lu.astype(fdt), level.odd_piv, v
        ).astype(work)

    def pad(v, n):  # append zero rows up to length n
        return jnp.concatenate((v, jnp.zeros((n - v.shape[0], *v.shape[1:]), v.dtype)))

    stack = []
    for level in factors.levels:
        n_odd, n_even = level.odd_lu.shape[0], level.even_lower.shape[0]
        b_odd, b_even = rhs[1::2], rhs[0::2]
        if transpose:
            moved = _blocks_times(level.lower_transfer, b_odd, True)
            reduced = b_even - pad(moved, n_even)
            reduced = reduced.at[1:].add(
                -_blocks_times(level.upper_transfer[: n_even - 1], b_odd[: n_even - 1], True)
            )
            stack.append((level, b_odd))
        else:
            g = odd_solve(level, b_odd)
            reduced = b_even.at[1:].add(-_blocks_times(level.even_lower[1:], g[: n_even - 1]))
            reduced = reduced.at[:n_odd].add(-_blocks_times(level.even_upper[:n_odd], g))
            stack.append((level, g))
        rhs = reduced
    x = _block_thomas_solve_normalized(factors.leaf, rhs, transpose)
    for level, saved in reversed(stack):
        n_odd = level.odd_lu.shape[0]
        x_prev, x_next = x[:n_odd], pad(x[1:], n_odd)[:n_odd]
        if transpose:
            from_next = _blocks_times(level.even_lower[1:], x[1:], True)
            pulled = _blocks_times(level.even_upper[:n_odd], x_prev, True) + pad(
                from_next, n_odd
            )[:n_odd]
            x_odd = odd_solve(level, saved - pulled)
        else:
            x_odd = (
                saved
                - _blocks_times(level.lower_transfer, x_prev)
                - _blocks_times(level.upper_transfer, x_next)
            )
        merged = jnp.zeros((x.shape[0] + n_odd, *x.shape[1:]), work)
        x = merged.at[0::2].set(x).at[1::2].set(x_odd)
    return x


def block_thomas_solve(
    factors: BlockTridiagFactors
    | NormalizedBlockTridiagFactors
    | CyclicReductionFactors
    | GeneratedBlockTridiagFactors,
    rhs: jax.Array,
    transpose: bool = False,
    adjoint: bool = False,
) -> jax.Array:
    """Solve using precomputed factors.

    With ``transpose=True`` this solves the *transposed* system
    ``A^T x = rhs`` reusing the same factors: for the same elimination order
    the Schur complements of ``A^T`` are exactly ``Delta_k^T`` (inductively,
    ``Delta'_{N-1} = D_{N-1}^T`` and ``Delta'_k = D_k^T - L_{k+1}^T
    Delta_{k+1}^{-T} U_k^T = Delta_k^T``), so the stored LU factors serve
    both directions via ``trans=1`` triangular solves. The off-diagonal
    blocks swap roles and transpose: the downward sweep uses ``L_{k+1}^T``
    where the forward solve used ``U_k``, and the upward substitution uses
    ``U_{k-1}^T`` where it used ``L_k``. One elimination thus covers the
    forward and the adjoint solve, exactly what implicit differentiation
    needs.

    :class:`GeneratedBlockTridiagFactors` is accepted here on the same terms.
    Those factors carry no off-diagonal bands, so both sweeps call the factored
    ``block_fn`` again, one block at a time, in place of reading them; the
    transposed solve is exact under that policy too, because it needs the same
    two blocks per row.

    :class:`NormalizedBlockTridiagFactors` (``normalized=True``) solve through
    the stored ``C_k`` and apply each Schur LU once rather than twice, with the
    same transpose and adjoint contracts, and so do the
    :class:`CyclicReductionFactors` of :func:`block_cyclic_reduction_factor`.
    Normalized factors also use the least memory in reverse mode: a cotangent of
    ``rhs`` is one more solve, where the other kinds save their off-diagonal
    blocks from both sweeps.

    Args:
        factors: output of :func:`block_thomas_factor` or
            :func:`block_thomas_factor_fn`, under any storage policy.
        rhs: ``(n_blocks, m)`` or ``(n_blocks, m, n_rhs)``.
        transpose: if True, solve ``A^T x = rhs`` instead of ``A x = rhs``.
            ``A^T`` is the plain transpose, without conjugation.
        adjoint: if True, solve ``A^H x = rhs`` (conjugate transpose) from the
            same factors, as ``x = conj(A^{-T} conj(rhs))``. For a Hermitian
            ``A`` this equals the forward solve. Exclusive with ``transpose``.

    Returns:
        Solution with the same shape as ``rhs``.
    """
    if adjoint:
        if transpose:
            raise ValueError("transpose and adjoint are mutually exclusive")
        return jnp.conj(block_thomas_solve(factors, jnp.conj(rhs), transpose=True))
    if isinstance(factors, GeneratedBlockTridiagFactors):
        return _block_thomas_solve_regenerated(factors, rhs, transpose)
    if isinstance(factors, NormalizedBlockTridiagFactors):
        return _block_thomas_implicit_normalized(factors, rhs, transpose)
    if isinstance(factors, CyclicReductionFactors):
        return _cyclic_reduction_solve(factors, rhs, transpose)
    delta_lu, delta_piv, lower, upper = factors
    lower, upper = jnp.asarray(lower), jnp.asarray(upper)
    # The stored bands are read by index inside the same scans that serve the
    # generated factors; ``upper[-1]`` and ``lower[0]`` are masked out there.
    read_bands = GeneratedBlockTridiagFactors(
        delta_lu,
        delta_piv,
        lambda k: (lower[k], jnp.zeros((), lower.dtype), upper[k]),
        rhs.shape[0],
        jnp.result_type(lower),
    )
    return _block_thomas_solve_regenerated(read_bands, rhs, transpose)


_STORES = ("lu", "inverse")


@jax.tree_util.register_pytree_node_class
@dataclasses.dataclass(frozen=True, eq=False)
class OperatorBlockTridiagFactors:
    """Schur factors of a block-tridiagonal system with operator couplings.

    Returned by :func:`block_thomas_factor_ops`, consumed by
    :func:`block_thomas_solve_ops`. No off-diagonal block is stored: the
    solve applies ``L_k`` and ``U_k`` through ``couple``.

    Attributes:
        blocks: ``(n_blocks, m, m)``; LU factors of ``Delta_k`` for
            ``store="lu"``, or ``Delta_k^{-1}`` for ``store="inverse"``, in the
            factor precision.
        pivots: ``(n_blocks, m)`` LU pivots, or ``None`` for ``"inverse"``.
        params: coupling parameters passed to ``couple``. A pytree *child*,
            so batched or traced coefficients can cross ``jit``/``vmap``.
        couple: the coupling action (static; see :func:`block_thomas_factor_ops`).
        work_dtype: working precision of the diagonal blocks (static).
        store: ``"lu"`` or ``"inverse"`` (static).
    """

    blocks: jax.Array
    pivots: jax.Array | None
    params: object
    couple: Callable
    work_dtype: object
    store: str

    def tree_flatten(self):
        return (self.blocks, self.pivots, self.params), (self.couple, self.work_dtype, self.store)

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        return cls(*children, *aux_data)


def block_thomas_factor_ops(
    diag: jax.Array | Callable[[jax.Array], jax.Array],
    couple: Callable,
    params=None,
    *,
    n_blocks: int | None = None,
    factor_dtype=None,
    store: str = "lu",
) -> OperatorBlockTridiagFactors:
    """Schur sweep for block-tridiagonal systems whose couplings are operators.

    Same elimination order and recurrences as :func:`block_thomas_factor`, for
    ``L_k x_{k-1} + D_k x_k + U_k x_{k+1} = b_k`` with dense ``D_k`` and
    ``L_k``, ``U_k`` available only as actions, e.g. ``a_k S + b_k diag(mu)``
    with one sparse stencil ``S``. Each step materializes at most one ``m x m``
    block and forms ``U_k Delta_{k+1}^{-1} L_{k+1}`` by applying ``U_k`` to a
    matrix instead of the stored-band route's dense ``m^3`` product.

    Coupling contract. ``couple(params, k, Z, *, which, transpose)`` must return
    ``C Z`` for a 2-D ``Z`` of shape ``(m, r)``, ``r >= 1``, where ``C`` is
    ``L_k`` (``which="lower"``) or ``U_k`` (``which="upper"``), transposed when
    ``transpose=True``. ``k`` is a traced int32 in ``[0, n_blocks)``; ``which``
    and ``transpose`` are static Python values. It must be linear in ``Z`` and a
    pure function of ``(params, k)``. ``L_0`` and ``U_{n-1}`` never affect the
    result but are applied to exact zeros, so they must be finite. Transposed
    actions are required by ``store="inverse"`` and by ``transpose=True``
    solves, hence by :func:`jax.linear_transpose` and reverse mode of the solve;
    ``store="lu"`` primal solves never request them. Batched or traced
    coefficients belong in ``params``, which the factors carry as data;
    ``couple`` itself is static, so pass the same function object each time to
    avoid recompiling.

    Storage. ``store="lu"`` keeps LU factors and pivots of ``Delta_k``: one
    ``lu_solve`` of the materialized ``L_{k+1}`` plus one ``lu_factor`` per
    step, and two triangular solves per block per application.
    ``store="inverse"`` keeps ``Delta_k^{-1}``: the step applies ``L_{k+1}^T``
    to ``Delta_{k+1}^{-T}`` and inverts ``Delta_k``, and each application is a
    matrix product. Both store ``n_blocks * m^2`` values, a third of the
    stored-band factors.

    Args:
        diag: ``(n_blocks, m, m)`` diagonal blocks, or ``diag(k) -> (m, m)``
            evaluated once per block (then ``n_blocks`` is required).
        couple: coupling action, contract above.
        params: pytree passed as the first argument of ``couple``.
        n_blocks: static block count; inferred from an array ``diag``.
        factor_dtype: optional lower precision for the Schur factorizations or
            inverses, with the contract of :func:`block_thomas_factor`
            (practically ``jnp.float32``). Coupling actions and the
            substitution accumulate in the working precision of ``diag``.
        store: ``"lu"`` or ``"inverse"``.

    Returns:
        :class:`OperatorBlockTridiagFactors` for :func:`block_thomas_solve_ops`.
    """
    if store not in _STORES:
        raise ValueError(f"store must be one of {_STORES}, got {store!r}")
    if callable(diag):
        if n_blocks is None:
            raise ValueError("n_blocks is required when diag is callable")
        diag_fn = diag
    else:
        if n_blocks is not None and n_blocks != diag.shape[0]:
            raise ValueError("n_blocks disagrees with diag.shape[0]")
        n_blocks = int(diag.shape[0])
        diag_fn = lambda k: diag[k]  # noqa: E731
    if n_blocks < 1:
        raise ValueError("n_blocks must be positive")

    d_last = diag_fn(jnp.int32(n_blocks - 1))
    work = jnp.result_type(d_last)
    fdt = work if factor_dtype is None else _same_kind(factor_dtype, work)
    apply = partial(couple, params)
    indices = jnp.arange(n_blocks - 1, dtype=jnp.int32)
    pivots: jax.Array | None

    if store == "lu":
        eye = jnp.eye(d_last.shape[-1], dtype=work)

        def step(delta_next, k):
            lower_next = apply(k + 1, eye, which="lower", transpose=False)
            solved = lu_solve(delta_next, lower_next.astype(fdt)).astype(work)
            product = apply(k, solved, which="upper", transpose=False)
            delta = lu_factor((diag_fn(k) - product).astype(fdt))
            return delta, delta

        last = lu_factor(d_last.astype(fdt))
        _, (lus, pivs) = jax.lax.scan(step, last, indices, reverse=True)
        blocks = jnp.concatenate([lus, last[0][None]], axis=0)
        pivots = jnp.concatenate([pivs, last[1][None]], axis=0)
    else:
        swap = partial(jnp.swapaxes, axis1=-1, axis2=-2)

        def step_inverse(inv_next, k):
            # Delta_{k+1}^{-1} L_{k+1} = (L_{k+1}^T Delta_{k+1}^{-T})^T: one action,
            # no dense L and no m^3 product.
            solved = swap(apply(k + 1, swap(inv_next).astype(work), which="lower", transpose=True))
            product = apply(k, solved, which="upper", transpose=False)
            inv = jnp.linalg.inv((diag_fn(k) - product).astype(fdt))
            return inv, inv

        last_inverse = jnp.linalg.inv(d_last.astype(fdt))
        _, inverses = jax.lax.scan(step_inverse, last_inverse, indices, reverse=True)
        blocks, pivots = jnp.concatenate([inverses, last_inverse[None]], axis=0), None
    return OperatorBlockTridiagFactors(blocks, pivots, params, couple, work, store)


def block_thomas_solve_ops(
    factors: OperatorBlockTridiagFactors, rhs: jax.Array, transpose: bool = False
) -> jax.Array:
    """Solve with :class:`OperatorBlockTridiagFactors`, primal or transposed.

    The recurrences are those of :func:`_block_thomas_solve_regenerated`: a
    reverse scan carrying ``z_{k+1} = Delta_{k+1}^{-1} sigma_{k+1}`` and
    forming ``sigma_k = b_k - U_k z_{k+1}``, then a forward scan forming
    ``x_k = Delta_k^{-1} (sigma_k - L_k x_{k-1})``. For ``transpose=True`` the
    couplings become ``L_{k+1}^T`` and ``U_{k-1}^T`` and ``Delta_k^{-1}``
    becomes ``Delta_k^{-T}``. The same factors serve ``A^T``.

    Both scans iterate over block indices and thread one ``(n_blocks, m, r)``
    buffer through the carry, so nothing linear in ``rhs`` is a scan input and
    the solve stays transposable on JAX releases before 0.10. Factors are read
    one block per step as scan constants: under ``vmap`` a batched scan input
    moves its batch axis behind the scan axis and copies the band, a batched
    constant does not.

    Args:
        factors: output of :func:`block_thomas_factor_ops`.
        rhs: ``(n_blocks, m)`` or ``(n_blocks, m, n_rhs)``; ``couple`` always
            receives 2-D ``(m, r)`` operands.
        transpose: solve ``A^T x = rhs``; requires transposed coupling actions.

    Returns:
        Solution with the shape of ``rhs``, in the promoted precision of
        ``rhs`` and the diagonal blocks.
    """
    blocks, pivots = factors.blocks, factors.pivots
    n_blocks = int(blocks.shape[0])
    if int(rhs.shape[0]) != n_blocks:
        raise ValueError("rhs leading dimension must equal n_blocks")
    work = jnp.result_type(rhs, factors.work_dtype)
    fdt = _same_kind(blocks.dtype, work)

    # Recompute coupling weights in reverse mode instead of saving a copy per scan step.
    def apply(k, z, *, which, transpose):
        couple = partial(factors.couple, factors.params, which=which, transpose=transpose)
        return jax.checkpoint(couple, prevent_cse=False)(k, z)

    vector = rhs.ndim == 2
    buffer = (rhs[..., None] if vector else rhs).astype(work)
    read = lambda values, k: jax.lax.dynamic_index_in_dim(values, k, 0, keepdims=False)  # noqa: E731
    write = lambda values, v, k: jax.lax.dynamic_update_index_in_dim(values, v, k, 0)  # noqa: E731

    if factors.store == "lu":

        def inverse(k, v):
            factor = (read(blocks, k).astype(fdt), read(pivots, k))
            return lu_solve(factor, v.astype(fdt), trans=int(transpose)).astype(work)

    else:

        def inverse(k, v):
            block = read(blocks, k)
            block = jnp.swapaxes(block, -1, -2) if transpose else block
            return _matmul(block, v.astype(fdt)).astype(work)

    # Without this, reverse mode saves every per-step block read as a stacked
    # scan residual (a copy of the band per scan). Rematerializing leaves the
    # index as the only per-step residual; the band itself is loop-invariant.
    inverse = jax.checkpoint(
        inverse, prevent_cse=False, policy=jax.checkpoint_policies.nothing_saveable
    )

    # The zero carries make the boundary couplings (U_{n-1}, L_0, or their
    # transposed counterparts at the clamped index) act on exact zeros.
    def down(carry, k):
        z_next, values = carry
        if transpose:
            k_next = jnp.minimum(k + 1, n_blocks - 1)
            coupled = apply(k_next, z_next, which="lower", transpose=True)
        else:
            coupled = apply(k, z_next, which="upper", transpose=False)
        sigma = read(values, k) - coupled
        return (inverse(k, sigma), write(values, sigma, k)), None

    def up(carry, k):
        x_previous, values = carry
        if transpose:
            k_previous = jnp.maximum(k - 1, 0)
            coupled = apply(k_previous, x_previous, which="upper", transpose=True)
        else:
            coupled = apply(k, x_previous, which="lower", transpose=False)
        x = inverse(k, read(values, k) - coupled)
        return (x, write(values, x, k)), None

    indices = jnp.arange(n_blocks, dtype=jnp.int32)
    zero = jnp.zeros(buffer.shape[1:], work)
    (_, sigma), _ = jax.lax.scan(down, (zero, buffer), indices, reverse=True)
    (_, solution), _ = jax.lax.scan(up, (zero, sigma), indices)
    return solution[..., 0] if vector else solution


def block_thomas(
    lower: jax.Array,
    diag: jax.Array,
    upper: jax.Array,
    rhs: jax.Array,
) -> jax.Array:
    """Solve a block-tridiagonal system by Schur-complement elimination.

    Convenience wrapper: :func:`block_thomas_factor` (``normalized=True``)
    then :func:`block_thomas_solve`. For repeated solves with the same matrix,
    call the two stages directly and reuse the factors. The normalized factors
    apply each Schur LU once per sweep, which matters most here: a gradient
    runs one primal and one transposed solve on the same factors.

    Args:
        lower: ``L_k`` blocks, ``(n_blocks, m, m)``; ``lower[0]`` ignored.
        diag: ``D_k`` blocks, ``(n_blocks, m, m)``.
        upper: ``U_k`` blocks, ``(n_blocks, m, m)``; ``upper[-1]`` ignored.
        rhs: ``(n_blocks, m)`` or ``(n_blocks, m, n_rhs)``.

    Returns:
        ``x`` with the same shape as ``rhs``.
    """
    factors = block_thomas_factor(lower, diag, upper, normalized=True)
    return jax.lax.custom_linear_solve(
        lambda x: block_tridiag_matvec(lower, diag, upper, x),
        rhs.astype(jnp.result_type(lower, diag, upper, rhs)),
        solve=lambda _, b: block_thomas_solve(factors, b),
        transpose_solve=lambda _, b: block_thomas_solve(factors, b, transpose=True),
    )


def block_tridiag_matvec(
    lower: jax.Array, diag: jax.Array, upper: jax.Array, x: jax.Array
) -> jax.Array:
    """Apply a block-tridiagonal operator without forming a dense matrix.

    ``(A x)_k = L_k x_{k-1} + D_k x_k + U_k x_{k+1}``, evaluated for every
    block at once. ``x`` and the result share the layout of the right-hand
    side, ``(n_blocks, m)`` or ``(n_blocks, m, n_rhs)``. This independent
    operator action is also used by residual diagnostics.

    Args:
        lower: sub-diagonal blocks, shape ``(n_blocks, m, m)``; ``lower[0]``
            is not used.
        diag: diagonal blocks, shape ``(n_blocks, m, m)``.
        upper: super-diagonal blocks, shape ``(n_blocks, m, m)``;
            ``upper[-1]`` is not used.
        x: input, shape ``(n_blocks, m)`` or ``(n_blocks, m, n_rhs)``.

    Returns:
        ``A x`` with the same leading layout as ``x``.
    """
    sub = "kij,kj...->ki..."
    y = _einsum(sub, diag, x)
    y = y.at[1:].add(_einsum(sub, lower[1:], x[:-1]))
    y = y.at[:-1].add(_einsum(sub, upper[:-1], x[1:]))
    return y


def block_tridiag_relative_residual(
    lower: jax.Array,
    diag: jax.Array,
    upper: jax.Array,
    solution: jax.Array,
    rhs: jax.Array,
) -> jax.Array:
    """Return ``||b - A x||_2 / max(||b||_2, tiny)`` per right-hand side.

    A vector right-hand side returns a scalar. Multiple right-hand sides return
    one value per final column. Every block row is included, so this diagnostic
    cannot silently omit a truncated high-mode tail.

    Args:
        lower: sub-diagonal blocks, shape ``(n_blocks, m, m)``.
        diag: diagonal blocks, shape ``(n_blocks, m, m)``.
        upper: super-diagonal blocks, shape ``(n_blocks, m, m)``.
        solution: candidate ``x``, shape ``(n_blocks, m)`` or
            ``(n_blocks, m, n_rhs)``.
        rhs: right-hand side ``b`` with the same shape as ``solution``.

    Returns:
        Real relative residual: a scalar for a vector right-hand side, shape
        ``(n_rhs,)`` for multiple right-hand sides.
    """
    residual = rhs - block_tridiag_matvec(lower, diag, upper, solution)
    axes = tuple(range(residual.ndim - 1)) if residual.ndim > 2 else None
    residual_norm = jnp.linalg.norm(residual, axis=axes)
    rhs_norm = jnp.linalg.norm(rhs, axis=axes)
    tiny = jnp.finfo(residual.real.dtype).tiny
    return residual_norm / jnp.maximum(rhs_norm, tiny)


def _lu_solve_mixed(delta, rhs: jax.Array, *, trans: int = 0) -> jax.Array:
    """Solve ``delta x = rhs`` in the complex precision of ``delta`` when ``rhs`` is complex."""
    work = jnp.result_type(delta[0], rhs)
    fdt = _same_kind(delta[0].dtype, work)
    return lu_solve(
        (delta[0].astype(fdt), delta[1]),
        rhs.astype(fdt),
        trans=trans,
    ).astype(work)


def _project_cotangent(cotangent: jax.Array, like: jax.Array) -> jax.Array:
    """Project a differentiated cotangent back to a primal array's dtype."""
    if jnp.issubdtype(like.dtype, jnp.complexfloating):
        return cotangent.astype(like.dtype)
    return jnp.real(cotangent).astype(like.dtype)


def _solve_matrix_and_rhs(delta, matrix_rhs, rhs):
    """Keep matrix-side arithmetic independent of the source column count."""
    return lu_solve(delta, matrix_rhs.astype(delta[0].dtype)), _lu_solve_mixed(delta, rhs)


def mixed_precision_block_thomas(
    lower: jax.Array,
    diag: jax.Array,
    upper: jax.Array,
    rhs: jax.Array,
    *,
    factor_dtype=jnp.float32,
    refine_steps: int = 2,
    implicit_adjoint: bool = True,
) -> jax.Array:
    """Block-tridiagonal solve with a low-precision factorization + refinement.

    Factors once with :func:`block_thomas_factor` in ``factor_dtype``, the
    dense Schur-complement LU factorizations, the dominant cost of the sweep,
    then run at (e.g.) float32 throughput, up to 32x that of float64 on
    consumer GPUs, and recovers working-precision accuracy with
    ``refine_steps`` sweeps of :func:`solvax.refine.iterative_refinement`. Each
    sweep forms the residual with the working-precision operator and corrects
    it with one low-precision :func:`block_thomas_solve`, so the result matches
    the full-precision solve to working-precision accuracy whenever
    ``kappa(A) * u_low < 1`` (Carson & Higham 2018; see :mod:`solvax.refine`).

    This composes the existing factor/solve with iterative refinement, no
    parallel scan, and stays jit/vmap/grad-transparent like the rest of the
    module.

    Args:
        lower: ``L_k`` blocks, ``(n_blocks, m, m)``; ``lower[0]`` ignored.
        diag: ``D_k`` blocks, ``(n_blocks, m, m)``.
        upper: ``U_k`` blocks, ``(n_blocks, m, m)``; ``upper[-1]`` ignored.
        rhs: ``(n_blocks, m)`` or ``(n_blocks, m, n_rhs)``.
        factor_dtype: precision for the LU factorizations (default float32,
            the fast low precision supported by the LAPACK/cuSOLVER ``getrf``
            backend; half precision is not, see :func:`block_thomas_factor`).
        refine_steps: number of refinement sweeps (static int); ``0`` returns
            the bare low-precision solve.
        implicit_adjoint: kept for compatibility and ignored. Forward and
            reverse mode always differentiate the solve implicitly
            (:func:`jax.lax.custom_linear_solve`): the tangent and adjoint
            systems ``A dx = db - dA x`` and ``A^T lam = cotangent`` are solved
            by the same refinement with the transposed low-precision factors,
            with no extra factorization and no taping of the refinement loop, so
            the derivatives inherit the refined working-precision error.

    Returns:
        ``x`` with the shape of ``rhs`` and the promoted precision of the bands and ``rhs``.
    """
    dtype = jnp.result_type(lower, diag, upper, rhs)
    factors = block_thomas_factor(lower, diag, upper, factor_dtype=factor_dtype)
    lower_t, diag_t, upper_t = _transpose_bands(lower, diag, upper)

    def refined(bands, transpose):
        def solve(_, b):
            x, _ = iterative_refinement(
                lambda v: block_tridiag_matvec(*bands, v),
                b,
                lambda r: block_thomas_solve(factors, r, transpose=transpose),
                iterations=refine_steps,
                residual_dtype=jnp.result_type(b),
            )
            return x

        return solve

    return jax.lax.custom_linear_solve(
        lambda x: block_tridiag_matvec(lower, diag, upper, x),
        rhs.astype(dtype),
        solve=refined((lower, diag, upper), False),
        transpose_solve=refined((lower_t, diag_t, upper_t), True),
    )


def _band_gradients(lam: jax.Array, x: jax.Array):
    """Band gradients of a solve: ``bar A = -lambda x^T`` restricted to the band.

    ``bar D_j = -lam_j x_j^T``, ``bar L_j = -lam_j x_{j-1}^T`` (``j >= 1``),
    ``bar U_j = -lam_j x_{j+1}^T`` (``j <= N-2``); trailing right-hand-side
    axes are summed out.
    """
    lam2 = lam.reshape(lam.shape[0], lam.shape[1], -1)
    x2 = x.reshape(x.shape[0], x.shape[1], -1)
    outer = lambda a, b: -_einsum("jmr,jnr->jmn", a, b)  # noqa: E731
    x_below = jnp.concatenate([jnp.zeros_like(x2[:1]), x2[:-1]], axis=0)
    x_above = jnp.concatenate([x2[1:], jnp.zeros_like(x2[:1])], axis=0)
    diag_bar = outer(lam2, x2)
    lower_bar = outer(lam2, x_below).at[0].set(0.0)
    upper_bar = outer(lam2, x_above).at[-1].set(0.0)
    return lower_bar, diag_bar, upper_bar


def _block_thomas_truncated_impl(
    lower: jax.Array,
    diag: jax.Array,
    upper: jax.Array,
    rhs_low: jax.Array,
    keep_lowest: int,
) -> jax.Array:
    """Block-tridiagonal solve returning only the lowest ``keep_lowest`` blocks.

    Requires the right-hand side to vanish for ``k >= keep_lowest``
    (``rhs_low`` holds the nonzero head). The downward Schur sweep runs over
    all blocks but stores nothing above ``keep_lowest``; the upward
    substitution stops there. Peak memory O(keep_lowest * m^2), independent
    of ``n_blocks``.

    Args:
        lower, diag, upper: as in :func:`block_thomas`.
        rhs_low: nonzero head of the right-hand side, shape
            ``(keep_lowest, m)`` or ``(keep_lowest, m, n_rhs)``.
        keep_lowest: static number of solution blocks to compute
            (1 <= keep_lowest <= n_blocks; equality recovers the full solve).

    Returns:
        The lowest ``keep_lowest`` solution blocks, same layout as ``rhs_low``.
    """
    k = keep_lowest
    n = diag.shape[0]
    if not 1 <= k <= n:
        raise ValueError("need 1 <= keep_lowest <= n_blocks")
    if rhs_low.shape[0] != k:
        raise ValueError("rhs_low must have keep_lowest leading blocks")

    band_dtype = jnp.result_type(lower, diag, upper)
    work = jnp.result_type(band_dtype, rhs_low)
    lower, diag, upper = (
        lower.astype(band_dtype),
        diag.astype(band_dtype),
        upper.astype(band_dtype),
    )
    rhs_low = jnp.asarray(rhs_low, work)

    # Tail sweep (blocks n-1 .. k): carry only the running Schur complement.
    def tail_step(carry, inputs):
        delta_next = carry
        d_j, u_j, l_next = inputs
        delta_j = lu_factor(d_j - _matmul(u_j, lu_solve(delta_next, l_next)))
        return delta_j, None

    last = lu_factor(diag[-1])
    tail_inputs = (diag[k:-1], upper[k:-1], lower[k + 1 :])
    delta_tail, _ = jax.lax.scan(tail_step, last, tail_inputs, reverse=True)

    # Head sweep (blocks k-1 .. 0): rhs is nonzero here; the sigma feeding in
    # from above is zero because the rhs vanishes for j >= k.
    def head_step(carry, inputs):
        delta_next_lu, delta_next_piv, sigma_next = carry
        d_j, u_j, l_next, b_j = inputs
        x, solved_sigma = _solve_matrix_and_rhs(
            (delta_next_lu, delta_next_piv), l_next, sigma_next
        )
        sigma_j = (b_j - _matmul(u_j, solved_sigma)).astype(work)
        # Prevent merging the Schur and source GEMMs.
        lu_j, piv_j = lu_factor(d_j - _matmul(_schur_barrier(u_j), x))
        return (lu_j, piv_j, sigma_j), (lu_j, piv_j, sigma_j)

    upper_head = upper[:k]
    lower_next = lower[1 : k + 1]
    if k == n:
        # The head sweep now covers every block; its top step has no block
        # above, encoded as U_{n-1} = 0 (the padded lower partner is then
        # annihilated, and the initial carry acts as a dummy).
        upper_head = upper_head.at[-1].set(0.0)
        lower_next = jnp.concatenate([lower_next, lower[:1]], axis=0)

    carry0 = (delta_tail[0], delta_tail[1], jnp.zeros_like(rhs_low[0], work))
    head_inputs = (diag[:k], upper_head, lower_next, rhs_low)
    _, (lus, pivs, sigmas) = jax.lax.scan(
        head_step, carry0, head_inputs, reverse=True
    )

    def up_step(x_prev, inputs):
        lu_j, piv_j, l_j, sigma_j = inputs
        x_j = _lu_solve_mixed((lu_j, piv_j), sigma_j - _matmul(l_j, x_prev))
        return x_j, x_j

    x0 = _lu_solve_mixed((lus[0], pivs[0]), sigmas[0])
    inputs_up = (lus[1:], pivs[1:], lower[1:k], sigmas[1:])
    _, xs = jax.lax.scan(up_step, x0, inputs_up)
    return jnp.concatenate([x0[None], xs], axis=0)


def _transpose_bands(
    lower: jax.Array, diag: jax.Array, upper: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Bands of ``A^T`` for a block-tridiagonal ``A``.

    ``(A^T)_{j,j-1} = (A_{j-1,j})^T = U_{j-1}^T`` and
    ``(A^T)_{j,j+1} = (A_{j+1,j})^T = L_{j+1}^T``: the off-diagonals swap and
    each block transposes. The out-of-domain slots ``lower[0]``/``upper[-1]``
    stay zero.
    """
    t = lambda a: jnp.swapaxes(a, -1, -2)  # noqa: E731
    lower_t = jnp.concatenate([jnp.zeros_like(upper[:1]), t(upper[:-1])], axis=0)
    upper_t = jnp.concatenate([t(lower[1:]), jnp.zeros_like(lower[:1])], axis=0)
    return lower_t, t(diag), upper_t


def _windowed_leading_solve(
    lower: jax.Array,
    diag: jax.Array,
    upper: jax.Array,
    rhs_low: jax.Array,
    keep_lowest: int,
    window: int,
) -> tuple[jax.Array, int]:
    """Solve the leading ``W = keep_lowest + window`` principal subsystem.

    Uses a homogeneous closure at block ``W`` (the tail is dropped): with the
    right-hand side zero above ``keep_lowest``, block ``j`` of the full solution
    is reproduced with error ``O(rho^{W-j})`` under block diagonal dominance
    (Demko--Moss--Smith decay). Returns the ``W`` leading solution blocks and
    ``W``; peak memory ``O(W m^2)``, independent of the block count.
    """
    n = diag.shape[0]
    w = min(keep_lowest + window, n)
    pad = jnp.zeros((w - keep_lowest, *rhs_low.shape[1:]), rhs_low.dtype)
    rhs = jnp.concatenate([rhs_low, pad], axis=0)
    return block_thomas(lower[:w], diag[:w], upper[:w], rhs), w


@partial(jax.custom_vjp, nondiff_argnums=(4, 5))
def _block_thomas_truncated_bounded(
    lower: jax.Array,
    diag: jax.Array,
    upper: jax.Array,
    rhs_low: jax.Array,
    keep_lowest: int,
    adjoint_window: int,
) -> jax.Array:
    return _block_thomas_truncated_impl(lower, diag, upper, rhs_low, keep_lowest)


def _bounded_fwd(lower, diag, upper, rhs_low, keep_lowest, adjoint_window):
    x_low = _block_thomas_truncated_impl(lower, diag, upper, rhs_low, keep_lowest)
    return x_low, (lower, diag, upper, rhs_low)


def _bounded_bwd(keep_lowest, adjoint_window, residual, cotangent):
    lower, diag, upper, rhs_low = residual
    lower_t, diag_t, upper_t = _transpose_bands(lower, diag, upper)

    # rhs-adjoint (exact): b_bar = P_K A^{-T} E_K x_bar is itself a truncated
    # solve of the transpose -- O(keep_lowest * m^2), no truncation error.
    rhs_bar = _block_thomas_truncated_impl(
        lower_t, diag_t, upper_t, cotangent, keep_lowest
    )

    # band-adjoint (windowed): the full primal/adjoint spread over all blocks but
    # decay away from the lowest block window; a leading-window re-solve gives the
    # band gradients at O((keep_lowest + adjoint_window) m^2) with O(rho^{2 w})
    # error (Demko decay). Grad blocks G_j = -lambda_j x_{.}^T.
    n, m = diag.shape[0], diag.shape[-1]
    x_win, w = _windowed_leading_solve(
        lower, diag, upper, rhs_low, keep_lowest, adjoint_window
    )
    lam_win, _ = _windowed_leading_solve(
        lower_t, diag_t, upper_t, cotangent, keep_lowest, adjoint_window
    )
    outer = jax.vmap(lambda a, b: _einsum("i...,j...->ij", a, b))
    x_below = jnp.concatenate([jnp.zeros_like(x_win[:1]), x_win[:-1]], axis=0)
    x_above = jnp.concatenate([x_win[1:], jnp.zeros_like(x_win[:1])], axis=0)
    diag_bar = -outer(lam_win, x_win)
    lower_bar = (-outer(lam_win, x_below)).at[0].set(0.0)
    upper_bar = (-outer(lam_win, x_above)).at[-1].set(0.0)

    tail = jnp.zeros((n - w, m, m), diag.dtype)
    pad = lambda g: jnp.concatenate([g, tail], axis=0)  # noqa: E731
    return pad(lower_bar), pad(diag_bar), pad(upper_bar), rhs_bar


_block_thomas_truncated_bounded.defvjp(_bounded_fwd, _bounded_bwd)



def _as_window(adjoint_window):
    """Coerce a window argument to an int, accepting :class:`LocalizationWindow`.

    The advisor returns a record rather than a bare integer, and its whole
    point is to be handed straight back to the solver. Comparing it against a
    bound before coercing it is what made that documented call fail, so the
    coercion happens first, through ``operator.index`` so that anything with
    ``__index__`` --- the advisor's record, a NumPy integer --- is accepted and
    a float is not.
    """
    try:
        return operator.index(adjoint_window)
    except TypeError as exc:
        raise TypeError(
            "adjoint_window must be an integer or expose __index__ "
            f"(got {type(adjoint_window).__name__})"
        ) from exc


def block_thomas_truncated(
    lower: jax.Array,
    diag: jax.Array,
    upper: jax.Array,
    rhs_low: jax.Array,
    keep_lowest: int,
    *,
    adjoint_window: int | None = None,
) -> jax.Array:
    """Block-tridiagonal solve returning only the lowest ``keep_lowest`` blocks.

    Requires the right-hand side to vanish for ``k >= keep_lowest``
    (``rhs_low`` holds the nonzero head). The downward Schur sweep runs over all
    blocks but stores nothing above ``keep_lowest``; the upward substitution
    stops there. Peak memory ``O(keep_lowest * m^2)``, independent of
    ``n_blocks``.

    Args:
        lower, diag, upper: as in :func:`block_thomas`.
        rhs_low: nonzero head of the right-hand side, shape
            ``(keep_lowest, m)`` or ``(keep_lowest, m, n_rhs)``.
        keep_lowest: static number of solution blocks to compute
            (1 <= keep_lowest <= n_blocks; equality recovers the full solve).
        adjoint_window: if ``None`` (default), reverse mode differentiates the
            elimination directly, taping the sweep at ``O(n_blocks * m^2)``. If
            an integer ``w`` --- or any object exposing ``__index__``, such as
            the :class:`LocalizationWindow` returned by
            :func:`localization_crossover_window` --- the exact-window custom
            VJP is used. The bands are routed through the same generated
            construction as :func:`block_thomas_truncated_fn`, so both entry
            points give bitwise-identical finite-window gradients: the
            right-hand-side cotangent is exact at every window, every retained
            row ``j < keep_lowest + w`` contributes exactly, and the only error
            is the omission of the rows above. The differentiated solve runs at
            ``O((keep_lowest + w) m^2)`` memory, independent of ``n_blocks``.
            That omitted tail decays geometrically in ``w`` for block
            diagonally dominant systems; ``w >= n_blocks`` reproduces the exact
            gradient.

    Returns:
        The lowest ``keep_lowest`` solution blocks, same layout as ``rhs_low``.
    """
    if not 1 <= keep_lowest <= diag.shape[0]:
        raise ValueError("need 1 <= keep_lowest <= n_blocks")
    if rhs_low.shape[0] != keep_lowest:
        raise ValueError("rhs_low must have keep_lowest leading blocks")
    if adjoint_window is None:
        return _block_thomas_truncated_impl(lower, diag, upper, rhs_low, keep_lowest)
    adjoint_window = _as_window(adjoint_window)
    if adjoint_window < 0:
        raise ValueError("adjoint_window must be non-negative")
    # Route the windowed reverse mode through the generated exact-window rule so
    # that both public entry points give the same finite-window semantics. The
    # bands are handed over as the differentiable parameter pytree and indexed
    # by the generator, which costs nothing here (they are already
    # materialized) and buys the exactness decomposition: exact right-hand-side
    # cotangent at every window, exact cotangents for every retained row, and an
    # error equal to the omitted rows alone. The superseded leading-principal
    # closure remains reachable through ``_block_thomas_truncated_bounded`` for
    # the ablation reported in the tests. The accuracy costs nothing: at
    # N=256, m=16, w=6 both paths compile to the same 116.3 KiB of reverse-mode
    # temporaries and run in the same 0.61 ms, because indexing a materialized
    # band is what the old closure did anyway.
    return block_thomas_truncated_fn(
        _band_block_fn,
        diag.shape[0],
        rhs_low,
        keep_lowest,
        params=(lower, diag, upper),
        adjoint_window=adjoint_window,
    )


def _band_block_fn(params, k):
    """Index stored bands as a generated row: ``(L_k, D_k, U_k)``.

    Used to give :func:`block_thomas_truncated` the same exact-window reverse
    rule as the generated entry point; the parameter pytree is the band triple
    itself, so the row cotangents pull back to the arrays directly.
    """
    lower, diag, upper = params
    return lower[k], diag[k], upper[k]


def _block_thomas_selected_fn_state(
    block_fn: Callable[[jax.Array], tuple[jax.Array, jax.Array, jax.Array]],
    n_blocks: int,
    rhs_low: jax.Array,
    source_blocks: int,
    retain_blocks: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Exact leading ``retain_blocks`` blocks of the *full* generated solve.

    This is the selected-head primitive: the elimination visits and eliminates
    **every** one of the ``n_blocks`` rows -- the tail sweep folds the whole
    remainder into the running Schur complement -- so the returned blocks are
    exact blocks of the full ``n_blocks``-row solution, not a leading-principal
    (homogeneous-closure) approximation of them. Only storage and the final
    upward substitution are restricted to the head.

    The two lengths are deliberately independent:

    * ``source_blocks`` is the support of the right-hand side (it must vanish
      above it), and
    * ``retain_blocks`` is how many exact solution blocks are returned.

    Decoupling them is what lets a reverse rule request an extra *halo* block
    beyond the physically returned head, which the exact-window parameter
    adjoint needs to form the upper-block cotangent of its last retained row.

    Blocks are produced per index by ``block_fn(k) -> (L_k, D_k, U_k)`` inside
    the sweeps, so the ``(n_blocks, m, m)`` band arrays are never materialized:
    dense workspace is ``O(retain_blocks * m^2)`` plus a single block triple,
    independent of ``n_blocks``. No explicit inverse is formed.

    Args:
        block_fn: maps a (traced) int32 index ``k`` to the three ``(m, m)``
            blocks ``(L_k, D_k, U_k)``. ``L_0`` and ``U_{n_blocks-1}`` are
            ignored.
        n_blocks: static total number of blocks (>= 1).
        rhs_low: nonzero head of the right-hand side, shape
            ``(source_blocks, m)`` or ``(source_blocks, m, n_rhs)``; the
            right-hand side must vanish for ``k >= source_blocks``.
        source_blocks: static support of the right-hand side.
        retain_blocks: static number of exact solution blocks to return
            (``source_blocks <= retain_blocks <= n_blocks``; equality with
            ``n_blocks`` recovers the full solve).

    Returns:
        The lowest ``retain_blocks`` exact solution blocks, plus the retained
        head factors used by residual diagnostics.
    """
    n = n_blocks
    if not 1 <= source_blocks <= retain_blocks <= n:
        raise ValueError("need 1 <= source_blocks <= retain_blocks <= n_blocks")
    if rhs_low.shape[0] != source_blocks:
        raise ValueError("rhs_low must have source_blocks leading blocks")

    l_last, d_last, u_last = block_fn(jnp.int32(n - 1))
    band_dtype = jnp.result_type(l_last, d_last, u_last)
    work = jnp.result_type(band_dtype, rhs_low)
    rhs_low = jnp.asarray(rhs_low, work)
    l_last = l_last.astype(band_dtype)
    last_delta = lu_factor(d_last.astype(band_dtype))

    # Zero-pad the source up to the retained length: the extra rows carry no
    # forcing, so padding changes nothing mathematically and lets the head
    # sweep below run over the retained window uniformly.
    if retain_blocks > source_blocks:
        pad = jnp.zeros(
            (retain_blocks - source_blocks,) + rhs_low.shape[1:], rhs_low.dtype
        )
        rhs_low = jnp.concatenate([rhs_low, pad], axis=0)

    k = retain_blocks
    if k < n:
        # Tail sweep (blocks n-1 .. k): carry the running Schur complement
        # and the L block of the row just processed (needed one step below).
        tail_carry0 = (last_delta, l_last)

        def tail_step(carry, j):
            delta_next, l_next = carry
            l_j, d_j, u_j = block_fn(j)
            x = lu_solve(delta_next, l_next)
            delta_j = lu_factor((d_j - _matmul(u_j, x)).astype(band_dtype))
            return (delta_j, l_j.astype(band_dtype)), None

        (delta_head, l_head), _ = jax.lax.scan(
            tail_step, tail_carry0, jnp.arange(k, n - 1, dtype=jnp.int32), reverse=True
        )
        head_carry0 = (delta_head, l_head, jnp.zeros_like(rhs_low[0], work))
        head_inputs = (jnp.arange(k, dtype=jnp.int32), rhs_low)
    else:
        # Full recovery starts at the actual top block. Solving a dummy
        # identity system here needlessly factors/solves zero RHSs and tapes
        # those operations in reverse mode. The top U block is never used.
        head_carry0 = (last_delta, l_last, rhs_low[-1])
        head_inputs = (jnp.arange(k - 1, dtype=jnp.int32), rhs_low[:-1])

    def head_step(carry, inputs):
        delta_next, l_next, sigma_next = carry
        j, b_j = inputs
        l_j, d_j, u_j = block_fn(j)
        x, solved_sigma = _solve_matrix_and_rhs(delta_next, l_next, sigma_next)
        sigma_j = (b_j - _matmul(u_j, solved_sigma)).astype(work)
        delta_j = lu_factor((d_j - _matmul(_schur_barrier(u_j), x)).astype(band_dtype))
        l_j = l_j.astype(band_dtype)
        return (delta_j, l_j, sigma_j), (delta_j[0], delta_j[1], sigma_j, l_j)

    _, (lus, pivs, sigmas, ls) = jax.lax.scan(
        head_step, head_carry0, head_inputs, reverse=True
    )
    if k == n:
        delta_last, l_last, sigma_last = head_carry0
        lus = jnp.concatenate([lus, delta_last[0][None]], axis=0)
        pivs = jnp.concatenate([pivs, delta_last[1][None]], axis=0)
        sigmas = jnp.concatenate([sigmas, sigma_last[None]], axis=0)
        ls = jnp.concatenate([ls, l_last[None]], axis=0)

    def up_step(x_prev, inputs):
        lu_j, piv_j, l_j, sigma_j = inputs
        x_j = _lu_solve_mixed((lu_j, piv_j), sigma_j - _matmul(l_j, x_prev))
        return x_j, x_j

    x0 = _lu_solve_mixed((lus[0], pivs[0]), sigmas[0])
    inputs_up = (lus[1:], pivs[1:], ls[1:], sigmas[1:])
    _, xs = jax.lax.scan(up_step, x0, inputs_up)
    solution = jnp.concatenate([x0[None], xs], axis=0)
    return solution, lus, pivs, sigmas, ls


def _block_thomas_truncated_fn_state(
    block_fn: Callable[[jax.Array], tuple[jax.Array, jax.Array, jax.Array]],
    n_blocks: int,
    rhs_low: jax.Array,
    keep_lowest: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Selected-head solve whose source support equals its retained length.

    Thin compatibility wrapper over :func:`_block_thomas_selected_fn_state`
    with ``source_blocks = retain_blocks = keep_lowest``; the behaviour of
    :func:`block_thomas_truncated_fn` is unchanged.
    """
    return _block_thomas_selected_fn_state(
        block_fn, n_blocks, rhs_low, keep_lowest, keep_lowest
    )


def _window_lengths(n_blocks: int, keep_lowest: int, adjoint_window: int):
    """Retained row count ``W`` and primal window ``M`` of the exact-window rule.

    ``W = min(K + w, N)`` rows contribute exactly to the parameter gradient.
    Row ``W-1`` needs ``x_W`` to form its upper-block cotangent, so the primal
    window carries one halo block: ``M = min(W + 1, N)``.
    """
    w_rows = min(keep_lowest + adjoint_window, n_blocks)
    return w_rows, min(w_rows + 1, n_blocks)


def _adjoint_t(a: jax.Array) -> jax.Array:
    """Transpose used to build the adjoint chain, in JAX's cotangent convention.

    The mathematical statement of the method transposes with a conjugate
    (``A^*``) under a sesquilinear pairing. JAX, however, represents the
    cotangent of a complex value so that reverse mode propagates through the
    *plain* transpose: for a real objective the incoming output cotangent
    already carries the conjugation, and re-conjugating here would apply it
    twice. This is verified directly against ordinary reverse mode by the
    complex tests rather than inferred from the real case -- with a conjugate
    transpose the complex gradient is wrong at **every** window, including the
    full window where it must be exact.
    """
    return jnp.swapaxes(a, -1, -2)


def _generated_transpose_block_fn(block_fn, params, n_blocks: int):
    """Row ``j`` of ``A^H`` for a generated chain: ``(U_{j-1}^H, D_j^H, L_{j+1}^H)``.

    The out-of-domain slots (``L_0`` of the transpose at ``j = 0`` and its
    ``U_{N-1}`` at ``j = N-1``) are never read by the elimination, so clamping
    the neighbour index is safe and costs no branch.
    """

    def transposed_block_fn(j):
        _, _, u_prev = block_fn(params, jnp.maximum(j - 1, 0))
        _, d_j, _ = block_fn(params, j)
        l_next, _, _ = block_fn(params, jnp.minimum(j + 1, n_blocks - 1))
        return _adjoint_t(u_prev), _adjoint_t(d_j), _adjoint_t(l_next)

    return transposed_block_fn


def _retained_row_cotangents(lam_win: jax.Array, x_win: jax.Array):
    """Exact block cotangents of the retained rows ``j < W``.

    With exact adjoint blocks ``lam_win`` (length ``W``) and exact primal
    blocks ``x_win`` (length ``M = min(W+1, N)``), the implicit rule
    ``bar A = -lambda x^T`` (JAX cotangent convention; see :func:`_adjoint_t`)
    restricted to row ``j`` gives

        bar L_j = -lam_j x_{j-1}^T,
        bar D_j = -lam_j x_j^T,
        bar U_j = -lam_j x_{j+1}^T,

    with ``x_{-1} = 0`` and, when ``W = N``, ``x_N = 0``. Trailing
    right-hand-side axes are contracted. Because both windows hold exact blocks
    of the full solutions, every returned row cotangent is exact -- no decay
    assumption is used here.
    """
    w_rows = lam_win.shape[0]
    lam2 = lam_win.reshape(w_rows, lam_win.shape[1], -1)
    x2 = x_win.reshape(x_win.shape[0], x_win.shape[1], -1)
    zero = jnp.zeros((1,) + lam2.shape[1:], x2.dtype)

    x_at = x2[:w_rows]
    x_below = jnp.concatenate([zero, x2[: w_rows - 1]], axis=0) if w_rows > 1 else zero
    above = x2[1 : w_rows + 1]
    if above.shape[0] < w_rows:  # W == N: no halo, x_N = 0
        above = jnp.concatenate([above, zero], axis=0)

    def outer(a, b):
        # Plain (not conjugated) outer product: see _adjoint_t for why JAX's
        # cotangent convention must not re-conjugate here.
        return -_einsum("jmr,jnr->jmn", a, b)

    return outer(lam2, x_below), outer(lam2, x_at), outer(lam2, above)


@partial(jax.custom_vjp, nondiff_argnums=(0, 1, 3, 4))
def _truncated_fn_bounded(
    block_fn,
    n_blocks: int,
    params,
    keep_lowest: int,
    adjoint_window: int,
    rhs_low: jax.Array,
) -> jax.Array:
    solution, _, _, _, _ = _block_thomas_truncated_fn_state(
        lambda j: block_fn(params, j), n_blocks, rhs_low, keep_lowest
    )
    return solution


def _truncated_fn_fwd(block_fn, n_blocks, params, keep_lowest, adjoint_window, rhs_low):
    # Exact-window forward rule: run the full-tail selected-head elimination
    # once, retaining the exact primal window x_0..x_{M-1} (physical head plus
    # the one-block halo the reverse rule needs). Only x_0..x_{K-1} is returned.
    _, primal_window = _window_lengths(n_blocks, keep_lowest, adjoint_window)
    x_window, _, _, _, _ = _block_thomas_selected_fn_state(
        lambda j: block_fn(params, j),
        n_blocks,
        rhs_low,
        keep_lowest,
        primal_window,
    )
    return x_window[:keep_lowest], (params, rhs_low, x_window)


def _truncated_fn_bwd(block_fn, n_blocks, keep_lowest, adjoint_window, residuals, ct):
    """Exact-window reverse rule.

    Both the right-hand-side cotangent and every retained row cotangent are
    *exact* at any window: the adjoint is obtained from a full-tail
    selected-head solve of the conjugate-transposed generated chain, so its
    retained blocks are exact blocks of the full adjoint, and they are paired
    with the exact primal window saved by the forward rule. The only
    approximation is the omission of the operator rows ``j >= W``; nothing
    inside the window is approximated (contrast the leading-principal closure
    kept for ablation in :func:`_leading_principal_params_bar`).
    """
    params, rhs_low, x_window = residuals
    n, k = n_blocks, keep_lowest
    retained_rows, _ = _window_lengths(n, k, adjoint_window)

    # Exact adjoint window: full-tail selected-head solve of A^H with the
    # output cotangent as its (K-supported) source, retaining W exact blocks.
    transposed_block_fn = _generated_transpose_block_fn(block_fn, params, n)
    lam_window, _, _, _, _ = _block_thomas_selected_fn_state(
        transposed_block_fn, n, ct, k, retained_rows
    )

    # Exact source cotangent: bar b = P_K lambda, independent of the window.
    rhs_bar = _project_cotangent(lam_window[:k], rhs_low)

    # Exact retained-row cotangents, pulled back through the generator's own
    # VJP at each index. Live state is O((W+1) m^2) plus the params cotangent,
    # independent of n_blocks.
    lower_bar, diag_bar, upper_bar = _retained_row_cotangents(lam_window, x_window)

    def accumulate(carry, inputs):
        j, l_bar, d_bar, u_bar = inputs
        primal_blocks, pullback = jax.vjp(lambda p: block_fn(p, j), params)
        projected = jax.tree.map(
            _project_cotangent, (l_bar, d_bar, u_bar), primal_blocks
        )
        (contribution,) = pullback(projected)
        return jax.tree.map(jnp.add, carry, contribution), None

    zero = jax.tree.map(jnp.zeros_like, params)
    indices = jnp.arange(retained_rows, dtype=jnp.int32)
    params_bar, _ = jax.lax.scan(
        accumulate, zero, (indices, lower_bar, diag_bar, upper_bar)
    )
    return params_bar, rhs_bar


@partial(jax.custom_vjp, nondiff_argnums=(0, 1, 3, 4))
def _truncated_fn_masked(
    block_fn,
    n_blocks: int,
    params,
    keep_lowest: int,
    adjoint_window: int,
    rhs_low: jax.Array,
    row_mask: jax.Array,
) -> jax.Array:
    """Windowed solve whose retained rows are selected by a *traced* mask.

    Identical to :func:`_truncated_fn_bounded` in the forward direction --- the
    mask does not enter the primal at all --- and identical in reverse when the
    mask is all ones. Its reason to exist is ``vmap``: ``adjoint_window`` is
    static and therefore shared by every chain in a batch, whereas a mask is
    ordinary data and can differ per chain.
    """
    solution, _, _, _, _ = _block_thomas_selected_fn_state(
        lambda k: block_fn(params, k), n_blocks, rhs_low, keep_lowest, keep_lowest
    )
    return solution


def _truncated_fn_masked_fwd(
    block_fn, n_blocks, params, keep_lowest, adjoint_window, rhs_low, row_mask
):
    _, primal_window = _window_lengths(n_blocks, keep_lowest, adjoint_window)
    x_window, _, _, _, _ = _block_thomas_selected_fn_state(
        lambda k: block_fn(params, k), n_blocks, rhs_low, keep_lowest, primal_window
    )
    return x_window[:keep_lowest], (params, rhs_low, x_window, row_mask)


def _truncated_fn_masked_bwd(
    block_fn, n_blocks, keep_lowest, adjoint_window, residuals, ct
):
    """Exact-window reverse rule with a per-chain row selection.

    The mask multiplies the *retained row* cotangents only. It must not touch
    the source cotangent ``bar b = P_K lambda``, which is exact at every window
    and would be silently corrupted by narrowing it -- that gradient does not
    depend on the window and masking it would introduce an error the uniform
    path does not have.
    """
    params, rhs_low, x_window, row_mask = residuals
    n, k = n_blocks, keep_lowest
    retained_rows, _ = _window_lengths(n, k, adjoint_window)

    transposed_block_fn = _generated_transpose_block_fn(block_fn, params, n)
    lam_window, _, _, _, _ = _block_thomas_selected_fn_state(
        transposed_block_fn, n, ct, k, retained_rows
    )
    rhs_bar = _project_cotangent(lam_window[:k], rhs_low)

    lower_bar, diag_bar, upper_bar = _retained_row_cotangents(lam_window, x_window)
    weights = row_mask.astype(lower_bar.dtype).reshape((-1,) + (1,) * (lower_bar.ndim - 1))
    lower_bar = lower_bar * weights
    diag_bar = diag_bar * weights
    upper_bar = upper_bar * weights

    def accumulate(carry, inputs):
        j, l_bar, d_bar, u_bar = inputs
        primal_blocks, pullback = jax.vjp(lambda p: block_fn(p, j), params)
        projected = jax.tree.map(
            _project_cotangent, (l_bar, d_bar, u_bar), primal_blocks
        )
        (contribution,) = pullback(projected)
        return jax.tree.map(jnp.add, carry, contribution), None

    zero = jax.tree.map(jnp.zeros_like, params)
    indices = jnp.arange(retained_rows, dtype=jnp.int32)
    params_bar, _ = jax.lax.scan(
        accumulate, zero, (indices, lower_bar, diag_bar, upper_bar)
    )
    # The mask selects an approximation; it is not a quantity the primal
    # depends on, so its cotangent is exactly zero.
    return params_bar, rhs_bar, jnp.zeros_like(row_mask)


_truncated_fn_masked.defvjp(_truncated_fn_masked_fwd, _truncated_fn_masked_bwd)


def _leading_principal_params_bar(
    block_fn, n_blocks: int, params, keep_lowest: int, adjoint_window: int, rhs_low, ct
):
    """Superseded leading-principal closure, retained only for ablation.

    Reconstructs the retained primal and adjoint states from the leading
    ``W x W`` principal submatrix instead of the full chain. Its retained
    blocks are therefore *not* blocks of the full solution, so its gradient
    error contains an interface-induced term inside the window in addition to
    the omitted tail. This is not the production path; it is retained only so
    that the cost of the superseded closure can be measured against the
    exact-window construction.
    """
    n, k = n_blocks, keep_lowest
    w_rows = min(k + adjoint_window, n)
    indices = jnp.arange(w_rows, dtype=jnp.int32)
    lower_w, diag_w, upper_w = jax.lax.map(lambda j: block_fn(params, j), indices)

    x_win, _ = _windowed_leading_solve(lower_w, diag_w, upper_w, rhs_low, k, w_rows - k)
    lower_t, diag_t, upper_t = _transpose_bands(lower_w, diag_w, upper_w)
    lam_win, _ = _windowed_leading_solve(lower_t, diag_t, upper_t, ct, k, w_rows - k)
    lower_bar, diag_bar, upper_bar = _band_gradients(lam_win, x_win)

    def accumulate(carry, inputs):
        j, l_bar, d_bar, u_bar = inputs
        _, pullback = jax.vjp(lambda p: block_fn(p, j), params)
        (contribution,) = pullback((l_bar, d_bar, u_bar))
        return jax.tree.map(jnp.add, carry, contribution), None

    zero = jax.tree.map(jnp.zeros_like, params)
    params_bar, _ = jax.lax.scan(
        accumulate, zero, (indices, lower_bar, diag_bar, upper_bar)
    )
    return params_bar


_truncated_fn_bounded.defvjp(_truncated_fn_fwd, _truncated_fn_bwd)


@partial(jax.custom_vjp, nondiff_argnums=(0, 1, 3, 4, 6))
def _truncated_fn_bounded_with_residual(
    block_fn,
    n_blocks: int,
    params,
    keep_lowest: int,
    adjoint_window: int,
    rhs_low: jax.Array,
    residual_rhs_index,
):
    """Exact-window solve that also reports the residual of its own sweep.

    The residual is a by-product of factors the forward elimination already
    forms, so it costs no extra sweep. It is *not* differentiated: the reverse
    rule below returns cotangents from the solution alone, which is sound only
    because the public wrapper hands the residual back through
    ``stop_gradient``, making its incoming cotangent structurally zero.
    """
    solution, lus, pivs, sigmas, lowers = _block_thomas_truncated_fn_state(
        lambda j: block_fn(params, j), n_blocks, rhs_low, keep_lowest
    )
    residual = _residual_from_state(
        solution, lus, pivs, sigmas, lowers, rhs_low, residual_rhs_index
    )
    return solution, residual


def _truncated_fn_residual_fwd(
    block_fn, n_blocks, params, keep_lowest, adjoint_window, rhs_low,
    residual_rhs_index,
):
    _, primal_window = _window_lengths(n_blocks, keep_lowest, adjoint_window)
    x_window, lus, pivs, sigmas, lowers = _block_thomas_selected_fn_state(
        lambda j: block_fn(params, j),
        n_blocks,
        rhs_low,
        keep_lowest,
        primal_window,
    )
    residual = _residual_from_state(
        x_window[:keep_lowest],
        lus[:keep_lowest],
        pivs[:keep_lowest],
        sigmas[:keep_lowest],
        lowers[:keep_lowest],
        rhs_low,
        residual_rhs_index,
    )
    return (x_window[:keep_lowest], residual), (params, rhs_low, x_window)


def _truncated_fn_residual_bwd(
    block_fn, n_blocks, keep_lowest, adjoint_window, residual_rhs_index,
    residuals, cotangents,
):
    solution_cotangent, _ = cotangents  # the residual's cotangent is zero
    return _truncated_fn_bwd(
        block_fn, n_blocks, keep_lowest, adjoint_window, residuals,
        solution_cotangent,
    )


_truncated_fn_bounded_with_residual.defvjp(
    _truncated_fn_residual_fwd, _truncated_fn_residual_bwd
)



_FORWARD_MODE_HINT = (
    "the exact-window rule is registered as a custom vector--Jacobian product, "
    "which defines reverse mode only, so `jax.jacfwd` and `jax.jvp` cannot be "
    "pushed through it -- they raise here rather than falling back to a taped "
    "path.\n\n"
    "Two ways forward, depending on what you need:\n"
    "  * for a *derivative audit* against reverse mode, differentiate the "
    "untruncated entry point `block_thomas_checkpointed_fn`, which supports "
    "both modes and is exact;\n"
    "  * for forward sensitivities as the production derivative, call this "
    "function without `params` and differentiate the band arrays, or use "
    "`block_thomas_truncated`.\n\n"
    "A code that takes reverse-mode gradients but forward-mode audits needs "
    "both paths available; that is expected, not a misuse."
)


def _reraise_forward_mode(error: Exception) -> None:
    """Turn JAX's generic custom_vjp message into an actionable one.

    JAX says only \"can't apply forward-mode autodiff (jvp) to a custom_vjp
    function\", which is true and tells the caller nothing about what to do
    instead. Naming the entry point that does support forward mode is the whole
    content of the answer, so it belongs in the error.
    """
    text = str(error)
    if "custom_vjp" in text and ("jvp" in text or "forward-mode" in text):
        raise TypeError(f"{text}\n\n{_FORWARD_MODE_HINT}") from error
    raise


def block_thomas_truncated_fn(
    block_fn: Callable[..., tuple[jax.Array, jax.Array, jax.Array]],
    n_blocks: int,
    rhs_low: jax.Array,
    keep_lowest: int,
    *,
    params=None,
    adjoint_window: int | None = None,
    chain_window: jax.Array | None = None,
) -> jax.Array:
    """Truncated block-tridiagonal solve with on-the-fly block assembly.

    The full band arrays are never materialized, and each block index is
    assembled once. See :func:`block_thomas_truncated_fn_with_residual` when an
    algebraic residual of the retained Schur system is also required.

    By default ``block_fn`` maps an index to blocks, ``k -> (L_k, D_k, U_k)``,
    and reverse mode differentiates through the generated sweeps (taping them
    at ``O(n_blocks m^2)``). Passing ``params`` (any pytree) switches
    ``block_fn`` to the explicit form ``(params, k) -> (L_k, D_k, U_k)`` and
    selects a structure-preserving custom VJP governed by ``adjoint_window``:
    the right-hand-side gradient is an exactly generated truncated solve of
    ``A^T`` (three block assemblies per index), and the ``params`` gradient
    pulls the windowed band cotangents back through ``block_fn``'s own VJP at
    each of the leading ``keep_lowest + adjoint_window`` indices. Forward and
    reverse then both run at memory independent of ``n_blocks``, the band
    arrays are never materialized in either direction.

    Args:
        block_fn: ``k -> (L_k, D_k, U_k)``, or ``(params, k) -> ...`` when
            ``params`` is given. ``L_0`` and ``U_{n_blocks-1}`` are ignored.
        n_blocks: static total number of blocks (>= 1).
        rhs_low: nonzero head of the right-hand side, shape
            ``(keep_lowest, m)`` or ``(keep_lowest, m, n_rhs)``.
        keep_lowest: static number of solution blocks to compute.
        params: optional differentiable parameters consumed by ``block_fn``.
        adjoint_window: window ``w`` for the ``params`` gradient (required with
            ``params``); band-gradient error decays as ``O(rho^{2w})`` for
            block diagonally dominant systems, exactly as for
            :func:`block_thomas_truncated`.
        chain_window: optional *traced* per-chain window, at most
            ``adjoint_window``. Because ``adjoint_window`` is static it is
            shared by every chain under ``vmap``, which forces one worst-case
            width on the whole batch; ``chain_window`` is ordinary data and so
            can differ per chain. ``adjoint_window`` then bounds the retained
            rows (and hence the memory) while each chain contributes only its
            own. Passing ``chain_window=adjoint_window`` reproduces the uniform
            gradient exactly.

    Returns:
        The lowest ``keep_lowest`` solution blocks, same layout as ``rhs_low``.
    """
    if params is not None:
        if adjoint_window is None:
            raise ValueError("params requires a non-negative adjoint_window")
        adjoint_window = _as_window(adjoint_window)
        if adjoint_window < 0:
            raise ValueError("params requires a non-negative adjoint_window")
        try:
            if chain_window is not None:
                retained_rows, _ = _window_lengths(
                    n_blocks, keep_lowest, adjoint_window
                )
                rows = jnp.arange(retained_rows, dtype=jnp.int32)
                mask = (rows < keep_lowest + jnp.asarray(chain_window)).astype(
                    jnp.result_type(rhs_low).type(0).real.dtype
                )
                return _truncated_fn_masked(
                    block_fn, n_blocks, params, keep_lowest, adjoint_window,
                    rhs_low, mask,
                )
            return _truncated_fn_bounded(
                block_fn, n_blocks, params, keep_lowest, adjoint_window, rhs_low
            )
        except TypeError as error:  # forward-mode through a custom_vjp
            _reraise_forward_mode(error)
            raise
    if chain_window is not None:
        raise ValueError("chain_window requires params")
    solution, _, _, _, _ = _block_thomas_truncated_fn_state(
        block_fn, n_blocks, rhs_low, keep_lowest
    )
    return solution


def block_thomas_selected_tail_fn(
    block_fn: Callable[[jax.Array], tuple[jax.Array, jax.Array, jax.Array]],
    n_blocks: int,
    rhs_low: jax.Array,
    keep_highest: int,
    *,
    solution_low: jax.Array | None = None,
) -> jax.Array:
    """Exact highest blocks of a generated block-tridiagonal solve.

    This is the tail counterpart to :func:`block_thomas_truncated_fn`.  The
    right-hand side must vanish above its supplied ``rhs_low`` prefix, while
    the returned state contains the highest ``keep_highest`` blocks of the
    full solution. Unless an exact ``solution_low`` is supplied, a
    selected-head solve first obtains the exact final source block using the
    library's high-to-low Schur orientation. A high-to-low sweep then composes
    only the transfer maps from that block to the requested tail. Dense primal
    workspace is therefore
    ``O((source_blocks + keep_highest) * m**2)`` and independent of
    ``n_blocks``. This orientation does not require the leading diagonal block
    itself to be invertible; only the complete block-tridiagonal system and its
    high-to-low Schur complements must be nonsingular.

    The kernel is useful for spectral-tail diagnostics when physical moments
    need only a selected head: callers can evaluate both boundaries without
    materializing the full band arrays or full solution.  It is a pure-JAX
    recurrence and supports ``jit`` and ordinary autodiff.  Reverse-mode
    autodiff tapes the full generated sweep; no bounded custom VJP is implied.

    Args:
        block_fn: maps a traced int32 block index to ``(L_k, D_k, U_k)``.
            ``L_0`` and ``U_{n_blocks-1}`` are ignored.
        n_blocks: static total number of blocks (>= 1).
        rhs_low: nonzero prefix of the right-hand side, shape
            ``(source_blocks, m)`` or ``(source_blocks, m, n_rhs)``.
        keep_highest: static number of highest solution blocks to return.
        solution_low: optional exact solution on the same prefix and with the
            same shape as ``rhs_low``. Supplying the output of
            :func:`block_thomas_truncated_fn` avoids recomputing that head.

    Returns:
        Exact blocks ``x[n_blocks-keep_highest:n_blocks]`` in ascending block
        order, preserving any trailing right-hand-side axes.
    """
    source_blocks = rhs_low.shape[0]
    if not 1 <= source_blocks <= n_blocks:
        raise ValueError("need 1 <= rhs_low.shape[0] <= n_blocks")
    if not 1 <= keep_highest <= n_blocks:
        raise ValueError("need 1 <= keep_highest <= n_blocks")

    if solution_low is None:
        low_solution = block_thomas_truncated_fn(
            block_fn, n_blocks, rhs_low, source_blocks
        )
    else:
        if solution_low.shape != rhs_low.shape:
            raise ValueError("solution_low must have the same shape as rhs_low")
        low_solution = solution_low
    tail_start = n_blocks - keep_highest
    overlap = max(0, source_blocks - tail_start)
    if source_blocks == n_blocks:
        return low_solution[-keep_highest:]

    lower_last, diag_last, _ = block_fn(jnp.int32(n_blocks - 1))
    last = lu_factor(diag_last)
    transfer_last = -lu_solve(last, lower_last)
    maps = jnp.zeros(
        (keep_highest,) + transfer_last.shape, dtype=transfer_last.dtype
    )
    maps = maps.at[-1].set(transfer_last)

    def eliminate(step, carry):
        delta_next, lower_next, selected_maps = carry
        index = jnp.int32(n_blocks - 2) - step
        lower, diagonal, upper = block_fn(index)
        solved_lower = lu_solve(delta_next, lower_next)
        delta = lu_factor(diagonal - _matmul(upper, solved_lower))
        transfer = -lu_solve(delta, lower)
        selected_maps = _einsum("kij,jl->kil", selected_maps, transfer)
        slot = index - tail_start
        selected_maps = jax.lax.cond(
            index >= tail_start,
            lambda values: values.at[slot].set(transfer),
            lambda values: values,
            selected_maps,
        )
        return delta, lower, selected_maps

    steps = n_blocks - source_blocks - 1
    if steps:
        _, _, maps = jax.lax.fori_loop(
            0, steps, eliminate, (last, lower_last, maps)
        )
    mapped_tail = _einsum("kij,j...->ki...", maps, low_solution[-1])
    if overlap:
        return jnp.concatenate(
            [low_solution[tail_start:source_blocks], mapped_tail[overlap:]], axis=0
        )
    return mapped_tail


def _residual_from_state(solution, lus, pivs, sigmas, lowers, rhs_low,
                         residual_rhs_index):
    """RMS residual of the Schur system, from factors the sweep already formed.

    Evaluates ``L @ (U @ x) - P @ rhs`` on the retained rows. The eliminated
    tail is already folded into ``sigmas``, so this measures the whole system
    without reconstructing a block above the window or materializing a band.
    Shared by both entry points so the diagnostic means the same thing on the
    taped and the exact-window paths.
    """
    effective_rhs = sigmas
    effective_rhs = effective_rhs.at[1:].add(
        -_einsum("kij,kj...->ki...", lowers[1:], solution[:-1])
    )

    if residual_rhs_index is not None:
        if rhs_low.ndim != 3:
            raise ValueError("residual_rhs_index requires multiple right-hand sides")
        if not 0 <= residual_rhs_index < rhs_low.shape[-1]:
            raise ValueError("residual_rhs_index is out of range")
        residual_solution = solution[..., residual_rhs_index]
        residual_rhs = effective_rhs[..., residual_rhs_index]
    else:
        residual_solution = solution
        residual_rhs = effective_rhs

    def factor_residual(lu, piv, value, rhs):
        size = lu.shape[0]
        lower = jnp.tril(lu, -1) + jnp.eye(size, dtype=lu.dtype)
        upper = jnp.triu(lu)
        permutation = jax.lax.linalg.lu_pivots_to_permutation(piv, size)
        return _matmul(lower, _matmul(upper, value)) - rhs[permutation]

    residual = jax.vmap(factor_residual)(lus, pivs, residual_solution, residual_rhs)
    return jnp.linalg.norm(residual) / jnp.sqrt(residual.size)


def block_thomas_truncated_fn_with_residual(
    block_fn,
    n_blocks: int,
    rhs_low: jax.Array,
    keep_lowest: int,
    *,
    params=None,
    adjoint_window=None,
    residual_rhs_index: int | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Return the generated truncated solution and its Schur-system RMS residual.

    The residual is evaluated from the retained pivoted LU factors as
    ``L @ (U @ x) - P @ rhs``. It therefore includes the eliminated high-mode
    tail without reconstructing another solution block or materializing the
    original diagonal band.

    Args:
        block_fn: generator of row ``j``. Takes ``(j)`` when ``params`` is
            ``None`` and ``(params, j)`` otherwise.
        n_blocks: chain length.
        rhs_low: right-hand side on the leading ``keep_lowest`` blocks.
        keep_lowest: number of leading blocks returned.
        params: compact parameters the rows are generated from. Supplying them
            selects the exact-window reverse rule of
            :func:`block_thomas_truncated_fn` for the solution, instead of
            taping the elimination, and requires ``adjoint_window``.
        adjoint_window: retained adjoint rows beyond ``keep_lowest``. Accepts an
            integer or a :class:`LocalizationWindow`. ``adjoint_window >=
            n_blocks`` retains every row and is exact.
        residual_rhs_index: which right-hand-side column the residual measures.

    Returns:
        ``(solution, residual)``. The residual is a diagnostic and carries no
        derivative: it is returned through ``stop_gradient`` so that
        differentiating a function of it yields zero rather than a wrong
        number. Differentiate the solution.
    """
    if params is None:
        solution, lus, pivs, sigmas, lowers = _block_thomas_truncated_fn_state(
            block_fn, n_blocks, rhs_low, keep_lowest
        )
        residual = _residual_from_state(
            solution, lus, pivs, sigmas, lowers, rhs_low, residual_rhs_index
        )
        return solution, residual

    if adjoint_window is None:
        raise ValueError("params requires a non-negative adjoint_window")
    window = _as_window(adjoint_window)
    if window < 0:
        raise ValueError("params requires a non-negative adjoint_window")

    solution, residual = _truncated_fn_bounded_with_residual(
        block_fn, n_blocks, params, keep_lowest, window, rhs_low,
        residual_rhs_index,
    )
    return solution, jax.lax.stop_gradient(residual)


def localization_profile_fn(
    block_fn: Callable[[jax.Array], tuple[jax.Array, jax.Array, jax.Array]],
    n_blocks: int,
) -> jax.Array:
    """Per-row localization factors ``rho_k = ||Delta_k^{-1} L_k||_2`` of a chain.

    These are the *exact* per-step factors of the block inverse, not an
    asymptotic envelope. Writing the downward Schur recursion that the
    selected-head solve already runs,

        Delta_{N-1} = D_{N-1},
        Delta_k     = D_k - U_k Delta_{k+1}^{-1} L_{k+1},

    the block inverse factorizes as an ordered product of the local ratios
    ``-Delta_k^{-1} L_k`` (Meurant, SIAM J. Matrix Anal. Appl. 13, 707 (1992),
    block form), so ``rho_k`` measures how much the influence of a source
    shrinks when it is propagated across row ``k``.

    This matters because a single uniform decay rate is the wrong model for
    operators whose coupling and diagonal scale differently with the row index
    -- for a Legendre-mode kinetic chain the collisional diagonal grows like
    ``nu * k^2`` while the streaming coupling stays ``O(1)``, so the chain is
    *not* localized at low ``k`` and becomes strongly localized above a
    crossover. Fitting one ``rho`` to such a chain reports the non-localized
    head and badly underestimates how well a window will work.

    The profile runs the *same* Schur recursion the forward elimination
    performs, but as a separate sweep: the solve does not currently hand its
    factors back, so this costs one extra downward pass plus a norm estimate
    per row. Sharing the factors would remove that pass; it has not been done.
    No    extra factorization is needed beyond the norm estimates.

    Args:
        block_fn: maps a traced int32 index ``k`` to ``(L_k, D_k, U_k)``.
        n_blocks: static number of block rows (>= 2).

    Returns:
        ``rho`` of shape ``(n_blocks,)``. Entry ``k`` is
        ``||Delta_k^{-1} L_k||_2`` for ``k >= 1``; entry ``0`` is set to
        ``inf`` because row 0 has no sub-diagonal block to propagate.

    See also:
        :func:`localization_crossover_window`, which turns this profile into a
        heuristic starting window, and :func:`check_localized_gradient`, which
        establishes accuracy afterwards.
    """
    if n_blocks < 2:
        raise ValueError("need n_blocks >= 2")

    _, d_last, _ = block_fn(jnp.int32(n_blocks - 1))

    def scan_step(delta, k):
        lower, _, _ = block_fn(k + 1)
        solved = jnp.linalg.solve(delta, lower)
        rho_next = jnp.linalg.norm(solved, ord=2)
        _, diag_k, upper_k = block_fn(k)
        return diag_k - _matmul(upper_k, solved), rho_next

    _, rhos = jax.lax.scan(
        scan_step, d_last, jnp.arange(n_blocks - 2, -1, -1, dtype=jnp.int32)
    )
    # scan ran k = N-2 .. 0 and produced rho_{k+1}; restore ascending order and
    # pad the missing row-0 entry.
    rho_ascending = rhos[::-1]
    return jnp.concatenate([jnp.array([jnp.inf], dtype=rho_ascending.dtype), rho_ascending])


@dataclasses.dataclass(frozen=True)
class LocalizationWindow:
    """What the localization diagnostic found, and what it does not promise.

    Attributes:
        window: the suggested ``adjoint_window``. A starting point, not a
            certified width for any tolerance.
        crossover_row: first row at which the primal envelope ``rho_k`` falls
            below ``threshold``, or ``n_blocks`` if it never does.
        localized: whether such a row exists within the chain.
        primal_profile: the full ``rho_k`` array the decision was read from.
        certified: whether the window carries a proof that the realized
            gradient error is within ``tolerance``. ``False`` from
            :func:`localization_crossover_window`, which is a diagnostic;
            ``True`` from :func:`certified_adjoint_window`.
        status: ``"heuristic"``, ``"certified"`` or ``"full-window"``.
        tolerance: the relative tolerance certified against, when certified.
        tail_bound: absolute bound on ``||grad - g_W||`` at this window.
        gradient_lower_bound: the certified lower bound on ``||grad||`` that
            made the relative statement possible.
        certified_relative_error: ``tail_bound / gradient_lower_bound`` -- the
            proven relative gradient error, at or below ``tolerance``.
    """

    window: int
    crossover_row: int
    localized: bool
    primal_profile: np.ndarray
    certified: bool = False
    status: str = "heuristic"
    tolerance: float | None = None
    tail_bound: float | None = None
    gradient_lower_bound: float | None = None
    certified_relative_error: float | None = None

    def __int__(self) -> int:
        return int(self.window)

    def __index__(self) -> int:
        return int(self.window)


def localization_crossover_window(
    block_fn: Callable[[jax.Array], tuple[jax.Array, jax.Array, jax.Array]],
    n_blocks: int,
    keep_lowest: int,
    *,
    threshold: float = 1.0,
    margin: int = 2,
) -> LocalizationWindow:
    """Where the chain starts to contract, as a heuristic starting window.

    This is a **diagnostic, not an error certificate.** It accepts no gradient
    tolerance and cannot return one, because it uses only part of what the tail
    bound needs. Specifically it reads the *primal* envelope
    ``rho_k = ||Delta_k^{-1} L_k||`` and reports the first row where that falls
    below ``threshold``, plus a margin. The bound on the omitted tail,

        ||grad - g_W|| <= sum_{j>=W} gamma_j Lambda_j (X_{j-1} + X_j + X_{j+1}),

    requires the *transposed* envelopes ``Lambda_j``, the
    generator sensitivity ``gamma_j``, the scales of the source and output
    cotangent, and a cumulative sum over the omitted rows rather than the first
    index at which one factor crosses one. None of those enter here.

    What it is good for is the thing needed first: an initial window that is on
    the right order, obtained before any differentiated solve, on operators
    where fitting a single decay rate to the leading rows is wrong by orders of
    magnitude. Establish accuracy afterwards with
    :func:`check_localized_gradient`, which compares nested windows.

    Args:
        block_fn: row generator, as in :func:`localization_profile_fn`.
        n_blocks: static number of block rows.
        keep_lowest: source/output support ``K``.
        threshold: criterion on ``rho_k`` (default 1).
        margin: extra rows kept beyond the crossing.

    Returns:
        A :class:`LocalizationWindow`. It converts to ``int``, so it can be
        passed straight to ``adjoint_window=``. If the chain never localizes
        within ``n_blocks`` the full window is returned, which makes the
        gradient exact rather than silently wrong.
    """
    rho = np.asarray(localization_profile_fn(block_fn, n_blocks))
    localized = np.flatnonzero(np.isfinite(rho) & (rho < threshold))
    full = n_blocks - keep_lowest
    if localized.size == 0:
        return LocalizationWindow(
            window=full, crossover_row=n_blocks, localized=False,
            primal_profile=rho, status="full-window",
        )
    crossing = int(localized[0])
    return LocalizationWindow(
        window=int(min(max(crossing + margin - keep_lowest, 0), full)),
        crossover_row=crossing, localized=True, primal_profile=rho,
    )


def suggest_adjoint_window(
    block_fn: Callable[[jax.Array], tuple[jax.Array, jax.Array, jax.Array]],
    n_blocks: int,
    keep_lowest: int,
    *,
    threshold: float = 1.0,
    margin: int = 2,
) -> int:
    """Deprecated alias for :func:`localization_crossover_window`.

    The old name suggested a recommendation backed by an accuracy guarantee,
    which this rule does not provide. Returns a plain ``int`` for backward
    compatibility. Scheduled for removal one release after 0.9.x.

    Args:
        block_fn: row generator, as in :func:`localization_crossover_window`.
        n_blocks: static number of block rows.
        keep_lowest: source/output support ``K``.
        threshold: criterion on the primal envelope ``rho_k``.
        margin: extra rows kept beyond the crossing.

    Returns:
        ``int(localization_crossover_window(...))``, after emitting a
        ``DeprecationWarning``.
    """
    warnings.warn(
        "suggest_adjoint_window is deprecated; use "
        "localization_crossover_window, which returns a LocalizationWindow "
        "diagnostic and is explicit that the result is heuristic rather than "
        "a certified window for a tolerance.",
        DeprecationWarning,
        stacklevel=2,
    )
    return int(
        localization_crossover_window(
            block_fn, n_blocks, keep_lowest, threshold=threshold, margin=margin
        )
    )


def _generator_sensitivity(
    block_fn: Callable[..., tuple[jax.Array, jax.Array, jax.Array]],
    params,
    n_blocks: int,
) -> jax.Array:
    """``gamma_j = ||D B_j(p)||_F`` for every row of a generated chain.

    ``B_j`` is the map from the parameters to row ``j``'s block triple, so
    ``gamma_j`` bounds how much of a row cotangent the generator can transmit
    back into parameter space: ``||D B_j(p)^*[M]||_2 <= gamma_j ||M||_F``. The
    Frobenius norm is used rather than the induced 2-norm because it is an
    upper bound on it and is computable exactly, where the induced norm would
    need an iteration that converges from *below* -- the wrong side for a
    certificate.

    Cost is one full Jacobian per row, mapped so that only one is live at a
    time. That is affordable as a setup diagnostic and prohibitive inside a
    solve, which is why :func:`certified_adjoint_window` accepts a precomputed
    ``sensitivity`` for callers whose parameter vector is large or whose
    generator has a known analytic bound.
    """

    flat, unravel = jax.flatten_util.ravel_pytree(params)
    basis = jnp.eye(flat.size, dtype=flat.dtype)
    # A complex parameter is differentiated as R^2, not as C: the generator is
    # not assumed holomorphic, and `jacfwd` refuses complex input for exactly
    # that reason. Summing over both real tangent directions gives the
    # Frobenius norm of the real Jacobian, which is the object the bound needs.
    # For a generator that *is* holomorphic this over-counts by sqrt(2), which
    # is the safe direction for a certificate.
    if jnp.issubdtype(flat.dtype, jnp.complexfloating):
        basis = jnp.concatenate([basis, 1j * basis], axis=0)

    def row_norm(j):
        def column(tangent_flat):
            _, tangent = jax.jvp(
                lambda p: block_fn(p, j), (params,), (unravel(tangent_flat),)
            )
            leaves = jax.tree_util.tree_leaves(tangent)
            squares = [jnp.sum(jnp.abs(leaf) ** 2) for leaf in leaves]
            return sum(squares[1:], squares[0])

        return jnp.sqrt(jnp.sum(jax.vmap(column)(basis)))

    return jax.lax.map(row_norm, jnp.arange(n_blocks, dtype=jnp.int32))


def _tail_bound_profile(
    block_fn,
    params,
    n_blocks: int,
    keep_lowest: int,
    sensitivity: jax.Array | None,
) -> np.ndarray:
    """Log of the unscaled tail bound ``T(W)`` for every retained-row count.

    Returns ``log T`` indexed by ``W`` in ``[keep_lowest, n_blocks]``, where

        ||grad - g_W|| <= S * T(W),
        T(W) = sum_{j>=W} gamma_j Lambda_j (X_{j-1} + X_j + X_{j+1}),

    ``S = ||lambda_{K-1}||_F ||x_{K-1}||_F`` is the scale supplied separately by
    the caller's own data, and ``X``, ``Lambda`` are the primal and transposed
    envelopes normalized to one at row ``K-1``.

    The envelopes are ordered products of per-row transfer norms. Above the
    source support the primal recursion is homogeneous, ``x_j = -Delta_j^{-1}
    L_j x_{j-1}``, so ``||x_j|| <= rho_j ||x_{j-1}||`` with ``rho`` exactly the
    profile :func:`localization_profile_fn` already computes; the adjoint obeys
    the same recursion on the conjugate-transposed chain. Everything is
    accumulated in logs, because these products run over the whole chain and a
    chain that is not localized in its head has ``rho > 1`` there -- a direct
    product overflows long before the interesting rows are reached.
    """
    n, k = n_blocks, keep_lowest
    rho = np.asarray(localization_profile_fn(lambda j: block_fn(params, j), n))
    transposed = _generated_transpose_block_fn(block_fn, params, n)
    rho_t = np.asarray(localization_profile_fn(transposed, n))
    if sensitivity is None:
        gamma = np.asarray(_generator_sensitivity(block_fn, params, n))
    else:
        gamma = np.asarray(sensitivity)
        if gamma.shape != (n,):
            raise ValueError(f"sensitivity must have shape ({n},); got {gamma.shape}")

    with np.errstate(divide="ignore"):
        log_rho = np.log(np.abs(rho).astype(np.float64))
        log_rho_t = np.log(np.abs(rho_t).astype(np.float64))
        log_gamma = np.log(np.abs(gamma).astype(np.float64))

    # X_j and Lambda_j for j in [K-1, N-1], with index N reserved for the
    # out-of-chain block x_N = 0 that the last retained row pairs against.
    log_x = np.full(n + 1, -np.inf)
    log_lam = np.full(n + 1, -np.inf)
    log_x[k - 1] = 0.0
    log_lam[k - 1] = 0.0
    for j in range(k, n):
        log_x[j] = log_x[j - 1] + log_rho[j]
        log_lam[j] = log_lam[j - 1] + log_rho_t[j]

    # Row j contributes gamma_j * ||lambda_j|| * (||x_{j-1}|| + ||x_j|| + ||x_{j+1}||).
    neighbourhood = np.logaddexp(
        np.logaddexp(log_x[k - 1 : n - 1], log_x[k:n]), log_x[k + 1 : n + 1]
    )
    terms = log_gamma[k:n] + log_lam[k:n] + neighbourhood

    # Suffix log-sum-exp: entry w is the bound for retaining rows [0, K+w).
    suffix = np.full(n - k + 1, -np.inf)
    for i in range(n - k - 1, -1, -1):
        suffix[i] = np.logaddexp(terms[i], suffix[i + 1])
    return suffix


@dataclasses.dataclass(frozen=True)
class ChainWindowPlan:
    """How to run a batch of chains whose certified windows differ.

    Attributes:
        buckets: ``(window, chain_indices)`` pairs. Every chain in a bucket is
            solved with that bucket's static ``adjoint_window``, so each bucket
            is one traced shape.
        retained_rows: total retained block rows under this plan.
        uniform_retained_rows: total under the single worst-case window, which
            is what one static window over the whole batch costs.
        reduction: fraction of retained rows the plan removes.
        ideal_retained_rows: total if every chain had its own window --- the
            bound no bucketing can beat.
    """

    buckets: tuple[tuple[int, np.ndarray], ...]
    retained_rows: int
    uniform_retained_rows: int
    reduction: float
    ideal_retained_rows: int


def plan_chain_windows(
    windows,
    keep_lowest: int,
    *,
    max_buckets: int = 4,
) -> ChainWindowPlan:
    """Group chains with different windows into a few static ones.

    ``adjoint_window`` is static, so one ``vmap`` over a batch runs every chain
    at the widest window any chain needs. When the chains are a collisionality
    scan that is badly wasteful: the criterion gives up on the least collisional
    chain and drags the whole batch to the full window, while most chains would
    localize in a fraction of it.

    Padding to the maximum does not fix this --- it *is* the problem. What fixes
    it is a segmented layout: sort the chains by window, cut them into at most
    ``max_buckets`` groups, and trace one shape per group. This function chooses
    those cuts optimally, by dynamic programming over the distinct window
    values, minimizing total retained rows ``sum_b |b| (K + W_b)``.

    Args:
        windows: per-chain windows, e.g. from :func:`certified_adjoint_window`
            applied to each chain.
        keep_lowest: source and output support ``K``.
        max_buckets: how many distinct traced shapes to allow. More buckets
            approach the per-chain ideal at the cost of more compilations.

    Returns:
        A :class:`ChainWindowPlan`. Run each bucket separately::

            for window, chains in plan.buckets:
                grads = jax.vmap(lambda c: gradient(c, adjoint_window=window))(chains)

        Use ``chain_window=`` inside a bucket if the chains within it should
        still use their individual windows; that changes which rows contribute
        but not the retained state, which the bucket's static window fixes.
    """
    windows = np.asarray(windows, dtype=np.int64)
    if windows.ndim != 1 or windows.size == 0:
        raise ValueError("windows must be a non-empty one-dimensional array")
    if max_buckets < 1:
        raise ValueError("need max_buckets >= 1")
    k = int(keep_lowest)

    values, counts = np.unique(windows, return_counts=True)  # ascending
    n_values = values.size
    buckets = min(int(max_buckets), n_values)

    # cost[i][j] = rows for chains with window in values[i..j], all run at
    # values[j] -- the widest in the group.
    prefix = np.concatenate([[0], np.cumsum(counts)])

    def segment_cost(i, j):
        return int(prefix[j + 1] - prefix[i]) * (k + int(values[j]))

    # best[b][j]: minimum rows covering values[0..j] with b+1 buckets.
    best = np.full((buckets, n_values), np.inf)
    cut = np.zeros((buckets, n_values), dtype=np.int64)
    for j in range(n_values):
        best[0, j] = segment_cost(0, j)
    for b in range(1, buckets):
        for j in range(n_values):
            for i in range(1, j + 1):
                candidate = best[b - 1, i - 1] + segment_cost(i, j)
                if candidate < best[b, j]:
                    best[b, j] = candidate
                    cut[b, j] = i

    edges, j, b = [], n_values - 1, buckets - 1
    while b > 0:
        i = int(cut[b, j])
        edges.append((i, j))
        j, b = i - 1, b - 1
    edges.append((0, j))
    edges.reverse()

    assignment = []
    for i, j in edges:
        window = int(values[j])
        members = np.flatnonzero((windows >= values[i]) & (windows <= values[j]))
        assignment.append((window, members))

    retained = int(sum(len(m) * (k + w) for w, m in assignment))
    uniform = int(windows.size * (k + int(values[-1])))
    ideal = int(np.sum(windows + k))
    return ChainWindowPlan(
        buckets=tuple(assignment),
        retained_rows=retained,
        uniform_retained_rows=uniform,
        reduction=1.0 - retained / uniform,
        ideal_retained_rows=ideal,
    )


def certified_adjoint_window(
    block_fn: Callable[..., tuple[jax.Array, jax.Array, jax.Array]],
    n_blocks: int,
    keep_lowest: int,
    params,
    rhs_low: jax.Array,
    cotangent: jax.Array,
    *,
    rtol: float = 1.0e-6,
    sensitivity: jax.Array | None = None,
    probe_window: int | None = None,
) -> LocalizationWindow:
    r"""Smallest window whose gradient error is *provably* within ``rtol``.

    This is the certificate that :func:`localization_crossover_window` declines
    to give. It is possible because the exact-window rule leaves exactly one
    approximation to bound: every retained row cotangent and the source
    cotangent are exact blocks of the full solve, so

    .. math::
        \nabla_p J - g_W = \sum_{j \ge W} DB_j(p)^*[\bar L_j, \bar D_j, \bar U_j]

    holds with equality, and the row cotangents are the rank-one products
    :math:`\bar L_j = -\lambda_j x_{j-1}^*` and its neighbours. Bounding each
    factor by its envelope gives a fully computable

    .. math::
        \|\nabla_p J - g_W\| \le S \sum_{j\ge W} \gamma_j \Lambda_j
            (X_{j-1} + X_j + X_{j+1}) =: B(W),

    with :math:`S = \|\lambda_{K-1}\|\,\|x_{K-1}\|` read off one selected-head
    solve of the caller's own data and :math:`\gamma_j = \|DB_j(p)\|_F`.

    Making that *relative* needs a lower bound on the gradient itself, which
    norms of the summands cannot supply -- they cannot see cancellation. So one
    windowed gradient is evaluated at a probe window, and the reverse triangle
    inequality turns it into one: :math:`\|\nabla_p J\| \ge \|g_{W_0}\| -
    B(W_0)`. That bound is valid whichever window produced it, so the search
    over windows costs no further differentiated solves.

    The returned window therefore satisfies
    :math:`\|\nabla_p J - g_W\| \le \mathtt{rtol}\,\|\nabla_p J\|` --- a
    statement about the realized gradient error, not about the bound.

    Cost is two localization sweeps, ``n_blocks`` generator Jacobians, and one
    or two differentiated solves. It is a setup computation: call it when the
    operator or parameters change materially, not inside an optimizer step.

    Args:
        block_fn: row generator ``(params, k) -> (L_k, D_k, U_k)``.
        n_blocks: static number of block rows.
        keep_lowest: source and output support ``K`` (>= 1).
        params: the parameters the gradient is taken with respect to.
        rhs_low: the ``(K, m, ...)`` source, as passed to the solver.
        cotangent: the output cotangent, same shape as the returned head. This
            is problem data: the certified window depends on what is being
            differentiated, not on the operator alone.
        rtol: target relative gradient error.
        sensitivity: precomputed ``gamma`` of shape ``(n_blocks,)``, if the
            per-row Jacobians are too expensive or an analytic bound is known.
        probe_window: window at which to evaluate the probe gradient. Defaults
            to the heuristic crossover window, widening automatically if the
            resulting lower bound is not positive.

    Returns:
        A :class:`LocalizationWindow` with ``certified=True``, carrying the
        absolute bound, the gradient lower bound, and the certified relative
        error. If no proper window is certifiable the full window is returned,
        whose bound is zero because its tail is empty -- an over-estimate,
        never an under-estimate.

    See also:
        :func:`localization_crossover_window` for the cheap uncertified
        starting point, and :func:`check_localized_gradient` for the empirical
        refinement check that needs no generator Jacobians.
    """
    if n_blocks < 2:
        raise ValueError("need n_blocks >= 2")
    if not 1 <= keep_lowest <= n_blocks:
        raise ValueError("need 1 <= keep_lowest <= n_blocks")
    if not 0.0 < rtol < 1.0:
        raise ValueError("rtol must lie strictly between zero and one")

    n, k = n_blocks, keep_lowest
    full = n - k
    log_tail = _tail_bound_profile(block_fn, params, n, k, sensitivity)

    # S: the scale the envelopes are relative to. Both heads are exact blocks
    # of the full solutions, so a K-row selected-head solve suffices for each.
    primal_fn = lambda j: block_fn(params, j)  # noqa: E731
    x_head, *_ = _block_thomas_selected_fn_state(primal_fn, n, rhs_low, k, k)
    transposed = _generated_transpose_block_fn(block_fn, params, n)
    lam_head, *_ = _block_thomas_selected_fn_state(transposed, n, cotangent, k, k)
    scale = float(jnp.linalg.norm(x_head[k - 1])) * float(jnp.linalg.norm(lam_head[k - 1]))

    def bound(window: int) -> float:
        return scale * float(np.exp(log_tail[min(int(window), full)]))

    def gradient_norm(window: int) -> float:
        def head(p):
            return block_thomas_truncated_fn(
                block_fn, n, rhs_low, keep_lowest=k, params=p, adjoint_window=int(window)
            )

        _, pullback = jax.vjp(head, params)
        (grad,) = pullback(cotangent)
        squares = [
            float(jnp.sum(jnp.abs(leaf) ** 2))
            for leaf in jax.tree_util.tree_leaves(grad)
        ]
        return float(np.sqrt(sum(squares)))

    heuristic = localization_crossover_window(primal_fn, n, k)
    if probe_window is None:
        probe = min(int(heuristic.window), full)
    else:
        probe = min(max(int(probe_window), 0), full)

    # The reverse triangle inequality needs ||g_probe|| > B(probe) to say
    # anything. Widen until it does; the full window always does, because its
    # tail is empty and its bound is therefore exactly zero.
    lower = gradient_norm(probe) - bound(probe)
    while lower <= 0.0 and probe < full:
        probe = min(max(probe, 1) * 2, full)
        lower = gradient_norm(probe) - bound(probe)

    if lower <= 0.0:
        # The gradient is numerically zero: no proper window is certifiable
        # against a relative tolerance, and the exact one is the honest answer.
        return LocalizationWindow(
            window=full,
            crossover_row=heuristic.crossover_row,
            localized=heuristic.localized,
            primal_profile=heuristic.primal_profile,
            certified=True,
            status="full-window",
            tolerance=float(rtol),
            tail_bound=0.0,
            gradient_lower_bound=float(max(lower, 0.0)),
            certified_relative_error=0.0,
        )

    target = rtol * lower
    admissible = np.flatnonzero(scale * np.exp(log_tail) <= target)
    window = int(admissible[0]) if admissible.size else full
    achieved = bound(window)
    return LocalizationWindow(
        window=window,
        crossover_row=heuristic.crossover_row,
        localized=heuristic.localized,
        primal_profile=heuristic.primal_profile,
        certified=True,
        status="certified" if window < full else "full-window",
        tolerance=float(rtol),
        tail_bound=achieved,
        gradient_lower_bound=lower,
        certified_relative_error=achieved / lower,
    )


def check_localized_gradient(
    gradient_fn: Callable[[int], object],
    window: int,
    *,
    increment: int = 2,
    rtol: float = 1e-6,
    atol: float = 0.0,
) -> dict[str, object]:
    """Compare a windowed gradient against a wider one: an honest accuracy gate.

    The localization diagnostic cannot certify a tolerance, so accuracy has to
    be established the ordinary way --- by refining the window until the
    gradient stops moving. This runs that check once and reports it, at the
    cost of one extra differentiated solve.

    It is a convergence check, not a proof: agreement between two nested
    windows is evidence that the omitted tail is small, not a bound on it. What
    *is* guaranteed, by construction, is that the full window is exact, so
    refinement converges to the true gradient.

    Args:
        gradient_fn: maps an ``adjoint_window`` to a gradient pytree.
        window: the window under test.
        increment: how many further rows to retain for the comparison.
        rtol, atol: tolerances for the relative difference.

    Returns:
        A dict with the two gradients, their relative difference, whether the
        comparison passed, and a recommendation.
    """
    g_w = gradient_fn(int(window))
    g_wide = gradient_fn(int(window) + int(increment))
    leaves_w = jax.tree_util.tree_leaves(g_w)
    leaves_wide = jax.tree_util.tree_leaves(g_wide)
    num = sum(
        float(jnp.sum(jnp.abs(a - b) ** 2))
        for a, b in zip(leaves_w, leaves_wide, strict=True)
    )
    den = sum(float(jnp.sum(jnp.abs(b) ** 2)) for b in leaves_wide)
    rel = float(np.sqrt(num) / max(np.sqrt(den), np.finfo(float).tiny))
    passed = bool(np.sqrt(num) <= atol + rtol * np.sqrt(den))
    return {
        "window": int(window),
        "comparison_window": int(window) + int(increment),
        "gradient": g_w,
        "comparison_gradient": g_wide,
        "relative_difference": rel,
        "passed": passed,
        "recommendation": (
            "window appears sufficient at this tolerance"
            if passed
            else f"increase adjoint_window beyond {int(window) + int(increment)}"
        ),
    }
