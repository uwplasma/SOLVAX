"""Block-tridiagonal Schur elimination: factor reuse and the adjoint solve.

`block_thomas_factor` runs the downward Schur sweep once; `block_thomas_solve`
then applies it to any right-hand side, and with `transpose=True` solves the
*transposed* system A^T x = b from the *same* factors, exactly the pairing
implicit differentiation needs (one elimination covers the forward and the
adjoint solve).

The last section keeps the same reuse but a third of the storage: when the
blocks are generated rather than stored, the off-diagonal bands can be rebuilt
during substitution instead of retained.

Expected runtime: about a second on a laptop CPU.
"""

import jax
import jax.numpy as jnp
import numpy as np

import solvax as sx

print(f"Factoring the block tridiagonal system on {jax.default_backend()}", flush=True)

jax.config.update("jax_enable_x64", True)

n_blocks, m = 24, 6  # number of blocks and block size
rng = np.random.default_rng(0)

lower = jnp.asarray(rng.standard_normal((n_blocks, m, m)))
upper = jnp.asarray(rng.standard_normal((n_blocks, m, m)))
diag = jnp.asarray(rng.standard_normal((n_blocks, m, m)) + 4.0 * m * np.eye(m))

# One elimination, reused across right-hand sides.
factors = sx.block_thomas_factor(lower, diag, upper)
rhs = jnp.asarray(rng.standard_normal((n_blocks, m)))
x = sx.block_thomas_solve(factors, rhs)
x_scaled = sx.block_thomas_solve(factors, 2.0 * rhs)
print("linearity check (x_scaled == 2 x):", bool(jnp.allclose(x_scaled, 2.0 * x)), flush=True)

# The transposed solve reuses the same factors — no second elimination.
x_adj = sx.block_thomas_solve(factors, rhs, transpose=True)


def fwd(v):
    return sx.block_thomas_solve(factors, v)


(x_adj_ref,) = jax.linear_transpose(fwd, rhs)(rhs)
print(
    "adjoint matches jax.linear_transpose:",
    bool(jnp.allclose(x_adj, x_adj_ref, atol=1e-10)),
    flush=True,
)

# The convenience wrapper factors + solves in one call.
x_oneshot = sx.block_thomas(lower, diag, upper, rhs)
print("one-shot matches factor/solve:", bool(jnp.allclose(x_oneshot, x, atol=1e-12)), flush=True)


# Normalized couplings: keep C_k = Delta_k^{-1} L_k so each Schur LU is applied
# once per solve instead of twice. Same answers, N m^2 more storage.
normalized = sx.block_thomas_factor(lower, diag, upper, normalized=True)
x_norm = sx.block_thomas_solve(normalized, rhs)
x_norm_adj = sx.block_thomas_solve(normalized, rhs, transpose=True)
print("normalized solve matches stored:", bool(jnp.allclose(x_norm, x, atol=1e-12)), flush=True)
print(
    "normalized transpose matches stored:",
    bool(jnp.allclose(x_norm_adj, x_adj, atol=1e-12)),
    flush=True,
)


# Same reuse, a third of the state: with generated rows, the off-diagonal bands
# need not be kept — each substitution sweep rebuilds the block it needs.
def row(k):
    return lower[k], diag[k], upper[k]


lean = sx.block_thomas_factor_fn(row, n_blocks, store_offdiagonals=False)
x_lean = sx.block_thomas_solve(lean, rhs)
x_lean_adj = sx.block_thomas_solve(lean, rhs, transpose=True)
print("regenerated bands match stored:", bool(jnp.allclose(x_lean, x, atol=1e-12)), flush=True)
print("regenerated adjoint matches:", bool(jnp.allclose(x_lean_adj, x_adj, atol=1e-12)), flush=True)


def retained_bytes(factors):
    return sum(int(leaf.nbytes) for leaf in jax.tree_util.tree_leaves(factors))


full = sx.block_thomas_factor_fn(row, n_blocks)
print(
    "retained state:",
    f"{retained_bytes(lean) / retained_bytes(full):.2f}x the full-band factors",
    flush=True,
)
