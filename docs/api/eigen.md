# Eigenpair API

`generalized_eigenpairs` is the targeted eigensolver for Hermitian block-tridiagonal
pencils with first-order implicit derivatives; see {doc}`../solvers/generalized_eigenpairs`.

## Application-supplied eigenpairs

`eigenpair_reverse` accepts application-supplied primal and left eigensolvers,
then differentiates their certified simple eigenpair implicitly. Eigenvalue
cotangents use the left/right perturbation identity. Eigenvector cotangents use
Nelson's bordered system, with optional application-supplied preconditioning
and a transposed reduced-resolvent solve.

The eigensolver iteration is deliberately outside SOLVAX and outside the
autodiff tape. This keeps the interface useful for propagator, rational,
Jacobi--Davidson, or external eigensolvers without duplicating them here. A
condition-number guard rejects clusters and exceptional points where a
single-mode derivative is not well defined.

Example with a two-by-two operator whose eigenpair is known in closed form; a
real application injects its residual-certified matrix-free solver:

```python
import jax
import jax.numpy as jnp
import solvax as sx

initial_mode = jnp.ones(2, dtype=jnp.complex128)
parameters = jnp.asarray(0.0)

def build(parameters):
    matrix = jnp.asarray(
        [[0.5 + 0.3 * parameters + 0.2j, 0.0],
         [parameters, -1.0 + 3.0j]],
        dtype=jnp.complex128,
    )
    return lambda vector: matrix @ vector

def primal_solver(parameters, _apply, _start):
    # A real application injects its residual-certified matrix-free solver.
    eigenvalue = 0.5 + 0.3 * parameters + 0.2j
    eigenvector = jnp.asarray(
        [1.0, parameters / (eigenvalue + 1.0 - 3.0j)],
        dtype=jnp.complex128,
    )
    return eigenvalue, eigenvector

def left_solver(_parameters, _apply, _start, _eigenvalue):
    return jnp.asarray([1.0, 0.0], dtype=jnp.complex128)

def objective(parameters):
    eigenvalue, eigenvector = sx.eigenpair_reverse(
        parameters,
        build,
        initial_mode,
        primal_solver=primal_solver,
        left_solver=left_solver,
    )
    normalized = eigenvector / jnp.linalg.norm(eigenvector)
    return jnp.real(eigenvalue) + 0.1 * jnp.real(normalized[1])

gradient = jax.grad(objective)(parameters)
```

For `leftᴴ right = 1` the eigenvalue rule is `dλ = leftᴴ (dA) right`;
eigenvector observables use one bordered reduced-resolvent solve.

```{eval-rst}
.. automodule:: solvax.eigen
   :members:
   :member-order: bysource
   :exclude-members: generalized_eigenpairs
```

## Targeted generalized eigenpairs

```{eval-rst}
.. autofunction:: solvax.eigen.generalized_eigenpairs
```
