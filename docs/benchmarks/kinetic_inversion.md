# Kinetic transport inversion

What it measures: the end-to-end application the truncated adjoints exist for —
recovering a collisionality profile of a spectral kinetic ladder from
truncated low-moment observations by damped Newton, with gradient and Hessian
flowing through the bounded adjoint. See {doc}`../solvers/block_tridiagonal`.

Reproduce:

```bash
python -m benchmarks.benchmark_kinetic_inversion --json
```

Records: `benchmarks/results/gpu/kinetic_inversion.json` for the
inversion and `benchmarks/results/gpu/physics_scale_a2.json` for the large-scale
generated-block run.

## Inversion (m=36, N=96)

Damped Newton converges quadratically to the exact profile — loss
`4.7e-2 → 1.6e-14` in eight steps, recovered `(nu0, a)` agrees with the true `(1.0, 0.6)` to 5e-10,
and the recorded finite-difference check of the adjoint gradient passed (no
tolerance is recorded). The extended-profile misfit Hessian spectrum `{3e-10, 1e-5, 1.5e-1}`
shows the quadratic coefficient is unidentifiable from truncated moments —
the adjoint machinery diagnoses observability for free.

## Physics scale on GPU (m=195, generated blocks)

With the generated-block bounded adjoint
(`block_thomas_truncated_fn(params=..., adjoint_window=8)`) at the
drift-kinetic block size m=195:

| N_modes | gradient scratch | naive tape (estimate) |
|---|---|---|
| 256 | 33.7 MiB | 0.23 GB |
| 1024 | 33.7 MiB | 0.93 GB |
| 4096 | **33.7 MiB (flat)** | 3.7 GB |

The bounded-adjoint scratch stays flat while the tape estimate grows linearly.
An observability finding comes with it: at physics scale only the local
low-mode collisionality is recoverable — Newton pins `nu0` to 0.9972 across all
sizes, while the recovered slope is 0.93, 1.93 and 5.96 at N_modes = 256, 1024
and 4096. Truncated observations bound both the memory *and* the information.

## Three-path memory record (GPU record, m=36)

From `memory_scaling` in `benchmarks/results/gpu/kinetic_inversion.json`
(compiled temporary memory):

| N | naive tape | array-band bounded | generated bounded |
|---|---|---|---|
| 32 | 2.63 MiB | 1.06 MiB | 1.41 MiB |
| 64 | 5.48 MiB | 2.01 MiB | 1.41 MiB |
| 128 | 11.18 MiB | 3.91 MiB | 1.41 MiB |
| 256 | 22.59 MiB | 7.71 MiB | 1.41 MiB |
| 512 | 45.41 MiB | 15.30 MiB | **1.41 MiB (flat)** |
