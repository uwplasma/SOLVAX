# Bounded-memory truncated adjoint

What it measures: the reverse-mode memory of `block_thomas_truncated` with and
without the structure-preserving custom VJP (`adjoint_window`), and the
geometric convergence of the windowed band gradient. See the
{doc}`../solvers/block_tridiagonal` guide for the construction.

Reproduce:

```bash
python benchmarks/benchmark_bounded_adjoint.py --json
```

Record: `benchmarks/results/bounded_adjoint.json` (m=4, keep_lowest=2, window
4, block-diagonally-dominant, float64, CPU).

## Reverse-mode scratch memory vs block count

XLA compiled `temp_size_in_bytes` for `jax.grad` of a loss through the
truncated solve. The plain tape grows linearly with the block count `N`; the
windowed custom VJP is nearly flat: it adds about 8 bytes per block, against
about 780 bytes per block for the tape.

| N | naive tape | `adjoint_window=4` | ratio |
|---|---|---|---|
| 16 | 16.5 KiB | 8.1 KiB | 2.0× |
| 32 | 28.8 KiB | 8.3 KiB | 3.5× |
| 64 | 53.3 KiB | 8.5 KiB | 6.3× |
| 128 | 102.3 KiB | 9.0 KiB | 11.4× |
| 256 | 200.3 KiB | 10.0 KiB | 20.0× |
| 512 | 396.3 KiB | 12.0 KiB | 33.0× |
| 1024 | 788.3 KiB | 16.0 KiB | 49.3× |

## Band-gradient error vs window

The right-hand-side gradient is exact at every window; the band gradient
converges geometrically at the proved $O(\rho^{2w})$ rate
{cite}`demko1984,benzi2013`:

| window `w` | relative error |
|---|---|
| 0 | 1.40e-3 |
| 2 | 9.67e-9 |
| 4 | 6.69e-15 |
| 6 | < 1e-16 (float64 floor) |
| 8 | < 1e-16 (float64 floor) |

## On GPU

The same flat-versus-linear scaling compiles on the A4000: naive 33→802 KiB
across N=16→1024, bounded flat at ~32 KiB
(`benchmarks/results/gpu/bounded_adjoint.json`), with the windowed decay
reaching 7.1e-24 by w=8.
