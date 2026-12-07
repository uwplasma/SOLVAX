"""Measure the reverse-mode cost of ``chunk_map`` with and without ``checkpoint``.

Each configuration runs in its own process so that the peak device memory
reported by the allocator belongs to that configuration alone. Run with no
arguments to execute the whole table, or select one configuration with
``--child``.

    python benchmarks/benchmark_chunk_map_checkpoint.py --items 8192 --width 512

The table in ``docs/sharding.md`` is ``--items 16384 --width 512 --chunk-size
512`` (add ``--x64`` for its float64 rows). ``--kernel biot-savart`` replaces
the matrix-vector layers by the field of a ring of ``--segments`` straight
segments at ``--items`` points.
"""

from __future__ import annotations

import argparse
import json
import resource
import statistics
import subprocess
import sys
import time

CONFIGS = [
    # (chunk_size, checkpoint, backend)
    (None, False, "native"),
    ("k", False, "native"),
    ("k", True, "native"),
    ("k", False, "auto"),
    ("k", True, "auto"),
]


def _child(args) -> dict[str, object]:
    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh

    import solvax

    if args.x64:
        jax.config.update("jax_enable_x64", True)
    dtype = jnp.float64 if args.x64 else jnp.float32
    xs = jnp.full((args.items, args.width), 0.1, dtype=dtype)
    weight = jnp.ones((args.width, args.width), dtype=dtype) / args.width
    chunk = None if args.chunk == 0 else args.chunk
    mesh = None
    if args.devices > 1:
        mesh = Mesh(jax.devices()[: args.devices], ("batch",))

    def item(scale, x):
        for _ in range(args.depth):
            x = jnp.sin(scale * x) @ weight + x
        return jnp.sum(x**2)

    if args.kernel == "biot-savart":
        angle = jnp.linspace(0.0, 2 * jnp.pi, args.segments, endpoint=False, dtype=dtype)
        ring = jnp.stack([jnp.cos(angle), jnp.sin(angle), jnp.zeros_like(angle)], axis=1)
        segment = jnp.roll(ring, -1, axis=0) - ring
        t = jnp.linspace(0.0, 1.0, args.items, dtype=dtype)
        xs = jnp.stack([0.5 * t, jnp.full_like(t, 0.3), t - 0.5], axis=1)

        def item(scale, x):
            d = x - ring
            field = jnp.cross(segment, d) / jnp.sum(d * d, axis=1, keepdims=True) ** 1.5
            return jnp.sum((scale * jnp.sum(field, axis=0)) ** 2)

    def loss(a, scale):
        mapped = solvax.chunk_map(
            lambda x: item(scale, x),
            a,
            chunk_size=chunk,
            backend=args.backend,
            mesh=mesh,
            checkpoint=args.checkpoint,
        )
        return jnp.sum(mapped)

    fn = jax.jit(jax.value_and_grad(loss, argnums=(0, 1)))
    scale = jnp.asarray(1.1, dtype=dtype)
    started = time.perf_counter()
    compiled = fn.lower(xs, scale).compile()
    compile_seconds = time.perf_counter() - started
    value, _ = compiled(xs, scale)
    value.block_until_ready()
    samples = []
    for _ in range(args.repeats):
        started = time.perf_counter()
        out = compiled(xs, scale)
        jax.block_until_ready(out)
        samples.append(time.perf_counter() - started)
    stats = jax.devices()[0].memory_stats() or {}
    return {
        "chunk_size": chunk,
        "checkpoint": args.checkpoint,
        "backend": args.backend,
        "devices": args.devices,
        "platform": jax.default_backend(),
        "compile_seconds": compile_seconds,
        "warm_median_seconds": statistics.median(samples),
        "temp_bytes": int(compiled.memory_analysis().temp_size_in_bytes),
        "device_peak_bytes": stats.get("peak_bytes_in_use"),
        "host_maxrss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        * (1 if sys.platform == "darwin" else 1024),
        "value": float(value),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--items", type=int, default=8192)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--depth", type=int, default=12)
    parser.add_argument("--kernel", choices=("mlp", "biot-savart"), default="mlp")
    parser.add_argument("--segments", type=int, default=3072)
    parser.add_argument("--chunk-size", type=int, default=256, help="width of the chunked rows")
    parser.add_argument("--devices", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--x64", action="store_true")
    parser.add_argument("--json", action="store_true", help="print the table as JSON")
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--chunk", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--checkpoint", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--backend", default="native", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.child:
        print(json.dumps(_child(args)))
        return
    rows = []
    for chunk, checkpoint, backend in CONFIGS:
        print(f"Benchmarking {backend} chunk={chunk} checkpoint={checkpoint}",
              file=sys.stderr, flush=True)
        cmd = [
            sys.executable,
            __file__,
            "--child",
            "--items", str(args.items),
            "--width", str(args.width),
            "--depth", str(args.depth),
            "--kernel", args.kernel,
            "--segments", str(args.segments),
            "--devices", str(args.devices),
            "--repeats", str(args.repeats),
            "--backend", backend,
            "--chunk", str(args.chunk_size if chunk == "k" else 0),
        ]  # fmt: skip
        if checkpoint:
            cmd.append("--checkpoint")
        if args.x64:
            cmd.append("--x64")
        done = subprocess.run(cmd, capture_output=True, text=True)
        if done.returncode:
            error = done.stderr.strip().splitlines()[-1] if done.stderr else "failed"
            rows.append({"chunk_size": chunk, "checkpoint": checkpoint, "backend": backend,
                         "error": error})  # fmt: skip
        else:
            rows.append(json.loads(done.stdout.strip().splitlines()[-1]))
    if args.json:
        print(json.dumps(rows, indent=2))
        return
    print("chunk  ckpt backend  compile_s  warm_s  temp_MB  peak_MB  RSS_MB")
    for row in rows:
        head = f"{row['chunk_size']!s:>5} {row['checkpoint']!s:>5} {row['backend']:>7}"
        if "error" in row:
            print(f"{head}  {row['error']}")
            continue
        peak = row["device_peak_bytes"]
        peak = "n/a" if peak is None else f"{peak / 1e6:.1f}"
        print(
            f"{head} {row['compile_seconds']:10.2f} {row['warm_median_seconds']:7.4f} "
            f"{row['temp_bytes'] / 1e6:8.1f} {peak:>8} {row['host_maxrss_bytes'] / 1e6:7.0f}"
        )


if __name__ == "__main__":
    main()
