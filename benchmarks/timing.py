"""Warm execution times for JAX benchmarks."""

import time

import jax
import numpy as np


def timed_jax(fn, *args):
    compiled = jax.jit(fn)
    result = compiled(*args)
    jax.block_until_ready(result)
    times = []
    for _ in range(5):
        start = time.perf_counter()
        result = compiled(*args)
        jax.block_until_ready(result)
        times.append(time.perf_counter() - start)
    return result, float(np.median(times) * 1e3)
