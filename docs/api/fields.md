# Fields API

```{eval-rst}
.. automodule:: solvax.fields
   :members:
   :member-order: bysource
```

## Accuracy and memory

`volume_biot_savart` treats each cell as a current element at its centre (midpoint rule), so outside the current the
field converges as `h**2` in the cell size `h`. It reproduces Ampere's law for a long wire of finite radius inside and
outside, and the on-axis field of a circular loop, within the tolerances of `tests/test_fields.py`. Inside the current,
cells next to the point dominate the error; `core_length` of about one cell size smooths that near field.

The cost is one term per point and cell, `O(m n)`. The points are evaluated `batch_size` at a time with
`jax.lax.map` and each batch is rematerialised in reverse mode, so the largest array, forward or in a gradient, is
`batch_size * n * 3` values. For many cells on a uniform grid, an FFT convolution is cheaper.
