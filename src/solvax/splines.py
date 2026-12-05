r"""Cubic interpolating splines in Hermite form: fit once, evaluate anywhere.

:func:`cubic_spline` returns the knots, the data and the knot slopes of a
piecewise cubic; :func:`cubic_spline_evaluate` gives its value, first or second
derivative at any points, or several of them from one interval search.
:func:`cubic_spline_coefficients` gives the power coefficients of each interval,
which :func:`piecewise_cubic_evaluate` evaluates without rebuilding them.
:func:`tensor_spline_coefficients` and :func:`piecewise_bicubic_evaluate` do the
same for the tensor-product spline on a rectilinear 2-D grid.
On the interval :math:`[x_i, x_{i+1}]` of width
:math:`h_i`, with secant :math:`\delta_i = (y_{i+1} - y_i)/h_i` and slopes
:math:`s_i`, the cubic in :math:`u = x - x_i` is

.. math::

    y_i + s_i u + \frac{3\delta_i - 2 s_i - s_{i+1}}{h_i} u^2
    + \frac{s_i + s_{i+1} - 2\delta_i}{h_i^2} u^3 .

For the C2 splines the slopes solve one tridiagonal system (one cyclic system
for ``bc="periodic"``), the continuity of the second derivative at the interior
knots, de Boor (2001), *A Practical Guide to Splines*, chapter IV, eq. (6)-(7),
closed by the end condition:

- ``"not-a-knot"``: the third derivative is continuous at the second and the
  next-to-last knot; a cubic is reproduced exactly.
- ``"natural"``: zero second derivative at both ends.
- ``"clamped"``: the first derivative at the ends is ``end_slopes``, or with
  ``end_slopes="bessel"`` the slope of the parabola through the three end
  knots, de Boor's Bessel end condition (VMEC's ``spline_cubic`` uses it); it
  equals SciPy clamped at those slopes to round-off and reproduces any
  quadratic.
- ``"parabolic-runout"``: the cubic term of the end interval is zero, so that
  interval is a parabola, and so is the continuation beyond that end; the
  slope row is :math:`s_0 + s_1 = 2\delta_0`.
- ``"periodic"``: value, slope and curvature match across the seam; ``y[-1]``
  is ignored and taken as ``y[0]``, and the spline repeats with period
  ``x[-1] - x[0]``.

A pair ``bc=(left, right)`` takes one of the first four per end, as
``bc_type=(left, right)`` of :class:`scipy.interpolate.CubicSpline`; a single
string is the same condition at both ends. These are SciPy's conventions, and
the systems are its rows (SciPy has no run-out end).

.. code-block:: python

    x = jnp.array([0.0, 0.1, 0.35, 0.6, 1.0])
    spline = cubic_spline(x, x**2 - 3 * x + 1, bc="clamped", end_slopes="bessel")
    cubic_spline_evaluate(spline, 0.8)  # -0.76 up to rounding: the quadratic itself

The run-out end reproduces any quadratic: it is the end condition
:math:`f'''(x_0^+) = 0` that de Boor attributes to Kershaw among the end
conditions of cubic spline interpolation
(https://pages.cs.wisc.edu/~deboor/toast/pages011.html). Measured on smooth
data, the value error next to that end falls as :math:`h^3`, against
:math:`h^4` for not-a-knot and :math:`h^2` for natural; away from the ends all
give :math:`h^4`. It suits
data whose end slope is unknown and whose few points near the end do not fix a
third derivative well, or a spline that must continue past its end knot as a
parabola rather than a cubic.

Instead of a C2 spline, ``monotone=True`` takes the Fritsch-Carlson slopes,
Fritsch & Carlson, *SIAM J. Numer. Anal.* 17 (1980) 238, in the
weighted-harmonic-mean form of Fritsch & Butland (1984) with the three-point
end rule of Moler, *Numerical Computing with MATLAB* (2004), section 3.4: the
algorithm of :class:`scipy.interpolate.PchipInterpolator`. It is C1 only, and on
monotone data it cannot overshoot. ``slopes="akima"`` takes the slopes of Akima,
*J. ACM* 17 (1970) 589, with his end extension (two secants beyond each end,
continued linearly), and ``slopes="makima"`` the modified weights of Moler and
Ionita (2019): the rules of :class:`scipy.interpolate.Akima1DInterpolator`.
Where both Akima weights are below 1e-9 of their largest value (taken per data
column here, over all of them in SciPy) the slope is Akima's own fallback, the
mean of the two secants next to the knot; SciPy takes the mean of the two
outer secants, and the values differ by less than that threshold. There, on
four equal secants for instance, the slope is continuous but not
differentiable in the data: finite differences in single knot values do not
agree with any derivative. Automatic differentiation gives the derivative of
the fallback. On a run of equal secants this is the derivative of makima, and
of Akima with weights ``sqrt(w**2 + eps**2)`` for any ``eps > 0``; along any
perturbation that adds a linear function to the data it is exact. Use
``"makima"`` where derivatives matter.

``slopes="secant-mean"`` takes the mean of the two secants at each knot and
the one secant at an end; on equal spacings this is the Catmull-Rom slope, on
unequal ones it is first-order accurate. ``slopes="bessel"`` takes the slope of
the parabola through the knot and its two neighbours, and of the parabola
through the three end knots at an end (Bessel's slope, de Boor 2001, chapter
IV): second-order accurate, it reproduces any quadratic. Both are linear in the
data, so complex data are allowed. An array ``slopes`` gives the knot slopes
directly, a C1 Hermite spline as :class:`scipy.interpolate.CubicHermiteSpline`.

Knots lie on the leading axis of ``y``; trailing axes are independent data
sets that share the knots and are fitted in one solve. Outside the knots a
non-periodic spline continues the cubic of the end interval, or gives NaN
with ``extrapolate=False``. Everything is written in ``jax.numpy`` and the
tridiagonal solves of :mod:`solvax.tridiagonal`, so fit and evaluation compose
with ``jit``, ``vmap``, ``jvp`` and ``grad`` with respect to the knots, the
data and the evaluation points.
:func:`cubic_spline_integrate` gives the exact integral between two limits.

Knots must be real and strictly increasing; this is checked when ``x`` is
concrete and not inside a trace, where repeated or unsorted knots give NaN or
an undefined result. Data may be complex (except with ``monotone=True`` and
the Akima slopes); the knots and points stay real. With knot spacings that
differ by a factor of 1e6 the values agree with SciPy to about 4e-10 of the
data scale for every end condition on 16 or more knots, and for all but
not-a-knot on fewer; the not-a-knot end rows lose more on few knots, up to
1e-4 on four.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from solvax.tridiagonal import cyclic_tridiagonal_solve, tridiagonal_solve

__all__ = [
    "CubicSpline",
    "cubic_spline",
    "cubic_spline_evaluate",
    "cubic_spline_integrate",
    "cubic_spline_antiderivative",
    "cubic_spline_coefficients",
    "piecewise_cubic_evaluate",
    "tensor_spline_coefficients",
    "piecewise_bicubic_evaluate",
]

_BCS = ("not-a-knot", "natural", "clamped", "periodic", "parabolic-runout")


def _ends(bc) -> tuple[str, str]:
    """The end conditions ``(left, right)`` of ``bc``, a name or a pair of names."""
    ends = (bc, bc) if isinstance(bc, str) else bc
    if not (isinstance(ends, tuple) and len(ends) == 2 and all(e in _BCS for e in ends)):
        raise ValueError(f"unknown bc {bc!r}; expected one of {_BCS} or a pair of them")
    if "periodic" in ends and ends[0] != ends[1]:
        raise ValueError("bc='periodic' holds at both ends and cannot be paired with another")
    return ends


class CubicSpline(NamedTuple):
    """Piecewise cubic Hermite interpolant: knots, data and knot slopes.

    Attributes:
        x: knots, shape ``(n,)``, strictly increasing.
        y: data at the knots, shape ``(n, *batch)``.
        slopes: first derivative at the knots, shape of ``y``.
        period: ``x[-1] - x[0]`` for a periodic spline, zero otherwise.
        smooth: true when the slopes make the spline C2 (the end conditions of
            ``bc``), false for the C1 slopes of ``monotone=True``; it decides
            how :func:`cubic_spline_coefficients` forms the coefficients.
    """

    x: jax.Array
    y: jax.Array
    slopes: jax.Array
    period: jax.Array
    smooth: jax.Array


def _column(v: jax.Array, ndim: int) -> jax.Array:
    """Append unit axes so a knot-axis vector broadcasts against ``ndim``-d data."""
    return v.reshape(v.shape + (1,) * (ndim - v.ndim))


def _pchip_slopes(h: jax.Array, d: jax.Array) -> jax.Array:
    """Fritsch-Butland interior slopes and Moler's three-point end slopes."""
    hl, hr = _column(h[:-1], d.ndim), _column(h[1:], d.ndim)
    dl, dr = d[:-1], d[1:]
    w1, w2 = 2.0 * hr + hl, hr + 2.0 * hl
    same = dl * dr > 0
    safe_l, safe_r = jnp.where(same, dl, 1.0), jnp.where(same, dr, 1.0)
    interior = jnp.where(same, (w1 + w2) / (w1 / safe_l + w2 / safe_r), 0.0)

    def end(dk, dk1, hk, hk1):
        m = ((2.0 * hk + hk1) * dk - hk * dk1) / (hk + hk1)
        m = jnp.where(jnp.sign(m) != jnp.sign(dk), 0.0, m)
        flip = (jnp.sign(dk) != jnp.sign(dk1)) & (jnp.abs(m) > 3.0 * jnp.abs(dk))
        return jnp.where(flip, 3.0 * dk, m)

    first = end(d[0], d[1], h[0], h[1])
    last = end(d[-1], d[-2], h[-1], h[-2])
    return jnp.concatenate([first[None], interior, last[None]], axis=0)


def _akima_slopes(d: jax.Array, modified: bool) -> jax.Array:
    """Akima's weighted secants, two secants added beyond each end."""
    lo, hi = 2.0 * d[0] - d[1], 2.0 * d[-1] - d[-2]
    m = jnp.concatenate([(2.0 * lo - d[0])[None], lo[None], d, hi[None], (2.0 * hi - d[-1])[None]])
    w = jnp.abs(jnp.diff(m, axis=0))
    if modified:
        w = w + 0.5 * jnp.abs(m[1:] + m[:-1])
    f1, f2 = w[2:], w[:-2]
    f12 = f1 + f2
    ok = f12 > 1e-9 * jnp.max(f12, axis=0)
    weighted = m[1:-2] + f2 / jnp.where(ok, f12, 1.0) * (m[2:-1] - m[1:-2])
    return jnp.where(ok, weighted, 0.5 * (m[1:-2] + m[2:-1]))


def _bessel_slopes(h: jax.Array, d: jax.Array) -> jax.Array:
    """Slope of the parabola through each knot and its neighbours, and through
    the three end knots at the ends."""
    w0, w1 = h[1:] / (h[:-1] + h[1:]), h[:-1] / (h[:-1] + h[1:])
    mid = _column(w0, d.ndim) * d[:-1] + _column(w1, d.ndim) * d[1:]
    return jnp.concatenate([2 * d[:1] - mid[:1], mid, 2 * d[-1:] - mid[-1:]])


_RULES = {
    "akima": lambda h, d: _akima_slopes(d, False),
    "makima": lambda h, d: _akima_slopes(d, True),
    "secant-mean": lambda h, d: jnp.concatenate([d[:1], 0.5 * (d[:-1] + d[1:]), d[-1:]]),
    "bessel": _bessel_slopes,
}


def cubic_spline(
    x: jax.Array,
    y: jax.Array,
    *,
    bc: str | tuple[str, str] = "not-a-knot",
    end_slopes: tuple | str = (0.0, 0.0),
    monotone: bool = False,
    slopes: jax.Array | str | None = None,
) -> CubicSpline:
    """Fit a cubic spline through ``(x[i], y[i])``.

    Args:
        x: strictly increasing knots, shape ``(n,)``, ``n >= 2``.
        y: data, shape ``(n, *batch)``; trailing axes are fitted together.
        bc: ``"not-a-knot"``, ``"natural"``, ``"clamped"``,
            ``"parabolic-runout"`` or ``"periodic"``, or a pair
            ``(left, right)`` of the first four. Not-a-knot at both ends needs
            ``n >= 4`` for a cubic: with three knots it is the parabola through
            the data. With two knots and no clamped end the spline is the
            line; next to a clamped end, a not-a-knot end of two knots takes
            the secant as its slope, as in SciPy. Periodic needs ``n >= 4``
            and ignores ``y[-1]``.
        end_slopes: first derivative at ``x[0]`` and ``x[-1]``, used at the
            ends that are ``"clamped"`` and ignored at the others; scalars or
            arrays of the batch shape; ``"bessel"``, for one end or both,
            takes the slope of the parabola through the three end knots (the
            Bessel end condition).
        monotone: Fritsch-Carlson (PCHIP) slopes instead of a C2 spline;
            ``bc`` must then be left at its default and is not used.
        slopes: ``"akima"`` or ``"makima"`` for Akima slopes (real data),
            ``"secant-mean"`` or ``"bessel"`` for those local rules, or the
            knot slopes themselves, shape of ``y``; ``bc`` and ``monotone``
            must then be left at their defaults. Two knots give the line.

    Returns:
        A :class:`CubicSpline` for :func:`cubic_spline_evaluate`.
    """
    try:
        concrete = np.asarray(x)
    except jax.errors.TracerArrayConversionError:
        concrete = None
    if concrete is not None and not np.all(np.diff(concrete) > 0):
        raise ValueError("knots must be strictly increasing")
    x = jnp.asarray(x)
    x = x.astype(jnp.result_type(x, float))
    if jnp.iscomplexobj(x):
        raise ValueError("knots must be real")
    dtype = jnp.result_type(x, y)
    y = jnp.asarray(y, dtype)
    nonlinear = monotone or isinstance(slopes, str) and slopes in ("akima", "makima")
    if nonlinear and jnp.iscomplexobj(y):
        raise ValueError("monotone=True and Akima slopes need real data")
    n = x.shape[0]
    if x.ndim != 1 or y.shape[:1] != (n,):
        raise ValueError("x must be one-dimensional and y must have len(x) rows")
    ends = _ends(bc)
    default = ends == ("not-a-knot", "not-a-knot")
    if (monotone or slopes is not None) and not default or (monotone and slopes is not None):
        raise ValueError(
            "monotone=True and slopes take no boundary condition and exclude each other"
        )
    if isinstance(slopes, str) and slopes not in _RULES:
        raise ValueError(f"unknown slopes {slopes!r}; expected one of {tuple(_RULES)} or an array")
    periodic = ends[0] == "periodic"
    if n < 2 or (periodic and n < 4):
        raise ValueError(f"bc={bc!r} needs at least {4 if periodic else 2} knots")
    if periodic:
        y = y.at[-1].set(y[0])
    h = jnp.diff(x)
    d = jnp.diff(y, axis=0) / _column(h, y.ndim)
    if isinstance(end_slopes, str):
        end_slopes = (end_slopes, end_slopes)
    if any(isinstance(e, str) for e in end_slopes):
        if any(isinstance(e, str) and e != "bessel" for e in end_slopes):
            raise ValueError(f"end_slopes {end_slopes!r}: each end is 'bessel' or a number")
        b = _bessel_slopes(h, d) if n > 2 else jnp.concatenate([d, d])
        pairs = zip(end_slopes, (0, -1), strict=True)
        end_slopes = tuple(b[i] if isinstance(e, str) else e for e, i in pairs)
    smooth = not monotone and slopes is None
    zero, c2 = jnp.zeros((), x.dtype), jnp.asarray(smooth)
    if slopes is not None and not isinstance(slopes, str):
        return CubicSpline(x, y, jnp.broadcast_to(jnp.asarray(slopes, dtype), y.shape), zero, c2)
    if (n == 2 and "clamped" not in ends) or (n == 3 and default and smooth):
        # Line or parabola through the data: its slope at a knot is a weighted secant.
        s = jnp.concatenate([d, d]) if n == 2 else _bessel_slopes(h, d)
        return CubicSpline(x, y, s, zero, c2)
    if isinstance(slopes, str):
        return CubicSpline(x, y, _RULES[slopes](h, d), zero, c2)
    if monotone:
        return CubicSpline(x, y, _pchip_slopes(h, d), zero, c2)
    if periodic:
        hl, hr = jnp.roll(h, 1), h  # widths left and right of knots 0 .. n-2
        dl, dr = jnp.roll(d, 1, axis=0), d
        rhs = 3.0 * (_column(hr, y.ndim) * dl + _column(hl, y.ndim) * dr)
        s = cyclic_tridiagonal_solve(hr, 2.0 * (hl + hr), hl, rhs)
        return CubicSpline(x, y, jnp.concatenate([s, s[:1]], axis=0), x[-1] - x[0], c2)
    # Interior rows: continuity of the second derivative at knots 1 .. n-2.
    lower = jnp.concatenate([zero[None], h[1:], zero[None]])
    diag = jnp.concatenate([zero[None], 2.0 * (h[:-1] + h[1:]), zero[None]])
    upper = jnp.concatenate([zero[None], h[:-1], zero[None]])
    rhs = 3.0 * (_column(h[1:], y.ndim) * d[:-1] + _column(h[:-1], y.ndim) * d[1:])

    def end_row(kind, k):
        """Diagonal, off-diagonal and right-hand side of the row of end ``k`` (0 left,
        1 right); the right-hand side is formed when called, after both rows are set,
        which keeps the order of operations, and so the rounding of the gradients."""
        if kind == "not-a-knot" and n > 2:
            if k == 0:
                w = x[2] - x[0]
                return h[1], w, lambda: ((h[0] + 2 * w) * h[1] * d[0] + h[0] ** 2 * d[1]) / w
            w = x[-1] - x[-3]
            return h[-2], w, lambda: (h[-1] ** 2 * d[-2] + (2 * w + h[-1]) * h[-2] * d[-1]) / w
        if kind == "natural":
            return 2.0, 1.0, lambda: 3.0 * d[-k]
        if kind == "parabolic-runout":
            return 1.0, 1.0, lambda: 2.0 * d[-k]
        slope = d[0] if kind == "not-a-knot" else end_slopes[k]  # two knots: the secant
        return 1.0, 0.0, lambda: jnp.broadcast_to(jnp.asarray(slope, dtype), y.shape[1:])

    (d0, u0, r0), (d1, l1, r1) = end_row(ends[0], 0), end_row(ends[1], 1)
    diag = diag.at[0].set(d0).at[-1].set(d1)
    upper, lower = upper.at[0].set(u0), lower.at[-1].set(l1)
    r0, r1 = r0(), r1()
    rhs = jnp.concatenate([r0[None], rhs, r1[None]], axis=0)
    return CubicSpline(x, y, tridiagonal_solve(lower, diag, upper, rhs), zero, c2)


def cubic_spline_evaluate(
    spline: CubicSpline,
    points: jax.Array,
    *,
    derivative: int | tuple[int, ...] = 0,
    uniform: bool = False,
    extrapolate: bool = True,
) -> jax.Array | tuple[jax.Array, ...]:
    """Value (``derivative=0``), first or second derivative of a spline.

    A tuple such as ``derivative=(0, 1)`` returns a tuple of those orders from
    one interval search.

    Args:
        spline: the result of :func:`cubic_spline`.
        points: evaluation points of any shape.
        derivative: 0, 1 or 2, or a tuple of them.
        uniform: the caller promises equally spaced knots; the interval
            index is ``floor((p - x[0]) / h)``, moved by one where a
            comparison with its knots disagrees, instead of a search. The
            interval, and so every result, is the one the search gives, at
            the knots and beyond the ends too, unlike the plain floor of
            :func:`piecewise_cubic_evaluate`. Checked when ``x`` is
            concrete; under a trace a non-uniform grid gives wrong values.
        extrapolate: false gives NaN at points outside ``[x[0], x[-1]]``, as
            SciPy's ``extrapolate=False``; their gradients are zero, and those
            of the other points are unchanged. A periodic spline always wraps,
            unlike SciPy's.

    Returns:
        Array (or tuple of arrays) of shape ``points.shape + batch``. A periodic spline is
        evaluated at the points reduced into ``[x[0], x[-1])``; any other
        continues its end cubics beyond the knots. At an interior knot the
        cubic of the interval to its right is used, at ``x[-1]`` that of the
        last interval: this decides the second derivative of a monotone
        spline there and the derivative of any order with respect to the point.
    """
    _check_orders(derivative)
    i, u, (y0, s0, c2, c3) = _locate(spline, points, uniform)
    orders = derivative if isinstance(derivative, tuple) else (derivative,)
    values = tuple(_horner(k, (c3, c2, s0, y0), u) for k in orders)
    if not extrapolate:
        values = _within(values, _inside(spline.x, points, spline.period > 0))
    return values if isinstance(derivative, tuple) else values[0]


def _check_orders(derivative) -> None:
    """Accept exactly the integers 0, 1, 2, alone or in a non-empty tuple."""
    orders = derivative if isinstance(derivative, tuple) else (derivative,)
    if not orders or any(type(k) is not int or k not in (0, 1, 2) for k in orders):
        raise ValueError("derivative must be 0, 1 or 2, or a tuple of them")


def _horner(k: int, c, u):
    """Order-``k`` derivative of ``c[0] u^3 + c[1] u^2 + c[2] u + c[3]``."""
    c3, c2, c1, c0 = c
    if k == 0:
        return c0 + u * (c1 + u * (c2 + u * c3))
    if k == 1:
        return c1 + u * (2.0 * c2 + 3.0 * u * c3)
    return 2.0 * c2 + 6.0 * u * c3


def _inside(x, points, periodic) -> jax.Array:
    """Whether each point lies in ``[x[0], x[-1]]``; true everywhere on a periodic axis."""
    x = jnp.asarray(x)
    p = jnp.asarray(points, x.dtype)
    return periodic | ((p >= x[0]) & (p <= x[-1]))


def _within(values: tuple, inside: jax.Array) -> tuple:
    """NaN at the points outside: a select, so their cotangents are zero."""
    return tuple(jnp.where(_column(inside, v.ndim), v, jnp.nan) for v in values)


def _interval(
    x: jax.Array, p: jax.Array, uniform: bool = False, exact: bool = True, barrier: bool = False
) -> tuple[jax.Array, jax.Array]:
    """Index ``i`` of the interval holding each point, ``x[i] <= p < x[i + 1]``,
    the end intervals extended, and the points. ``uniform`` computes it directly
    on equal spacings; without ``exact`` a point at a knot may get either
    neighbour. ``barrier`` keeps a searched index out of the fusions that use it."""
    n = x.shape[0]
    if uniform:
        try:
            concrete = np.asarray(x)
        except jax.errors.TracerArrayConversionError:
            concrete = None
        if concrete is not None and not np.allclose(np.diff(concrete), concrete[1] - concrete[0]):
            raise ValueError("uniform=True needs equally spaced knots")
        step = (x[-1] - x[0]) / (n - 1)
        i = jnp.floor((p - x[0]) / step)
        if not exact:
            return jnp.clip(i, 0, n - 2).astype(jnp.int32), p  # clip, then cast
        # A NaN point fails the comparison and takes the last interval, as in the search.
        i = jnp.maximum(jnp.where(i < n - 2, i, n - 2), 0).astype(jnp.int32)
        # Rounding can put the estimate one interval off at a knot.
        i = i + (p >= x[i + 1]).astype(i.dtype) - (p < x[i]).astype(i.dtype)
        return jnp.clip(i, 0, n - 2), p
    # Comparing with every knot is fastest for a few knots; binary search beyond.
    method = "compare_all" if n <= 32 else "scan_unrolled"
    i = jnp.clip(jnp.searchsorted(x, p, side="right", method=method) - 1, 0, n - 2)
    # XLA:CPU fuses the unrolled binary search into every gather that uses the index
    # and repeats it per gathered column; the barrier stops that. The points pass
    # with the index: a barrier on the index alone makes reverse mode through fit
    # and evaluation slower. After the comparison with every knot the barrier gains
    # nothing and costs a few per cent, so it is left out there.
    barrier = barrier and method == "scan_unrolled"
    return jax.lax.optimization_barrier((i, p)) if barrier else (i, p)


def _traced(points, p: jax.Array) -> bool:
    """Whether the index of several points needs the barrier: not for constant
    points, whose search XLA folds at compile time, as it does without it."""
    return isinstance(points, jax.core.Tracer) and p.size > 1


def _locate(spline: CubicSpline, points, uniform: bool = False, barrier: bool = True):
    """Interval index, offset and power coefficients at the (wrapped) points."""
    x, y, s, period, _ = spline
    p = jnp.asarray(points, x.dtype)
    p = jnp.where(period > 0, x[0] + jnp.mod(p - x[0], jnp.where(period > 0, period, 1.0)), p)
    i, p = _interval(x, p, uniform, barrier=barrier and _traced(points, p))
    h = _column(x[i + 1] - x[i], y.ndim - 1 + p.ndim)
    u = _column(p - x[i], y.ndim - 1 + p.ndim)
    y0, y1, s0, s1 = y[i], y[i + 1], s[i], s[i + 1]
    delta = (y1 - y0) / h
    c2 = (3.0 * delta - 2.0 * s0 - s1) / h
    c3 = (s0 + s1 - 2.0 * delta) / (h * h)
    return i, u, (y0, s0, c2, c3)


def cubic_spline_antiderivative(spline: CubicSpline, points: jax.Array) -> jax.Array:
    """Integral of the spline from the first knot ``x[0]`` to each point.

    It vanishes at ``x[0]`` and is negative for points below it. Beyond the
    knots it integrates the end cubics; for a periodic spline it adds the
    integral over one period for each whole period between ``x[0]`` and the
    point. The result has shape ``points.shape + batch``; its derivative in
    the points is the spline value. One evaluation, half the work of
    ``cubic_spline_integrate(spline, x[0], points)``.

    Args:
        spline: spline from :func:`cubic_spline`.
        points: abscissae of any shape, cast to the knot dtype.

    Returns:
        Array of shape ``points.shape + batch`` holding ``int_{x[0]}^{p} s(t) dt``.
    """
    x, period = spline.x, spline.period
    p = jnp.asarray(points, x.dtype)
    _, _, coef = _locate(spline, x[:-1], barrier=False)
    h = _column(jnp.diff(x), spline.y.ndim)
    full = sum(c * h ** (k + 1) / (k + 1) for k, c in enumerate(coef))
    prefix = jnp.concatenate([jnp.zeros_like(full[:1]), jnp.cumsum(full, axis=0)])
    i, u, coef = _locate(spline, p)
    partial = sum(c * u ** (k + 1) / (k + 1) for k, c in enumerate(coef))
    turns = jnp.where(period > 0, jnp.floor((p - x[0]) / jnp.where(period > 0, period, 1.0)), 0)
    return prefix[i] + partial + _column(turns, partial.ndim) * prefix[-1]


def cubic_spline_integrate(spline: CubicSpline, a: jax.Array, b: jax.Array) -> jax.Array:
    """Exact integral of the spline from ``a`` to ``b`` (negative when ``a > b``).

    ``a`` and ``b`` broadcast together; the result has their shape plus the
    batch shape. Limits outside the knots integrate the extrapolated end
    cubics, or whole periods of a periodic spline. A definite integral is
    returned rather than an antiderivative because the latter needs a base
    point; ``a = x[0]`` gives the cumulative integral. The result is the
    difference of two antiderivatives, so an interval much shorter than the
    distance of its ends from ``x[0]`` loses digits to cancellation.

    Args:
        spline: spline from :func:`cubic_spline`.
        a: lower limit(s); broadcasts with ``b``.
        b: upper limit(s); broadcasts with ``a``.

    Returns:
        Array of shape ``broadcast(a, b).shape + batch`` holding ``int_a^b s(t) dt``.
    """
    # Each limit keeps its own shape; the batch axes trail both, so they broadcast.
    return cubic_spline_antiderivative(spline, b) - cubic_spline_antiderivative(spline, a)


def cubic_spline_coefficients(spline: CubicSpline) -> jax.Array:
    """Power coefficients of each interval, in the layout of SciPy's ``PPoly.c``.

    Returns ``c`` of shape ``(4, n - 1, *batch)``: on ``[x[i], x[i+1]]`` the
    spline is ``sum_k c[k, i] (x - x[i]) ** (3 - k)``. For a C2 spline the
    knot second derivatives are solved from the moment equations, closed by
    the spline's own end slopes (the same spline for every end condition),
    and ``c[0]``, ``c[1]``, ``c[2]`` are formed from them: the slope formula
    for ``c[0]``, ``(s0 + s1 - 2 delta) / h^2``, cancels to O(h^2) of its terms
    and carries about five times more rounding. The moment equations take the
    second differences of the data before dividing by the spacings. A spline
    that is only C1 (``spline.smooth`` false) has its coefficients formed
    from the slopes.

    Args:
        spline: spline from :func:`cubic_spline`.

    Returns:
        Array ``c`` of shape ``(4, n - 1, *batch)``, highest power first, with
        ``c[3]`` equal to the knot values ``y[:-1]``.
    """
    return _coefficients(spline, natural=(False, False))


def _coefficients(spline: CubicSpline, natural: tuple[bool, bool]) -> jax.Array:
    """:func:`cubic_spline_coefficients`; ``natural[k]`` sets zero curvature at end ``k``."""
    x, y, s = spline.x, spline.y, spline.slopes
    h = _column(jnp.diff(x), y.ndim)
    d = jnp.diff(y, axis=0) / h
    c1 = jnp.stack(
        [(s[:-1] + s[1:] - 2.0 * d) / h**2, (3.0 * d - 2.0 * s[:-1] - s[1:]) / h, s[:-1]]
    )
    zero = jnp.zeros((1,), x.dtype)
    hl, hr = jnp.concatenate([zero, jnp.diff(x)]), jnp.concatenate([jnp.diff(x), zero])
    # Second differences of the data before dividing: exact on equal spacings, where
    # differencing the secants d would lose the digits that d and d' share.
    dy = jnp.diff(y, axis=0)
    jump = (dy[1:] - dy[:-1] * (h[1:] / h[:-1])) / h[1:]
    rhs = 6.0 * jnp.concatenate([d[:1] - s[:1], jump, s[-1:] - d[-1:]], axis=0)
    if natural[0]:  # exact zeros, not the rounding of 6 (d - s) / h at the end
        hr, rhs = hr.at[0].set(0.0), rhs.at[0].set(0.0)
    if natural[1]:
        hl, rhs = hl.at[-1].set(0.0), rhs.at[-1].set(0.0)
    m = tridiagonal_solve(hl, 2.0 * (hl + hr), hr, rhs)
    c2 = jnp.stack(
        [(m[1:] - m[:-1]) / (6.0 * h), 0.5 * m[:-1], d - h * (2.0 * m[:-1] + m[1:]) / 6.0]
    )
    return jnp.concatenate([jnp.where(spline.smooth, c2, c1), y[None, :-1]])


def piecewise_cubic_evaluate(
    x: jax.Array,
    coefficients: jax.Array,
    points: jax.Array,
    *,
    derivative: int | tuple[int, ...] = 0,
    uniform: bool = False,
    periodic: bool = False,
    extrapolate: bool = True,
) -> jax.Array | tuple[jax.Array, ...]:
    """Evaluate stored interval coefficients, as returned by :func:`cubic_spline_coefficients`.

    Args:
        x: the knots, shape ``(n,)``.
        coefficients: shape ``(4, n - 1, *batch)``, highest power first.
        points: evaluation points of any shape.
        derivative: 0, 1 or 2, or a tuple of them.
        uniform: the caller promises equally spaced knots; the interval is
            then ``floor((p - x[0]) / h)`` instead of a search. Checked when
            ``x`` is concrete; under a trace a non-uniform grid gives wrong
            values. At a knot rounding may select either neighbouring
            interval, which matters only where the second derivative jumps;
            :func:`cubic_spline_evaluate` with ``uniform=True`` corrects the
            floor to the interval of the search.
        periodic: reduce the points into ``[x[0], x[-1])``, period
            ``x[-1] - x[0]``; otherwise the end cubics continue beyond the knots.
        extrapolate: as in :func:`cubic_spline_evaluate`.

    Returns:
        Array (or tuple) of shape ``points.shape + batch``.
    """
    _check_orders(derivative)
    i, u = _index(x, points, uniform, periodic)
    c = coefficients[:, i]
    u = _column(u, c.ndim - 1)
    values = tuple(
        _horner(k, c, u) for k in (derivative if isinstance(derivative, tuple) else (derivative,))
    )
    if not extrapolate:
        values = _within(values, _inside(x, points, periodic))
    return values if isinstance(derivative, tuple) else values[0]


def _index(x: jax.Array, points: jax.Array, uniform: bool, periodic: bool):
    """Interval index and offset of each point, as for :func:`piecewise_cubic_evaluate`."""
    x = jnp.asarray(x)
    p = jnp.asarray(points, x.dtype)
    if periodic:
        p = x[0] + jnp.mod(p - x[0], x[-1] - x[0])
    i, p = _interval(x, p, uniform, exact=False, barrier=_traced(points, p))
    return i, p - x[i]


_FITS = {"monotone": {"monotone": True}} | {rule: {"slopes": rule} for rule in _RULES}


def tensor_spline_coefficients(
    x: jax.Array, y: jax.Array, f: jax.Array, *, bc: tuple = ("not-a-knot", "not-a-knot")
) -> jax.Array:
    """Power coefficients of the tensor-product cubic spline through ``f[i, j]``.

    The spline is fitted along ``x`` (with ``bc[0]``), and its interval
    coefficients are fitted along ``y`` (with ``bc[1]``); by linearity this is
    the tensor-product interpolant, whatever the order. Each entry of ``bc`` is
    an end condition of :func:`cubic_spline`, a pair ``(left, right)`` of them,
    or ``"monotone"`` or a ``slopes`` rule of :func:`cubic_spline`. The C2
    coefficients come from the knot second derivatives, as in
    :func:`cubic_spline_coefficients`: formed from the slopes, the highest
    coefficients carry one more power of ``1/h`` of rounding and the block of
    ``d_x^3 d_y^3`` loses a digit; a natural end has its second derivative set
    to zero exactly, since through the end slopes their rounding is amplified
    by the cross block. A slope rule along ``y`` is applied to the knot values
    and the x-slopes, the corner data of a bicubic Hermite patch. For the
    linear rules ``"secant-mean"`` and ``"bessel"`` this is the tensor product;
    the others are not linear in the data, so the spline is then only C1 in
    ``x`` between the y-knots, and swapping the axes of the data and of ``bc``
    gives a different interpolant. ``"clamped"`` sets the slope at its end to
    zero. A periodic axis ignores the last row (``bc[0]``) or column
    (``bc[1]``) of ``f``.

    Args:
        x, y: strictly increasing knots, shapes ``(nx,)`` and ``(ny,)``.
        f: data, shape ``(nx, ny, *batch)``.
        bc: the fit along ``x`` and along ``y``.

    Returns:
        ``c`` of shape ``(4, nx - 1, 4, ny - 1, *batch)``: on the cell
        ``[x[i], x[i+1]] x [y[j], y[j+1]]`` the spline is
        ``sum_ab c[a, i, b, j] (x - x[i]) ** (3 - a) (y - y[j]) ** (3 - b)``.
    """

    def fit(t, v, kind):
        return cubic_spline(t, v, **_FITS.get(kind, {"bc": kind}))

    along_x = fit(x, f, bc[0])
    if bc[1] in _FITS:  # not linear: fit the knot values and x-slopes along y, then Hermite in x
        knots = jnp.moveaxis(jnp.stack([along_x.y, along_x.slopes], 2), 1, 0)  # (ny, nx, 2, ...)
        c = jnp.moveaxis(
            cubic_spline_coefficients(fit(y, knots, bc[1])), 2, 0
        )  # (nx, 4, ny - 1, 2, ...)
        hermite = CubicSpline(x, c[:, :, :, 0], c[:, :, :, 1], along_x.period, jnp.asarray(False))
        return cubic_spline_coefficients(hermite)
    ends = [("", "") if k in _FITS else _ends(k) for k in bc]  # a slope rule along x
    natural = [(left == "natural", right == "natural") for left, right in ends]
    c = _coefficients(along_x, natural[0])  # (4, nx - 1, ny, *batch)
    c = _coefficients(fit(y, jnp.moveaxis(c, 2, 0), bc[1]), natural[1])
    return jnp.moveaxis(c, (0, 1), (2, 3))


def piecewise_bicubic_evaluate(
    x: jax.Array,
    y: jax.Array,
    coefficients: jax.Array,
    px: jax.Array,
    py: jax.Array,
    *,
    derivative: tuple = (0, 0),
    uniform: tuple[bool, bool] = (False, False),
    periodic: tuple[bool, bool] = (False, False),
    extrapolate: bool = True,
) -> jax.Array | tuple[jax.Array, ...]:
    """Evaluate :func:`tensor_spline_coefficients` or a mixed partial derivative.

    Args:
        x, y: the knots.
        coefficients: shape ``(4, nx - 1, 4, ny - 1, *batch)``.
        px, py: coordinates of the points; they broadcast together, so
            ``px[:, None]`` and ``py[None, :]`` evaluate on a grid.
        derivative: ``(i, j)`` for ``d^(i+j) / dx^i dy^j`` with ``i, j`` in
            0, 1, 2, or a tuple of such pairs, evaluated from one search.
        uniform, periodic: per axis, as in :func:`piecewise_cubic_evaluate`.
        extrapolate: false gives NaN where a point is outside the knots of a
            non-periodic axis, as in :func:`cubic_spline_evaluate`.

    Returns:
        Array (or tuple) of the broadcast shape of the points plus ``batch``.
    """
    pairs = derivative if derivative and isinstance(derivative[0], tuple) else (derivative,)
    if not isinstance(derivative, tuple) or not all(
        isinstance(d, tuple) and len(d) == 2 and all(type(k) is int and 0 <= k <= 2 for k in d)
        for d in pairs
    ):
        raise ValueError("derivative must be a pair of orders 0, 1, 2, or a tuple of pairs")
    i, u = _index(x, px, uniform[0], periodic[0])
    j, v = _index(y, py, uniform[1], periodic[1])
    i, u, j, v = jnp.broadcast_arrays(i, u, j, v)
    batch = coefficients.shape[4:]
    block = coefficients[:, i.ravel(), :, j.ravel()]  # (m, a, b, *batch)
    block = block.reshape(u.size, 4, 4, np.prod(batch, dtype=int))
    along_x = {a: _horner(a, jnp.unstack(block, axis=1), u.reshape(-1, 1, 1)) for a, _ in pairs}
    values = tuple(
        _horner(b, jnp.unstack(along_x[a], axis=1), v.reshape(-1, 1)).reshape(u.shape + batch)
        for a, b in pairs
    )
    if not extrapolate:
        inside = _inside(x, px, periodic[0]) & _inside(y, py, periodic[1])
        values = _within(values, inside)
    return values if isinstance(derivative[0], tuple) else values[0]
