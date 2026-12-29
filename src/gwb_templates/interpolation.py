"""
JAX interpolation helpers.

* :class:`LinearInterpolator` — multilinear interpolation on an N-dimensional grid.
* :class:`CubicInterpolator` — C1 cubic interpolation on an N-dimensional grid.
* :func:`log_log_interpolate` / :func:`make_log_log_interpolator` — interpolation of
  an expensive function of frequency in log-log space.

None of them extrapolates: outside the range of the grid, both the interpolated value
and its derivatives are NaN. Points on the edges are inside.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from itertools import product
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax.core import Tracer
from jax.typing import ArrayLike


class _Axis:
    """
    A strictly increasing grid axis.

    Cells are located by direct indexing when the axis is uniformly spaced, which is
    much cheaper than the binary search needed otherwise.
    """

    def __init__(self, nodes: ArrayLike) -> None:
        self.nodes: jax.Array = jnp.asarray(nodes)
        if self.nodes.ndim != 1 or self.nodes.size < 2:
            raise ValueError("A grid axis must be 1D with at least two nodes.")
        self.uniform: bool = False
        # Nodes computed inside a JAX transformation have no values to inspect.
        if not isinstance(self.nodes, Tracer):
            steps = np.diff(np.asarray(self.nodes))
            if not np.all(steps > 0):
                raise ValueError("A grid axis must be strictly increasing.")
            self.uniform = bool(np.allclose(steps, steps.mean(), rtol=1e-6, atol=0.0))

    def locate(self, x: ArrayLike) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Return the cell index, the position within it in [0, 1], and its width."""
        x = jnp.asarray(x)
        nodes = self.nodes
        last = nodes.size - 2
        if self.uniform:
            guess = (x - nodes[0]) / (nodes[-1] - nodes[0]) * (last + 1)
            cell = jnp.clip(jnp.clip(guess, 0, last).astype(int), 0, last)
            # Round-off can put a point next to a node in the neighbouring cell.
            cell = cell + (x >= nodes[cell + 1]).astype(int) - (x < nodes[cell])
            cell = jnp.clip(cell, 0, last)
        else:
            cell = jnp.clip(jnp.searchsorted(nodes, x, side="right") - 1, 0, last)
        left = nodes[cell]
        width = nodes[cell + 1] - left
        # A factor, rather than a ``where`` on the result, so that derivatives are NaN
        # too instead of 0.
        inside = jnp.where((x >= nodes[0]) & (x <= nodes[-1]), 1.0, jnp.nan)
        return cell, inside * (x - left) / width, width


class _GridInterpolator:
    """
    Values on an N-dimensional rectilinear grid.

    Args:
        axes: One strictly increasing 1D array per dimension.
        values: Grid values, of shape ``(len(axes[0]), len(axes[1]), ...)``.
    """

    def __init__(self, axes: Sequence[ArrayLike], values: ArrayLike) -> None:
        self.axes: tuple[_Axis, ...] = tuple(_Axis(nodes) for nodes in axes)
        self.values: jax.Array = jnp.asarray(values)
        shape = tuple(axis.nodes.size for axis in self.axes)
        if self.values.shape != shape:
            raise ValueError(f"values has shape {self.values.shape}, expected {shape}.")

    def _check_points(self, points: tuple[ArrayLike, ...]) -> None:
        if len(points) != len(self.axes):
            raise TypeError(f"Expected {len(self.axes)} coordinates.")


class LinearInterpolator(_GridInterpolator):
    """
    Multilinear interpolation on an N-dimensional rectilinear grid.

    Args:
        axes: One strictly increasing 1D array per dimension.
        values: Grid values, of shape ``(len(axes[0]), len(axes[1]), ...)``.
    """

    def __call__(self, *points: ArrayLike) -> jax.Array:
        """Interpolate at ``points`` (one per dimension, broadcast together)."""
        self._check_points(points)
        located = [axis.locate(x) for axis, x in zip(self.axes, points)]
        result: Any = 0.0
        for corner in product((0, 1), repeat=len(located)):
            weight: Any = 1.0
            for upper, (_, t, _) in zip(corner, located):
                weight = weight * (t if upper else 1.0 - t)
            index = tuple(cell + b for b, (cell, _, _) in zip(corner, located))
            result = result + weight * self.values[index]
        return result


class CubicInterpolator(_GridInterpolator):
    """
    C1 piecewise-cubic (Hermite) interpolation on an N-dimensional rectilinear grid.

    In one dimension, the slope at each node is the mean of the slopes of the two
    adjacent segments (one-sided at the ends), so the result depends on the 4 nodes
    around a point. In N dimensions this rule is applied along each axis in turn, which
    involves ``4**N`` nodes (against ``2**N`` for :class:`LinearInterpolator`).

    Args:
        axes: One strictly increasing 1D array per dimension.
        values: Grid values, of shape ``(len(axes[0]), len(axes[1]), ...)``.
    """

    @staticmethod
    def _stencil(axis: _Axis, x: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Indices and weights of the 4 nodes around ``x``, on a new last dimension."""
        nodes = axis.nodes
        n = nodes.size
        cell, t, width = axis.locate(x)
        index = jnp.clip(cell[..., None] + jnp.arange(-1, 3), 0, n - 1)

        # Hermite basis: values at the two nodes of the cell, and their slopes.
        value1 = t**2 * (3.0 - 2.0 * t)
        slope0 = t * (1.0 - t) ** 2 * width
        slope1 = t**2 * (t - 1.0) * width
        # Weights of the slopes of the previous, current, and next segments. The first
        # and last cells miss a neighbour: use the slope of the cell itself.
        has_previous, has_next = cell > 0, cell < n - 2
        previous = jnp.where(has_previous, 0.5, 0.0) * slope0
        following = jnp.where(has_next, 0.5, 0.0) * slope1
        current = slope0 + slope1 - previous - following
        # Segment slopes in terms of the node values.
        previous = previous / jnp.where(
            has_previous, nodes[cell] - nodes[index[..., 0]], 1.0
        )
        current = current / width
        following = following / jnp.where(
            has_next, nodes[index[..., 3]] - nodes[cell + 1], 1.0
        )
        weights = (
            -previous,
            1.0 - value1 + previous - current,
            value1 + current - following,
            following,
        )
        return index, jnp.stack(weights, axis=-1)

    def __call__(self, *points: ArrayLike) -> jax.Array:
        """Interpolate at ``points`` (one per dimension, broadcast together)."""
        self._check_points(points)
        ndim = len(points)
        coordinates = jnp.broadcast_arrays(*(jnp.asarray(x) for x in points))
        shape = coordinates[0].shape
        stencils = [self._stencil(a, x) for a, x in zip(self.axes, coordinates)]
        # Block of 4**N values around each point, contracted one axis at a time.
        result = self.values[
            tuple(
                index.reshape(shape + (1,) * i + (4,) + (1,) * (ndim - 1 - i))
                for i, (index, _) in enumerate(stencils)
            )
        ]
        for i in reversed(range(ndim)):
            weights = stencils[i][1].reshape(shape + (1,) * i + (4,))
            result = jnp.sum(result * weights, axis=-1)
        return result


def _log_log_nodes(freq: jax.Array, n_points: int) -> tuple[jax.Array, jax.Array]:
    """
    Log-spaced nodes spanning [freq[0], freq[-1]], and their logarithms.

    The end points of the log grid are set from ``freq`` itself: round-off in
    ``geomspace`` could otherwise leave ``freq``'s own edges just outside the grid,
    where the interpolators return NaN.
    """
    xx = jnp.geomspace(freq[0], freq[-1], n_points)
    log_xx = jnp.log(xx)
    log_xx = log_xx.at[0].set(jnp.log(freq[0])).at[-1].set(jnp.log(freq[-1]))
    return xx, log_xx


def make_log_log_interpolator(
    freq: jax.Array,
    compute_fn: Callable[..., jax.Array],
    *args: Any,
    n_points: int = 100,
    method: str = "linear",
) -> Callable[[jax.Array], jax.Array]:
    """
    Pre-compute a log-log interpolator for ``compute_fn`` over [freq_min, freq_max].

    Evaluates ``compute_fn`` once on a coarse log-spaced grid, builds a
    :class:`LinearInterpolator` or :class:`CubicInterpolator` on ``log(freq)`` vs
    ``log(y)``, and returns a callable that maps any target frequency array to
    interpolated values via ``exp(interp(log(freq)))``. Use at module level to avoid
    repeating the expensive ``compute_fn`` evaluation on every template call.

    Args:
        freq: Target frequency array.
        compute_fn: Callable ``(freq_array, *args) -> jnp.ndarray``.
        *args: Extra positional arguments forwarded to ``compute_fn``.
        n_points: Number of coarse-grid evaluation points (default 100).
        method: ``"linear"`` (default) or ``"cubic"``.

    Returns:
        JAX-differentiable callable that accepts a frequency array and returns
        ``exp(interp(log(freq)))``, or NaN outside [freq_min, freq_max].
    """
    xx, log_xx = _log_log_nodes(freq, n_points)
    yy = compute_fn(xx, *args)
    zero_mask = yy <= 0
    safe_yy = jnp.where(zero_mask, 1.0, yy)
    _log_interp: Callable[[jax.Array], jax.Array]
    if method == "linear":
        _log_interp = LinearInterpolator((log_xx,), jnp.log(safe_yy))
    elif method == "cubic":
        _log_interp = CubicInterpolator((log_xx,), jnp.log(safe_yy))
    else:
        raise ValueError(f"Unknown interpolation method {method!r}.")
    _zero_float = zero_mask * 1.0

    def _interpolator(freq: jax.Array) -> jax.Array:
        log_f = jnp.log(freq)
        out_zero = (
            jnp.interp(log_f, log_xx, _zero_float, left=jnp.nan, right=jnp.nan) > 0.5
        )
        return jnp.where(out_zero, 0.0, jnp.exp(_log_interp(log_f)))

    return _interpolator


def log_log_interpolate(
    freq: jax.Array,
    compute_fn: Callable[..., jax.Array],
    *args: Any,
    n_points: int = 100,
) -> jax.Array:
    """
    Evaluate compute_fn on a coarse log-spaced grid and interpolate in log-log space.

    Builds n_points frequencies spanning [freq[0], freq[-1]], evaluates
    compute_fn(grid, *args), then interpolates log(y) vs log(freq) and returns
    exp(interp(log(freq))).

    Args:
        freq: Target frequency array.
        compute_fn: Callable(freq_array, *args) -> jnp.ndarray.
        *args: Extra positional arguments forwarded to compute_fn.
        n_points: Number of coarse-grid evaluation points (default 100).

    Returns:
        Array of the same shape as freq. Entries outside [freq[0], freq[-1]]
        (possible only if ``freq`` is not sorted) are NaN.
    """
    xx, log_xx = _log_log_nodes(freq, n_points)
    yy = compute_fn(xx, *args)
    zero_mask = yy <= 0
    safe_yy = jnp.where(zero_mask, 1.0, yy)
    log_f = jnp.log(freq)
    log_result = jnp.interp(
        log_f, log_xx, jnp.log(safe_yy), left=jnp.nan, right=jnp.nan
    )
    out_zero = (
        jnp.interp(log_f, log_xx, zero_mask * 1.0, left=jnp.nan, right=jnp.nan) > 0.5
    )
    return jnp.where(out_zero, 0.0, jnp.exp(log_result))
