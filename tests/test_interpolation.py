"""Interpolators: accuracy, gradients, and NaN outside the grid (only there)."""

import unittest
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from scipy.interpolate import CubicHermiteSpline, RegularGridInterpolator

from gwb_templates.interpolation import (
    CubicInterpolator,
    LinearInterpolator,
    log_log_interpolate,
    make_log_log_interpolator,
)
from gwb_templates.template import get_template_from_registry

F_OK = 1e-3

# name -> (valid parameters, grid range of each interpolated parameter by index,
#          frequency range or None if frequency is not interpolated)
CASES = {
    "CosmicStringModelII": ((-12.03,), {0: (-22.0, -8.0)}, (1e-5, 1e3)),
    "CosmicStringModelIII": ((-12.03,), {0: (-22.0, -8.0)}, (1e-5, 1e3)),
    "AbelianHiggsModelII": ((-12.03, -0.5), {0: (-22.0, -8.0)}, (1e-5, 1e3)),
    "CosmicStringModelIIDof": (
        (-10.03, 0.2, 30.0),
        {
            0: (-10.1, -9.9),
            1: (np.log10(5e-3), np.log10(50.0)),
            2: (0.0, 120.0),
        },
        (1e-5, 1.0),
    ),
    "ResonantFeature": ((0.3, 10.0, 0.5), {1: (1e-3, 100.0)}, None),
    "ResonantFeatureLog": ((-0.5, 1.0, 0.5), {1: (-3.0, 2.0)}, None),
    "FlatResonant": ((-10.0, 0.3, 10.0, 0.5), {2: (1e-3, 100.0)}, None),
    "FlatResonantLog": ((-10.0, -0.5, 1.0, 0.5), {2: (-3.0, 2.0)}, None),
}


UNIFORM = np.linspace(-2.0, 1.0, 31)
NON_UNIFORM = np.array([0.0, 0.3, 1.0, 1.1, 2.5, 4.0])


class TestInterpolators(unittest.TestCase):
    """Compare with SciPy at random points and on every node, edges included."""

    def setUp(self):
        self.rng = np.random.default_rng(0)

    def _points(self, axis):
        return np.concatenate([axis, self.rng.uniform(axis[0], axis[-1], 200)])

    def test_linear(self):
        for axes in (
            (UNIFORM,),
            (UNIFORM, NON_UNIFORM),
            (NON_UNIFORM, UNIFORM[:4], NON_UNIFORM, UNIFORM),
        ):
            values = self.rng.normal(size=[len(a) for a in axes])
            points = [self.rng.permutation(self._points(a))[:200] for a in axes]
            with self.subTest(ndim=len(axes)):
                out = LinearInterpolator(axes, values)(*points)
                expected = RegularGridInterpolator(axes, values)(np.stack(points, -1))
                np.testing.assert_allclose(out, expected, atol=1e-12)

    def test_linear_gradient_is_the_cell_slope(self):
        for axis in (UNIFORM, NON_UNIFORM):
            values = self.rng.normal(size=len(axis))
            slopes = np.diff(values) / np.diff(axis)
            grad = jax.vmap(jax.grad(LinearInterpolator((axis,), values)))
            np.testing.assert_allclose(
                grad(jnp.array(0.5 * (axis[1:] + axis[:-1]))), slopes, rtol=1e-10
            )
            # On a node: slope of the cell to the right (to the left at the end).
            np.testing.assert_allclose(
                grad(jnp.array(axis)), np.append(slopes, slopes[-1]), rtol=1e-10
            )

    def test_cubic(self):
        for axis in (UNIFORM, NON_UNIFORM):
            values = self.rng.normal(size=len(axis))
            interp = CubicInterpolator((axis,), values)
            secants = np.diff(values) / np.diff(axis)
            slopes = np.r_[secants[0], (secants[1:] + secants[:-1]) / 2, secants[-1]]
            expected = CubicHermiteSpline(axis, values, slopes)
            x = jnp.array(self._points(axis))
            np.testing.assert_allclose(interp(x), expected(x), atol=1e-12)
            np.testing.assert_allclose(
                jax.vmap(jax.grad(interp))(x), expected(x, 1), atol=1e-10
            )

    def test_nan_outside(self):
        for axis in (UNIFORM, NON_UNIFORM):
            x = jnp.array([axis[0] - 1e-6, axis[-1] + 1e-6, -jnp.inf, jnp.inf, jnp.nan])
            for interp in (
                LinearInterpolator((axis,), axis**2),
                CubicInterpolator((axis,), axis**2),
            ):
                self.assertTrue(jnp.isnan(interp(x)).all())
                self.assertTrue(jnp.isnan(jax.vmap(jax.grad(interp))(x)).all())

    def test_invalid_grids(self):
        with self.assertRaises(ValueError):
            CubicInterpolator((UNIFORM[::-1],), UNIFORM)
        with self.assertRaises(ValueError):
            LinearInterpolator((UNIFORM, UNIFORM), UNIFORM)


class TestAgainstTrueFunctions(unittest.TestCase):
    """
    Interpolation error on known functions, compared with its theoretical bound.

    Both interpolators are tested in 1 to 4 dimensions. Templates use linear ones in 2
    (Models II, III) and 4 (Model II DOF), and cubic ones in 1 (resonant features).
    """

    # f(x) = sin(sum_i c_i x_i): every derivative is bounded by a product of c_i.
    COEFFICIENTS = np.array([1.3, 0.7, 1.0, 0.4])
    N_POINTS = 5000

    def setUp(self):
        self.rng = np.random.default_rng(1)

    def _axis(self, n, uniform):
        steps = np.ones(n - 1) if uniform else self.rng.uniform(0.5, 1.5, n - 1)
        nodes = np.append(0.0, np.cumsum(steps))
        return 3.0 * nodes / nodes[-1]

    def _points(self, axes):
        return [self.rng.uniform(a[0], a[-1], self.N_POINTS) for a in axes]

    def _linear_errors(self, axes):
        """Max errors of the value and of each partial derivative, and bounds."""
        c = self.COEFFICIENTS[: len(axes)]
        phase = sum(
            ci * x for ci, x in zip(c, np.meshgrid(*axes, indexing="ij", sparse=True))
        )
        interp = LinearInterpolator(axes, np.sin(phase))
        points = self._points(axes)
        true_phase = c @ np.array(points)
        value_error = np.max(np.abs(interp(*points) - np.sin(true_phase)))

        # |error| <= sum_i h_i^2 / 8 max|d_i^2 f|
        h = np.array([np.diff(a).max() for a in axes])
        terms = (c * h) ** 2 / 8.0

        argnums = tuple(range(len(axes)))
        grads = np.array(jax.vmap(jax.grad(interp, argnums))(*map(jnp.array, points)))
        grad_errors = np.max(np.abs(grads - c[:, None] * np.cos(true_phase)), axis=1)
        # Secant slope along i, interpolated linearly along the other axes.
        grad_bounds = c**2 * h / 2.0 + c * (terms.sum() - terms)
        return value_error, terms.sum(), grad_errors, grad_bounds

    def test_linear(self):
        for ndim, n in ((1, 200), (2, 100), (3, 40), (4, 36)):
            for uniform in (True, False):
                axes = [self._axis(n + i, uniform) for i in range(ndim)]
                with self.subTest(ndim=ndim, uniform=uniform):
                    error, bound, grad_errors, grad_bounds = self._linear_errors(axes)
                    self.assertLess(error, 1e-2)
                    self.assertLessEqual(error, bound)
                    # The bound is nearly reached, so the check above is not vacuous.
                    self.assertGreater(error, 0.3 * bound)
                    self.assertTrue(np.all(grad_errors <= grad_bounds))

    def test_linear_is_second_order(self):
        """Halving the grid spacing divides the error by 4."""
        for ndim, n in ((1, 50), (2, 50), (3, 20), (4, 10)):
            with self.subTest(ndim=ndim):
                coarse, fine = (
                    self._linear_errors([self._axis(k * n + 1, True)] * ndim)[0]
                    for k in (1, 2)
                )
                self.assertAlmostEqual(np.log2(coarse / fine), 2.0, delta=0.2)

    def test_linear_is_exact_for_multilinear_functions(self):
        """Including the cross terms, e.g. x * y."""
        for ndim in (1, 2, 3, 4):
            axes = [self._axis(5 + i, uniform=i % 2 == 0) for i in range(ndim)]
            values = np.ones([a.size for a in axes])
            for i, x in enumerate(np.meshgrid(*axes, indexing="ij")):
                values = values * (i + 1.0 - 0.5 * x)
            points = self._points(axes)
            expected = np.prod(
                [i + 1.0 - 0.5 * x for i, x in enumerate(points)], axis=0
            )
            with self.subTest(ndim=ndim):
                out = LinearInterpolator(axes, values)(*points)
                np.testing.assert_allclose(out, expected, atol=1e-12)

    def _cubic_errors(self, axes):
        """Same as ``_linear_errors``, away from the end cells."""
        c = self.COEFFICIENTS[: len(axes)]
        phase = sum(
            ci * x for ci, x in zip(c, np.meshgrid(*axes, indexing="ij", sparse=True))
        )
        interp = CubicInterpolator(axes, np.sin(phase))
        points = self._points([a[1:-1] for a in axes])
        true_phase = c @ np.array(points)
        value_error = np.max(np.abs(interp(*points) - np.sin(true_phase)))
        argnums = tuple(range(len(axes)))
        grads = np.array(jax.vmap(jax.grad(interp, argnums))(*map(jnp.array, points)))
        grad_errors = np.max(np.abs(grads - c[:, None] * np.cos(true_phase)), axis=1)

        steps = [np.diff(a) for a in axes]
        h = np.array([d.max() for d in steps])
        # Along one axis: error of the node slopes (mean of the adjacent secants), plus
        # that of Hermite interpolation with exact slopes.
        jumps = np.array([np.abs(np.diff(d)).max() for d in steps])
        slopes = c**2 * jumps / 4.0 + c**3 * h**2 / 6.0
        terms = slopes * h / 4.0 + (c * h) ** 4 / 384.0
        # Interpolating along the other axes amplifies it by at most sum |weights|.
        ratios = [max((d[1:] / d[:-1]).max(), (d[:-1] / d[1:]).max()) for d in steps]
        gain = np.prod(1.0 + np.array(ratios) / 4.0)
        grad_bounds = gain * (slopes + c**4 * h**3 / 24.0 + c * (terms.sum() - terms))
        return value_error, gain * terms.sum(), grad_errors, grad_bounds

    def test_cubic(self):
        for ndim, n in ((1, 200), (2, 100), (3, 40), (4, 25)):
            for uniform in (True, False):
                axes = [self._axis(n + i, uniform) for i in range(ndim)]
                with self.subTest(ndim=ndim, uniform=uniform):
                    error, bound, grad_errors, grad_bounds = self._cubic_errors(axes)
                    self.assertLess(error, 5e-3)
                    self.assertLessEqual(error, bound)
                    self.assertTrue(np.all(grad_errors <= grad_bounds))

    def test_cubic_end_cells(self):
        """There the node slope is one-sided, hence less accurate."""
        for uniform in (True, False):
            axis = self._axis(200, uniform)
            interp = CubicInterpolator((axis,), np.sin(axis))
            for lo, hi in (axis[:2], axis[-2:]):
                x = np.linspace(lo, hi, 50)
                error = np.max(np.abs(interp(x) - np.sin(x)))
                self.assertLess(error, np.diff(axis).max() ** 2 / 8.0)

    def test_cubic_is_third_order(self):
        """Halving the spacing divides the value error by 8, the gradient's by 4."""
        for ndim, n in ((1, 50), (2, 50), (3, 30), (4, 18)):
            coarse, fine = (
                self._cubic_errors([self._axis(k * n + 1, True)] * ndim) for k in (1, 2)
            )
            with self.subTest(ndim=ndim):
                self.assertAlmostEqual(np.log2(coarse[0] / fine[0]), 3.0, delta=0.25)
                order = np.log2(coarse[2].max() / fine[2].max())
                self.assertAlmostEqual(order, 2.0, delta=0.25)

    def test_cubic_is_exact_for_quadratics(self):
        """Products of quadratics (all cross terms), on a uniform grid."""
        for ndim in (1, 2, 3, 4):
            axes = [self._axis(7 + i, uniform=True) for i in range(ndim)]

            def function(coordinates):
                return np.prod(
                    [i + 1.0 - x + 0.4 * x**2 for i, x in enumerate(coordinates)],
                    axis=0,
                )

            values = function(np.meshgrid(*axes, indexing="ij"))
            points = self._points([a[1:-1] for a in axes])
            with self.subTest(ndim=ndim):
                out = CubicInterpolator(axes, values)(*points)
                np.testing.assert_allclose(out, function(points), rtol=1e-11)

    def test_cubic_reproduces_nodes(self):
        """Including those on the edges of a non-uniform grid."""
        for ndim in (1, 2, 3, 4):
            axes = [self._axis(4 + i, uniform=False) for i in range(ndim)]
            values = self.rng.normal(size=[a.size for a in axes])
            with self.subTest(ndim=ndim):
                out = CubicInterpolator(axes, values)(
                    *np.meshgrid(*axes, indexing="ij")
                )
                np.testing.assert_allclose(out, values, atol=1e-12)

    def test_cubic_nan_outside_any_axis(self):
        axes = [self._axis(5, uniform=True)] * 4
        interp = CubicInterpolator(axes, np.ones([5] * 4))
        for i in range(4):
            point = [1.0] * 4
            self.assertAlmostEqual(float(interp(*point)), 1.0, places=12)
            point[i] = 3.1
            self.assertTrue(jnp.isnan(interp(*point)))
            self.assertTrue(
                jnp.isnan(jnp.array(jax.grad(interp, (0, 1, 2, 3))(*point))).all()
            )

    def test_log_log(self):
        """Smooth broken power law, for which |d^2 log(y) / d log(f)^2| <= 2."""

        def spectrum(f):
            x = f / 1e-2
            return 1e-10 * x**3 / (1.0 + x**2) ** 2

        freq = jnp.geomspace(1e-5, 1.0, 3000)
        true = spectrum(freq)
        for n_points in (100, 400):
            h = np.log(1e5) / (n_points - 1)
            linear_bound = np.expm1(2.0 * h**2 / 8.0)
            results = {
                "function": log_log_interpolate(freq, spectrum, n_points=n_points),
                "linear": make_log_log_interpolator(freq, spectrum, n_points=n_points)(
                    freq
                ),
                "cubic": make_log_log_interpolator(
                    freq, spectrum, n_points=n_points, method="cubic"
                )(freq),
            }
            errors = {
                k: float(jnp.max(jnp.abs(v / true - 1))) for k, v in results.items()
            }
            with self.subTest(n_points=n_points):
                for name in ("function", "linear"):
                    self.assertLessEqual(errors[name], linear_bound)
                    self.assertGreater(errors[name], 0.3 * linear_bound)
                self.assertLess(errors["cubic"], 0.3 * errors["linear"])


class TestTemplatesOutsideGrid(unittest.TestCase):
    def test_parameters(self):
        freq = jnp.array([F_OK])
        for name, (pars, ranges, _) in CASES.items():
            model: Any = get_template_from_registry(name)
            omega = jax.jit(model._omega_from_parameter_vector)
            grad = jax.jit(model.grad_theta_omega_gw_h2)
            for i, (lo, hi) in ranges.items():
                margin = 1e-3 * (hi - lo)
                for value, inside in (
                    (lo + margin, True),
                    (hi - margin, True),
                    (lo - margin, False),
                    (hi + margin, False),
                ):
                    theta = jnp.array(pars).at[i].set(value)
                    check = jnp.isfinite if inside else jnp.isnan
                    with self.subTest(name=name, index=i, value=value):
                        self.assertTrue(check(omega(freq, theta)).all())
                        self.assertTrue(
                            check(model._omega_from_parameter_vector(freq, theta)).all()
                        )
                        # Not every component depends on the interpolated value.
                        self.assertTrue(check(grad(freq, theta)[..., i]).all())

    def test_frequency(self):
        for name, (pars, _, freq_range) in CASES.items():
            if freq_range is None:
                continue
            lo, hi = freq_range
            freq = jnp.array([0.0, 0.99 * lo, lo, F_OK, hi, 1.01 * hi])
            expected = np.array([True, True, False, False, False, True])
            model: Any = get_template_from_registry(name)
            theta = jnp.array(pars)
            with self.subTest(name=name):
                out = model._omega_from_parameter_vector(freq, theta)
                np.testing.assert_array_equal(jnp.isnan(out), expected)
                grad = model.grad_theta_omega_gw_h2(freq, theta)
                np.testing.assert_array_equal(
                    jnp.isnan(grad), np.tile(expected[:, None], theta.size)
                )


class TestLogLogInterpolation(unittest.TestCase):
    @staticmethod
    def _spectrum(freq):
        return freq**2

    @staticmethod
    def _zero(freq):
        return 0.0 * freq

    def test_edges_are_inside(self):
        """Round-off must not push the end points of ``freq`` off the grid."""
        rng = np.random.default_rng(0)
        for lo, hi in np.sort(rng.uniform(-6, 3, (30, 2)), axis=1):
            freq = jnp.array([10.0**lo, 10.0**hi])
            expected = self._spectrum(freq)
            for out in (
                log_log_interpolate(freq, self._spectrum),
                make_log_log_interpolator(freq, self._spectrum)(freq),
                make_log_log_interpolator(freq, self._spectrum, method="cubic")(freq),
            ):
                np.testing.assert_allclose(out, expected, rtol=1e-10)

    def test_nan_outside(self):
        outside = jnp.array([1e-5, 1e1])
        # A spectrum vanishing at the edges must not turn into 0 outside.
        for fn in (self._spectrum, self._zero):
            interp = make_log_log_interpolator(jnp.array([1e-4, 1.0]), fn)
            self.assertTrue(jnp.isnan(interp(outside)).all())
            # Unsorted input: the grid only spans [freq[0], freq[-1]].
            out = log_log_interpolate(jnp.array([1e-4, 1e-5, 1e1, 1.0]), fn)
            np.testing.assert_array_equal(jnp.isnan(out), [False, True, True, False])


if __name__ == "__main__":
    unittest.main(verbosity=2)
