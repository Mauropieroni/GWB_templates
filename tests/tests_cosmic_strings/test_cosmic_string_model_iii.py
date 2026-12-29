import unittest
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from gwb_templates import constants as c
from gwb_templates.utils import gradient_autodiff
from gwb_templates.template import get_template_from_registry

N_FREQ = 50
fvec = jnp.geomspace(c.f_min, c.f_max, N_FREQ)

model: Any = get_template_from_registry("CosmicStringModelIII")
# log_Gmu (must be within grid range -22 .. -8)
PARS = jnp.array([-12.0])


class TestCosmicStringModelIII(unittest.TestCase):
    """
    The template uses JAX bilinear interpolation so it is fully differentiable.
    Gradient tests compare against jax.jacfwd and finite differences.
    """

    def test_shape(self):
        out = model.omega_gw_h2(fvec, *PARS)
        self.assertEqual(out.shape, (N_FREQ,))

    def test_nonnegative(self):
        out = model.omega_gw_h2(fvec, *PARS)
        self.assertTrue(jnp.all(out >= 0.0).item())

    def test_finite(self):
        out = model.omega_gw_h2(fvec, *PARS)
        self.assertTrue(jnp.all(jnp.isfinite(out)).item())

    def test_returns_jax_array(self):
        out = model.omega_gw_h2(fvec, *PARS)
        self.assertIsInstance(out, jax.Array)

    def test_gradient_shape(self):
        grad = model.grad_theta_omega_gw_h2(fvec, PARS)
        self.assertEqual(grad.shape, (N_FREQ, len(PARS)))

    def test_gradient_vs_jacfwd(self):
        grad = model.grad_theta_omega_gw_h2(fvec, PARS)

        grad_fwd = gradient_autodiff(
            model._omega_from_parameter_vector,
            fvec,
            PARS,
        )

        self.assertAlmostEqual(jnp.sum(jnp.abs(grad - grad_fwd)).item(), 0.0, places=15)

    def test_gradient_vs_finite_difference(self):
        """Within a grid cell, and on a grid node (forward derivative)."""
        step = 1e-4
        for log_gmu, lower in ((-12.03, -step), (-12.0, 0.0)):
            grad = model.grad_theta_omega_gw_h2(fvec, jnp.array([log_gmu]))[:, 0]
            log_diff = jnp.log(model.omega_gw_h2(fvec, log_gmu + step)) - jnp.log(
                model.omega_gw_h2(fvec, log_gmu + lower)
            )
            expected = log_diff / (step - lower) * model.omega_gw_h2(fvec, log_gmu)
            np.testing.assert_allclose(grad, expected, rtol=1e-6)

    def test_larger_gmu_gives_larger_spectrum(self):
        """Increasing G*mu should increase the signal amplitude."""
        pars_small = jnp.array([-14.0])
        pars_large = jnp.array([-11.0])
        out_small = model.omega_gw_h2(fvec, *pars_small)
        out_large = model.omega_gw_h2(fvec, *pars_large)
        mid = N_FREQ // 2
        self.assertGreater(float(out_large[mid]), float(out_small[mid]))

    def test_grid_range(self):
        prior = model.prior_by_param["log_Gmu"]
        self.assertAlmostEqual(prior["min"], -22.0)
        self.assertAlmostEqual(prior["max"], -8.0)
        self.assertAlmostEqual(float(model.freq_axis[0]), -5.0)
        self.assertAlmostEqual(float(model.freq_axis[-1]), 3.0)

    def test_reproduces_grid_nodes(self):
        """Nodes over the whole grid, including its edges, are recovered."""
        freq = 10.0**model.freq_axis
        for i in (0, 20, 70, 130, 140):
            out = model.omega_gw_h2(freq, model.gmu_axis[i])
            np.testing.assert_allclose(jnp.log10(out), model.log10_omega[i], rtol=1e-10)


if __name__ == "__main__":
    unittest.main(verbosity=2)
