import unittest

import jax
import jax.numpy as jnp

from gwb_templates import constants as c
from gwb_templates.template import get_template_from_registry
from gwb_templates.utils import gradient_autodiff

N_FREQ = 100
fvec = jnp.geomspace(c.f_min, c.f_max, N_FREQ)

model = get_template_from_registry("PBHDoublePeakNonGaussianSIGW")
# M_PBH [g], Omega_f, tau_NL
PARS = jnp.array([1.0e4, 1.0e-10, 1.0e-3])


class TestPBHDoublePeakNonGaussian(unittest.TestCase):
    """
    There's no hand-written analytical gradient here (the formula is a chain
    of power laws over 3 scalar parameters, where a manual derivation offers
    no advantage over autodiff), so grad_theta_omega_gw_h2 falls back to
    autodiff; the gradient test just checks it's finite and matches an
    independent jax.jacfwd call.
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

    def test_total_is_sum_of_components(self):
        total = model.omega_gw_h2(fvec, *PARS)
        non_gaussian = model.omega_gw_h2_non_gaussian(fvec, *PARS)
        gaussian = model.omega_gw_h2_gaussian(fvec, *PARS)
        self.assertTrue(jnp.array_equal(total, non_gaussian + gaussian))

    def test_gradient_shape(self):
        grad = model.grad_theta_omega_gw_h2(fvec, PARS)
        self.assertEqual(grad.shape, (N_FREQ, len(PARS)))

    def test_gradient_vs_jacfwd(self):
        grad = model.grad_theta_omega_gw_h2(fvec, PARS)
        grad_fwd = gradient_autodiff(model._omega_from_parameter_vector, fvec, PARS)
        self.assertAlmostEqual(jnp.sum(jnp.abs(grad - grad_fwd)).item(), 0.0, places=15)

    def test_bibtex_present(self):
        bib = model.get_bibtex()
        self.assertIn("2403.00660", bib)
        self.assertIn("2409.11333", bib)


if __name__ == "__main__":
    unittest.main(verbosity=2)
