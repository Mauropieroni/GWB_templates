r"""
Doubly-peaked GW spectrum from PBH isocurvature perturbations with local-type
primordial non-Gaussianity.

Primordial black holes (PBHs) forming from an isocurvature perturbation with
a local non-Gaussianity parameter ``tau_NL`` source an induced GW spectrum
with two peaks: a non-Gaussian-induced peak, sourced by the non-Gaussian tail
of the PBH number-density fluctuations, which dominates at low frequency and
scales as :math:`\tau_{\rm NL}^2`; and a Gaussian-induced peak, from the
ordinary (Gaussian) isocurvature power spectrum, which dominates close to the
UV cutoff frequency :math:`f_{\rm UV}` set by the PBH formation horizon mass.

Reference: T. Papanikolaou et al., Phys. Lett. B 857, 138997 (2024),
arXiv:2403.00660 [Papanikolaou:2024kjb]; X.-C. He et al., JCAP 12, 039
(2024), arXiv:2409.11333 [He:2024luf].
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, ClassVar

import jax
import jax.numpy as jnp

from gwb_templates.scalar_induced_templates.base import ScalarInducedTemplate

# Non-reduced / reduced Planck mass in GeV, and the gram -> GeV conversion
# factor. Only used by the (currently unused, see module history) PBH
# evaporation and clustering frequency scales ``_f_evap`` / ``_f_c``.
_M_PL_GEV: float = 1.22e19
_M_PL_REDUCED_GEV: jax.Array = _M_PL_GEV / jnp.sqrt(8.0 * jnp.pi)
_GEV_PER_GRAM: float = 5.6e23


class PBHDoublePeakNonGaussianSIGW(ScalarInducedTemplate):
    r"""
    Doubly-peaked SIGW spectrum from PBH isocurvature with local
    non-Gaussianity (3 parameters).

    Free parameters
    ---------------
    M_PBH
        PBH mass at formation, in grams.
    Omega_f
        PBH abundance (energy-density fraction) at formation.
    tau_NL
        Amplitude of the local-type trispectrum non-Gaussianity parameter
        sourcing the non-Gaussian tail of the isocurvature perturbation.

    Notes
    -----
    The total spectrum is the sum of a non-Gaussian-induced peak
    (:meth:`omega_gw_h2_non_gaussian`) and a Gaussian-induced peak
    (:meth:`omega_gw_h2_gaussian`).
    """

    bibtex_entries: ClassVar[tuple[str, ...]] = (
        r"""
@article{Papanikolaou:2024kjb,
    author = "Papanikolaou, Theodoros and He, Xin-Chen and Ma, Xiao-Han and
        Cai, Yi-Fu and Saridakis, Emmanuel N. and Sasaki, Misao",
    title = "{New probe of non-Gaussianities with primordial black hole
        induced gravitational waves}",
    eprint = "2403.00660",
    archivePrefix = "arXiv",
    primaryClass = "astro-ph.CO",
    reportNumber = "YITP-24-22",
    doi = "10.1016/j.physletb.2024.138997",
    journal = "Phys. Lett. B",
    volume = "857",
    pages = "138997",
    year = "2024"
}
""",
        r"""
@article{He:2024luf,
    author = "He, Xin-Chen and Cai, Yi-Fu and Ma, Xiao-Han and
        Papanikolaou, Theodoros and Saridakis, Emmanuel N. and Sasaki, Misao",
    title = "{Gravitational waves from primordial black hole isocurvature:
        the effect of non-Gaussianities}",
    eprint = "2409.11333",
    archivePrefix = "arXiv",
    primaryClass = "astro-ph.CO",
    reportNumber = "YITP-24-93",
    doi = "10.1088/1475-7516/2024/12/039",
    journal = "JCAP",
    volume = "12",
    pages = "039",
    year = "2024"
}
""",
    )

    def __init__(
        self,
        *,
        model_name: str | None = None,
        model_label: str | None = None,
        parameter_labels: Mapping[str, str] | None = None,
        prior_by_param: Mapping[str, Any] | None = None,
    ) -> None:
        default_labels = {
            "M_PBH": r"$M_{\rm PBH}\;[\mathrm{g}]$",
            "Omega_f": r"$\Omega_{\rm PBH,f}$",
            "tau_NL": r"$\tau_{\rm NL}$",
        }
        default_priors = {
            "M_PBH": {"min": 10.0, "max": 1.0e8},
            "Omega_f": {"min": 1.0e-12, "max": 1.0e-4},
            "tau_NL": {"min": 1.0e-11, "max": 1.0e-2},
        }

        super().__init__(
            model_name=model_name,
            model_label=(
                model_label
                if model_label is not None
                else "PBH Double-Peak Non-Gaussian SIGW"
            ),
            parameter_labels=(
                parameter_labels if parameter_labels is not None else default_labels
            ),
            prior_by_param=(
                prior_by_param if prior_by_param is not None else default_priors
            ),
        )

    def _f_uv(self, M_PBH: jax.Array) -> jax.Array:
        """UV cutoff frequency set by the PBH formation horizon mass."""
        return 1.7e3 * (M_PBH / 1.0e4) ** (-5.0 / 6.0)

    def _f_d(self, M_PBH: jax.Array, Omega_f: jax.Array) -> jax.Array:
        """Damping frequency of the non-Gaussian peak above the UV cutoff."""
        return 4.0e-7 * self._f_uv(M_PBH) * (Omega_f / 1.0e-10) ** (2.0 / 3.0)

    def _f_evap(self, M_PBH: jax.Array) -> jax.Array:
        """PBH-evaporation frequency scale. Currently unused, see module history."""
        return (
            0.75
            * (_M_PL_REDUCED_GEV / _GEV_PER_GRAM / M_PBH) ** (2.0 / 3.0)
            * self._f_uv(M_PBH)
        )

    def _f_c(self, M_PBH: jax.Array, tau_NL: jax.Array) -> jax.Array:
        """PBH-clustering frequency scale. Currently unused, see module history."""
        return 7.0e-3 * (tau_NL / 1.0e-3) ** (1.0 / 3.0) * self._f_uv(M_PBH)

    def _f_l(self, M_PBH: jax.Array, Omega_f: jax.Array) -> jax.Array:
        """IR frequency below which the non-Gaussian peak flattens to ``f``."""
        return (
            5.0e-7
            * self._f_uv(M_PBH)
            * (Omega_f / 1.0e-10) ** (11.0 / 21.0)
            * (M_PBH / 1.0e4) ** (-1.0 / 7.0)
        )

    def _non_gaussian_peak(
        self,
        frequency: jax.Array,
        M_PBH: jax.Array,
        Omega_f: jax.Array,
        tau_NL: jax.Array,
    ) -> jax.Array:
        return (
            (tau_NL / 1.0e-3) ** 2
            * 1.0e10
            * (M_PBH / 1.0e4) ** (34.0 / 9.0)
            * (frequency / self._f_uv(M_PBH)) ** (17.0 / 3.0)
            / (1.0 + (frequency / self._f_d(M_PBH, Omega_f)) ** (24.0 / 3.0))
        )

    def omega_gw_h2_non_gaussian(
        self,
        frequency: jax.Array,
        M_PBH: jax.Array,
        Omega_f: jax.Array,
        tau_NL: jax.Array,
    ) -> jax.Array:
        """
        Non-Gaussian-induced peak only (not part of the abstract template
        interface; provided for diagnostic plotting).
        """
        f_l = self._f_l(M_PBH, Omega_f)
        peak_at_f = self._non_gaussian_peak(frequency, M_PBH, Omega_f, tau_NL)
        peak_at_f_l = self._non_gaussian_peak(f_l, M_PBH, Omega_f, tau_NL)
        # jnp.where evaluates both branches element-wise; a Python if/else
        # would break under jit/vmap.
        return jnp.where(frequency >= f_l, peak_at_f, peak_at_f_l * (frequency / f_l))

    def omega_gw_h2_gaussian(
        self,
        frequency: jax.Array,
        M_PBH: jax.Array,
        Omega_f: jax.Array,
        tau_NL: jax.Array,
    ) -> jax.Array:
        """Gaussian-induced peak only (see :meth:`omega_gw_h2_non_gaussian`)."""
        f_uv = self._f_uv(M_PBH)
        gaussian_val = (
            1.0e-28
            * (frequency / f_uv) ** (11.0 / 3.0)
            * (M_PBH / 1.0e4) ** (34.0 / 9.0)
            * (Omega_f / 1.0e-10) ** (16.0 / 3.0)
        )
        return jnp.where(frequency <= 2.0 * f_uv, gaussian_val, 0.0)

    def omega_gw_h2(
        self,
        frequency: jax.Array,
        M_PBH: jax.Array,
        Omega_f: jax.Array,
        tau_NL: jax.Array,
    ) -> jax.Array:
        r"""Evaluate the total (non-Gaussian + Gaussian) spectrum at ``frequency``."""
        return self.omega_gw_h2_non_gaussian(
            frequency, M_PBH, Omega_f, tau_NL
        ) + self.omega_gw_h2_gaussian(frequency, M_PBH, Omega_f, tau_NL)
