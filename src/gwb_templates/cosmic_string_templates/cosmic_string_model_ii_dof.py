"""
Cosmic String Model II with non-SM degree-of-freedom changes (3 parameters).

Extends :class:`CosmicStringModelII` with two extra parameters describing a BSM
species that becomes relativistic at temperature ``T_delta``, adding ``delta_g``
degrees of freedom. Backed by a precomputed 4D data grid over (log_Gmu,
log_T_delta, delta_g, log10_frequency), evaluated via JAX quadrilinear
interpolation so that JAX automatic differentiation works. The result is NaN outside
the grid.

Reference: arXiv:1309.6637 (Blanco-Pillado, Olum & Shlaer — original BOS
           loop-number-density distribution);
           arXiv:1909.00819 (Auclair et al. — BOS P_n distribution applied
           to LISA cosmic-string forecasts);
           arXiv:2405.03740 (GW from cosmic strings in LISA: reconstruction
           pipeline and physics interpretation).
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any, ClassVar, TypeAlias

import jax
import jax.numpy as jnp
import numpy as np

from gwb_templates.interpolation import LinearInterpolator
from gwb_templates.template import NumericalTemplate, DifferentiationBackend

ArrayLike: TypeAlias = float | int | np.ndarray | jax.Array

_DEFAULT_DATA_FILENAME = "DOF-Model-II_BOS-arrays.npz"
_DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def _load_grid_4d(
    filename: str,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Load the precomputed (log_Gmu, log_T_delta, delta_g, log10_f) grid."""
    path = os.path.join(_DATA_DIR, filename)
    data = np.load(path)
    gmu_axis = jnp.array(data["log_Gmu"])
    t_delta_axis = jnp.array(data["log_T_delta"])
    delta_g_axis = jnp.array(data["delta_g"])
    freq_axis = jnp.array(data["log_freq"])
    log10_omega = jnp.array(data["cdf_grid"])
    return gmu_axis, t_delta_axis, delta_g_axis, freq_axis, log10_omega


# ── Template class ────────────────────────────────────────────────────────────


class CosmicStringModelIIDof(NumericalTemplate):
    r"""
    Cosmic String Model II with non-SM DOF changes (arXiv:1909.00819, BOS).

    Adds a BSM species that becomes relativistic at temperature ``T_delta``,
    contributing ``delta_g`` extra degrees of freedom, on top of the
    :class:`CosmicStringModelII` spectrum.

    Free parameters
    ---------------
    log_Gmu
        :math:`\log_{10}` of the string tension :math:`G\mu`. Grid range
        :math:`-10.1 \le \log G\mu \le -9.9`.
    log_T_delta
        :math:`\log_{10}` of the BSM transition temperature (GeV).
    delta_g
        Number of extra relativistic degrees of freedom.

    Outside the grid range (in any parameter or in frequency, which covers
    :math:`-5 \le \log_{10}(f/\mathrm{Hz}) \le 0`) the spectrum and its derivatives
    are NaN.
    """

    jittable: ClassVar[bool] = True
    differentiation_backend: ClassVar[DifferentiationBackend] = "autodiff"

    bibtex_entries: ClassVar[tuple[str, ...]] = (
        r"""
@article{Auclair:2019wcv,
    author = "Auclair, Pierre and others",
    title = "{Probing the gravitational wave background from cosmic strings with
        LISA}",
    eprint = "1909.00819",
    archivePrefix = "arXiv",
    primaryClass = "astro-ph.CO",
    doi = "10.1088/1475-7516/2020/04/034",
    journal = "JCAP",
    volume = "04",
    pages = "034",
    year = "2020"
}
""",
        r"""
@article{Blanco-Pillado:2024aca,
    author = "Blanco-Pillado, Jose J. and Cui, Yanou and Kuroyanagi, Sachiko and
        Lewicki, Marek and Nardini, Germano and Pieroni, Mauro and Rybak, Ivan Yu. and
        Sousa, Lara and Wachter, Jeremy M.",
    collaboration = "LISA Cosmology Working Group",
    title = "{Gravitational waves from cosmic strings in LISA: reconstruction pipeline
        and physics interpretation}",
    eprint = "2405.03740",
    archivePrefix = "arXiv",
    primaryClass = "astro-ph.CO",
    reportNumber = "LISA-COSWG-24-02, CERN-TH-2024-085",
    doi = "10.1088/1475-7516/2025/05/006",
    journal = "JCAP",
    volume = "05",
    pages = "006",
    year = "2025"
}
""",
        r"""
@article{Blanco-Pillado:2013qja,
    author = "Blanco-Pillado, Jose J. and Olum, Ken D. and Shlaer, Benjamin",
    title = "{The number of cosmic string loops}",
    eprint = "1309.6637",
    archivePrefix = "arXiv",
    primaryClass = "astro-ph.CO",
    doi = "10.1103/PhysRevD.89.023512",
    journal = "Phys. Rev. D",
    volume = "89",
    number = "2",
    pages = "023512",
    year = "2014"
}
""",
    )

    def __init__(
        self,
        data_filename: str = _DEFAULT_DATA_FILENAME,
        *,
        model_name: str | None = None,
        model_label: str | None = None,
        parameter_labels: Mapping[str, str] | None = None,
        prior_by_param: Mapping[str, Any] | None = None,
    ) -> None:
        """
        Args:
            data_filename: Filename of the precomputed 4D grid inside the
                ``cosmic_string_templates/data`` directory.
        """
        self.data_filename: str = str(data_filename)

        gmu_axis, t_delta_axis, delta_g_axis, _, _ = _load_grid_4d(self.data_filename)

        default_labels = {
            "log_Gmu": r"$\log_{10}(G\mu)$",
            "log_T_delta": r"$\log_{10}(T_\Delta/\mathrm{GeV})$",
            "delta_g": r"$\Delta g$",
        }
        default_priors = {
            "log_Gmu": {"min": float(gmu_axis[0]), "max": float(gmu_axis[-1])},
            "log_T_delta": {
                "min": float(t_delta_axis[0]),
                "max": float(t_delta_axis[-1]),
            },
            "delta_g": {
                "min": float(delta_g_axis[0]),
                "max": float(delta_g_axis[-1]),
            },
        }

        super().__init__(
            model_name=model_name,
            model_label=(
                model_label
                if model_label is not None
                else "Cosmic String Model II (DOF)"
            ),
            parameter_labels=(
                parameter_labels if parameter_labels is not None else default_labels
            ),
            prior_by_param=(
                prior_by_param if prior_by_param is not None else default_priors
            ),
        )

    def setup(self) -> None:
        """Load the precomputed 4D grid into JAX arrays."""
        gmu_axis, t_delta_axis, delta_g_axis, freq_axis, log10_omega = _load_grid_4d(
            self.data_filename
        )
        self.gmu_axis: jax.Array = gmu_axis
        self.t_delta_axis: jax.Array = t_delta_axis
        self.delta_g_axis: jax.Array = delta_g_axis
        self.freq_axis: jax.Array = freq_axis
        self.log10_omega: jax.Array = log10_omega
        # The delta_g axis is not uniformly spaced.
        self._interp = LinearInterpolator(
            (gmu_axis, t_delta_axis, delta_g_axis, freq_axis), log10_omega
        )

    def omega_gw_h2(
        self,
        frequency: ArrayLike,
        log_Gmu: ArrayLike,
        log_T_delta: ArrayLike,
        delta_g: ArrayLike,
    ) -> jax.Array:
        r"""Evaluate :math:`\Omega_{\mathrm{GW}} h^2(f)` for Model II (DOF)."""
        log10_f = jnp.log10(jnp.asarray(frequency))
        return 10.0 ** self._interp(log_Gmu, log_T_delta, delta_g, log10_f)
