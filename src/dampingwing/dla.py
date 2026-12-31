"""Local damped Lyman-alpha absorber at the source redshift."""

from __future__ import annotations

import numpy as np

from .constants import c_cms
from .cross_section import sigma_voigt


def tau_dla(lam_obs_A, logNHI, z, T_DLA=1.0e4):
    """Optical depth of an HI column 10**logNHI [cm^-2] at redshift z."""
    lam_rest_cm = np.asarray(lam_obs_A, float) / (1.0 + float(z)) * 1.0e-8
    return (10.0 ** float(logNHI)) * sigma_voigt(c_cms / lam_rest_cm, T_DLA)


def transmission_dla(lam_obs_A, logNHI, z, T_DLA=1.0e4):
    return np.exp(-tau_dla(lam_obs_A, logNHI, z, T_DLA=T_DLA))
