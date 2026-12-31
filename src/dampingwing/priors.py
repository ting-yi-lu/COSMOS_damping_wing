"""Priors on the Lya line parameters.

References
----------
T24 : Tang et al. 2024, arXiv:2402.06070, Eq. (1) and Table 2
M18 : Mason et al. 2018, ApJ 856, 2 (arXiv:1709.05356), Eq. (1)-(3)
"""

from __future__ import annotations

import numpy as np

# T24 Table 2: (median EW = exp(mu) [A], sigma in ln EW) for three equal-number
# M_UV subsets with medians -19.5, -18.5, -17.5.
_TANG24 = ((-19.0, 10.0, 1.75), (-18.0, 16.0, 1.51), (np.inf, 27.0, 0.99))
SIGMA_V_M18 = 0.24      # dex, M18 Eq. (2)


def tang24_params(Muv):
    """(mu, sigma) of ln EW for this M_UV: the T24 subset whose range contains it
    (M_UV <~ -19, -19 to -18, >~ -18)."""
    if not np.isfinite(Muv):
        raise ValueError(f"M_UV must be finite to choose the EW prior, got {Muv}")
    for upper, median, sigma in _TANG24:
        if Muv <= upper:
            return float(np.log(median)), float(sigma)


def ln_prior_EW_tang24(EW, Muv):
    """ln p(EW) up to a constant. T24 Eq. (1): log-normal in EW,
    p(x) = exp[-(ln x - mu)^2 / (2 sigma^2)] / (sqrt(2 pi) sigma x)."""
    if EW <= 0:
        return -np.inf
    mu, sigma = tang24_params(Muv)
    return -0.5 * ((np.log(EW) - mu) / sigma) ** 2 - np.log(EW)


def mason18_median_log_dv(Muv, z):
    """Median log10(dv / km s^-1). M18 Eq. (3):
    log10 dv = 0.32 gamma (M_UV + 20.0 + 0.26 z) + 2.34,
    gamma = -0.3 for M_UV >= -20.0 - 0.26 z, else -0.7."""
    gamma = -0.3 if Muv >= -20.0 - 0.26 * z else -0.7
    return 0.32 * gamma * (Muv + 20.0 + 0.26 * z) + 2.34


def ln_prior_DV_mason18(DV, Muv, z):
    """ln p(dv) up to a constant. M18 Eq. (1)-(2): log-normal in dv with
    scatter 0.24 dex about the median of Eq. (3). Only dv > 0."""
    if DV <= 0:
        return -np.inf
    x = np.log10(DV)
    return -0.5 * ((x - mason18_median_log_dv(Muv, z)) / SIGMA_V_M18) ** 2 - np.log(DV)


def draw_EW_tang24(rng, Muv, EW_max=300.0):
    mu, sigma = tang24_params(Muv)
    while True:
        ew = float(np.exp(rng.normal(mu, sigma)))
        if ew <= EW_max:
            return ew


def draw_DV_mason18(rng, Muv, z, DV_max=1000.0):
    while True:
        dv = float(10.0 ** rng.normal(mason18_median_log_dv(Muv, z), SIGMA_V_M18))
        if dv <= DV_max:
            return dv
