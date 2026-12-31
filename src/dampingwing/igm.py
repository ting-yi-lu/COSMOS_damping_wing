"""IGM Lyman-alpha damping wing from neutral gas outside an ionized bubble.

References
----------
ME98  : Miralda-Escude 1998, ApJ 501, 15 (astro-ph/9708253)
M16   : Mortlock 2016 (arXiv:1511.01107)
FCK06 : Fan, Carilli & Keating 2006, ARA&A 44, 415 (astro-ph/0602375)
D14   : Dijkstra 2014, PASA 31, e040 (arXiv:1406.7292)
B22   : Bosman et al. 2022, MNRAS 514, 55 (arXiv:2108.03699)

Geometry
--------
The source sits at ``z_source`` inside an ionized bubble. Along the line of
sight the bubble ends at comoving distance ``D_bub_cMpc`` from the source, at
redshift ``z_edge``. Between ``z_edge`` and ``z_end`` (the end of
reionization) the IGM has neutral fraction ``xHI_out``.

    tau(lam_obs) = int_{z_end}^{z_edge} xHI_out n_H(z) sigma[nu_obs (1+z)]
                   c dz / [H(z) (1+z)]

Wavelengths at or blueward of Lya at ``z_edge`` hit the resonance in the
neutral gas and are opaque (tau = inf).

Gas inside the bubble is treated separately: ``tau_bubble_resonant`` is the
reference form, and model.DampingWingModel applies the same expression from a
precomputed array.
"""

from __future__ import annotations

import bisect
import math

import numpy as np
from astropy import units as u
from astropy.cosmology import Planck18 as COSMO, z_at_value

from .constants import (
    GAMMA_ALPHA, LYA_LAMBDA_A, LYA_LAMBDA_CM, SIGMA_INT, X_H_DEFAULT, c_cms, m_p,
)
from .cross_section import sigma_wing

Z_END_DEFAULT = 5.3     # end of reionization (B22: "Hydrogen reionisation ends by z=5.3")


def n_H_proper(z, X_H=X_H_DEFAULT):
    """Proper mean hydrogen number density [cm^-3]:
    n_H = X_H Omega_b rho_crit,0 (1+z)^3 / m_p."""
    z = np.asarray(z, float)
    rho_b0 = COSMO.Ob0 * COSMO.critical_density0.cgs.value
    return float(X_H) * rho_b0 * (1.0 + z) ** 3 / m_p


def tau_gunn_peterson(z, xHI=1.0, X_H=X_H_DEFAULT):
    """Gunn-Peterson optical depth at Lya resonance for gas at redshift z.

    FCK06 Eq. (1); D14 Eq. (25):
        tau_GP = (pi e^2 f_alpha / m_e c) lambda_alpha n_HI / H(z).
    About 4.7e5 for a neutral IGM at z = 7 (D14: 7.0e5 [(1+z)/10]^1.5).
    """
    z = np.asarray(z, float)
    return SIGMA_INT * LYA_LAMBDA_CM * xHI * n_H_proper(z, X_H) / COSMO.H(z).cgs.value


def z_edge_from_D(D_bub_cMpc, z_source, D_eps=1.0e-3):
    """Redshift of the bubble edge, D_bub_cMpc comoving Mpc in front of the source:
    chi(z_edge) = chi(z_source) - D_bub, with chi the line-of-sight comoving distance."""
    R = max(float(D_bub_cMpc), float(D_eps))
    z_s = float(z_source)
    if R < 1.0:
        # d(chi)/dz = c / H(z): first-order step. Relative error in the distance
        # below 3e-4 (at 1 cMpc), absolute error in z below 1e-6.
        # (The root finder below fails when the root sits next to its upper bracket.)
        return z_s - R * COSMO.H(z_s).to_value(u.km / u.s / u.Mpc) / (c_cms * 1.0e-5)
    chi_s = COSMO.comoving_distance(z_s).to_value(u.Mpc)
    chi_e = max(chi_s - R, 1.0e-6)
    return float(z_at_value(COSMO.comoving_distance, chi_e * u.Mpc, zmin=0.0, zmax=z_s).value)


def tau_igm_wing(lam_obs_A, z_source, D_bub_cMpc, xHI_out=1.0, z_end=Z_END_DEFAULT,
                 profile="bach_lee2015", n_z=600, D_eps=1.0e-3, X_H=X_H_DEFAULT):
    """Damping-wing optical depth of the neutral IGM beyond the bubble edge.

    Numerical form of ME98 Eq. (9)-(10) / M16 Eq. (38), with the exact H(z):
        tau(lam_obs) = int_{z_end}^{z_edge} xHI_out n_H(z) sigma[nu_obs (1+z)]
                       c dz / [H(z) (1+z)].
    With profile="peebles" and matter domination it reduces to ME98 Eq. (11)-(12);
    with profile="lorentzian" to M16 Eq. (40). Both are in ``tau_igm_wing_closed``.

    xHI_out : float, or callable xHI(z), neutral fraction outside the bubble.
    z_end   : redshift where the neutral IGM ends.
    profile : cross-section form, see cross_section.sigma_wing.
    n_z     : number of integration nodes (log-spaced in distance from the edge).

    Returns tau with the shape of lam_obs_A; inf where the wavelength is at or
    blueward of Lya at the bubble edge.
    """
    lam = np.atleast_1d(np.asarray(lam_obs_A, float))
    z_e = z_edge_from_D(D_bub_cMpc, z_source, D_eps=D_eps)
    tau = np.zeros_like(lam)
    opaque = lam <= LYA_LAMBDA_A * (1.0 + z_e)
    tau[opaque] = np.inf
    if z_e <= z_end or opaque.all():
        return tau.reshape(np.shape(lam_obs_A))

    # nodes: s = z_e - z, log-spaced so the region next to the edge is resolved
    s = np.concatenate([[0.0], np.logspace(-9.0, np.log10(z_e - z_end), int(n_z))])
    z = z_e - s
    x = xHI_out(z) if callable(xHI_out) else float(xHI_out)
    weight = x * n_H_proper(z, X_H) * c_cms / (COSMO.H(z).cgs.value * (1.0 + z))

    lam_red = lam[~opaque]
    nu_local = c_cms / (lam_red[None, :] * 1.0e-8) * (1.0 + z[:, None])
    integrand = weight[:, None] * sigma_wing(nu_local, profile=profile)
    tau[~opaque] = np.trapezoid(integrand, x=s, axis=0)
    return tau.reshape(np.shape(lam_obs_A))


def tau_igm_wing_closed(lam_obs_A, z_edge, z_end=Z_END_DEFAULT, xHI_out=1.0,
                        X_H=X_H_DEFAULT, profile="peebles"):
    """Closed-form damping wing for constant xHI_out in a matter-dominated universe.

        tau = (tau_GP R_alpha / pi) (1+delta)^{3/2} [I(x2) - I(x1)],
        1+delta = lam_obs / [lambda_alpha (1+z_edge)],
        x2 = 1 / (1+delta),  x1 = (1+z_end) / [(1+z_edge)(1+delta)],
        R_alpha = Gamma lambda_alpha / (4 pi c) = 2.02e-8   (ME98 Sec. 2).

    profile="peebles": ME98 Eq. (11), with the integral of Eq. (12),
        I(x) = x^{9/2}/(1-x) + 9/7 x^{7/2} + 9/5 x^{5/2} + 3 x^{3/2} + 9 x^{1/2}
               - 9/2 ln[(1+x^{1/2})/(1-x^{1/2})].
    profile="lorentzian": M16 Eq. (40) in the same normalisation,
        I(x) = x^{1/2}/(1-x) - 1/2 ln[(1+x^{1/2})/(1-x^{1/2})].

    Used as an independent check of ``tau_igm_wing``.
    """
    lam = np.asarray(lam_obs_A, float)
    one_plus_delta = lam / (LYA_LAMBDA_A * (1.0 + z_edge))

    def I(x):
        sx = np.sqrt(x)
        log = np.log(np.abs((1.0 + sx) / (1.0 - sx)))
        if profile == "peebles":
            return (x**4.5 / (1.0 - x) + 9.0 / 7.0 * x**3.5 + 9.0 / 5.0 * x**2.5
                    + 3.0 * x**1.5 + 9.0 * sx - 4.5 * log)
        if profile == "lorentzian":
            return sx / (1.0 - x) - 0.5 * log
        raise ValueError("closed form exists for 'peebles' and 'lorentzian' only")

    R_alpha = GAMMA_ALPHA * LYA_LAMBDA_CM / (4.0 * np.pi * c_cms)
    tau_gp = float(tau_gunn_peterson(z_edge, xHI=xHI_out, X_H=X_H))
    x2 = 1.0 / one_plus_delta
    x1 = (1.0 + z_end) / ((1.0 + z_edge) * one_plus_delta)
    with np.errstate(divide="ignore", invalid="ignore"):
        tau = tau_gp * R_alpha / np.pi * one_plus_delta**1.5 * (I(x2) - I(x1))
    return np.where(one_plus_delta > 1.0, tau, np.inf)


def tau_igm_wing_me98(lam_obs_A, z_edge, z_end=Z_END_DEFAULT, xHI_out=1.0, X_H=X_H_DEFAULT):
    """ME98 Eq. (11)-(12). See ``tau_igm_wing_closed``."""
    return tau_igm_wing_closed(lam_obs_A, z_edge, z_end, xHI_out, X_H, profile="peebles")


def tau_bubble_resonant(lam_obs_A, z_source, z_edge, xHI_bubble, X_H=X_H_DEFAULT):
    """Resonant optical depth of residual HI inside the bubble (Gunn-Peterson,
    FCK06 Eq. 1, evaluated at the redshift where the photon is at resonance).

    A photon observed at lam_obs is at Lya resonance at 1+z = lam_obs/1215.67.
    If that redshift lies inside the bubble it meets residual neutral gas with
    tau = tau_GP(z) * xHI_bubble. Zero elsewhere.
    """
    lam = np.asarray(lam_obs_A, float)
    z_res = lam / LYA_LAMBDA_A - 1.0
    inside = (z_res > z_edge) & (z_res < z_source)
    tau = np.zeros_like(lam)
    if np.any(inside):
        tau[inside] = tau_gunn_peterson(z_res[inside], xHI=float(xHI_bubble), X_H=X_H)
    return tau


# ------------------------------------------------------------------
# Look-up table on the red side of systemic Lya
# ------------------------------------------------------------------

def build_igm_lut(lam_obs_A, z_source, D_grid_cMpc, **kw):
    """tau_igm_wing on a (D_bub, wavelength) grid for one source.

    Use only for wavelengths redward of Lya at z_source, where tau is finite
    for every D_bub > 0. Keyword arguments go to ``tau_igm_wing``.
    """
    lam = np.asarray(lam_obs_A, float)
    D_grid = np.asarray(D_grid_cMpc, float)
    tau = np.array([tau_igm_wing(lam, z_source, R, **kw) for R in D_grid])
    if not np.all(np.isfinite(tau)):
        raise ValueError("LUT wavelengths must be redward of Lya at z_source")
    return dict(lam_obs_A=lam, z_source=float(z_source), D_grid_cMpc=D_grid,
                log_tau=np.log(np.maximum(tau, 1.0e-300)), settings=dict(kw))


def tau_from_lut(D_bub_cMpc, lut):
    """Interpolate the LUT in log R (linear in log tau) on the LUT's own grid."""
    logD = np.log10(lut["D_grid_cMpc"])
    x = np.log10(np.clip(float(D_bub_cMpc), lut["D_grid_cMpc"][0], lut["D_grid_cMpc"][-1]))
    hi = int(np.clip(np.searchsorted(logD, x, side="right"), 1, len(logD) - 1))
    lo = hi - 1
    w = (x - logD[lo]) / (logD[hi] - logD[lo])
    return np.exp((1.0 - w) * lut["log_tau"][lo] + w * lut["log_tau"][hi])


# ------------------------------------------------------------------
# Table in (bubble size, fractional offset from the bubble edge)
# ------------------------------------------------------------------

class EdgeOffsetTable:
    """tau_igm_wing tabulated against delta = lam_obs / [lambda_alpha (1+z_edge)] - 1.

    At fixed delta the optical depth changes slowly with the bubble size, and
    the divergence at the edge (tau ~ 1/delta) sits at delta = 0 for every
    size, so one table serves wavelengths on both sides of systemic Lya. This
    is what makes a transparent bubble interior as fast as an absorbed one.

    Interpolation is linear in log tau against log size and log delta.
    Every size in D_grid_cMpc must leave neutral gas in front of z_end
    (D below chi(z_source) - chi(z_end)), so that every row is finite.
    """

    def __init__(self, z_source, D_grid_cMpc, delta_max, n_delta=260, delta_min=1.0e-7, **kw):
        self.z_source = float(z_source)
        self.D_grid = np.asarray(D_grid_cMpc, float)
        self.log_D = np.log10(self.D_grid)
        self.log_delta = np.linspace(np.log10(delta_min), np.log10(delta_max), int(n_delta))
        delta = 10.0 ** self.log_delta
        self.z_edge_grid = np.array([z_edge_from_D(R, z_source, kw.get("D_eps", 1.0e-3))
                                     for R in self.D_grid])
        # exact edge redshift for any size: chi(z) tabulated finely, inverted by interpolation
        self._z_tab = np.linspace(min(self.z_edge_grid.min(), self.z_source) - 1.0e-3, self.z_source, 6000)
        self._chi_tab = COSMO.comoving_distance(self._z_tab).to_value(u.Mpc)
        tau = np.array([tau_igm_wing(LYA_LAMBDA_A * (1.0 + ze) * (1.0 + delta), z_source, R, **kw)
                        for R, ze in zip(self.D_grid, self.z_edge_grid)])
        if not np.all(tau > 0.0):
            raise ValueError("a size in D_grid_cMpc leaves no neutral gas in front of z_end")
        self.log_tau = np.log(tau)
        self._D_lo, self._D_hi = float(self.D_grid[0]), float(self.D_grid[-1])
        self._log_D_list = self.log_D.tolist()

    def _clip(self, D_bub_cMpc):
        return min(max(float(D_bub_cMpc), self._D_lo), self._D_hi)

    def z_edge(self, D_bub_cMpc):
        return float(np.interp(self._chi_tab[-1] - self._clip(D_bub_cMpc), self._chi_tab, self._z_tab))

    def _row(self, D):
        x = math.log10(D)
        hi = min(max(bisect.bisect_right(self._log_D_list, x), 1), len(self._log_D_list) - 1)
        lo = hi - 1
        w = (x - self._log_D_list[lo]) / (self._log_D_list[hi] - self._log_D_list[lo])
        return (1.0 - w) * self.log_tau[lo] + w * self.log_tau[hi]

    def log_tau_at_delta(self, log10_delta, D_bub_cMpc):
        """ln tau at the given log10 of the offset delta from the bubble edge (delta > 0
        only). Used to interpolate between tables of nearby source redshifts at a
        fixed offset from the edge."""
        return np.interp(log10_delta, self.log_delta, self._row(self._clip(D_bub_cMpc)))

    def tau(self, lam_obs_A, D_bub_cMpc):
        """Optical depth at lam_obs_A; inf at or blueward of Lya at the bubble edge.
        Sizes outside the table are taken at its nearest end."""
        lam = np.asarray(lam_obs_A, float)
        D = self._clip(D_bub_cMpc)
        row = self._row(D)
        z_e = float(np.interp(self._chi_tab[-1] - D, self._chi_tab, self._z_tab))
        delta = lam * (1.0 / (LYA_LAMBDA_A * (1.0 + z_e))) - 1.0
        out = np.full(lam.shape, np.inf)
        ok = delta > 0.0
        out[ok] = np.exp(np.interp(np.log10(delta[ok]), self.log_delta, row))
        return out
