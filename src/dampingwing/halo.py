"""Halo mass and circular velocity of a galaxy from its UV magnitude.

Used for the cut of the Lya line below the circular velocity (Mason et al.
2018, Sec. 2.2): gas falling into the halo absorbs the line flux at velocity
offsets below v_circ. As in Mason's reionizer code (used by Mason+18,
Whitler+20, Lu+24, Nikolic+25):

- the halo mass comes from the UV luminosity function model of Mason, Trenti
  & Treu (2015), at the tabulated redshift nearest to the source, with no
  scatter;
- v_circ = (10 G M_h H(z))^(1/3), the circular velocity at the virial radius
  of a halo with mean density 200 times the critical density.

The cosmology is the package's (Planck18); Mason's code uses Planck15, which
changes v_circ by less than 1%.
"""

from __future__ import annotations

from importlib.resources import files

import numpy as np

from .igm import COSMO

_G_KMS2_MPC_PER_MSUN = 4.30091727e-9        # G in km^2 s^-2 Mpc / Msun


def _load_table():
    path = files("dampingwing") / "data" / "mason15_muv_logmh.csv"
    lines = [ln for ln in path.read_text().splitlines() if ln and not ln.startswith("#")]
    assert lines[0] == "z,Muv,logMh", lines[0]
    d = np.array([[float(v) for v in ln.split(",")] for ln in lines[1:]])
    return {float(z): (d[d[:, 0] == z, 1], d[d[:, 0] == z, 2]) for z in np.unique(d[:, 0])}


_TABLE = None


def logMh_from_Muv(Muv, z):
    """log10(M_h / Msun) of a galaxy of UV magnitude Muv at redshift z (Mason+15,
    nearest tabulated redshift: 4.9, 5.9, 6.8, 7.9, 9.0, 10.4, ...)."""
    global _TABLE
    if _TABLE is None:
        _TABLE = _load_table()
    zt = min(_TABLE, key=lambda x: abs(x - float(z)))
    M, lm = _TABLE[zt]
    return np.interp(Muv, M, lm, left=np.nan, right=np.nan)


def vcirc_kms(logMh, z):
    """Circular velocity [km/s] at the virial radius, (10 G M_h H(z))^(1/3)."""
    H = COSMO.H(float(z)).value                                 # km/s/Mpc
    return (10.0 * _G_KMS2_MPC_PER_MSUN * 10.0 ** np.asarray(logMh, float) * H) ** (1.0 / 3.0)


def vcirc_from_Muv(Muv, z):
    """v_circ [km/s] of the halo of a galaxy of UV magnitude Muv at redshift z."""
    return vcirc_kms(logMh_from_Muv(Muv, z), z)


# ---------------------------------------------------------------- residual HI inside the bubble
ALPHA_B_1E4K = 2.59e-13          # case-B recombination coefficient at 1e4 K [cm^3 s^-1]
SIGMA_HI_STELLAR = 2.0e-18       # photoionization cross-section averaged over a stellar spectrum [cm^2]


def xHI_background(Gamma_bg, z, X_H=0.75, alpha=ALPHA_B_1E4K, Delta=1.0):
    """Equilibrium neutral fraction of gas at overdensity Delta ionized by a
    background Gamma_bg [s^-1] (highly ionized limit): x = alpha n_e / Gamma."""
    from .igm import n_H_proper
    n_H = n_H_proper(z, X_H) * Delta
    n_e = n_H * (1.0 + (1.0 - X_H) / (4.0 * X_H))        # H II plus singly ionized He
    return alpha * n_e / float(Gamma_bg)


def r_eq_pMpc(Ndot_ion, Gamma_bg, sigma=SIGMA_HI_STELLAR):
    """Distance [pMpc] where the source's own photoionization rate,
    Ndot sigma / (4 pi r^2), equals the background Gamma_bg."""
    return float(np.sqrt(Ndot_ion * sigma / (4.0 * np.pi * Gamma_bg))) / 3.0857e24


def Ndot_ion_from_Muv(Muv, log_xi_ion=25.5, f_esc=0.1):
    """Escaping ionizing photon rate [s^-1]: f_esc xi_ion L_nu(1500 A)."""
    L_nu = 4.0 * np.pi * (3.0857e19) ** 2 * 10.0 ** (-0.4 * (float(Muv) + 48.6))
    return float(f_esc) * 10.0 ** float(log_xi_ion) * L_nu


def equilibrium_xHI(x_bg, r_eq):
    """x(r) = x_bg / [1 + (r_eq / r)^2]: source plus uniform background, gas at
    the mean density, highly ionized limit. r and r_eq in pMpc."""
    return lambda r: float(x_bg) / (1.0 + (float(r_eq) / np.asarray(r, float)) ** 2)
