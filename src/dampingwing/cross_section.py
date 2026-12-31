"""Lyman-alpha absorption cross sections.

References
----------
D14  : Dijkstra 2014, PASA 31, e040 (arXiv:1406.7292)
ME98 : Miralda-Escude 1998, ApJ 501, 15 (astro-ph/9708253)
L13  : Lee 2013, ApJ 772, 123 (arXiv:1306.0181); coefficient first in
       Lee 2003, ApJ 594, 637, Eq. (13)
M16  : Mortlock 2016, in "Understanding the Epoch of Cosmic Reionization"
       (arXiv:1511.01107)
BL15 : Bach & Lee 2015, MNRAS 446, 264 (doi:10.1093/mnras/stu2030)

Normalisation: every profile here integrates over frequency to
pi e^2 f / (m_e c) (tests/test_physics.py).
"""

from __future__ import annotations

import numpy as np
from scipy.special import wofz

from .constants import GAMMA_ALPHA, LYA_NU, SIGMA_INT, c_cms, k_B, m_p

WING_PROFILES = ("bach_lee2015", "lorentzian", "lee2013", "peebles")

# BL15 Eq. (18): coefficients of the deviation function f(x), Eq. (17).
_BL15_A, _BL15_B, _BL15_C, _BL15_D = 0.376, 7.666, 1.922, -1.036


def bach_lee_correction(nu):
    """Ratio of the Kramers-Heisenberg Lya cross section to the Lorentzian.

    BL15 Eq. (16)-(18):
        sigma = sigma_L * 4 (w/w0)^4 / (1 + w/w0)^2 * [1 + f(w)],
        f = a (1 - exp(-b x)) + c x + d x^2,   x = 1 - w/w0,
        a = 0.376, b = 7.666, c = 1.922, d = -1.036.
    BL15 state it holds within 1% for lambda >= 1100 A, including the
    long-wavelength (Rayleigh) limit. Two independent Kramers-Heisenberg sums
    done for this package agree with it to 0.6% over 1150-1460 A and 1.3% out
    to 5000 A. On the blue side the fit is less accurate: +1.5% at 1120 A, +4%
    at 1100 A, +9% at 1080 A. Only the local absorber uses the blue side (IGM
    gas always sees the photon redward of its own Lya), and there the optical
    depth is small. Near the line it reduces to 1 - 1.80 (w - w0)/w0, the
    first-order result of Lee (2013), -1.792. Equals 1 at resonance.
    """
    r = np.asarray(nu, float) / LYA_NU
    x = 1.0 - r
    f = _BL15_A * (1.0 - np.exp(-_BL15_B * x)) + _BL15_C * x + _BL15_D * x**2
    # Outside its stated range (blueward of 1100 A) the fit turns negative near
    # 1067 A; a cross section cannot, so floor it at zero.
    return np.maximum(4.0 * r**4 / (1.0 + r) ** 2 * (1.0 + f), 0.0)


def doppler_width_hz(T):
    """Thermal Doppler width of Lya, dnu_D = nu_alpha v_th / c with
    v_th = sqrt(2 k T / m_p) (D14, text after Eq. 15)."""
    v_th = np.sqrt(2.0 * k_B * float(T) / m_p)
    return (v_th / c_cms) * LYA_NU


def sigma_voigt(nu, T, wing_correction=True):
    """Lya Voigt cross section [cm^2]. nu in Hz (absorber frame), T in K.

    wing_correction : multiply by ``bach_lee_correction`` (BL15 Eq. 16), which
    is 1 at resonance and corrects the Lorentzian wings of the Voigt profile.
    It matters for large columns (N_HI >~ 1e21 cm^-2).

    D14 Eq. (15): sigma(x) = sigma_0 phi(x), with
        sigma_0 = f_alpha / (sqrt(pi) dnu_D) * pi e^2 / (m_e c)
                = 5.88e-14 (T / 1e4 K)^-1/2 cm^2,
        x = (nu - nu_alpha) / dnu_D,  a_v = A_alpha / (4 pi dnu_D),
    where phi is the Voigt function normalised to phi(0) = 1 (D14 footnote 8:
    its integral over x is sqrt(pi)). Here phi(x) = H(a_v, x) = Re[w(x + i a_v)],
    with w the Faddeeva function. H must NOT be divided by sqrt(pi) again;
    that factor is already inside sigma_0.
    """
    nu = np.asarray(nu, float)
    dnu_D = doppler_width_hz(T)
    x = (nu - LYA_NU) / dnu_D
    a = GAMMA_ALPHA / (4.0 * np.pi * dnu_D)
    H = np.real(wofz(x + 1j * a))            # Voigt-Hjerting function, H(a, 0) ~ 1
    sigma_0 = SIGMA_INT / (np.sqrt(np.pi) * dnu_D)
    sigma = sigma_0 * H
    return sigma * bach_lee_correction(nu) if wing_correction else sigma


def sigma_wing(nu, profile="bach_lee2015"):
    """Lya damping-wing cross section [cm^2], no thermal core, for the IGM.

    nu : frequency in the absorber frame [Hz].
    profile :
      "bach_lee2015" (default)
          the Lorentzian below times ``bach_lee_correction``: the analytic fit
          to the full quantum-mechanical (Kramers-Heisenberg) cross section,
          BL15 Eq. (16)-(18), good to 1% for lambda >= 1100 A.
      "lorentzian"
          sigma = (pi e^2 f / m_e c) (Gamma / 4 pi^2) / [(nu - nu_a)^2 + (Gamma / 4 pi)^2],
          BL15 Eq. (3); the wing limit of D14 Eq. (15). Under-estimates the
          red wing near the line (lambda < 1353 A) and over-estimates it far
          from the line (BL15 Fig. 2).
      "lee2013"
          the Lorentzian times (1 - 1.792 (nu - nu_a) / nu_a), the first-order
          quantum-mechanical correction (L13 Eq. 7; D14 Eq. 20). It
          strengthens the red wing. First order only: use near the line.
      "peebles"
          two-level form with the (nu / nu_a)^4 Rayleigh factor, ME98 Eq. (8)
          (after Peebles 1993, Sec. 23). It weakens the red wing and
          under-estimates the absorption by up to ~5% (M16 Sec. 7.1). Kept
          because the ME98 closed formula is built on it.
    """
    nu = np.asarray(nu, float)
    dnu = nu - LYA_NU
    lorentz = SIGMA_INT * (GAMMA_ALPHA / (4.0 * np.pi**2)) / (
        dnu**2 + (GAMMA_ALPHA / (4.0 * np.pi)) ** 2)
    if profile == "bach_lee2015":
        return lorentz * bach_lee_correction(nu)
    if profile == "lorentzian":
        return lorentz
    if profile == "lee2013":
        return lorentz * np.maximum(1.0 - 1.792 * dnu / LYA_NU, 0.0)
    if profile == "peebles":
        r = nu / LYA_NU
        return SIGMA_INT * GAMMA_ALPHA * r**4 / (
            4.0 * np.pi**2 * dnu**2 + 0.25 * GAMMA_ALPHA**2 * r**6)
    raise ValueError(f"unknown profile {profile!r}; use one of {WING_PROFILES}")
