"""Units, continuum, intrinsic Lya line, S/N and noise.

Flux convention: observed-frame f_nu in micro-Jansky. The continuum is a
rest-frame power law in f_nu,

    f_nu(lam_rest) = A_1500_uJy * (lam_rest / 1500 A)**beta_fnu.
"""

from __future__ import annotations

import warnings

import numpy as np
from astropy.cosmology import Planck18 as COSMO

from .constants import C_A_PER_S, LYA_LAMBDA_A, c_kms

FWHM_TO_SIGMA = 1.0 / (2.0 * np.sqrt(2.0 * np.log(2.0)))


def uJy_to_flam_A(f_uJy, lam_A):
    """uJy -> erg/s/cm^2/A."""
    return C_A_PER_S * np.asarray(f_uJy, float) * 1.0e-29 / np.asarray(lam_A, float) ** 2


def flam_A_to_uJy(f_lam, lam_A):
    """erg/s/cm^2/A -> uJy."""
    return np.asarray(f_lam, float) * np.asarray(lam_A, float) ** 2 / (C_A_PER_S * 1.0e-29)


def Muv_to_A1500_uJy(Muv, z):
    """Absolute UV magnitude -> observed f_nu at rest 1500 A [uJy].
    m_AB = M_UV + DM(z) - 2.5 log10(1+z);  f_nu = 10^{-0.4 (m_AB - 23.9)} uJy."""
    m_AB = float(Muv) + float(COSMO.distmod(float(z)).value) - 2.5 * np.log10(1.0 + float(z))
    return 10.0 ** (-0.4 * (m_AB - 23.9))


def A1500_uJy_to_Muv(A_1500_uJy, z):
    m_AB = 23.9 - 2.5 * np.log10(float(A_1500_uJy))
    return m_AB - float(COSMO.distmod(float(z)).value) + 2.5 * np.log10(1.0 + float(z))


def pwl_v1_to_A1500_beta(pwl_a, pwl_b):
    """Inspection-time form f_nu_uJy = 10**pwl_b * lam_rest_um**pwl_a -> (A_1500_uJy, beta_fnu)."""
    return float(10.0 ** float(pwl_b) * 0.15 ** float(pwl_a)), float(pwl_a)


def powerlaw_continuum_uJy(lam_rest_A, A_1500_uJy, beta_fnu):
    return float(A_1500_uJy) * (np.asarray(lam_rest_A, float) / 1500.0) ** float(beta_fnu)


def lya_line_flam(lam_obs_A, EW, dv_kms, z, f_lam_cont_at_line, line_fwhm_kms=250.0):
    """Gaussian Lya emission line in observed f_lambda.

    EW is the rest-frame equivalent width [A] relative to the continuum at
    the line, before any IGM or DLA absorption. dv_kms is the offset of the
    line centre from systemic.
    """
    lam = np.asarray(lam_obs_A, float)
    lam0 = LYA_LAMBDA_A * (1.0 + float(dv_kms) / c_kms) * (1.0 + float(z))
    sig = float(line_fwhm_kms) * FWHM_TO_SIGMA * lam0 / c_kms
    area = float(EW) * (1.0 + float(z)) * float(f_lam_cont_at_line)
    return area * np.exp(-0.5 * ((lam - lam0) / sig) ** 2) / (np.sqrt(2.0 * np.pi) * sig)


def intrinsic_spectrum_uJy(lam_obs_A, A_1500_uJy, beta_fnu, EW, dv_kms, z, line_fwhm_kms=250.0):
    """Continuum plus Lya line on the observed grid [uJy], before absorption."""
    lam = np.asarray(lam_obs_A, float)
    cont = powerlaw_continuum_uJy(lam / (1.0 + float(z)), A_1500_uJy, beta_fnu)
    f_lam_cont = uJy_to_flam_A(cont, lam)
    lam0 = LYA_LAMBDA_A * (1.0 + float(dv_kms) / c_kms) * (1.0 + float(z))
    cont_at_line = uJy_to_flam_A(
        powerlaw_continuum_uJy(lam0 / (1.0 + float(z)), A_1500_uJy, beta_fnu), lam0)
    line = lya_line_flam(lam, EW, dv_kms, z, cont_at_line, line_fwhm_kms)
    return flam_A_to_uJy(f_lam_cont + line, lam)


def measure_sn_pix_1400(wl_obs_um, fnu, fnu_err, z, win_rest_A=(1380.0, 1420.0)):
    """Continuum S/N near rest 1400 A, per native pixel and per 100 km/s.

    Two S/N are in use and they differ by a factor of up to ~7 (PRISM at z = 7):
      sn_pix_1400   median flux over median error per native pixel in the window;
      sn100_1400    the same per 100 km/s, sn_pix_1400 * sqrt(100 km/s / dv_pix), with
                    dv_pix the median pixel width [km/s] in the window. This is the
                    S/N_1400 of the mocks (setups.snr_per_pixel inverts it) and of the
                    papers.
    Call on the native (unbinned) spectrum. Returns a dict with flux_1400, noise_1400,
    sn_pix_1400, sn100_1400, dv_pix_kms and n_pix_1400.
    """
    out = dict(flux_1400=np.nan, noise_1400=np.nan, sn_pix_1400=np.nan, sn100_1400=np.nan,
               dv_pix_kms=np.nan, n_pix_1400=0)
    z = float(z)
    wl = np.asarray(wl_obs_um, float)
    fn = np.asarray(fnu, float)
    fe = np.asarray(fnu_err, float)
    if not np.isfinite(z) or wl.size == 0:
        return out
    rest = wl * 1.0e4 / (1.0 + z)
    m = (rest >= win_rest_A[0]) & (rest <= win_rest_A[1]) & np.isfinite(fn) & np.isfinite(fe) & (fe > 0)
    out["n_pix_1400"] = int(m.sum())
    if not m.any():
        return out
    out["flux_1400"] = float(np.median(fn[m]))
    out["noise_1400"] = float(np.median(fe[m]))
    out["sn_pix_1400"] = out["flux_1400"] / out["noise_1400"]
    if wl.size >= 2:
        dv = c_kms * np.gradient(wl) / wl
        out["dv_pix_kms"] = float(np.median(dv[m]))
        out["sn100_1400"] = out["sn_pix_1400"] * np.sqrt(100.0 / out["dv_pix_kms"])
    return out


def measure_sn_1400(wl_obs_um, fnu, fnu_err, z, win_rest_A=(1380.0, 1420.0)):
    """Deprecated (12 Dec 2026): use measure_sn_pix_1400. Its "sn_1400" is the S/N per native
    pixel, not the S/N_1400 per 100 km/s of the mocks and papers (now "sn100_1400")."""
    warnings.warn("measure_sn_1400 is deprecated: use measure_sn_pix_1400 (sn_pix_1400 per pixel, "
                  "sn100_1400 per 100 km/s)", DeprecationWarning, stacklevel=2)
    out = measure_sn_pix_1400(wl_obs_um, fnu, fnu_err, z, win_rest_A)
    out["sn_1400"] = out["sn_pix_1400"]
    return out


def add_noise_from_snr1400(lam_obs_A, flux_uJy, snr, z, rest_ref_A=1400.0, rng=None):
    """Add constant-sigma Gaussian noise so that S/N per pixel at rest 1400 A equals snr."""
    lam = np.asarray(lam_obs_A, float)
    flux = np.asarray(flux_uJy, float)
    f_ref = float(np.interp(rest_ref_A * (1.0 + float(z)), lam, flux))
    sigma = abs(f_ref) / max(float(snr), 1.0e-12)
    rng = np.random.default_rng() if rng is None else rng
    return flux + rng.normal(0.0, sigma, size=flux.shape), np.full_like(flux, sigma)
