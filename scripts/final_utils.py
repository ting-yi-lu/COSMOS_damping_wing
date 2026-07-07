"""
final_utils.py

Single source of truth for the damping-wing mock + inference pipeline.

Unit convention
---------------
All observed fluxes are in microJanskies (uJy). Internally, the continuum +
line construction temporarily converts to f_lambda [erg/s/cm^2/A] to make the
EW definition unambiguous, then converts back to uJy before transmission and
LSF convolution.

Continuum parameterization
--------------------------
f_nu(lambda_rest_A) = A_1500_uJy * (lambda_rest_A / 1500.0)^beta_fnu

Both A_1500_uJy and beta_fnu are *data* (set by mock generation or by the
inspection-time power-law fit on real spectra). They are NOT MCMC parameters
in the current pipeline.

Forward model
-------------
forward_model_uJy(...) does, in order:
    1. continuum in uJy on the observed grid
    2. convert to f_lambda; add Lya emission line at lam0*(1+dv/c)*(1+z)
       with rest EW [A] and intrinsic FWHM [km/s]
    3. apply T_IGM * [(1-fcov) + fcov * T_DLA]
    4. convert back to uJy
    5. convolve with constant-R LSF
    6. (mocks only) add Gaussian noise calibrated to S/N at rest 1400 A
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.special import wofz

from astropy import constants as const
from astropy import units as u
from astropy.cosmology import Planck18 as COSMO, z_at_value


# ============================================================
# Constants
# ============================================================

c_kms = const.c.to("km/s").value
c_cms = const.c.cgs.value
C_A_PER_S = 2.99792458e18      # speed of light in A/s

k_B = const.k_B.cgs.value
m_p = const.m_p.cgs.value
m_e = const.m_e.cgs.value
e_charge = const.e.esu.value

LYA_LAMBDA_A = 1215.67
lya_lambda_cm = LYA_LAMBDA_A * 1e-8
lya_nu = c_cms / lya_lambda_cm

# Lya atomic parameters
F12 = 0.4162
GAMMA_ALPHA = 6.265e8  # s^-1

X_H_DEFAULT = 0.75

# Default LSF resolving power per JWST/NIRSpec disperser (CAMPFIRE-relevant subset)
R_OBS_BY_GRATING = {
    "PRISM": 100.0,
    "G140M": 1000.0,
    "G140H": 2700.0,
}


# ============================================================
# Filesystem
# ============================================================

def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)


# ============================================================
# Unit conversions
# ============================================================

def uJy_to_flam_A(f_uJy, lam_A):
    """uJy -> erg/s/cm^2/A. Both inputs scalar or array."""
    return C_A_PER_S * np.asarray(f_uJy, float) * 1e-29 / (np.asarray(lam_A, float) ** 2)


def flam_A_to_uJy(f_lam, lam_A):
    """erg/s/cm^2/A -> uJy. Both inputs scalar or array."""
    return np.asarray(f_lam, float) * (np.asarray(lam_A, float) ** 2) / (C_A_PER_S * 1e-29)


# ============================================================
# Magnitudes <-> continuum amplitude
# ============================================================

def Muv_to_A1500_uJy(Muv, z):
    """Absolute UV magnitude -> observed continuum f_nu at rest 1500 A, in uJy."""
    DM = float(COSMO.distmod(float(z)).value)
    m_AB = float(Muv) + DM - 2.5 * np.log10(1.0 + float(z))
    return 10.0 ** (-0.4 * (m_AB - 23.9))


def A1500_uJy_to_Muv(A_1500_uJy, z):
    """Inverse of Muv_to_A1500_uJy."""
    m_AB = 23.9 - 2.5 * np.log10(float(A_1500_uJy))
    DM = float(COSMO.distmod(float(z)).value)
    return m_AB - DM + 2.5 * np.log10(1.0 + float(z))


def pwl_v1_to_A1500_beta(pwl_a, pwl_b):
    """v1 form f_nu_uJy(lam_um) = 10^pwl_b * lam_um^pwl_a  ->  (A_1500_uJy, beta_fnu)."""
    A_1500_uJy = (10.0 ** float(pwl_b)) * (0.15 ** float(pwl_a))
    beta_fnu = float(pwl_a)
    return float(A_1500_uJy), beta_fnu


# ============================================================
# Continuum
# ============================================================

def powerlaw_continuum_uJy(lam_rest_A, A_1500_uJy, beta_fnu):
    """f_nu(lambda_rest_A) = A_1500_uJy * (lambda_rest_A/1500)^beta_fnu, in uJy."""
    lam = np.asarray(lam_rest_A, float)
    return float(A_1500_uJy) * (lam / 1500.0) ** float(beta_fnu)


# ============================================================
# Voigt cross section and DLA
# ============================================================

def sigma_alpha_voigt(nu, T):
    """Lya Voigt absorption cross section [cm^2]. nu in Hz, T in K."""
    nu = np.asarray(nu, float)
    T = float(T)

    v_th = np.sqrt(2.0 * k_B * T / m_p)
    delta_nu_D = (v_th / c_cms) * lya_nu

    x = (nu - lya_nu) / delta_nu_D
    a = GAMMA_ALPHA / (4.0 * np.pi * delta_nu_D)
    H = np.real(wofz(x + 1j * a)) / np.sqrt(np.pi)

    return (
        np.sqrt(np.pi) * e_charge ** 2 / (m_e * c_cms) * F12 / delta_nu_D * H
    )


def tau_dla(lam_obs_A, logNHI, z, T_DLA=1.0e4):
    lam_obs_A = np.asarray(lam_obs_A, float)
    lam_rest_A = lam_obs_A / (1.0 + float(z))
    nu = c_cms / (lam_rest_A * 1e-8)
    sigma = sigma_alpha_voigt(nu, T_DLA)
    return (10.0 ** float(logNHI)) * sigma


def transmission_dla(lam_obs_A, logNHI, z, T_DLA=1.0e4):
    return np.exp(-tau_dla(lam_obs_A=lam_obs_A, logNHI=logNHI, z=z, T_DLA=T_DLA))


# ============================================================
# IGM damping wing
# ============================================================

def n_H_proper(z, X_H=X_H_DEFAULT):
    """Proper hydrogen number density [cm^-3] at z, scalar or array."""
    z_arr = np.asarray(z, float)
    rho_crit0 = COSMO.critical_density0.cgs.value
    rho_b0 = COSMO.Ob0 * rho_crit0
    out = float(X_H) * rho_b0 * (1.0 + z_arr) ** 3 / m_p
    return float(out) if np.ndim(z_arr) == 0 else out


def z_edge_from_Rbub(R_bub_cMpc, z_source, R_eps=1.0e-3):
    R_bub_cMpc = max(float(R_bub_cMpc), float(R_eps))
    chi_source = COSMO.comoving_distance(float(z_source)).to_value(u.Mpc)
    chi_edge = max(chi_source - R_bub_cMpc, 1.0e-6)
    return float(z_at_value(
        COSMO.comoving_distance, chi_edge * u.Mpc, zmin=0.0, zmax=float(z_source)
    ))


def tau_igm_damping_wing(
    lam_obs_A,
    z_source,
    R_bub_cMpc,
    xHI_IGM=1.0,
    T_IGM=1.0e4,
    n_z=4000,
    R_eps=1.0e-3,
    X_H=X_H_DEFAULT,
):
    """Miralda-Escude 98 style LOS integral from z=0 to z_edge."""
    lam_obs_A = np.asarray(lam_obs_A, float)

    z_edge = z_edge_from_Rbub(R_bub_cMpc, z_source, R_eps=R_eps)
    z_grid = np.linspace(0.0, z_edge, int(n_z), dtype=float)

    dl_dz_cm = (c_cms / COSMO.H(z_grid).cgs.value) / (1.0 + z_grid)
    nHI = float(xHI_IGM) * n_H_proper(z_grid, X_H=X_H)

    lam_local_A = lam_obs_A[None, :] / (1.0 + z_grid[:, None])
    nu_local = c_cms / (lam_local_A * 1e-8)
    sigma = sigma_alpha_voigt(nu_local, T_IGM)

    integrand = nHI[:, None] * sigma * dl_dz_cm[:, None]
    trapz = getattr(np, "trapezoid", getattr(np, "trapz", None))
    return trapz(integrand, x=z_grid, axis=0)


def transmission_igm(
    lam_obs_A,
    R_bub_cMpc,
    z,
    xHI_IGM=1.0,
    T_IGM=1.0e4,
    n_z=4000,
    R_eps=1.0e-3,
    X_H=X_H_DEFAULT,
    igm_lut=None,
):
    if igm_lut is None:
        tau = tau_igm_damping_wing(
            lam_obs_A=lam_obs_A,
            z_source=z,
            R_bub_cMpc=R_bub_cMpc,
            xHI_IGM=xHI_IGM, T_IGM=T_IGM,
            n_z=n_z, R_eps=R_eps, X_H=X_H,
        )
        return np.exp(-tau)
    return transmission_igm_from_lut(lam_obs_A, R_bub_cMpc, igm_lut)


# ============================================================
# Total transmission (v2 fcov physics, kept)
# ============================================================

def total_transmission(
    lam_obs_A,
    R_bub_cMpc,
    logNHI,
    fcov,
    z,
    xHI_IGM=1.0,
    T_IGM=1.0e4,
    T_DLA=1.0e4,
    n_z_igm=4000,
    R_eps=1.0e-3,
    X_H=X_H_DEFAULT,
    igm_lut=None,
):
    """T = T_IGM * [(1-fcov) + fcov * T_DLA]. Unitless."""
    fcov = float(fcov)
    T_igm = transmission_igm(
        lam_obs_A=lam_obs_A, R_bub_cMpc=R_bub_cMpc, z=z,
        xHI_IGM=xHI_IGM, T_IGM=T_IGM,
        n_z=n_z_igm, R_eps=R_eps, X_H=X_H,
        igm_lut=igm_lut,
    )
    T_dla = transmission_dla(
        lam_obs_A=lam_obs_A, logNHI=logNHI, z=z, T_DLA=T_DLA,
    )
    return T_igm * ((1.0 - fcov) + fcov * T_dla)


# ============================================================
# Intrinsic spectrum (continuum + Lya emission), in uJy
# ============================================================

def intrinsic_spectrum_uJy(
    lam_obs_A,
    A_1500_uJy,
    beta_fnu,
    EW,
    dv_kms,
    z,
    line_fwhm_kms=250.0,
):
    """Continuum + Lya emission line, in uJy on the observed grid."""
    lam_obs_A = np.asarray(lam_obs_A, float)
    lam_rest_A = lam_obs_A / (1.0 + float(z))

    # Continuum: build in uJy, convert to f_lam to add line cleanly via EW.
    f_uJy_cont = powerlaw_continuum_uJy(lam_rest_A, A_1500_uJy, beta_fnu)
    f_lam_cont = uJy_to_flam_A(f_uJy_cont, lam_obs_A)

    # Lya line in observed-frame f_lam.
    lam0_rest_A = LYA_LAMBDA_A * (1.0 + float(dv_kms) / c_kms)
    lam0_obs_A = lam0_rest_A * (1.0 + float(z))
    sigma_obs_A = (float(line_fwhm_kms) / 2.355) * lam0_obs_A / c_kms

    f_lam_at_line = float(np.interp(lam0_obs_A, lam_obs_A, f_lam_cont))
    area_obs_flam = float(EW) * (1.0 + float(z)) * f_lam_at_line

    gauss = np.exp(-0.5 * ((lam_obs_A - lam0_obs_A) / sigma_obs_A) ** 2)
    gauss /= (np.sqrt(2.0 * np.pi) * sigma_obs_A)
    line_flam = area_obs_flam * gauss

    f_lam_total = f_lam_cont + line_flam
    return flam_A_to_uJy(f_lam_total, lam_obs_A)


# ============================================================
# Instrumental LSF
# ============================================================

def convolve_with_R(lam_obs_A, flux, R_obs):
    """Constant-R Gaussian LSF. R_obs may be scalar or per-pixel array (treated as median)."""
    lam_obs_A = np.asarray(lam_obs_A, float)
    flux = np.asarray(flux, float)

    if np.ndim(R_obs) == 0:
        R = float(R_obs)
    else:
        R = float(np.median(R_obs))

    if len(lam_obs_A) < 4 or not np.isfinite(R) or R <= 0:
        return flux.copy()

    lnlam = np.log(lam_obs_A)
    lnlam_uniform = np.linspace(lnlam.min(), lnlam.max(), len(lam_obs_A))
    flux_uniform = np.interp(lnlam_uniform, lnlam, flux)

    dln = float(np.median(np.diff(lnlam_uniform)))
    sigma_lnlam = (1.0 / R) / 2.355
    sigma_pix = sigma_lnlam / dln

    flux_conv_uniform = gaussian_filter1d(flux_uniform, sigma_pix, mode="nearest")
    return np.interp(lnlam, lnlam_uniform, flux_conv_uniform)


# ============================================================
# Noise
# ============================================================

def add_noise_from_snr1400(lam_obs_A, flux_uJy, snr, z, rest_ref_A=1400.0, rng=None):
    """Constant-sigma Gaussian noise calibrated so S/N at rest 1400 A = snr."""
    lam_obs_A = np.asarray(lam_obs_A, float)
    flux_uJy = np.asarray(flux_uJy, float)

    lam_ref_obs = float(rest_ref_A) * (1.0 + float(z))
    f_ref = float(np.interp(lam_ref_obs, lam_obs_A, flux_uJy))
    sigma = abs(f_ref) / max(float(snr), 1e-12)

    err = np.full_like(flux_uJy, sigma)
    if rng is None:
        rng = np.random.default_rng()
    noisy = flux_uJy + rng.normal(0.0, sigma, size=len(flux_uJy))
    return noisy, err


def measure_sn_1400(wl_obs_um, fnu, fnu_err, z, win_rest_A=(1380.0, 1420.0)):
    """Median flux, median noise, and S/N in a rest-frame window around 1400 A.

    Designed to be called on the native (unbinned) spectrum so the reported
    S/N is the rawest per-native-pixel quality measure for that source.

    Parameters
    ----------
    wl_obs_um : array
        Observed wavelength in micrometers.
    fnu : array
        Flux density in microjanskies, same shape as wl_obs_um.
    fnu_err : array
        1-sigma error on fnu, same shape.
    z : float
        Source redshift.
    win_rest_A : (float, float)
        Rest-frame window [lo, hi] in Angstroms. Default (1380, 1420) is
        away from Lya, C IV, and Si IV.

    Returns
    -------
    dict with keys:
        flux_1400   : median(fnu) in window  [uJy]    (NaN if no pixels)
        noise_1400  : median(fnu_err) in window [uJy] (NaN if no pixels)
        sn_1400     : flux_1400 / noise_1400          (NaN if no pixels)
        n_pix_1400  : number of valid native pixels used
    """
    out = dict(flux_1400=np.nan, noise_1400=np.nan, sn_1400=np.nan, n_pix_1400=0)
    z = float(z)
    if not np.isfinite(z):
        return out

    wl = np.asarray(wl_obs_um, float)
    fn = np.asarray(fnu, float)
    fe = np.asarray(fnu_err, float)
    if wl.size == 0:
        return out

    wl_rest_A = (wl * 1e4) / (1.0 + z)
    lo, hi = float(win_rest_A[0]), float(win_rest_A[1])
    mask = (wl_rest_A >= lo) & (wl_rest_A <= hi)
    mask &= np.isfinite(fn) & np.isfinite(fe) & (fe > 0)
    n = int(np.count_nonzero(mask))
    out["n_pix_1400"] = n
    if n == 0:
        return out

    f_med = float(np.median(fn[mask]))
    e_med = float(np.median(fe[mask]))
    out["flux_1400"] = f_med
    out["noise_1400"] = e_med
    if np.isfinite(e_med) and e_med > 0:
        out["sn_1400"] = float(f_med / e_med)
    return out


# ============================================================
# Full forward model
# ============================================================

def forward_model_uJy(
    lam_obs_A,
    A_1500_uJy,
    beta_fnu,
    EW,
    dv_kms,
    R_bub_cMpc,
    logNHI,
    fcov,
    z,
    R_obs,
    snr=None,
    igm_lut=None,
    xHI_IGM=1.0,
    T_IGM=1.0e4,
    T_DLA=1.0e4,
    n_z_igm=4000,
    R_eps=1.0e-3,
    X_H=X_H_DEFAULT,
    line_fwhm_kms=250.0,
    rng=None,
):
    """
    Compute a model spectrum on the given observed wavelength grid, in uJy.

    Returns (flux_uJy, err_uJy_or_None). If snr is given, Gaussian noise is
    added and an err array is returned; otherwise err is None and flux is
    the noiseless model.
    """
    lam_obs_A = np.asarray(lam_obs_A, float)

    f_uJy_intr = intrinsic_spectrum_uJy(
        lam_obs_A=lam_obs_A,
        A_1500_uJy=A_1500_uJy,
        beta_fnu=beta_fnu,
        EW=EW,
        dv_kms=dv_kms,
        z=z,
        line_fwhm_kms=line_fwhm_kms,
    )

    T = total_transmission(
        lam_obs_A=lam_obs_A,
        R_bub_cMpc=R_bub_cMpc,
        logNHI=logNHI,
        fcov=fcov,
        z=z,
        xHI_IGM=xHI_IGM, T_IGM=T_IGM, T_DLA=T_DLA,
        n_z_igm=n_z_igm, R_eps=R_eps, X_H=X_H,
        igm_lut=igm_lut,
    )

    f_uJy_abs = f_uJy_intr * T
    f_uJy_conv = convolve_with_R(lam_obs_A, f_uJy_abs, R_obs)

    err = None
    if snr is not None:
        f_uJy_conv, err = add_noise_from_snr1400(
            lam_obs_A, f_uJy_conv, snr, z, rest_ref_A=1400.0, rng=rng,
        )
    return f_uJy_conv, err


# ============================================================
# Spectrum I/O (single schema for mocks and real data)
# ============================================================

def save_spectrum(path, wl_obs_um, fl_uJy, flerr_uJy, meta):
    """Save a spectrum npz with the canonical schema."""
    path = Path(path)
    ensure_dir(path.parent)
    np.savez_compressed(
        path,
        wl_obs_um=np.asarray(wl_obs_um, float),
        fl_uJy=np.asarray(fl_uJy, float),
        flerr_uJy=np.asarray(flerr_uJy, float) if flerr_uJy is not None else np.array([]),
        meta_json=json.dumps(meta),
    )


def load_spectrum(path):
    """Return (wl_obs_um, fl_uJy, flerr_uJy, meta_dict)."""
    d = np.load(path, allow_pickle=True)
    meta = json.loads(str(d["meta_json"]))
    err = d["flerr_uJy"]
    err = None if err.size == 0 else np.asarray(err, float)
    return (
        np.asarray(d["wl_obs_um"], float),
        np.asarray(d["fl_uJy"], float),
        err,
        meta,
    )


# ============================================================
# IGM LUT helpers
# ============================================================

def build_igm_lut(
    lam_obs_A,
    z_source,
    R_grid_cMpc,
    xHI_IGM=1.0,
    T_IGM=1.0e4,
    n_z=4000,
    R_eps=1.0e-3,
    X_H=X_H_DEFAULT,
):
    """Pre-compute tau_igm(R_bub, lambda_obs) on a grid for one z_source."""
    lam_obs_A = np.asarray(lam_obs_A, float)
    R_grid_cMpc = np.asarray(R_grid_cMpc, float)
    tau_grid = []
    for Rb in R_grid_cMpc:
        tau = tau_igm_damping_wing(
            lam_obs_A=lam_obs_A,
            z_source=z_source,
            R_bub_cMpc=Rb,
            xHI_IGM=xHI_IGM, T_IGM=T_IGM,
            n_z=n_z, R_eps=R_eps, X_H=X_H,
        )
        tau_grid.append(tau)
    return {
        "lam_obs_A": lam_obs_A,
        "z_source": float(z_source),
        "R_grid_cMpc": R_grid_cMpc,
        "tau_grid": np.asarray(tau_grid, float),
        "xHI_IGM": float(xHI_IGM),
        "T_IGM": float(T_IGM),
        "n_z": int(n_z),
        "R_eps": float(R_eps),
        "X_H": float(X_H),
    }


def save_igm_lut(lut, path):
    path = Path(path)
    ensure_dir(path.parent)
    meta = {k: v for k, v in lut.items() if k not in ("lam_obs_A", "R_grid_cMpc", "tau_grid")}
    np.savez_compressed(
        path,
        lam_obs_A=np.asarray(lut["lam_obs_A"], float),
        R_grid_cMpc=np.asarray(lut["R_grid_cMpc"], float),
        tau_grid=np.asarray(lut["tau_grid"], float),
        meta_json=json.dumps(meta),
    )


def load_igm_lut(path):
    d = np.load(path, allow_pickle=True)
    meta = json.loads(str(d["meta_json"]))
    return dict(
        lam_obs_A=np.asarray(d["lam_obs_A"], float),
        R_grid_cMpc=np.asarray(d["R_grid_cMpc"], float),
        tau_grid=np.asarray(d["tau_grid"], float),
        z_source=float(meta["z_source"]),
        xHI_IGM=float(meta["xHI_IGM"]),
        T_IGM=float(meta["T_IGM"]),
        n_z=int(meta["n_z"]),
        R_eps=float(meta["R_eps"]),
        X_H=float(meta["X_H"]),
    )


def validate_lut_against_cfg(lut, cfg_igm_model, tol_z=0.05):
    """Raise if a loaded LUT was built with different physics than cfg asks for."""
    errors = []
    for k in ("xHI_IGM", "T_IGM", "X_H"):
        if not np.isclose(float(lut[k]), float(cfg_igm_model[k])):
            errors.append(f"  {k}: LUT={lut[k]} vs cfg={cfg_igm_model[k]}")
    if int(lut["n_z"]) != int(cfg_igm_model["n_z_igm"]):
        errors.append(f"  n_z: LUT={lut['n_z']} vs cfg={cfg_igm_model['n_z_igm']}")
    if errors:
        raise RuntimeError("IGM LUT physics does not match cfg igm_model:\n" + "\n".join(errors))


def interpolate_tau_igm_from_lut(lam_obs_A, R_bub_cMpc, lut):
    lam_obs_A = np.asarray(lam_obs_A, float)
    R_bub_cMpc = float(R_bub_cMpc)

    lam_lut = np.asarray(lut["lam_obs_A"], float)
    R_grid = np.asarray(lut["R_grid_cMpc"], float)
    tau_grid = np.asarray(lut["tau_grid"], float)

    logR_grid = np.log10(R_grid)
    logR_eval = np.log10(np.clip(R_bub_cMpc, R_grid.min(), R_grid.max()))

    hi = int(np.clip(np.searchsorted(logR_grid, logR_eval, side="right"), 1, len(logR_grid) - 1))
    lo = hi - 1
    x0, x1 = logR_grid[lo], logR_grid[hi]
    w = 0.0 if x1 == x0 else (logR_eval - x0) / (x1 - x0)

    tau_on_lut_grid = (1.0 - w) * tau_grid[lo, :] + w * tau_grid[hi, :]

    if len(lam_obs_A) == len(lam_lut) and np.allclose(lam_obs_A, lam_lut, rtol=0, atol=1e-8):
        return tau_on_lut_grid
    return np.interp(lam_obs_A, lam_lut, tau_on_lut_grid)


def transmission_igm_from_lut(lam_obs_A, R_bub_cMpc, lut):
    return np.exp(-interpolate_tau_igm_from_lut(lam_obs_A, R_bub_cMpc, lut))


# ============================================================
# Posterior helpers
# ============================================================

def highest_density_interval(samples, mass=0.68):
    x = np.asarray(samples, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan, np.nan
    if len(x) == 1:
        return float(x[0]), float(x[0])
    x = np.sort(x)
    mass = float(np.clip(mass, 1e-6, 0.999999))
    m = max(1, int(np.floor(mass * len(x))))
    widths = x[m:] - x[:-m]
    j = int(np.argmin(widths))
    return float(x[j]), float(x[j + m])


def estimate_mode_1d(samples, bounds=None, bins=80, smooth_sigma=1.25):
    x = np.asarray(samples, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan
    if bounds is None:
        lo, hi = np.nanpercentile(x, [0.5, 99.5])
    else:
        lo, hi = map(float, bounds)
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return float(np.nanmedian(x))
    hist, edges = np.histogram(x, bins=int(bins), range=(lo, hi), density=True)
    if smooth_sigma and smooth_sigma > 0:
        hist = gaussian_filter1d(hist.astype(float), float(smooth_sigma), mode="nearest")
    centers = 0.5 * (edges[:-1] + edges[1:])
    return float(centers[int(np.argmax(hist))])


def classify_boundary_pileup(samples, bounds, frac=0.15, edge_frac=0.05):
    x = np.asarray(samples, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return False, False
    lo, hi = map(float, bounds)
    width = hi - lo
    if width <= 0:
        return False, False
    edge = edge_frac * width
    return bool(np.mean(x <= lo + edge) >= frac), bool(np.mean(x >= hi - edge) >= frac)


# ============================================================
# Lya EW prior (Tang+24, retained from v2 for bsd scripts)
# ============================================================

def pW_Tang(Muv, W):
    if Muv <= -19.0:
        mu, sigma = 2.30, 1.75
    elif Muv >= -18.0:
        mu, sigma = 3.30, 0.99
    else:
        mu, sigma = 2.77, 1.51

    W = np.asarray(W, float)
    p = np.zeros_like(W)
    mask = W > 0.0
    Wm = W[mask]
    p[mask] = (
        np.exp(-(np.log(Wm) - mu) ** 2 / (2 * sigma ** 2))
        / (np.sqrt(2 * np.pi) * sigma * Wm)
    )
    return p


def make_muvlim_tag(muv_lim: float) -> str:
    return f"Muvlim{abs(float(muv_lim)):.1f}"