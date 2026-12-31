"""Mock spectra made with the same forward model that the fitter uses.

A mock is the model evaluated at known parameters on a realistic detector
pixel grid, plus Gaussian noise. Because generation and fitting share one
model, a recovery test measures what the data can constrain; it does not test
whether the model describes real sightlines.

The mock is rendered with the full model (LSF and pixel average) over a
wider range than the fit window, so its fine grid is not the fit's grid, and
pixels between the end of the fit window and the end of ``model_window_A`` are
rendered in full where the fit evaluates them at the pixel centre. Both
differences are far below the noise (tests/test_model.py).
"""

from __future__ import annotations

import numpy as np

from .constants import c_kms
from .halo import vcirc_from_Muv
from .lsf import R_NOMINAL, load_dispersion, resolution_curve
from .model import DampingWingModel
from .spectrum import Muv_to_A1500_uJy, powerlaw_continuum_uJy


def detector_pixel_grid(grating, lam_min_um, lam_max_um):
    """Pixel-centre wavelengths [um] of a NIRSpec disperser, one detector pixel
    per step, from the tabulated dispersion d(lambda)/d(pixel)."""
    w, dlds, _ = load_dispersion(grating)
    lam = [float(lam_min_um)]
    while lam[-1] < lam_max_um:
        lam.append(lam[-1] + float(np.interp(lam[-1], w, dlds)))
    return np.array(lam)


def make_mock_spectrum(theta, z, Muv, snr, grating="prism", lsf_scale=None, beta_fnu=0.0,
                       rest_range_A=(1080.0, 2350.0), model_window_A=(1090.0, 1450.0),
                       vcirc=None, dvsys_kms=0.0, rng=None, wl_um=None, R=None, grating_label=None,
                       noise_factor=None, add_noise=True, **model_kw):
    """One noisy mock spectrum.

    theta : (EW, DV, logD, logNHI, fcov).
    snr   : signal-to-noise per detector pixel of the unabsorbed continuum at
            rest 1400 A. Noise is white with constant sigma. A strong local
            absorber lowers the flux at 1400 A (to 0.85 of the continuum for
            N_HI = 1e23 cm^-2 and full covering, 0.2 for 1e24), so the S/N
            measured on such a mock (spectrum.measure_sn_pix_1400) is lower by
            that factor.
    lsf_scale : None uses the fixed resolving power of the disperser
            (lsf.R_NOMINAL: 100 for PRISM, 1000 for G140M); a number uses the
            tabulated R(lambda) times that factor.
    model_window_A : rest range rendered with the full forward model (LSF and
            pixel averaging). It must contain every fit window the mock will
            be fitted in. Redward of it the model's continuum-pixel branch is
            used: continuum times the IGM and DLA transmission at the pixel
            centre, so the continuum region carries the same weak absorption a
            real spectrum would. Blueward of it the flux is zero.
    vcirc : None (no line cut), "mason18" (v_circ of the halo from Muv and z,
            halo.vcirc_from_Muv) or a number in km/s; see DampingWingModel.
    dvsys_kms : offset of the true systemic redshift from the catalogue one,
            dvsys = c (z_true - z_cat) / (1 + z_cat). The mock is rendered at
            z_true = z; meta["z"] is the catalogue value z_cat, and
            meta["dvsys_true_kms"] holds the offset.
    wl_um : pixel-centre wavelengths [um] to use instead of the detector grid of
            ``grating`` (e.g. setups.pixel_grid). R : resolving power to use
            instead of the disperser's (needed when grating has no table).
            grating_label : the meta["grating"] value (default: grating upper case).
    noise_factor : per-pixel multiplier of sigma (e.g. setups.sky_noise_factor);
            snr is then the S/N where the factor is 1. The noise is
            sigma * factor * N(0, 1) from rng, so mocks made with the same rng
            seed at different snr share one unit-noise vector (paired noise).
    add_noise : False returns the noiseless model with the error array of snr
            (for noiseless-recovery tests).
    Other keywords (e.g. xHI_bubble) go to DampingWingModel.

    Returns (wl_obs_um, fl_uJy, flerr_uJy, meta). meta holds the true
    continuum (A_1500_uJy, beta_fnu) and the true parameters.
    """
    rng = np.random.default_rng() if rng is None else rng
    opz = 1.0 + float(z)
    if wl_um is None:
        wl_um = detector_pixel_grid(grating, rest_range_A[0] * opz * 1e-4, rest_range_A[1] * opz * 1e-4)
    wl_um = np.asarray(wl_um, float)
    A_1500 = Muv_to_A1500_uJy(Muv, z)
    if R is None:
        R = float(R_NOMINAL[str(grating).upper()]) if lsf_scale is None else resolution_curve(grating, lsf_scale)
    if isinstance(vcirc, str) and vcirc.lower() == "mason18":
        vcirc = float(vcirc_from_Muv(Muv, z))
    model_kw.setdefault("vcirc_kms", vcirc)
    model = DampingWingModel(wl_um * 1e4, z, A_1500, beta_fnu, R=R, fit_window=model_window_A,
                             cont_window=(model_window_A[1], rest_range_A[1] + 1.0), **model_kw)
    EW, DV, logD, logNHI, fcov = (float(t) for t in theta)

    flux = np.zeros_like(wl_um)
    flux[model.in_fit] = model([EW, DV, logD, logNHI, fcov])

    sigma = float(powerlaw_continuum_uJy(1400.0, A_1500, beta_fnu)) / float(snr)
    sig_pix = sigma * (np.ones_like(flux) if noise_factor is None else np.asarray(noise_factor, float))
    noisy = flux + sig_pix * rng.standard_normal(size=flux.shape) if add_noise else flux.copy()
    z_cat = (1.0 + float(z)) / (1.0 + float(dvsys_kms) / c_kms) - 1.0
    meta = dict(z=float(z_cat), z_true=float(z), dvsys_true_kms=float(dvsys_kms),
                vcirc_kms=model.vcirc_kms, grating=str(grating_label or grating).upper(), A_1500_uJy=float(A_1500),
                beta_fnu=float(beta_fnu), Muv=float(Muv), snr_target=float(snr),
                EW=EW, dv=DV, D_bub=10.0 ** logD, logNHI=logNHI, fcov=fcov,
                R_obs=float(model.R_at_lya), lsf_scale=None if lsf_scale is None else float(lsf_scale))
    return wl_um, noisy, sig_pix, meta
