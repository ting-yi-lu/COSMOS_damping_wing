"""MCMC fit of the damping-wing model to one spectrum.

Command line (same outputs as the legacy final_03_fit_single_spec.py):

    python -m dampingwing.fit --spec X.npz --cfg cfg.yml --outdir out/

Config keys (YAML). The legacy configs still work (``logRbub`` is read as
``logD``); the second block is new and optional.

    fit_window: {rest_min_A, rest_max_A}
    priors:     {EW, DV, logD, logNHI, fcov}   each [lo, hi]. With the default
                log-normal priors the lower bounds of EW and DV are raised to
                1e-3 A and 1 km/s, which removes less than 1e-6 of the prior.
    line:       {fwhm_kms}
    igm_model:  {xHI_IGM, T_DLA, X_H, D_eps}
    sampler:    {nwalkers, nsteps, nburn, thin, seed, moves: mixed | stretch}
                seed fixes both the starting positions and the proposals; it is
                combined with the spectrum id, so every spectrum gets its own
                stream (seed_per_spectrum: false switches that off).

    priors:     {EW_dist: tang24 | flat, DV_dist: mason18 | flat, beta: [-5, 3]}
                any other key or name raises an error (a misspelt one would
                otherwise switch a prior on or off unnoticed).
    continuum:  {mode: joint | fixed, window_A: [1350, 2300], min_snr: 2,
                 shape: powerlaw | turnover | dip}   (shape: continuum_shape; default powerlaw)
                a spectrum whose power-law amplitude is below min_snr sigma is
                not fitted: run_fit raises NoContinuumError.
    muv:        {source: photometry | spectrum}       photometry is the default
                photometry: M_UV is meta["Muv"], measured from photometry; a
                spectrum without it falls back to the spectrum (run_info
                Muv_source says which was used). spectrum: M_UV from the
                linear continuum fit (the old default).
    igm_model:  {z_end: 5.3, profile: bach_lee2015, xHI_bubble: 0}
    lsf:        {mode: constant | curve, scale: 1.4}
    model:      {hires_dlam_rest_A: 0.2}
    sampler:    {kind: nautilus | emcee}             nautilus is the default
                nautilus: {n_live: 2000, n_eff: 5000, n_networks: 1,
                           n_samples: 40000, n_like_max: 2000000, timeout_sec}
                emcee:    {min_steps_per_tau: 50, max_nsteps, burn_rounds: 3,
                           prune: true}              (see sampling.py)
    line:       {absorbed_by_local_gas: true}
    igm_model:  {v_DLA_kms: 0}

    likelihood: {covariance: diagonal}               the only one implemented
    line:       {vcirc: none | mason18 | <km/s>}   none when absent
    z_offset:   {marginalise: false, sigma_kms: null,
                 sigma_default_kms: {PRISM: 200, default: 50}}   (config: 240)
                marginalise: true samples dvsys, the offset of the true systemic
                redshift from meta["z"] [km/s], with a Gaussian prior of
                width sigma_kms truncated at 5 sigma. The width is, in order:
                meta["z_err"] (redshift units, converted), meta["dvsys_err_kms"],
                sigma_kms, sigma_default_kms[grating], sigma_default_kms.default.
                The old name of marginalise, fit, is still read. The redshift is
                not "fitted": the D posterior is marginalised over it.

Line cut at the circular velocity (line.vcirc). "mason18": the line flux
below v_circ of the halo is removed and the line rescaled to keep its EW, as
in Mason et al. 2018. v_circ comes from M_UV (the same M_UV as the line
priors) through the Mason+15 halo mass (halo.py), and is fixed per spectrum.
A number fixes v_circ in km/s.

M_UV. The line priors and the line cut need the galaxy's M_UV, and by default
(muv.source: photometry) it is meta["Muv"], measured from photometry. The
spectrum's flux scale is never used for it, so slit losses do not enter: in
the fit they only rescale (and, if chromatic, tilt) the continuum, which A1500
and beta absorb. Without meta["Muv"], or with muv.source: spectrum, M_UV comes
from the amplitude of the linear continuum fit (spectrum.A1500_uJy_to_Muv),
which a slit loss of 0.4 mag makes 0.4 mag too faint.

Priors. logD, logNHI and fcov are flat on their ranges. EW_dist "tang24"
(default) is the log-normal of Tang et al. 2024 for the galaxy's M_UV;
DV_dist "mason18" (default) is the log-normal of Mason et al. 2018 for its
M_UV and redshift. Both are truncated to the [lo, hi] range, and "flat"
restores a flat prior. See priors.py.

Continuum. continuum.mode "joint" (default) fits the amplitude A1500 and the
slope beta together with the other five parameters; the likelihood then also
covers the continuum window (the window stored at inspection in the spectrum
metadata, else continuum.window_A). A linear-flux fit in that window gives the
starting point, the A1500 prior range and the 2 sigma cut (and M_UV only
when there is no photometric one, see above). "fixed" holds the continuum at the metadata values,
as the legacy pipeline did.

lsf.mode "constant" (default) uses one fixed resolving power per disperser:
100 for PRISM, 1000 for G140M, 2700 for G140H. "curve" uses the tabulated
NIRSpec R(lambda) times the fixed factor lsf.scale. The resolution is never a
fitted parameter.

igm_model.xHI_bubble: 0 leaves the bubble interior transparent; null absorbs
everything blueward of systemic Lya; a number in between adds the resonant
absorption of that residual neutral fraction; fit makes that fraction a free
parameter (logxHIbub). ``run_fit_interiors`` sets this key from the names in INTERIORS.

Where to change the model. Every physical choice is an argument of
``model.DampingWingModel`` that ``build_model`` fills from the config, so a
variant needs a config key, not new code: the resolving power (lsf), the line
width and whether the local absorber also absorbs the line (line), the
neutral fraction beyond the edge, the end of reionization, the cross-section,
the bubble interior and the velocity of the local absorber (igm_model). A new
*free* parameter needs three edits: its name in ``model.PARAM_NAMES`` (or a new
list like ``CONT_NAMES``), its use in ``DampingWingModel._absorbed``, and its
range in ``_bounds``. The sampler is chosen by ``sampler.kind``.

Bubble-size limits
------------------
The upper prior bound on logD is lowered, per spectrum, to the largest
bubble the model can represent (no neutral gas left before z_end). The
summary then says whether the posterior is a measurement, a lower limit, an
upper limit or unconstrained (see stats.classify_constraint), gives the number
to quote for that kind (``logD_quote``, see stats.quote_constraint) and the
marginal likelihood of logD on a grid (``logD_likelihood``); run_info records
the sensitivity ceiling of the spectrum, the sampler diagnostics and the
best-fit chi-square.
"""

from __future__ import annotations

import argparse
import json
import zlib
from pathlib import Path

import numpy as np

from .continuum import fit_powerlaw_linear
from .igm import Z_END_DEFAULT
from .io import load_spectrum
from .lsf import GRATINGS, R_NOMINAL, resolution_curve
from .halo import vcirc_from_Muv
from .model import BUB_NAMES, CONT_NAMES, CONT_SHAPES, PARAM_NAMES, SHAPE_NAMES, ZOFF_NAMES, DampingWingModel
from .priors import (SIGMA_V_M18, ln_prior_DV_mason18, ln_prior_EW_tang24, mason18_median_log_dv,
                     tang24_params)
from .spectrum import A1500_uJy_to_Muv
from .sampling import SAMPLERS
from .stats import (classify_boundary_pileup, classify_constraint, estimate_mode_1d,
                    highest_density_interval, marginal_density, prior_width_ratio, quote_constraint)

# Factor applied to the tabulated curve when lsf.mode is "curve". Published
# factors for compact sources: 1/0.7 = 1.43 (Curtis-Lake et al. 2023, Methods),
# ~1.5 (Witstok et al. 2025), R ~ 45 at 1 um (Mason et al. 2025, footnote 4).
LSF_SCALE_DEFAULT = 1.4


def resolve_R(meta, cfg):
    """Resolving power for this spectrum: (R, description).

    Default (lsf.mode "constant"): one fixed value per disperser, 100 for
    PRISM, 1000 for G140M, 2700 for G140H (lsf.R_NOMINAL), or meta["R_obs"]
    when the grating is not known. lsf.mode "curve": the tabulated R(lambda)
    times the fixed factor lsf.scale. The resolution is never fitted.
    """
    lsf = cfg.get("lsf") or {}
    mode = str(lsf.get("mode", "constant")).lower()
    grating = str(meta.get("grating", ""))
    if mode == "curve" and grating.lower() in GRATINGS:
        scale = float(lsf.get("scale", LSF_SCALE_DEFAULT))
        return resolution_curve(grating.lower(), scale=scale), f"curve:{grating.lower()} x{scale:g}"
    R = float(R_NOMINAL[grating.upper()]) if grating.upper() in R_NOMINAL else float(meta["R_obs"])
    return R, f"constant:{R:g}"


CONT_WINDOW_DEFAULT_A = (1350.0, 2300.0)      # the inspector's default window


def continuum_mode(cfg):
    return str((cfg.get("continuum") or {}).get("mode", "joint")).lower()


CONT_DEPTH_DEFAULT = (0.0, 0.6)
LOG_CONT_WIDTH_DEFAULT = (0.5, 2.3)      # w = 3 to 200 A (rest)


def continuum_shape(cfg):
    """continuum.shape: "powerlaw" (default; the continuum is A1500 (lambda/1500)^beta),
    or "turnover" / "dip", which multiply the intrinsic spectrum by a shape near Lya
    with two free parameters, cont_depth (flat on priors.cont_depth, default 0-0.6)
    and log_cont_width (log10 of the e-folding width in rest A, flat on
    priors.log_cont_width, default 0.5-2.3); see model.DampingWingModel. Added
    12 Dec 2026 for the continuum misspecification tests; off by default."""
    shape = str((cfg.get("continuum") or {}).get("shape", "powerlaw")).lower()
    if shape not in CONT_SHAPES:
        raise ValueError(f"continuum.shape {shape!r} is not one of {CONT_SHAPES}")
    return shape


def continuum_window_A(meta, cfg):
    """Rest-frame continuum window [A]: the one stored at inspection, else the config, else the default."""
    lo, hi = meta.get("cont_rest_lo_um"), meta.get("cont_rest_hi_um")
    if lo is not None and hi is not None and np.isfinite(lo) and np.isfinite(hi) and hi > lo:
        return float(lo) * 1.0e4, float(hi) * 1.0e4
    w = (cfg.get("continuum") or {}).get("window_A", CONT_WINDOW_DEFAULT_A)
    return float(w[0]), float(w[1])


def initial_continuum(wl_obs_um, fl_uJy, flerr_uJy, meta, cfg):
    """Linear-flux power-law fit in the continuum window (continuum.fit_powerlaw_linear)."""
    rest = np.asarray(wl_obs_um, float) * 1.0e4 / (1.0 + float(meta["z"]))
    return fit_powerlaw_linear(rest, fl_uJy, flerr_uJy, continuum_window_A(meta, cfg))


def line_vcirc_kms(cfg, Muv, z):
    """v_circ [km/s] for the line cut (line.vcirc), or None for no cut."""
    v = (cfg.get("line") or {}).get("vcirc", None)
    if v is None or str(v).lower() in ("none", "false", "off"):
        return None
    if str(v).lower() == "mason18":
        vc = float(vcirc_from_Muv(Muv, z))
        if not np.isfinite(vc):
            raise ValueError(f"no Mason+15 halo mass for M_UV = {Muv:.2f} at z = {z:.2f}")
        return vc
    return float(v)


MUV_SOURCES = ("photometry", "spectrum")


def muv_source(cfg):
    """muv.source in lower case; a misspelt name raises."""
    src = str((cfg.get("muv") or {}).get("source", "photometry")).lower()
    if src not in MUV_SOURCES:
        raise ValueError(f"muv.source = {src!r} is not one of {list(MUV_SOURCES)}")
    return src


def fit_Muv(meta, cfg, A_1500_uJy):
    """(M_UV, source) for the line priors and the line cut. With muv.source
    photometry (default) M_UV is meta["Muv"], so slit losses in the spectrum do
    not enter; without it, and with muv.source spectrum, it comes from the
    amplitude of the linear continuum fit."""
    phot = meta.get("Muv", None)
    phot = float(phot) if phot is not None else np.nan
    if muv_source(cfg) == "photometry" and np.isfinite(phot):
        return phot, "photometry"
    src = "spectrum" if muv_source(cfg) == "spectrum" else "spectrum (no photometric M_UV)"
    return float(A1500_uJy_to_Muv(A_1500_uJy, float(meta["z"]))), src


def build_model(wl_obs_um, meta, cfg, A_1500_uJy=None, beta_fnu=None):
    """Model for one spectrum. The continuum arguments override the metadata values."""
    igm = cfg.get("igm_model") or {}
    mcfg = cfg.get("model") or {}
    R, _ = resolve_R(meta, cfg)
    A = float(meta["A_1500_uJy"] if A_1500_uJy is None else A_1500_uJy)
    # the fine grid must resolve the spectrum over the whole dvsys prior (+-5 sigma)
    dvsys_max = ZOFF_TRUNCATE_SIGMA * zoffset_sigma_kms(meta, cfg) if fit_zoffset(cfg) else 0.0
    return DampingWingModel(
        lam_pix_A=np.asarray(wl_obs_um, float) * 1.0e4,
        z=float(meta["z"]),
        A_1500_uJy=float(meta["A_1500_uJy"] if A_1500_uJy is None else A_1500_uJy),
        beta_fnu=float(meta["beta_fnu"] if beta_fnu is None else beta_fnu),
        R=R,
        fit_window=(float(cfg["fit_window"]["rest_min_A"]), float(cfg["fit_window"]["rest_max_A"])),
        cont_window=continuum_window_A(meta, cfg) if continuum_mode(cfg) == "joint" else None,
        line_fwhm_kms=float(cfg["line"]["fwhm_kms"]),
        line_absorbed_by_dla=bool(cfg["line"].get("absorbed_by_local_gas", True)),
        vcirc_kms=line_vcirc_kms(cfg, fit_Muv(meta, cfg, A)[0], float(meta["z"])),
        v_DLA_kms=float(igm.get("v_DLA_kms", 0.0)),
        xHI_out=float(igm.get("xHI_IGM", 1.0)),
        z_end=float(igm.get("z_end", Z_END_DEFAULT)),
        profile=str(igm.get("profile", "bach_lee2015")),
        xHI_bubble=0.0 if fit_xbub(cfg) else igm.get("xHI_bubble", 0.0),
        layout=fit_names(cfg),
        T_DLA=float(igm.get("T_DLA", 1.0e4)),
        X_H=float(igm.get("X_H", 0.75)),
        D_eps=float(igm.get("D_eps", 1.0e-3)),
        dl_rest_A=float(mcfg.get("hires_dlam_rest_A", 0.2)),
        dvsys_max_kms=dvsys_max,
        logD_range=tuple(float(v) for v in _prior_range(cfg, "logD")),
        cont_shape=continuum_shape(cfg),
    )


def fit_names(cfg):
    """Names of the sampled parameters, in order."""
    names = PARAM_NAMES + CONT_NAMES if continuum_mode(cfg) == "joint" else PARAM_NAMES
    names = names + SHAPE_NAMES if continuum_shape(cfg) != "powerlaw" else names
    names = names + BUB_NAMES if fit_xbub(cfg) else names
    return names + ZOFF_NAMES if fit_zoffset(cfg) else names


LOGXBUB_RANGE_DEFAULT = (-8.0, -3.0)


def fit_xbub(cfg):
    """igm_model.xHI_bubble: fit samples logxHIbub, a constant x_HI inside the bubble,
    flat on priors.logxHIbub (default -8 to -3: below -7 the interior is transparent,
    above -5 the blue side is absorbed, at z ~ 7)."""
    return str((cfg.get("igm_model") or {}).get("xHI_bubble", 0.0)).lower() == "fit"


ZOFF_SIGMA_DEFAULT_KMS = {"PRISM": 200.0, "default": 50.0}     # fallback; the config sets PRISM 240 (Bunker+24)
ZOFF_TRUNCATE_SIGMA = 5.0


def fit_zoffset(cfg):
    """z_offset.marginalise: sample dvsys with its prior, so the reported posteriors are
    marginalised over the redshift error. The older key z_offset.fit means the same and is
    still read; if both are given they must agree."""
    zc = cfg.get("z_offset") or {}
    if "marginalise" in zc and "fit" in zc and bool(zc["marginalise"]) != bool(zc["fit"]):
        raise ValueError("z_offset.marginalise and the old z_offset.fit disagree; give only marginalise")
    return bool(zc.get("marginalise", zc.get("fit", False)))


def zoffset_sigma_kms(meta, cfg):
    """Width [km/s] of the Gaussian prior on dvsys (see the module docstring)."""
    from .constants import c_kms
    zc = cfg.get("z_offset") or {}
    z_err = meta.get("z_err")
    if z_err is not None and np.isfinite(z_err) and z_err > 0:
        return float(c_kms * float(z_err) / (1.0 + float(meta["z"])))
    v = meta.get("dvsys_err_kms")
    if v is not None and np.isfinite(v) and v > 0:
        return float(v)
    if zc.get("sigma_kms") is not None:
        return float(zc["sigma_kms"])
    d = dict(ZOFF_SIGMA_DEFAULT_KMS, **(zc.get("sigma_default_kms") or {}))
    return float(d.get(str(meta.get("grating", "")).upper(), d["default"]))


def _prior_range(cfg, name):
    pr = cfg["priors"]
    if name == "logD" and "logD" not in pr:
        return pr["logRbub"]                      # legacy configs
    return pr[name]


PRIOR_KEYS = ("EW", "DV", "logD", "logNHI", "fcov", "beta", "EW_dist", "DV_dist", "logRbub", "logxHIbub",
              "cont_depth", "log_cont_width")
LINE_PRIORS = dict(EW_dist=("tang24", "flat"), DV_dist=("mason18", "flat"))


class NoContinuumError(RuntimeError):
    """The continuum of a spectrum is too weak for the fit (continuum.min_snr)."""


def line_prior_names(cfg):
    """(EW_dist, DV_dist) in lower case. A misspelt key or name raises instead of
    silently turning a prior on or off."""
    pr = cfg["priors"]
    unknown = [k for k in pr if k not in PRIOR_KEYS]
    if unknown:
        raise ValueError(f"unknown key(s) in priors: {unknown}; known keys are {list(PRIOR_KEYS)}")
    out = []
    for key, default in (("EW_dist", "tang24"), ("DV_dist", "mason18")):
        name = str(pr.get(key, default)).lower()
        if name not in LINE_PRIORS[key]:
            raise ValueError(f"priors.{key} = {pr.get(key)!r} is not one of {list(LINE_PRIORS[key])}")
        out.append(name)
    return tuple(out)


def _bounds(cfg, model=None, cont0=None, zoff_sigma=None):
    """Prior ranges of the sampled parameters, in order.

    - With a model, the upper bound on logD is capped at the largest distance
      the model can represent.
    - Where a log-normal prior is used the lower bound is kept above zero.
    - Joint continuum: beta is flat on priors.beta (default -5 to 3); A1500 is
      flat from 0 to ten times the linear-fit amplitude (or that amplitude plus
      20 sigma if larger), wide enough not to matter. cont0 is that linear fit.
    - z offset: dvsys within +-5 zoff_sigma.
    """
    b = np.array([_prior_range(cfg, k) for k in PARAM_NAMES], float)
    pr = cfg["priors"]
    ew_dist, dv_dist = line_prior_names(cfg)
    if ew_dist == "tang24":
        b[PARAM_NAMES.index("EW"), 0] = max(b[PARAM_NAMES.index("EW"), 0], 1.0e-3)
    if dv_dist == "mason18":
        b[PARAM_NAMES.index("DV"), 0] = max(b[PARAM_NAMES.index("DV"), 0], 1.0)
    if model is not None:
        i = PARAM_NAMES.index("logD")
        b[i, 1] = min(b[i, 1], np.log10(model.D_model_max_cMpc))
    if continuum_mode(cfg) == "joint":
        if cont0 is None:
            raise ValueError("joint continuum needs the linear-fit continuum for the amplitude range")
        A0, sA = float(cont0["A_1500"]), float(cont0["A_1500_err"])
        b = np.vstack([b, [0.0, max(10.0 * A0, A0 + 20.0 * sA)], pr.get("beta", [-5.0, 3.0])])
    if continuum_shape(cfg) != "powerlaw":
        b = np.vstack([b, pr.get("cont_depth", list(CONT_DEPTH_DEFAULT)),
                       pr.get("log_cont_width", list(LOG_CONT_WIDTH_DEFAULT))])
    if fit_xbub(cfg):
        b = np.vstack([b, pr.get("logxHIbub", list(LOGXBUB_RANGE_DEFAULT))])
    if fit_zoffset(cfg):
        if zoff_sigma is None:
            raise ValueError("z_offset.marginalise needs the prior width zoff_sigma")
        w = ZOFF_TRUNCATE_SIGMA * float(zoff_sigma)
        b = np.vstack([b, [-w, w]])
    return b


COVARIANCES = ("diagonal",)


def covariance_kind(cfg):
    """likelihood.covariance: the noise covariance C of the pixels. Only
    "diagonal" (independent pixels, C = diag sigma_i^2) is implemented; a full
    or banded C enters as ln L = -0.5 [r^T C^-1 r + ln det(2 pi C)], computed
    from a Cholesky factor of C made once per spectrum."""
    kind = str((cfg.get("likelihood") or {}).get("covariance", "diagonal")).lower()
    if kind not in COVARIANCES:
        raise NotImplementedError(f"likelihood.covariance {kind!r}: only {COVARIANCES} is implemented")
    return kind


def prepare_data(flux, err, good):
    """Constant pieces of the likelihood for a diagonal covariance: (index of the
    valid pixels, their flux, inverse variance, and the normalisation
    -0.5 sum ln(2 pi sigma^2))."""
    idx = np.flatnonzero(good)
    var = np.asarray(err, float)[idx] ** 2
    return idx, np.asarray(flux, float)[idx], 1.0 / var, float(-0.5 * np.sum(np.log(2.0 * np.pi * var)))


def log_prior(theta, bounds, line_prior=None, zoff_sigma=None):
    """ln prior up to a constant: flat inside bounds, times the line priors,
    times a Gaussian of width zoff_sigma on dvsys (the last entry) when given.

    line_prior : None for flat priors on EW and DV, or a dict with
    EW_dist, DV_dist, Muv, z (see priors.py)."""
    if np.any(theta < bounds[:, 0]) or np.any(theta > bounds[:, 1]):
        return -np.inf
    lp = 0.0
    if zoff_sigma is not None:
        lp += -0.5 * (float(theta[-1]) / float(zoff_sigma)) ** 2
    if line_prior is not None:
        if line_prior["EW_dist"] == "tang24":
            lp += ln_prior_EW_tang24(theta[0], line_prior["Muv"])
        if line_prior["DV_dist"] == "mason18":
            lp += ln_prior_DV_mason18(theta[1], line_prior["Muv"], line_prior["z"])
    return lp


def ln_prior_normalisation(bounds, names, line_prior=None, zoff_sigma=None):
    """ln of the integral of each prior factor, as ``log_prior`` codes it, over its
    range: {name: ln C_j}. ``log_prior - sum(ln C_j)`` is the normalised prior.

    flat:         C = hi - lo
    EW, tang24:   C = sigma sqrt(2 pi) [Phi(b) - Phi(a)],  a, b = (ln lo - mu)/sigma, (ln hi - mu)/sigma
    DV, mason18:  C = ln(10) sigma sqrt(2 pi) [Phi(b) - Phi(a)],  in log10 DV
    dvsys:        C = sigma sqrt(2 pi) [Phi(hi/sigma) - Phi(lo/sigma)]
    """
    from scipy.special import ndtr
    out = {}
    root = np.sqrt(2.0 * np.pi)
    for j, n in enumerate(names):
        lo, hi = float(bounds[j, 0]), float(bounds[j, 1])
        if n == "EW" and line_prior is not None and line_prior["EW_dist"] == "tang24":
            mu, sg = tang24_params(line_prior["Muv"])
            c = sg * root * (ndtr((np.log(hi) - mu) / sg) - ndtr((np.log(lo) - mu) / sg))
        elif n == "DV" and line_prior is not None and line_prior["DV_dist"] == "mason18":
            mu, sg = mason18_median_log_dv(line_prior["Muv"], line_prior["z"]), SIGMA_V_M18
            c = np.log(10.0) * sg * root * (ndtr((np.log10(hi) - mu) / sg) - ndtr((np.log10(lo) - mu) / sg))
        elif n == "dvsys" and zoff_sigma is not None:
            sg = float(zoff_sigma)
            c = sg * root * (ndtr(hi / sg) - ndtr(lo / sg))
        else:
            c = hi - lo
        out[n] = float(np.log(c))
    return out


def chi_square(theta, model, data):
    """sum_i (d_i - m_i)^2 / sigma_i^2 over the valid pixels. data: ``prepare_data``."""
    idx, d, ivar, _ = data
    r = d - model(theta)[idx]
    return float(np.dot(r * r, ivar))


def log_likelihood(theta, model, data):
    """Gaussian pixels with covariance C,

        ln L = -0.5 [r^T C^-1 r + ln det(2 pi C)],   r = d - m(theta),

    for the diagonal C = diag(sigma_i^2) used now (likelihood.covariance):

        ln L = -0.5 sum_i [(d_i - m_i)^2 / sigma_i^2 + ln(2 pi sigma_i^2)].
    """
    lnl = data[3] - 0.5 * chi_square(theta, model, data)
    return lnl if np.isfinite(lnl) else -np.inf


def log_probability(theta, model, data, bounds, line_prior=None):
    """ln prior + ln likelihood (see ``log_prior`` and ``log_likelihood``)."""
    lp = log_prior(theta, bounds, line_prior)
    return lp + log_likelihood(theta, model, data) if np.isfinite(lp) else -np.inf


def best_fit(samples, model, data, bounds, n_start=40, polish=True):
    """Smallest chi-square inside the prior ranges: (theta, chi2).

    The chain is a sample of the posterior, so its best point misses the
    minimum by about one unit in seven dimensions. The best of ``n_start``
    spread-out samples is therefore polished with a bounded simplex search.
    The priors on the line do not enter: this is the likelihood alone, for
    comparing two fits of the same spectrum.
    """
    from scipy.optimize import minimize

    idx = np.unique(np.linspace(0, len(samples) - 1, max(int(n_start), 1) * 25).astype(int))
    c2 = np.array([chi_square(samples[i], model, data) for i in idx])
    theta0 = np.array(samples[idx[int(np.argmin(c2))]], float)
    if not polish:
        return theta0, float(c2.min())
    lo, hi = bounds[:, 0], bounds[:, 1]

    def f(t):
        if np.any(t < lo) or np.any(t > hi):
            return 1.0e300
        return chi_square(t, model, data)

    r = minimize(f, theta0, method="Nelder-Mead",
                 options=dict(xatol=1e-4, fatol=1e-3, maxfev=4000, adaptive=True,
                              initial_simplex=theta0 + np.vstack([np.zeros(len(theta0)),
                                                                  np.diag(0.02 * (hi - lo))])))
    return (np.asarray(r.x, float), float(r.fun)) if r.fun < c2.min() else (theta0, float(c2.min()))


def split_half_shift(chain_1d):
    """Median of the second half of a chain minus that of the first half, in
    units of the posterior standard deviation. chain_1d has shape (steps, walkers).
    Well below 1 for a stationary chain."""
    h = chain_1d.shape[0] // 2
    sd = float(np.std(chain_1d))
    return float((np.median(chain_1d[h:]) - np.median(chain_1d[:h])) / sd) if sd > 0 else float("nan")


def summarize(samples, cfg, model=None, cont0=None, zoff_sigma=None):
    bounds = _bounds(cfg, model, cont0, zoff_sigma)
    out = {}
    for i, name in enumerate(fit_names(cfg)):
        x = samples[:, i]
        p16, p50, p84 = np.percentile(x, [16, 50, 84])
        lo, hi = classify_boundary_pileup(x, bounds[i])
        out[name] = dict(
            p16=float(p16), p50=float(p50), p84=float(p84),
            hdi68=list(highest_density_interval(x, 0.68)),
            hdi95=list(highest_density_interval(x, 0.95)),
            mode=estimate_mode_1d(x, bounds=bounds[i]),
            boundary_pileup_low=lo, boundary_pileup_high=hi,
            prior_width_ratio=prior_width_ratio(x, bounds[i]),
        )
    i = PARAM_NAMES.index("logD")
    lr = samples[:, i]
    out["D_bub_cMpc"] = {k: float(10 ** np.percentile(lr, q))
                         for k, q in (("p16", 16), ("p50", 50), ("p84", 84))}
    # What the posterior supports: a measurement, a one-sided limit, or nothing.
    c = classify_constraint(lr, bounds[i])
    c["prior_logD"] = [float(bounds[i, 0]), float(bounds[i, 1])]
    c["D_bub_lower_limit_cMpc"] = float(10 ** c["lower_limit"])
    c["D_bub_upper_limit_cMpc"] = float(10 ** c["upper_limit"])
    out["logD_constraint"] = c
    # the number to quote for that kind, and the marginal likelihood for later use
    out["logD_quote"] = quote_constraint(lr, bounds[i], c)
    centres, dens = marginal_density(lr, bounds[i])
    out["logD_likelihood"] = dict(logD=[float(v) for v in centres], density=[float(v) for v in dens],
                                  note="posterior density of logD; the prior is flat, so this is the "
                                       "likelihood marginalised over the other parameters (under their interim "
                                       "priors), up to a constant; flat beyond the upper end of the grid, where "
                                       "the model has no neutral gas left")
    return out


def fit_seed(meta, cfg):
    """Seed of one fit: sampler.seed combined with the spectrum id, so that every
    spectrum has its own random stream and a rerun reproduces it."""
    s = cfg["sampler"]
    seed = int(s.get("seed", 0))
    if bool(s.get("seed_per_spectrum", True)):
        seed += zlib.crc32(str(meta.get("spectrum_id", "")).encode())
    return seed % 2**31


def run_fit(wl_obs_um, fl_uJy, flerr_uJy, meta, cfg, progress=False):
    """Fit one spectrum. Returns a dict with model, samples, chain, logprob, summary, info."""
    joint = continuum_mode(cfg) == "joint"
    cont0 = initial_continuum(wl_obs_um, fl_uJy, flerr_uJy, meta, cfg) if joint else None
    if joint:
        min_snr = float((cfg.get("continuum") or {}).get("min_snr", 2.0))
        if not (cont0["ok"] and cont0["A_1500"] > 0 and cont0["A_1500"] > min_snr * cont0["A_1500_err"]):
            raise NoContinuumError(
                "no usable continuum in the continuum window: the power-law fit failed or its amplitude is "
                f"below {min_snr:g} sigma (A_1500 = {cont0['A_1500']:.4g} +- {cont0['A_1500_err']:.4g} uJy)")
        A0, beta0 = cont0["A_1500"], cont0["beta"]
    else:
        A0, beta0 = float(meta["A_1500_uJy"]), float(meta["beta_fnu"])
    model = build_model(wl_obs_um, meta, cfg, A0, beta0)
    zsig = zoffset_sigma_kms(meta, cfg) if fit_zoffset(cfg) else None
    covariance_kind(cfg)
    flux = np.asarray(fl_uJy, float)[model.in_fit]
    err = np.asarray(flerr_uJy, float)[model.in_fit]
    good = np.isfinite(flux) & np.isfinite(err) & (err > 0)
    if good[:model.n_wing].sum() == 0:
        raise RuntimeError("no valid pixels in the fit window")

    s = cfg["sampler"]
    kind = str(s.get("kind", "nautilus")).lower()
    if kind not in SAMPLERS:
        raise ValueError(f"sampler.kind {kind!r} is not one of {sorted(SAMPLERS)}")
    nwalkers = int(s.get("nwalkers", 64))
    names = fit_names(cfg)
    bounds = _bounds(cfg, model, cont0, zsig)
    seed = fit_seed(meta, cfg)
    rng = np.random.default_rng(seed)
    p0 = rng.uniform(bounds[:, 0], bounds[:, 1], size=(nwalkers, len(names)))
    if joint:
        # start the continuum near the linear fit; everything else over its whole prior
        p0[:, 5] = np.clip(rng.normal(A0, 3.0 * cont0["A_1500_err"], nwalkers), *(bounds[5] + [1e-12, 0]))
        p0[:, 6] = np.clip(rng.normal(beta0, 3.0 * cont0["beta_err"], nwalkers), *bounds[6])
    if zsig is not None:
        p0[:, -1] = np.clip(rng.normal(0.0, zsig, nwalkers), *bounds[-1])

    # M_UV for the line priors (and the line cut): photometric, else from the
    # linear-fit amplitude (never from the sampled one), fixed per spectrum
    Muv, Muv_src = fit_Muv(meta, cfg, A0)
    ew_dist, dv_dist = line_prior_names(cfg)
    line_prior = dict(EW_dist=ew_dist, DV_dist=dv_dist, Muv=Muv, z=float(meta["z"]))
    data = prepare_data(flux, err, good)
    samples, extra = SAMPLERS[kind](lambda t: log_prior(t, bounds, line_prior, zsig),
                                    lambda t: log_likelihood(t, model, data),
                                    p0, bounds, names, s, seed + 1, progress=progress)
    diag = extra["diagnostics"]
    theta_best, chi2_min = best_fit(samples, model, data, bounds)
    # interim prior, normalised, at every sample, and the evidence under it (for reweighting
    # to population priors later: p(d|Psi) = Z_int < pi(theta|Psi) / pi_int(theta) >)
    lnC = ln_prior_normalisation(bounds, names, line_prior, zsig)
    lnC_tot = float(sum(lnC.values()))
    ln_prior_interim = np.array([log_prior(t, bounds, line_prior, zsig) for t in samples]) - lnC_tot
    ln_box = float(np.sum(np.log(bounds[:, 1] - bounds[:, 0])))
    log_z_int = float(diag.get("log_evidence", np.nan)) + ln_box - lnC_tot

    _, R_desc = resolve_R(meta, cfg)
    err_wing = np.where(good, err, np.inf)
    info = dict(
        spectrum_id=str(meta.get("spectrum_id", "")), target_id=str(meta.get("target_id", "")),
        z=float(meta["z"]), Muv=float(Muv), Muv_source=Muv_src, continuum=continuum_mode(cfg),
        A_1500_init=float(A0), beta_init=float(beta0),
        A_1500_init_snr=float(A0 / cont0["A_1500_err"]) if joint and cont0["A_1500_err"] > 0 else float("nan"),
        cont_window_A=list(continuum_window_A(meta, cfg)) if joint else None,
        lsf=R_desc, R_at_lya=float(model.R_at_lya), xHI_bubble=model.xHI_bubble,
        vcirc_kms=model.vcirc_kms, dvsys_prior_sigma_kms=zsig,
        n_pix_fit=int(good.sum()), n_pix_wing=int(good[:model.n_wing].sum()),
        EW_prior=line_prior["EW_dist"], DV_prior=line_prior["DV_dist"],
        D_sens_floor_2sig_cMpc=model.sensitivity_floor_cMpc(err_wing, 4.0),
        D_model_max_cMpc=float(model.D_model_max_cMpc),
        D_sens_ceiling_1sig_cMpc=model.sensitivity_ceiling_cMpc(err_wing, 1.0),
        D_sens_ceiling_2sig_cMpc=model.sensitivity_ceiling_cMpc(err_wing, 4.0),
        ingestion_hash=str(meta.get("ingestion_hash", "")),
        seed=int(seed),
        chi2_min=float(chi2_min), theta_best={n: float(v) for n, v in zip(names, theta_best)},
        runtime_sec=float(diag["runtime_sec"]),
        acceptance_fraction=float(diag.get("acceptance_fraction", np.nan)),
        autocorr_time_max=float(diag.get("autocorr_time_max", np.nan)),
        steps_per_autocorr_time=float(diag.get("steps_per_autocorr_time", np.nan)),
        n_independent=float(diag.get("n_independent", diag.get("n_eff", np.nan))),
        rhat_max=float(diag.get("rhat_max", np.nan)),
        walkers_restarted_in_burn_in=int(diag.get("walkers_restarted_in_burn_in", 0)),
        walkers_dropped=int(diag.get("walkers_dropped", 0)),
        converged=bool(diag["converged"]),
        log_evidence=float(diag.get("log_evidence", np.nan)),
        log_evidence_normalised_prior=log_z_int, ln_prior_normalisation=lnC,
        logD_split_half_shift_sigma=(split_half_shift(extra["production"][:, :, PARAM_NAMES.index("logD")])
                                     if extra["production"] is not None else float("nan")),
        n_samples=int(len(samples)), nwalkers=nwalkers,
        nsteps=int(diag.get("nsteps_burn", 0)) + int(diag.get("nsteps_production", 0)),
        nburn=int(diag.get("nsteps_burn", 0)), thin=int(s.get("thin", 1)),
        moves=str(s.get("moves", "mixed")), sampler=diag,
    )
    return dict(model=model, samples=samples, ln_prior_interim=ln_prior_interim,
                chain=extra["chain"], logprob=extra["logprob"],
                production=extra["production"], sampler_output=extra,
                summary=summarize(samples, cfg, model, cont0, zsig), info=info,
                flux=flux, err=err, good=good, names=names, bounds=bounds, cont0=cont0, data=data)


# The three treatments of the gas inside the bubble (igm_model.xHI_bubble).
INTERIORS = {"transparent": 0.0, "absorbed": None, "fitted": "fit"}


def run_fit_interiors(wl_obs_um, fl_uJy, flerr_uJy, meta, cfg, interiors=("transparent", "absorbed"),
                      progress=False):
    """Fit one spectrum once per bubble interior and compare the fits.

    Returns {"transparent": res, "absorbed": res, "comparison": {...}}. The
    comparison holds the smallest chi-square of each fit and their difference
    (absorbed minus transparent: positive means the transparent interior fits
    better), and the difference of log evidence when the sampler provides it.
    Neither interior is treated as the default.
    """
    import copy

    out = {}
    for name in interiors:
        c = copy.deepcopy(cfg)
        c.setdefault("igm_model", {})["xHI_bubble"] = INTERIORS[name]
        out[name] = run_fit(wl_obs_um, fl_uJy, flerr_uJy, meta, c, progress=progress)
    if "transparent" in out and "absorbed" in out:
        t, a = out["transparent"]["info"], out["absorbed"]["info"]
        out["comparison"] = dict(
            chi2_min_transparent=t["chi2_min"], chi2_min_absorbed=a["chi2_min"],
            delta_chi2_absorbed_minus_transparent=a["chi2_min"] - t["chi2_min"],
            delta_log_evidence_transparent_minus_absorbed=t["log_evidence"] - a["log_evidence"],
            n_pix_fit=t["n_pix_fit"],
            kind_transparent=out["transparent"]["summary"]["logD_constraint"]["kind"],
            kind_absorbed=out["absorbed"]["summary"]["logD_constraint"]["kind"])
    return out


# ----------------------------------------------------------------------
# Diagnostic plots
# ----------------------------------------------------------------------

def truths_from_meta(meta):
    """Mock truth values in PARAM_NAMES order, or None."""
    meta = dict(meta)
    if "D_bub" not in meta and "R_bub" in meta:        # mocks written by the legacy scripts
        meta["D_bub"] = meta["R_bub"]
    keys = ("EW", "dv", "D_bub", "logNHI", "fcov")
    if not all(k in meta for k in keys):
        return None
    return [float(meta["EW"]), float(meta["dv"]), float(np.log10(float(meta["D_bub"]))),
            float(meta["logNHI"]), float(meta["fcov"])]


def write_plots(res, wl_obs_um, fl_uJy, flerr_uJy, meta, cfg, outdir, n_draw=50):
    import corner
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    outdir = Path(outdir)
    names, bounds = res["names"], res["bounds"]
    truths = truths_from_meta(meta)
    if truths is not None and "A1500" in names:          # mocks carry the true continuum
        truths = truths + [float(meta["A_1500_uJy"]), float(meta["beta_fnu"])]
    if truths is not None and "cont_depth" in names:
        truths = truths + [float(meta.get("cont_depth_true", np.nan)), float(meta.get("log_cont_width_true", np.nan))]
    if truths is not None and "logxHIbub" in names:
        truths = truths + [float(meta.get("logxHIbub_true", np.nan))]
    if truths is not None and "dvsys" in names:
        truths = truths + [float(meta.get("dvsys_true_kms", 0.0))]

    chain = res["chain"]
    if chain is not None:                                  # nested sampling has no chain
        fig, axes = plt.subplots(chain.shape[2], 1, figsize=(9, 1.9 * chain.shape[2]), sharex=True)
        for i, ax in enumerate(axes):
            ax.plot(chain[:, :, i], alpha=0.18, lw=0.6, color="black")
            ax.axvline(res["info"]["nburn"], color="tab:blue", lw=0.8)
            if truths is not None:
                ax.axhline(truths[i], color="red", ls="--", lw=1.0)
            ax.set_ylabel(names[i])
        axes[-1].set_xlabel("Step")
        fig.tight_layout(); fig.savefig(outdir / "chain.png", dpi=160); plt.close(fig)

    kw = dict(labels=list(names), range=[tuple(b) for b in bounds],
              show_titles=True, title_fmt=".3g")
    if truths is not None:
        kw.update(truths=truths, truth_color="red")
    fig = corner.corner(res["samples"], **kw)
    fig.savefig(outdir / "corner.png", dpi=160); plt.close(fig)

    model = res["model"]
    z = float(meta["z"])
    rest = np.asarray(wl_obs_um, float) * 1.0e4 / (1.0 + z)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.step(rest, fl_uJy, where="mid", color="k", lw=1.2, label="data")
    ax.fill_between(rest, fl_uJy - flerr_uJy, fl_uJy + flerr_uJy, step="mid",
                    color="grey", alpha=0.25)
    rng = np.random.default_rng(1234)
    for i in rng.choice(len(res["samples"]), size=min(n_draw, len(res["samples"])), replace=False):
        ax.step(model.lam_pix_fit / (1.0 + z), model(res["samples"][i]), where="mid",
                alpha=0.15, color="tab:blue", lw=1)
    ax.axvspan(cfg["fit_window"]["rest_min_A"], cfg["fit_window"]["rest_max_A"],
               color="red", alpha=0.08, label="fit window")
    ax.set_xlim(1050, 2350)
    sel = np.isfinite(fl_uJy) & (rest > 1170) & (rest < 2300)
    if sel.any():
        ymax = np.nanpercentile(np.asarray(fl_uJy)[sel], 99) * 1.3
        ax.set_ylim(-0.05 * ymax, ymax)
    ax.set_xlabel(r"Rest wavelength [$\mathrm{\AA}$]"); ax.set_ylabel(r"$f_\nu$ [$\mu$Jy]")
    ax.set_title(f"{meta.get('spectrum_id', '')}  z={z:.3f}  LSF {res['info']['lsf']}")
    ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(outdir / "ppc.png", dpi=160); plt.close(fig)


def main(argv=None):
    import yaml

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--spec", required=True)
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--igm_lut", default=None,
                    help="ignored; kept so legacy command lines still run")
    ap.add_argument("--no_plots", action="store_true")
    args = ap.parse_args(argv)

    with open(args.cfg) as fh:
        cfg = yaml.safe_load(fh)
    wl, fl, err, meta = load_spectrum(args.spec)
    if err is None:
        raise RuntimeError("flerr_uJy is missing from the spectrum file")
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    res = run_fit(wl, fl, err, meta, cfg)
    out = cfg.get("output") or {}
    np.save(outdir / "samples.npy", res["samples"])
    if out.get("save_chain_full", True) and res["chain"] is not None:
        np.save(outdir / "chain.npy", res["chain"])
    if out.get("save_logprob", True) and res["logprob"] is not None:
        np.save(outdir / "logprob.npy", res["logprob"])
    with open(outdir / "summary.json", "w") as fh:
        json.dump(res["summary"], fh, indent=2)
    info = dict(res["info"], spec=str(args.spec), cfg=str(args.cfg))
    with open(outdir / "run_info.json", "w") as fh:
        json.dump(info, fh, indent=2)
    if not args.no_plots:
        write_plots(res, wl, fl, err, meta, cfg, outdir, n_draw=int(out.get("ppc_draw", 50)))
    print(f"[DONE] {info['spectrum_id']}  runtime={info['runtime_sec']:.1f}s  "
          f"converged={info['converged']}  steps/tau={info['steps_per_autocorr_time']:.0f}  "
          f"Rhat={info['rhat_max']:.3f}  dropped={info['walkers_dropped']}  "
          f"chi2_min={info['chi2_min']:.1f}  LSF={info['lsf']}")


if __name__ == "__main__":
    main()
