#!/usr/bin/env python3
"""
final_03_fit_single_spec.py

Run MCMC inference on ONE spec_npz file (mock or CAMPFIRE; same code path).

The continuum (A_1500_uJy, beta_fnu) is read from spec_npz meta and held
FIXED during MCMC. The 5-D MCMC samples (EW, DV, logRbub, logNHI, fcov)
inside the rest-frame fit window from the cfg.

Inputs
------
--spec     path to spec_npz with canonical schema (wl_obs_um, fl_uJy,
           flerr_uJy, meta_json)
--cfg      MCMC config YAML
--igm_lut  one .npz LUT file OR a directory containing per-target LUTs
           named <target_id>_lut.npz OR per-R_obs LUTs containing 'Robs'
           in the filename
--outdir   output directory

Outputs
-------
samples.npy    : flattened posterior samples after burn+thin
chain.npy      : full chain (nsteps, nwalkers, ndim) if cfg.output.save_chain_full
logprob.npy    : log-prob trace (nsteps, nwalkers) if cfg.output.save_logprob
summary.json   : p16/p50/p84 + mode/HDI for each parameter, plus R_p16/p50/p84
                 in cMpc (derived from logRbub posterior)
run_info.json  : wall time, acceptance fraction, IGM LUT path, ingestion_hash, ...
corner.png, chain.png, ppc.png
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import corner
import emcee
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

sys.path.append(str(Path(__file__).parent.resolve()))
import final_utils as fu


LABELS = ["EW", "DV", "logRbub", "logNHI", "fcov"]


# ============================================================
# Cfg + LUT selection
# ============================================================

def load_cfg(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def select_igm_lut(igm_lut_arg, spec_id, R_obs):
    """
    Resolve the LUT path:
      file -> use it
      dir  -> look for <spec_id>_lut.npz first (spec_id is the per-spectrum id,
              i.e. spectrum_id for CAMPFIRE); else for a file with
              'Robs<int(R_obs)>' in its name; else error.
    """
    if igm_lut_arg is None:
        return None
    p = Path(igm_lut_arg)
    if p.is_file():
        return str(p)
    if not p.is_dir():
        raise FileNotFoundError(f"--igm_lut not found: {p}")

    cand = p / f"{spec_id}_lut.npz"
    if cand.exists():
        return str(cand)

    target = int(round(float(R_obs)))
    matches = []
    for fp in sorted(p.glob("*.npz")):
        m = re.search(r"Robs(\d+)", fp.name)
        if m and int(m.group(1)) == target:
            matches.append(fp)
    if len(matches) == 1:
        return str(matches[0])
    if len(matches) > 1:
        raise RuntimeError(f"Multiple LUTs in {p} match Robs{target}: {[m.name for m in matches]}")
    raise FileNotFoundError(
        f"No LUT in {p} matches spec_id={spec_id} or Robs{target}"
    )


# ============================================================
# Likelihood
# ============================================================

def log_prior(theta, cfg):
    EW, DV, logRbub, logNHI, fcov = theta
    p = cfg["priors"]
    if not (p["EW"][0] <= EW <= p["EW"][1]): return -np.inf
    if not (p["DV"][0] <= DV <= p["DV"][1]): return -np.inf
    if not (p["logRbub"][0] <= logRbub <= p["logRbub"][1]): return -np.inf
    if not (p["logNHI"][0] <= logNHI <= p["logNHI"][1]): return -np.inf
    if not (p["fcov"][0] <= fcov <= p["fcov"][1]): return -np.inf
    return 0.0


def model_uJy(theta, lam_obs_A, meta, cfg, igm_lut):
    EW, DV, logRbub, logNHI, fcov = theta
    igmcfg = cfg["igm_model"]
    flux, _ = fu.forward_model_uJy(
        lam_obs_A=lam_obs_A,
        A_1500_uJy=float(meta["A_1500_uJy"]),
        beta_fnu=float(meta["beta_fnu"]),
        EW=float(EW),
        dv_kms=float(DV),
        R_bub_cMpc=10.0 ** float(logRbub),
        logNHI=float(logNHI),
        fcov=float(fcov),
        z=float(meta["z"]),
        R_obs=float(meta["R_obs"]),
        snr=None,
        igm_lut=igm_lut,
        xHI_IGM=float(igmcfg["xHI_IGM"]),
        T_IGM=float(igmcfg["T_IGM"]),
        T_DLA=float(igmcfg["T_DLA"]),
        n_z_igm=int(igmcfg["n_z_igm"]),
        R_eps=float(igmcfg["R_eps"]),
        X_H=float(igmcfg["X_H"]),
        line_fwhm_kms=float(cfg["line"]["fwhm_kms"]),
    )
    return flux


def log_likelihood(theta, lam_obs_A, flux_obs, err_obs, meta, cfg, igm_lut):
    m = model_uJy(theta, lam_obs_A, meta, cfg, igm_lut)
    if not np.all(np.isfinite(m)):
        return -np.inf

    z = float(meta["z"])
    rest_A = lam_obs_A / (1.0 + z)
    w0 = float(cfg["fit_window"]["rest_min_A"])
    w1 = float(cfg["fit_window"]["rest_max_A"])
    mask = (rest_A >= w0) & (rest_A <= w1) & np.isfinite(err_obs) & (err_obs > 0)
    if mask.sum() == 0:
        return -np.inf

    diff = flux_obs[mask] - m[mask]
    var = err_obs[mask] ** 2
    return -0.5 * np.sum(diff * diff / var + np.log(2.0 * np.pi * var))


def log_probability(theta, lam_obs_A, flux_obs, err_obs, meta, cfg, igm_lut):
    lp = log_prior(theta, cfg)
    if not np.isfinite(lp):
        return -np.inf
    return lp + log_likelihood(theta, lam_obs_A, flux_obs, err_obs, meta, cfg, igm_lut)


# ============================================================
# Walker init
# ============================================================

def initialize_walkers(cfg):
    pr = cfg["priors"]
    s = cfg["sampler"]
    rng = np.random.default_rng(int(s["seed"]))
    n = int(s["nwalkers"])
    return np.column_stack([
        rng.uniform(*pr["EW"],      size=n),
        rng.uniform(*pr["DV"],      size=n),
        rng.uniform(*pr["logRbub"], size=n),
        rng.uniform(*pr["logNHI"],  size=n),
        rng.uniform(*pr["fcov"],    size=n),
    ])


# ============================================================
# Summaries
# ============================================================

def summarize(samples, cfg):
    out = {}
    pr = cfg["priors"]
    bounds_by_label = {"EW": pr["EW"], "DV": pr["DV"], "logRbub": pr["logRbub"],
                       "logNHI": pr["logNHI"], "fcov": pr["fcov"]}
    for i, name in enumerate(LABELS):
        x = samples[:, i]
        p16, p50, p84 = np.percentile(x, [16, 50, 84])
        hdi68_lo, hdi68_hi = fu.highest_density_interval(x, mass=0.68)
        hdi95_lo, hdi95_hi = fu.highest_density_interval(x, mass=0.95)
        mode = fu.estimate_mode_1d(x, bounds=bounds_by_label[name])
        pile_lo, pile_hi = fu.classify_boundary_pileup(x, bounds_by_label[name])
        out[name] = dict(
            p16=float(p16), p50=float(p50), p84=float(p84),
            hdi68=[float(hdi68_lo), float(hdi68_hi)],
            hdi95=[float(hdi95_lo), float(hdi95_hi)],
            mode=float(mode),
            boundary_pileup_low=bool(pile_lo),
            boundary_pileup_high=bool(pile_hi),
        )
    # Derived: R_bub in cMpc
    lr = samples[:, LABELS.index("logRbub")]
    out["R_bub_cMpc"] = dict(
        p16=float(10 ** np.percentile(lr, 16)),
        p50=float(10 ** np.percentile(lr, 50)),
        p84=float(10 ** np.percentile(lr, 84)),
    )
    return out


# ============================================================
# Plots
# ============================================================

def make_chain(sampler, truths_or_none, outpath):
    chain = sampler.get_chain()
    nsteps, nwalkers, ndim = chain.shape
    fig, axes = plt.subplots(ndim, 1, figsize=(9, 1.9 * ndim), sharex=True)
    if ndim == 1:
        axes = [axes]
    x = np.arange(nsteps)
    for i, ax in enumerate(axes):
        for j in range(nwalkers):
            ax.plot(x, chain[:, j, i], alpha=0.18, lw=0.6, color="black")
        if truths_or_none is not None and np.isfinite(truths_or_none[i]):
            ax.axhline(truths_or_none[i], color="red", ls="--", lw=1.0)
        ax.set_ylabel(LABELS[i])
        ax.grid(alpha=0.2)
    axes[-1].set_xlabel("Step")
    fig.tight_layout()
    fig.savefig(outpath, dpi=160)
    plt.close(fig)


def make_corner(samples, truths_or_none, cfg, outpath):
    pr = cfg["priors"]
    ranges = [pr["EW"], pr["DV"], pr["logRbub"], pr["logNHI"], pr["fcov"]]
    kw = dict(labels=LABELS, range=ranges, show_titles=True, title_fmt=".3g")
    if truths_or_none is not None and np.all(np.isfinite(truths_or_none)):
        kw["truths"] = truths_or_none
        kw["truth_color"] = "red"
    fig = corner.corner(samples, **kw)
    fig.savefig(outpath, dpi=160)
    plt.close(fig)


def make_ppc(samples, lam_obs_A, flux_obs, err_obs, meta, cfg, igm_lut, outpath, n_draw=50):
    z = float(meta["z"])
    rest = lam_obs_A / (1.0 + z)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(rest, flux_obs, color="k", lw=1.2, label="data")
    ax.fill_between(rest, flux_obs - err_obs, flux_obs + err_obs,
                    color="grey", alpha=0.25, label="+/-1sigma")

    rng = np.random.default_rng(1234)
    n_draw = min(int(n_draw), len(samples))
    idx = rng.choice(len(samples), size=n_draw, replace=False)
    for i in idx:
        ax.plot(rest, model_uJy(samples[i], lam_obs_A, meta, cfg, igm_lut),
                alpha=0.15, color="tab:blue", lw=1)

    w0 = float(cfg["fit_window"]["rest_min_A"])
    w1 = float(cfg["fit_window"]["rest_max_A"])
    ax.axvspan(w0, w1, color="red", alpha=0.10, label="fit window")
    ax.set_xlabel(r"Rest wavelength [$\AA$]")
    ax.set_ylabel("f_nu [uJy]")
    ax.set_xlim(1050, 1800)
    finite = np.isfinite(flux_obs) & (rest > 1170) & (rest < 1700)
    if finite.any():
        ymax = np.nanpercentile(flux_obs[finite], 99) * 1.3
        ax.set_ylim(-0.05 * ymax, ymax)
    ax.set_title(f"{meta.get('target_id', '')}  z={z:.3f}  Muv={meta.get('Muv', np.nan):.2f}  R={meta.get('R_obs', '?')}")
    ax.grid(alpha=0.2)
    ax.legend(frameon=False, loc="best")
    fig.tight_layout()
    fig.savefig(outpath, dpi=160)
    plt.close(fig)


def maybe_truths(meta):
    """If the spec_npz carries mock truth values, return them in LABELS order; else None."""
    keys = ["EW", "dv", "R_bub", "logNHI", "fcov"]
    if not all(k in meta for k in keys):
        return None
    try:
        return [
            float(meta["EW"]),
            float(meta["dv"]),
            float(np.log10(float(meta["R_bub"]))),
            float(meta["logNHI"]),
            float(meta["fcov"]),
        ]
    except Exception:
        return None


# ============================================================
# Main
# ============================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--igm_lut", default=None)
    args = ap.parse_args()

    cfg = load_cfg(args.cfg)
    wl_obs_um, fl_uJy, flerr_uJy, meta = fu.load_spectrum(args.spec)
    if flerr_uJy is None:
        raise RuntimeError("flerr_uJy is missing from spec_npz; cannot compute likelihood.")
    lam_obs_A = wl_obs_um * 1e4

    outdir = Path(args.outdir)
    fu.ensure_dir(outdir)

    # Load LUT and validate physics
    igm_lut = None
    igm_lut_path = None
    if args.igm_lut is not None:
        spec_id = meta.get("spectrum_id") or meta.get("target_id", "")
        igm_lut_path = select_igm_lut(args.igm_lut, spec_id,
                                      float(meta.get("R_obs", 100.0)))
        igm_lut = fu.load_igm_lut(igm_lut_path)
        fu.validate_lut_against_cfg(igm_lut, cfg["igm_model"])
        # Check z match
        if not np.isclose(igm_lut["z_source"], float(meta["z"]), atol=0.05):
            raise RuntimeError(
                f"LUT z_source={igm_lut['z_source']:.4f} disagrees with spec z={float(meta['z']):.4f} "
                f"by more than 0.05. Rebuild the LUT for this spectrum."
            )

    s = cfg["sampler"]
    nwalkers = int(s["nwalkers"])
    nsteps = int(s["nsteps"])
    nburn = int(s["nburn"])
    thin = int(s["thin"])
    ndim = len(LABELS)

    print(f"[INFO] spec  : {args.spec}")
    print(f"[INFO] z={meta['z']:.4f}  Muv={meta.get('Muv', np.nan):.2f}  R_obs={meta.get('R_obs', '?')}")
    print(f"[INFO] LUT   : {igm_lut_path}")
    print(f"[INFO] sampler: nwalkers={nwalkers}, nsteps={nsteps}, nburn={nburn}, thin={thin}")

    p0 = initialize_walkers(cfg)
    sampler = emcee.EnsembleSampler(
        nwalkers, ndim, log_probability,
        args=(lam_obs_A, fl_uJy, flerr_uJy, meta, cfg, igm_lut),
    )
    t0 = time.time()
    sampler.run_mcmc(p0, nsteps, progress=False)
    runtime = time.time() - t0

    chain = sampler.get_chain()
    logprob = sampler.get_log_prob()
    samples = sampler.get_chain(discard=nburn, thin=thin, flat=True)

    # Save artifacts
    np.save(outdir / "samples.npy", samples)
    if bool(cfg["output"].get("save_chain_full", True)):
        np.save(outdir / "chain.npy", chain)
    if bool(cfg["output"].get("save_logprob", True)):
        np.save(outdir / "logprob.npy", logprob)

    summary = summarize(samples, cfg)
    with open(outdir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    run_info = dict(
        spec=str(args.spec),
        cfg=str(args.cfg),
        igm_lut_path=igm_lut_path,
        spectrum_id=str(meta.get("spectrum_id", "")),
        target_id=str(meta.get("target_id", "")),
        z=float(meta["z"]),
        R_obs=float(meta.get("R_obs", np.nan)),
        Muv=float(meta.get("Muv", np.nan)),
        ingestion_hash=str(meta.get("ingestion_hash", "")),
        runtime_sec=float(runtime),
        acceptance_fraction=float(np.mean(sampler.acceptance_fraction)),
        n_samples=int(len(samples)),
        nwalkers=nwalkers, nsteps=nsteps, nburn=nburn, thin=thin,
    )
    with open(outdir / "run_info.json", "w") as f:
        json.dump(run_info, f, indent=2)

    truths = maybe_truths(meta)
    make_chain(sampler, truths, outdir / "chain.png")
    make_corner(samples, truths, cfg, outdir / "corner.png")
    make_ppc(samples, lam_obs_A, fl_uJy, flerr_uJy, meta, cfg, igm_lut,
             outdir / "ppc.png", n_draw=int(cfg["output"].get("ppc_draw", 50)))

    print(f"[DONE] runtime={runtime:.1f}s  acc_frac={run_info['acceptance_fraction']:.3f}  n_samples={run_info['n_samples']}")


if __name__ == "__main__":
    main()