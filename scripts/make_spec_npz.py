#!/usr/bin/env python3
# =====================================================================
# BLOCK 1 — WHAT THIS SCRIPT DOES
# =====================================================================
"""
make_spec_npz.py

Turn ONE reduced NIRSpec spectrum (a CAMPFIRE product FITS file) into the
canonical `spec_npz` file that the damping-wing fitter consumes.

The damping-wing code holds the CONTINUUM FIXED during the MCMC, so the only
"fitting" this script does is a rest-frame power-law fit to the continuum,
measured redward of Lyman-alpha where the spectrum is clean. Everything the
fitter needs about the source (redshift, spectral resolution, continuum
amplitude and slope) is written into the spec_npz `meta` dictionary.

PIPELINE POSITION
    make_spec_npz.py   ->  spec_npz/<id>.npz        (this script)
    final_01_make_igm_lut.py   reads spec_npz  ->  igm_lut/<id>_lut.npz
    final_03_run_inference.py  reads both      ->  inference/<id>/  (R_bub)

--------------------------------------------------------------------
INPUTS
    --fits     path to one CAMPFIRE product FITS spectrum (see BLOCK 3 for the
               expected columns/units).
    --z        source redshift (dimensionless).
    --grating  one of PRISM / G140M / G140H. Sets the spectral resolving power
               R_obs via final_utils.R_OBS_BY_GRATING.
    --cont_lo_A, --cont_hi_A
               continuum-fit window, REST-FRAME Angstrom. Default 1400-1800 A:
               redward of Lya (1216 A) and its damping wing, but blueward of
               the Balmer/[OII] region, so it is pure stellar continuum.

OUTPUT: spec_npz/<id>.npz  (via final_utils.save_spectrum), containing
    wl_obs_um  float array   observed-frame wavelength   [micron]
    fl_uJy     float array   flux density                [micro-Jansky, uJy]
    flerr_uJy  float array   1-sigma flux error          [micro-Jansky, uJy]
    meta       dict          everything below

    meta keys the fitter REQUIRES:
        z            float   source redshift                 [dimensionless]
        R_obs        float   spectral resolving power        [dimensionless]
        A_1500_uJy   float   continuum flux at rest 1500 A   [uJy]
        beta_fnu     float   continuum slope in f_nu         [dimensionless]
        spectrum_id  str     unique id; the LUT + inference dirs key off this
    meta keys that are provenance / QA (not required by the fitter):
        target_id, object_id, field, grating, Muv,
        cont_rest_lo_A, cont_rest_hi_A, cont_npix, cont_chi2_red,
        sn_1400, flux_1400, noise_1400, n_pix_1400,
        source_fits, ingestion_hash, generated_at, generator

CONTINUUM MODEL (rest frame, in f_nu):
    f_nu(lam_rest) = A_1500_uJy * (lam_rest / 1500 A) ** beta_fnu
This is the SAME functional form the fitter uses
(final_utils.powerlaw_continuum_uJy), so the numbers written here drop
straight into the forward model.

USAGE
    python make_spec_npz.py \
        --fits    data/example_spectrum.fits \
        --z       7.30 \
        --grating PRISM \
        --out     spec_npz/example.npz
"""

# =====================================================================
# BLOCK 2 — IMPORTS
# =====================================================================
from __future__ import annotations

import argparse
import hashlib
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")            # no display needed; we only save a PNG
import matplotlib.pyplot as plt
from astropy.io import fits

# final_utils holds the shared physics + IO (units-aware). Do not modify it.
sys.path.append(str(Path(__file__).parent.resolve()))
import final_utils as fu

LYA_REST_A = 1215.67             # Lyman-alpha rest wavelength [Angstrom]


# =====================================================================
# BLOCK 3 — FUNCTIONS
# =====================================================================
def read_campfire_fits(path):
    """
    Read one CAMPFIRE product FITS spectrum.

    Expected layout: the spectrum lives in the FIRST extension (hdul[1]) as a
    binary table with three columns:
        wave     observed-frame wavelength   [micron]
        fnu      flux density                [micro-Jansky, uJy]
        fnu_err  1-sigma flux error          [micro-Jansky, uJy]
    If your example file names the columns differently, change them here in
    this one place.

    Returns
        wl_obs_um  float array [micron]
        fnu_uJy    float array [uJy]
        fnu_err    float array [uJy]
    """
    with fits.open(path) as hdul:
        d = hdul[1].data
        wl_obs_um = np.asarray(d["wave"], dtype=float)
        fnu_uJy = np.asarray(d["fnu"], dtype=float)
        fnu_err = np.asarray(d["fnu_err"], dtype=float)
    return wl_obs_um, fnu_uJy, fnu_err


def select_continuum_window(wl_obs_um, z, lo_rest_A, hi_rest_A):
    """
    Boolean mask picking pixels inside the rest-frame continuum window AND
    with finite, positive flux and a usable error (needed for a log-space fit).

    Wavelength conversion:  lam_rest_A = wl_obs_um * 1e4 / (1 + z)
        (micron -> Angstrom is x1e4; de-redshift is / (1+z))
    """
    lam_rest_A = wl_obs_um * 1.0e4 / (1.0 + z)
    mask = (lam_rest_A >= lo_rest_A) & (lam_rest_A <= hi_rest_A)
    return lam_rest_A, mask


def fit_powerlaw_continuum(lam_rest_A, fnu_uJy, fnu_err, mask):
    """
    Weighted power-law fit of the continuum in the selected window.

    Model:  f_nu = A_1500 * (lam_rest / 1500 A) ** beta_fnu
    Taking log10 makes it LINEAR:
        log10(f_nu) = log10(A_1500) + beta_fnu * log10(lam_rest / 1500)
    so we fit a straight line y = c0 + beta * x with
        x = log10(lam_rest / 1500)
        y = log10(f_nu)
    weighting each point by its propagated log-space error
        sigma_y = fnu_err / (fnu * ln10).

    Returns a dict:
        A_1500_uJy    [uJy]           continuum flux at rest 1500 A
        beta_fnu      [dimensionless] continuum slope in f_nu
        cont_npix     [int]           number of pixels used in the fit
        cont_chi2_red [dimensionless] reduced chi^2 of the fit (linear space)
    """
    good = mask & np.isfinite(fnu_uJy) & (fnu_uJy > 0) & np.isfinite(fnu_err) & (fnu_err > 0)
    n = int(good.sum())
    if n < 2:
        raise RuntimeError(
            f"only {n} usable continuum pixels in the window; "
            f"widen --cont_lo_A/--cont_hi_A or check the spectrum."
        )

    x = np.log10(lam_rest_A[good] / 1500.0)
    y = np.log10(fnu_uJy[good])
    sigma_y = fnu_err[good] / (fnu_uJy[good] * np.log(10.0))   # error propagation

    # np.polyfit weights are 1/sigma; it returns [slope, intercept].
    beta_fnu, log10_A = np.polyfit(x, y, deg=1, w=1.0 / sigma_y)
    A_1500_uJy = 10.0 ** log10_A

    # Reduced chi^2 in linear flux space (QA only).
    model = A_1500_uJy * (lam_rest_A[good] / 1500.0) ** beta_fnu
    chi2 = np.sum(((fnu_uJy[good] - model) / fnu_err[good]) ** 2)
    cont_chi2_red = float(chi2 / max(n - 2, 1))

    return dict(A_1500_uJy=float(A_1500_uJy), beta_fnu=float(beta_fnu),
                cont_npix=n, cont_chi2_red=cont_chi2_red)


def make_qa_thumbnail(out_png, wl_obs_um, fnu_uJy, fnu_err, z, cont,
                      lo_rest_A, hi_rest_A, sid):
    """
    Save a quick-look PNG: spectrum + 1-sigma band, the fitted continuum, the
    continuum window (orange) and the Lya line. The continuum is held FIXED in
    the MCMC, so eyeball this before trusting R_bub.
    """
    lam_rest_A = wl_obs_um * 1.0e4 / (1.0 + z)
    cont_curve = fu.powerlaw_continuum_uJy(lam_rest_A, cont["A_1500_uJy"], cont["beta_fnu"])

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(lam_rest_A, fnu_uJy, lw=1.0, color="k", label="data")
    ax.fill_between(lam_rest_A, fnu_uJy - fnu_err, fnu_uJy + fnu_err,
                    color="0.7", alpha=0.4, lw=0, label=r"$\pm1\sigma$")
    ax.plot(lam_rest_A, cont_curve, lw=2, ls="--", color="tab:orange",
            label=f"continuum: A={cont['A_1500_uJy']:.3g} uJy, beta={cont['beta_fnu']:.2f}")
    ax.axvspan(lo_rest_A, hi_rest_A, color="orange", alpha=0.12, label="continuum window")
    ax.axvline(LYA_REST_A, color="red", ls=":", lw=1, label=r"Ly$\alpha$")
    ax.set_xlim(1100, 1900)
    finite = np.isfinite(fnu_uJy)
    if finite.any():
        ymax = np.nanpercentile(fnu_uJy[finite], 99) * 1.3
        ax.set_ylim(-0.05 * ymax, ymax)
    ax.set_xlabel(r"rest wavelength [$\mathrm{\AA}$]")
    ax.set_ylabel(r"$f_\nu$ [$\mu$Jy]")
    ax.set_title(f"{sid}   z={z:.3f}")
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(out_png, dpi=120)
    plt.close(fig)


def ingestion_hash(sid, z, grating, lo_A, hi_A, fits_path):
    """Short reproducibility hash of the inputs (provenance only)."""
    s = f"{sid}|{z:.5f}|{grating}|{lo_A:.2f}|{hi_A:.2f}|{os.path.basename(fits_path)}"
    return hashlib.md5(s.encode()).hexdigest()


# =====================================================================
# MAIN
# =====================================================================
def main():
    # -----------------------------------------------------------------
    # BLOCK 4 — READ IN PARAMETERS
    # -----------------------------------------------------------------
    ap = argparse.ArgumentParser(description="Prep one CAMPFIRE spectrum into a spec_npz.")
    ap.add_argument("--fits", required=True, help="Path to one CAMPFIRE product FITS spectrum.")
    ap.add_argument("--z", type=float, required=True, help="Source redshift [dimensionless].")
    ap.add_argument("--grating", required=True, choices=["PRISM", "G140M", "G140H"],
                    help="Disperser; sets R_obs via final_utils.R_OBS_BY_GRATING.")
    ap.add_argument("--cont_lo_A", type=float, default=1400.0,
                    help="Continuum-fit window low edge, REST Angstrom (default 1400).")
    ap.add_argument("--cont_hi_A", type=float, default=1800.0,
                    help="Continuum-fit window high edge, REST Angstrom (default 1800).")
    ap.add_argument("--id", default=None,
                    help="spectrum_id (default: FITS file stem). Keys the LUT + inference dirs.")
    ap.add_argument("--object_id", default="", help="Optional provenance.")
    ap.add_argument("--field", default="", help="Optional provenance.")
    ap.add_argument("--out", default=None,
                    help="Output .npz path (default: spec_npz/<id>.npz).")
    ap.add_argument("--no_thumbnail", action="store_true", help="Skip the QA PNG.")
    args = ap.parse_args()

    fits_path = os.path.expanduser(args.fits)
    if not os.path.isfile(fits_path):
        sys.exit(f"[ERROR] FITS not found: {fits_path}")

    sid = args.id if args.id else Path(fits_path).stem
    out_path = Path(args.out) if args.out else Path("spec_npz") / f"{sid}.npz"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # R_obs (resolving power) is fixed by the disperser.
    R_obs = float(fu.R_OBS_BY_GRATING[args.grating])

    print(f"[INFO] id={sid}  z={args.z:.3f}  grating={args.grating}  R_obs={R_obs:.0f}")
    print(f"[INFO] continuum window (rest): [{args.cont_lo_A:.0f}, {args.cont_hi_A:.0f}] A")

    # -----------------------------------------------------------------
    # BLOCK 5 — READ IN SPECTRUM
    # -----------------------------------------------------------------
    wl_obs_um, fnu_uJy, fnu_err = read_campfire_fits(fits_path)
    print(f"[INFO] read {len(wl_obs_um)} pixels; "
          f"observed range [{wl_obs_um.min():.3f}, {wl_obs_um.max():.3f}] um")

    # -----------------------------------------------------------------
    # BLOCK 6 — PRE-PROCESS (SELECT CONTINUUM WINDOW)
    # -----------------------------------------------------------------
    lam_rest_A, cont_mask = select_continuum_window(
        wl_obs_um, args.z, args.cont_lo_A, args.cont_hi_A)
    print(f"[INFO] {int(cont_mask.sum())} pixels fall in the continuum window")

    # -----------------------------------------------------------------
    # BLOCK 7 — FITTING (continuum power-law + S/N measurement)
    # -----------------------------------------------------------------
    cont = fit_powerlaw_continuum(lam_rest_A, fnu_uJy, fnu_err, cont_mask)
    # Muv comes straight from the fitted continuum amplitude and z.
    Muv = float(fu.A1500_uJy_to_Muv(cont["A_1500_uJy"], args.z))
    # Damping-wing-local S/N, measured on the native spectrum around rest 1400 A.
    sn = fu.measure_sn_1400(wl_obs_um, fnu_uJy, fnu_err, args.z, win_rest_A=(1380.0, 1420.0))
    print(f"[INFO] A_1500={cont['A_1500_uJy']:.4g} uJy  beta={cont['beta_fnu']:.3f}  "
          f"Muv={Muv:.2f}  chi2_red={cont['cont_chi2_red']:.2f}")
    print(f"[INFO] sn_1400={sn['sn_1400']:.2f}  (n_pix={sn['n_pix_1400']})")

    # -----------------------------------------------------------------
    # BLOCK 8 — OUTPUT (write spec_npz + QA thumbnail)
    # -----------------------------------------------------------------
    meta = dict(
        # --- required by the fitter ---
        spectrum_id=sid,
        z=float(args.z),
        R_obs=R_obs,
        A_1500_uJy=cont["A_1500_uJy"],
        beta_fnu=cont["beta_fnu"],
        # --- provenance / QA ---
        target_id=sid,
        object_id=str(args.object_id),
        field=str(args.field),
        grating=args.grating,
        Muv=Muv,
        cont_rest_lo_A=float(args.cont_lo_A),
        cont_rest_hi_A=float(args.cont_hi_A),
        cont_npix=int(cont["cont_npix"]),
        cont_chi2_red=cont["cont_chi2_red"],
        sn_1400=float(sn["sn_1400"]),
        flux_1400=float(sn["flux_1400"]),
        noise_1400=float(sn["noise_1400"]),
        n_pix_1400=int(sn["n_pix_1400"]),
        source_fits=os.path.basename(fits_path),
        ingestion_hash=ingestion_hash(sid, args.z, args.grating,
                                      args.cont_lo_A, args.cont_hi_A, fits_path),
        generated_at=datetime.now().isoformat(timespec="seconds"),
        generator="make_spec_npz.py",
    )

    # save_spectrum writes wl_obs_um [um], fl_uJy [uJy], flerr_uJy [uJy], meta.
    fu.save_spectrum(out_path, wl_obs_um, fnu_uJy, fnu_err, meta)
    print(f"[OK] wrote {out_path}")

    if not args.no_thumbnail:
        png = out_path.with_suffix(".png")
        make_qa_thumbnail(png, wl_obs_um, fnu_uJy, fnu_err, args.z, cont,
                          args.cont_lo_A, args.cont_hi_A, sid)
        print(f"[OK] wrote {png}  (check the continuum fit before running the fitter)")

    print("\nNext:")
    print(f"  python final_01_make_igm_lut.py --mode campfire "
          f"--cfg cfg/cfg_campfire_bayes.yml --specdir {out_path.parent} "
          f"--outdir {out_path.parent.parent}/igm_lut")
    print(f"  python final_03_run_inference.py --specdir {out_path.parent} "
          f"--cfg cfg/cfg_campfire_bayes.yml --igm_lut {out_path.parent.parent}/igm_lut "
          f"--out_root {out_path.parent.parent}")


if __name__ == "__main__":
    main()