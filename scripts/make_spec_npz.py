"""Step 1: Prepare the spectrum for the fit.

    python scripts/make_spec_npz.py --fits data/X_spec.fits --z 7.13 --grating PRISM --out output/X.npz

Input: a FITS file whose first extension is a table with the observed
wavelength [um], the flux density f_nu [uJy], and its 1-sigma uncertainty [uJy].
Other column names can be specified with --cols WAVE FLUX ERR.

Output:
    <out>.npz   wavelength, flux density, uncertainty, and the metadata used by
                the fit (spectrum_id, z, grating, continuum window, and
                optionally M_UV and the redshift uncertainty)
    <out>.png   the spectrum with a power-law fit to the continuum

The continuum fit in this step is used only to inspect the data. The continuum
is fitted again in step 2, together with all other parameters.
"""
import argparse
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits

from dampingwing.constants import LYA_LAMBDA_A
from dampingwing.continuum import fit_powerlaw_linear
from dampingwing.io import save_spectrum
from dampingwing.spectrum import A1500_uJy_to_Muv, measure_sn_pix_1400

RC = {"font.family": "serif", "mathtext.fontset": "stix", "xtick.direction": "in", "ytick.direction": "in",
      "xtick.top": True, "ytick.right": True, "xtick.minor.visible": True, "ytick.minor.visible": True}


def read_fits(path, cols=("wave", "fnu", "fnu_err")):
    """(wavelength [um], f_nu [uJy], error [uJy]), sorted in wavelength."""
    with fits.open(path) as hdul:
        d = hdul[1].data
        w, f, e = (np.asarray(d[c], float) for c in cols)
    if not 0.3 < np.nanmedian(w) < 30:
        raise SystemExit(f"median wavelength {np.nanmedian(w):.4g}: the wavelength column must be in micron")
    i = np.argsort(w)
    return w[i], f[i], e[i]


def continuum_check(w, f, e, z, window):
    """Power-law fit in the continuum window and the S/N near rest 1400 A."""
    c = fit_powerlaw_linear(w * 1e4 / (1 + z), f, e, window)
    sn = measure_sn_pix_1400(w, f, e, z)
    return c, sn


def plot_check(ax, w, f, e, z, window, c):
    rest = w * 1e4 / (1 + z)
    ax.step(rest, f, where="mid", color="k", lw=1, label="spectrum")
    ax.fill_between(rest, f - e, f + e, step="mid", color="0.6", alpha=0.35, lw=0)
    x = np.linspace(*window, 200)
    ax.plot(x, c["A_1500"] * (x / 1500) ** c["beta"], color="#D55E00", lw=2, label="power-law continuum")
    ax.axvspan(*window, color="#D55E00", alpha=0.07, lw=0)
    ax.axvline(LYA_LAMBDA_A, color="#0072B2", ls=":", lw=1.2, label=r"Ly$\alpha$")
    s = (rest > 1050) & (rest < 2350) & np.isfinite(f)
    top = 1.35 * np.nanpercentile(f[s], 98)
    ax.set(xlim=(1050, 2350), ylim=(-0.25 * top, top),
           xlabel=r"rest wavelength [$\rm\AA$]", ylabel=r"$f_\nu$ [$\mu$Jy]")
    ax.legend(frameon=False, fontsize=9)


def main():
    matplotlib.use("Agg")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--fits", required=True)
    ap.add_argument("--z", type=float, required=True, help="systemic redshift")
    ap.add_argument("--grating", required=True, choices=["PRISM", "G140M", "G140H"])
    ap.add_argument("--out", required=True, help="output file, <name>.npz")
    ap.add_argument("--id", default=None, help="name of the spectrum (default: name of --out)")
    ap.add_argument("--z_err", type=float, default=None,
                    help="uncertainty of the redshift (default: set in the configuration file, 240 km/s for PRISM)")
    ap.add_argument("--muv", type=float, default=None,
                    help="M_UV measured from photometry (recommended; default: measured from the spectrum)")
    ap.add_argument("--cont_window", type=float, nargs=2, default=(1350.0, 2300.0), metavar=("LO", "HI"),
                    help="rest-frame continuum window [A]")
    ap.add_argument("--cols", nargs=3, default=("wave", "fnu", "fnu_err"), metavar=("WAVE", "FNU", "ERR"))
    a = ap.parse_args()

    w, f, e = read_fits(a.fits, a.cols)
    c, sn = continuum_check(w, f, e, a.z, a.cont_window)
    out = Path(a.out).with_suffix(".npz")
    meta = dict(spectrum_id=a.id or out.stem, z=a.z, grating=a.grating, source_fits=Path(a.fits).name,
                cont_rest_lo_um=a.cont_window[0] * 1e-4, cont_rest_hi_um=a.cont_window[1] * 1e-4)
    if a.z_err is not None:
        meta["z_err"] = a.z_err
    if a.muv is not None:
        meta["Muv"] = a.muv
    save_spectrum(out, w, f, e, meta)

    plt.rcParams.update(RC)
    fig, ax = plt.subplots(figsize=(8, 4))
    plot_check(ax, w, f, e, a.z, a.cont_window, c)
    ax.set_title(f"{meta['spectrum_id']}, z = {a.z:g}", fontsize=10)
    fig.savefig(out.with_suffix(".png"), dpi=140, bbox_inches="tight")

    print(f"wrote {out} and {out.with_suffix('.png')}")
    print(f"continuum: {c['A_1500']:.4f} +- {c['A_1500_err']:.4f} uJy at 1500 A, slope {c['beta']:.2f} in f_nu, "
          f"chi2/pixel {c['chi2_red']:.2f} ({c['npix']} pixels)")
    if c["ok"]:
        print(f"M_UV from this continuum: {A1500_uJy_to_Muv(c['A_1500'], a.z):.2f}"
              + (f"; the fit will use --muv {a.muv:.2f}" if a.muv is not None else " (no slit-loss correction)"))
    print(f"S/N at 1400 A: {sn['sn_pix_1400']:.1f} per pixel, {sn['sn100_1400']:.2f} per 100 km/s")


if __name__ == "__main__":
    main()
