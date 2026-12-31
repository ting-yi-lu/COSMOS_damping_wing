"""Step 3: Summarize the results of the fit.

    python scripts/plot_fit.py --spec output/X.npz --cfg configs/damping_wing_fit.yml --fitdir output/X

This script reads the output of step 2 and writes the following files to --fitdir:
    result.txt          constraint on D, chi-square, and convergence for each interior
    spectrum_fit.png    spectrum with the 68% range of the fitted models, and residuals
    logD_posterior.png  posterior distribution of log10 D
    corner.png          posterior distributions and fitted values of all parameters
"""
import argparse
import copy
import json
from pathlib import Path

import matplotlib
import numpy as np
import yaml

from dampingwing.fit import INTERIORS, build_model, initial_continuum
from dampingwing.io import load_spectrum

RC = {"font.family": "serif", "mathtext.fontset": "stix", "xtick.direction": "in", "ytick.direction": "in",
      "xtick.top": True, "ytick.right": True, "xtick.minor.visible": True, "ytick.minor.visible": True}
COLOR = {"transparent": "#0072B2", "absorbed": "#D55E00", "fitted": "#009E73"}
STYLE = {"transparent": "-", "absorbed": "--", "fitted": ":"}
LABEL = {"EW": r"EW [$\rm\AA$]", "DV": r"$\Delta v$ [km/s]", "logD": r"$\log D$ [cMpc]", "logNHI": r"$\log N_{\rm HI}$",
         "fcov": r"$f_{\rm cov}$", "A1500": r"$A_{1500}$ [$\mu$Jy]", "beta": r"$\beta_\nu$", "dvsys": r"$\delta v_{\rm sys}$ [km/s]",
         "logxHIbub": r"$\log x_{\rm HI}^{\rm bub}$"}


def load_fit(fitdir):
    """{interior: dict(samples, names, summary, info)} of the last run of step 2 in this folder."""
    fitdir = Path(fitdir)
    status = json.load(open(fitdir / "status.json"))
    if status["status"] != "fitted":
        raise SystemExit(f"{fitdir}: {status['status']}, {status.get('reason')}")
    out = {}
    for k in COLOR:
        if k in status["kind"]:
            info = json.load(open(fitdir / k / "run_info.json"))
            out[k] = dict(samples=np.load(fitdir / k / "samples.npy"), info=info, names=list(info["theta_best"]),
                          summary=json.load(open(fitdir / k / "summary.json")))
    return out


def quote(q):
    """The number to report, from summary.json (logD_quote). Limits are 95%; 68% classes are hints."""
    kind, tag = q["kind"], " (68% hint only, not a constraint)" if q["hint"] else ""
    if kind == "measurement":
        lo, hi = q["D_cMpc_interval_68"]
        return f"D = {q['D_cMpc']:.3g} (+{hi - q['D_cMpc']:.2g} -{q['D_cMpc'] - lo:.2g}) cMpc, 68% interval" + tag
    if kind == "upper_limit":
        return f"D < {q['D_upper_cMpc']:.3g} cMpc" + (tag or " (95%)")
    if kind == "lower_limit":
        return f"D > {q['D_lower_cMpc']:.3g} cMpc" + (tag or " (95%)")
    return "D unconstrained"


def model_for(interior, w, f, e, meta, cfg):
    """The model of step 2 for one interior (same config, same metadata)."""
    c = copy.deepcopy(cfg)
    c.setdefault("igm_model", {})["xHI_bubble"] = INTERIORS[interior]
    c0 = initial_continuum(w, f, e, meta, c)
    return build_model(w, meta, c, c0["A_1500"], c0["beta"])


def model_band(model, samples, n=300):
    """16th, 50th and 84th percentile of the model on the fitted pixels."""
    i = np.random.default_rng(1).choice(len(samples), min(n, len(samples)), replace=False)
    return np.percentile([model(t) for t in samples[i]], [16, 50, 84], axis=0)


def plot_spectrum(axes, w, f, e, meta, cfg, fits):
    """Data and model in axes[0], residuals of each fit in axes[1]."""
    rest = w * 1e4 / (1 + meta["z"])
    axes[0].step(rest, f, where="mid", color="k", lw=1, label="spectrum")
    axes[0].fill_between(rest, f - e, f + e, step="mid", color="0.6", alpha=0.35, lw=0)
    for k, r in fits.items():
        m = model_for(k, w, f, e, meta, cfg)
        x = m.lam_pix_fit / (1 + meta["z"])
        lo, mid, hi = model_band(m, r["samples"])
        axes[0].fill_between(x, lo, hi, step="mid", color=COLOR[k], alpha=0.25, lw=0)
        axes[0].step(x, mid, where="mid", color=COLOR[k], ls=STYLE[k], lw=1.6, label=f"{k} interior")
        axes[1].step(x, (f[m.in_fit] - mid) / e[m.in_fit], where="mid", color=COLOR[k], ls=STYLE[k], lw=1)
    axes[1].axhline(0, color="0.5", lw=0.8)
    s = (rest > 1080) & (rest < 2350) & np.isfinite(f)
    top = 1.35 * np.nanpercentile(f[s], 98)
    axes[0].set(xlim=(1080, 2350), ylim=(-0.25 * top, top), ylabel=r"$f_\nu$ [$\mu$Jy]")
    axes[1].set(ylim=(-4, 4), xlabel=r"rest wavelength [$\rm\AA$]", ylabel=r"residual [$\sigma$]")
    axes[0].legend(frameon=False, fontsize=9)


def plot_logD(ax, fits):
    for k, r in fits.items():
        q = r["summary"]["logD_quote"]
        ax.hist(r["samples"][:, r["names"].index("logD")], bins=50, range=q["prior_logD"], density=True,
                histtype="step", lw=2, color=COLOR[k], ls=STYLE[k], label=f"{k}: {quote(q)}")
    ax.set(xlabel=r"$\log_{10}\, D$ [cMpc]", ylabel="posterior density")
    ax.set_ylim(0, 1.35 * ax.get_ylim()[1])
    ax.legend(frameon=False, fontsize=8, loc="upper right")


def fitted_value(name, values, quote_logD):
    """Median and 68% interval of one parameter; for logD, the constraint of result.txt."""
    if name == "logD" and quote_logD["kind"] != "measurement":
        q, level = quote_logD, "68%" if quote_logD["hint"] else "95%"
        if q["kind"] == "upper_limit":
            return f"< {q['logD_upper']:.2f} ({level})"
        if q["kind"] == "lower_limit":
            return f"> {q['logD_lower']:.2f} ({level})"
        return "unconstrained"
    lo, mid, hi = np.percentile(values, [16, 50, 84])
    digits = max(0, 1 - int(np.floor(np.log10(min(hi - mid, mid - lo)))))
    return rf"${mid:.{digits}f}^{{+{hi - mid:.{digits}f}}}_{{-{mid - lo:.{digits}f}}}$"


def plot_corner(fits):
    """Corner plot of all parameters, with the fitted values above the diagonal panels."""
    import corner
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator
    first = max(fits, key=lambda k: len(fits[k]["names"]))       # "fitted" has one more parameter
    names = fits[first]["names"]
    n = len(names)
    column = {k: {p: r["samples"][:, i] for i, p in enumerate(r["names"])} for k, r in fits.items()}
    rng = {p: tuple(np.percentile(np.concatenate([c[p] for c in column.values() if p in c]), [0.1, 99.9])) for p in names}
    style = dict(plot_datapoints=False, plot_density=False, levels=(0.68, 0.95), bins=25, smooth=1.0)
    fig = corner.corner(fits[first]["samples"], color=COLOR[first], range=[rng[p] for p in names],
                        labels=[LABEL.get(p, p) for p in names], max_n_ticks=3, hist_kwargs=dict(density=True),
                        label_kwargs=dict(fontsize=20), labelpad=0.08, **style)
    axes = np.array(fig.axes).reshape(n, n)
    for k in fits:
        if k == first:
            continue
        for i, p in enumerate(names):
            if p not in column[k]:
                continue
            axes[i, i].hist(column[k][p], bins=25, range=rng[p], density=True, histtype="step", color=COLOR[k])
            for j, q in enumerate(names[:i]):
                if q in column[k]:
                    corner.hist2d(column[k][q], column[k][p], ax=axes[i, j], range=[rng[q], rng[p]], color=COLOR[k], **style)
                    axes[i, j].set(xlim=rng[q], ylim=rng[p])
                    axes[i, j].xaxis.set_major_locator(MaxNLocator(3, prune="lower"))
                    axes[i, j].yaxis.set_major_locator(MaxNLocator(3, prune="lower"))
                    axes[i, j].tick_params(which="both", labelbottom=i == n - 1, labelleft=j == 0)
    for i, p in enumerate(names):
        shown = [k for k in fits if p in column[k]]
        top = max(np.histogram(column[k][p], bins=25, range=rng[p], density=True)[0].max() for k in shown)
        axes[i, i].set(xlim=rng[p], ylim=(0, 1.1 * top))
        for m, k in enumerate(reversed(shown)):
            axes[i, i].text(0.5, 1.04 + 0.2 * m, fitted_value(p, column[k][p], fits[k]["summary"]["logD_quote"]),
                            transform=axes[i, i].transAxes, ha="center", va="bottom", fontsize=20, color=COLOR[k])
        axes[i, i].text(0.5, 1.08 + 0.2 * len(shown), LABEL.get(p, p), transform=axes[i, i].transAxes,
                        ha="center", va="bottom", fontsize=20)
    for ax in fig.axes:
        ax.tick_params(labelsize=13)
    fig.legend(handles=[Line2D([], [], color=COLOR[k], lw=3, label=f"{k} interior") for k in fits],
               loc="upper right", fontsize=28, frameon=False)
    return fig


def result_text(meta, fits):
    out = [f"{meta['spectrum_id']}, z = {meta['z']:g}, {meta['grating']}",
           "D: line-of-sight distance from the galaxy to the first neutral gas [comoving Mpc]"]
    for k, r in fits.items():
        i = r["info"]
        out.append(f"{k:12s} {quote(r['summary']['logD_quote'])}; chi2 = {i['chi2_min']:.1f} for {i['n_pix_fit']} pixels; "
                   f"ln evidence = {i['log_evidence']:.2f}; converged: {i['converged']}")
    return "\n".join(out)


def main():
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update(RC)
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--spec", required=True)
    ap.add_argument("--cfg", required=True, help="configuration file used in step 2")
    ap.add_argument("--fitdir", required=True, help="output folder of step 2 (--outdir)")
    a = ap.parse_args()
    w, f, e, meta = load_spectrum(a.spec)
    cfg = yaml.safe_load(open(a.cfg))
    fits, d = load_fit(a.fitdir), Path(a.fitdir)

    text = result_text(meta, fits)
    (d / "result.txt").write_text(text + "\n")
    print(text)
    fig, ax = plt.subplots(2, 1, figsize=(9, 5.5), sharex=True, gridspec_kw=dict(height_ratios=[3, 1], hspace=0.05))
    plot_spectrum(ax, w, f, e, meta, cfg, fits)
    fig.savefig(d / "spectrum_fit.png", dpi=140, bbox_inches="tight")
    fig, ax = plt.subplots(figsize=(6.5, 4))
    plot_logD(ax, fits)
    fig.savefig(d / "logD_posterior.png", dpi=140, bbox_inches="tight")
    plot_corner(fits).savefig(d / "corner.png", dpi=100, bbox_inches="tight")


if __name__ == "__main__":
    main()
