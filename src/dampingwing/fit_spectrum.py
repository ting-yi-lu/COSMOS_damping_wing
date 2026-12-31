"""Fit one spectrum with the chosen bubble interior(s) and write the results.

    python -m dampingwing.fit_spectrum --spec spec.npz --interior transparent \\
        --cfg configs/damping_wing_fit.yml --outdir out/<spectrum_id>

This is the entry point for real spectra. It runs one fit per name
given to --interior (transparent, absorbed, fitted; see ``fit.INTERIORS``) and writes

    <outdir>/status.json                       fitted | no_continuum | failed, with the reason
    <outdir>/comparison.json                   transparent and absorbed only, if both are fitted: chi2_min, ln Z, differences
    <outdir>/<interior>/samples.npy            equal-weight posterior samples (parameter order in summary.json)
    <outdir>/<interior>/ln_prior_interim.npy   ln of the normalised fit prior at each sample; with
                                               run_info log_evidence_normalised_prior (Z_int) it gives
                                               p(d | Psi) = Z_int mean_k[pi(theta_k | Psi) / pi_int(theta_k)]
                                               for any population prior pi(theta | Psi)
    <outdir>/<interior>/summary.json           percentiles, classification of logD, the number to quote
    <outdir>/<interior>/run_info.json          setup and sampler diagnostics
    <outdir>/<interior>/corner.png, ppc.png    unless --no_plots

for each <interior>. A spectrum whose continuum is below
``continuum.min_snr`` sigma is not fitted; status.json then says "no_continuum".
The spectrum file is the .npz of ``io.save_spectrum``; its metadata must give z
and grating (or R_obs), and should give spectrum_id (it seeds the sampler).
``fit_spectrum(..., meta_update={...})`` replaces metadata entries before the
fit, e.g. a redshift or a continuum window that changed after the file was
written; status.json records what was replaced.
"""

from __future__ import annotations

import argparse
import json
import traceback
from pathlib import Path

import numpy as np

from .fit import INTERIORS, NoContinuumError, run_fit_interiors, write_plots
from .io import load_spectrum


def _clean(obj):
    """JSON without NaN or numpy types (NaN becomes null)."""
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, np.ndarray)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return float(obj) if np.isfinite(obj) else None
    return obj


def _write(path, obj):
    with open(path, "w") as fh:
        json.dump(_clean(obj), fh, indent=2)


def fit_spectrum(spec, cfg, outdir, plots=True, interiors=("transparent", "absorbed"), meta_update=None):
    """Fit the spectrum file ``spec`` with config dict ``cfg``; returns the status dict.
    meta_update: metadata entries that replace those stored in the file."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    wl, fl, err, meta = load_spectrum(spec)
    status = dict(spec=str(spec), spectrum_id=meta.get("spectrum_id"))
    if meta_update:
        status["meta_replaced"] = {k: dict(file=meta.get(k), used=v) for k, v in meta_update.items() if meta.get(k) != v}
        meta = dict(meta, **meta_update)
    status.update(z=meta.get("z"), grating=meta.get("grating"))
    if err is None:
        status.update(status="failed", reason="flerr_uJy is missing from the spectrum file")
        _write(outdir / "status.json", status)
        return status
    try:
        out = run_fit_interiors(wl, fl, err, meta, cfg, interiors=interiors)
    except NoContinuumError as e:
        status.update(status="no_continuum", reason=str(e))
        _write(outdir / "status.json", status)
        return status
    except Exception as e:
        status.update(status="failed", reason=f"{type(e).__name__}: {e}", traceback=traceback.format_exc())
        _write(outdir / "status.json", status)
        return status

    for name in interiors:
        res, d = out[name], outdir / name
        d.mkdir(exist_ok=True)
        np.save(d / "samples.npy", res["samples"])
        np.save(d / "ln_prior_interim.npy", res["ln_prior_interim"])
        _write(d / "summary.json", res["summary"])
        _write(d / "run_info.json", dict(res["info"], spec=str(spec), interior=name))
        if plots:
            c = dict(cfg, igm_model=dict(cfg.get("igm_model") or {}, xHI_bubble=INTERIORS[name]))
            write_plots(res, wl, fl, err, meta, c, d, n_draw=int((cfg.get("output") or {}).get("ppc_draw", 50)))
    if "comparison" in out:
        _write(outdir / "comparison.json", out["comparison"])
    status.update(
        status="fitted",
        converged={n: bool(out[n]["info"]["converged"]) for n in interiors},
        kind={n: out[n]["summary"]["logD_constraint"]["kind"] for n in interiors},
        quote={n: out[n]["summary"]["logD_quote"] for n in interiors},
        comparison=out.get("comparison"))
    _write(outdir / "status.json", status)
    return status


def main(argv=None):
    import yaml

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--spec", required=True, help="spectrum file (.npz of io.save_spectrum)")
    ap.add_argument("--cfg", required=True, help="YAML config, e.g. configs/damping_wing_fit.yml")
    ap.add_argument("--interior", required=True, nargs="+", choices=list(INTERIORS),
                    help="gas inside the bubble: transparent (no neutral gas), absorbed (all flux blueward of Lya is "
                         "absorbed), or fitted (its neutral fraction is a free parameter); one fit is run per name")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--no_plots", action="store_true")
    args = ap.parse_args(argv)
    with open(args.cfg) as fh:
        cfg = yaml.safe_load(fh)
    s = fit_spectrum(args.spec, cfg, args.outdir, plots=not args.no_plots, interiors=tuple(dict.fromkeys(args.interior)))
    if s["status"] == "fitted":
        for name, kind in s["kind"].items():
            print(f"[DONE] {s['spectrum_id']}  {name}: {kind}, converged: {s['converged'][name]}")
    else:
        print(f"[{s['status'].upper()}] {s['spectrum_id']}  {s['reason']}")
    return 0 if s["status"] != "failed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
