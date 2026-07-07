#!/usr/bin/env python3
"""
final_01_make_igm_lut.py

Build IGM damping-wing LUTs. Two modes:

mock mode
---------
Reads a paramrec config (with global.z, spectrum.rest_min_A/max_A, and
instrument.R_obs_grid). Writes one LUT per R_obs at the cfg z.

  python final_01_make_igm_lut.py \
      --mode mock \
      --cfg cfg/cfg_paramrec_bayes.yml \
      --outdir Data/runs/paramrec_XXX/igm_lut

campfire mode
-------------
Reads every spec_npz in --specdir and builds ONE LUT per spectrum, at
that spectrum's exact z and on its exact wavelength grid. Uses physics
parameters from the campfire cfg (igm_model section).

  python final_01_make_igm_lut.py \
      --mode campfire \
      --cfg cfg/cfg_campfire_bayes.yml \
      --specdir Data/runs/campfire_XXX/spec_npz \
      --outdir Data/runs/campfire_XXX/igm_lut
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import yaml

sys.path.append(str(Path(__file__).parent.resolve()))
import final_utils as fu


def load_cfg(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def make_obs_grid_for_mock(rest_min_A, rest_max_A, z, R_obs):
    """Linear observed grid with spacing set by R_obs."""
    lo = float(rest_min_A) * (1.0 + float(z))
    hi = float(rest_max_A) * (1.0 + float(z))
    dlam = 0.5 * (lo + hi) / float(R_obs)
    return np.arange(lo, hi + 0.5 * dlam, dlam, dtype=float)


def build_one_lut(lam_obs_A, z_source, cfg_igm, R_grid_cMpc):
    """Helper wrapping fu.build_igm_lut with cfg-driven physics."""
    return fu.build_igm_lut(
        lam_obs_A=lam_obs_A,
        z_source=float(z_source),
        R_grid_cMpc=R_grid_cMpc,
        xHI_IGM=float(cfg_igm["xHI_IGM"]),
        T_IGM=float(cfg_igm["T_IGM"]),
        n_z=int(cfg_igm["n_z_igm"]),
        R_eps=float(cfg_igm["R_eps"]),
        X_H=float(cfg_igm["X_H"]),
    )


def run_mock_mode(args, cfg):
    z = float(cfg["global"]["z"])
    rest_min_A = float(cfg["spectrum"]["rest_min_A"])
    rest_max_A = float(cfg["spectrum"]["rest_max_A"])
    R_obs_grid = list(cfg["instrument"]["R_obs_grid"])
    cfg_igm = cfg["igm_model"]

    outdir = Path(args.outdir)
    fu.ensure_dir(outdir)
    R_grid = np.logspace(args.R_min_log, args.R_max_log, args.n_R)

    print(f"[INFO] mock mode: z={z}, rest=[{rest_min_A:.0f}, {rest_max_A:.0f}] A, R_obs={R_obs_grid}")
    print(f"[INFO] R_bub grid: 10^[{args.R_min_log:.2f}, {args.R_max_log:.2f}] cMpc, n={args.n_R}")

    for R_obs in R_obs_grid:
        lam_obs_A = make_obs_grid_for_mock(rest_min_A, rest_max_A, z, R_obs)
        lut = build_one_lut(lam_obs_A, z, cfg_igm, R_grid)
        out = outdir / (
            f"igm_lut_z{z:.2f}_rest{int(rest_min_A)}_{int(rest_max_A)}_"
            f"Robs{int(R_obs)}_logR{args.R_min_log:.1f}_{args.R_max_log:.1f}_"
            f"nR{args.n_R}.npz"
        )
        fu.save_igm_lut(lut, out)
        print(f"[OK] wrote {out}  ({len(lam_obs_A)} pix)")


def run_campfire_mode(args, cfg):
    cfg_igm = cfg["igm_model"]
    specdir = Path(args.specdir)
    outdir = Path(args.outdir)
    fu.ensure_dir(outdir)
    R_grid = np.logspace(args.R_min_log, args.R_max_log, args.n_R)

    spec_paths = sorted(specdir.glob("*.npz"))
    if not spec_paths:
        raise FileNotFoundError(f"No .npz files in {specdir}")

    print(f"[INFO] campfire mode: {len(spec_paths)} spectra in {specdir}")
    print(f"[INFO] R_bub grid: 10^[{args.R_min_log:.2f}, {args.R_max_log:.2f}] cMpc, n={args.n_R}")
    print(f"[INFO] physics: xHI={float(cfg_igm['xHI_IGM'])}, T_IGM={float(cfg_igm['T_IGM']):.0f}K, "
          f"X_H={float(cfg_igm['X_H'])}, n_z={int(cfg_igm['n_z_igm'])}")

    for i, sp in enumerate(spec_paths, 1):
        wl_obs_um, fl_uJy, flerr_uJy, meta = fu.load_spectrum(sp)
        # Canonical per-spectrum id: prefer spectrum_id, else the file stem
        # (spec files are named by spectrum_id at ingest). Kept consistent with
        # final_03_fit_single_spec.select_igm_lut, which looks up <id>_lut.npz.
        spec_id = str(meta.get("spectrum_id") or meta.get("target_id") or sp.stem)
        target_id = spec_id
        z = float(meta["z"])
        lam_obs_A = wl_obs_um * 1e4

        # Trim to the wavelength range that matters for the wing fit,
        # with a generous margin around the cfg fit_window.
        rest_min_A = float(cfg["fit_window"]["rest_min_A"]) - 30.0
        rest_max_A = float(cfg["fit_window"]["rest_max_A"]) + 30.0
        lo_obs = rest_min_A * (1.0 + z)
        hi_obs = rest_max_A * (1.0 + z)
        m = (lam_obs_A >= lo_obs) & (lam_obs_A <= hi_obs)
        if not np.any(m):
            print(f"[SKIP] {target_id}: no pixels in [{lo_obs:.0f}, {hi_obs:.0f}] A")
            continue

        lam_lut_A = lam_obs_A[m]
        lut = build_one_lut(lam_lut_A, z, cfg_igm, R_grid)
        out = outdir / f"{target_id}_lut.npz"
        fu.save_igm_lut(lut, out)

        if i % 5 == 0 or i == len(spec_paths):
            print(f"[OK] {i}/{len(spec_paths)}  {target_id}  z={z:.3f}  {len(lam_lut_A)} pix")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["mock", "campfire"])
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--specdir", default=None, help="campfire mode only")
    ap.add_argument("--R_min_log", type=float, default=-1.0)
    ap.add_argument("--R_max_log", type=float, default=2.5)
    ap.add_argument("--n_R", type=int, default=120)
    args = ap.parse_args()

    cfg = load_cfg(args.cfg)

    if args.mode == "mock":
        run_mock_mode(args, cfg)
    else:
        if args.specdir is None:
            raise ValueError("--specdir required for campfire mode")
        run_campfire_mode(args, cfg)


if __name__ == "__main__":
    main()