# COSMOS damping-wing fitting

This repository contains scripts to fit the Lyman alpha damping wing in CAMPFIRE spectra and infer the size of the ionized bubble.

Given one reduced spectrum and its redshift, the pipeline (1) fits and then
*fixes* the UV continuum, (2) builds an IGM damping-wing model grid tailored to
that exact spectrum, and (3) runs an MCMC that infers the bubble radius (along
with the Lyα line and any intervening DLA) from the shape of the wing.

**You provide** a reduced spectrum (FITS), its redshift, and the grating.
**The scripts compute** the continuum fit, the S/N, the IGM model grid, and the
posterior on `R_bub`.

---

## Requirements

Python 3.10+ and:

```bash
pip install numpy scipy "astropy>=6.1" emcee corner matplotlib pyyaml
```

`astropy >= 6.1` is required for NumPy 2 compatibility.
`numpy==2.4.6`
---

## Layout

```
COSMOS_damping_wing_paper/
├── data/
│   └── capers_cosmos_p1_prism_clear_51918_spec.fits   example spectrum
├── scripts/
│   ├── make_spec_npz.py       FITS + z      -> canonical spec_npz (+ QA png)
│   ├── make_igm_lut.py        spec_npz      -> per-spectrum IGM damping-wing LUT
│   ├── fit_single_spec.py     spec_npz + LUT -> MCMC posterior on R_bub
│   ├── final_utils.py         shared physics + IO — do not edit
│   └── cfg/
│       └── cfg_campfire_bayes.yml   fit window, priors, IGM physics, sampler
├── output/                    created at run time (see Outputs)
└── README.md
```


---

## Quickstart

Run from the repository root. Set the source redshift (`--z`) from your catalog.

```bash
# 1/3  FITS -> spec_npz
python scripts/make_spec_npz.py \
    --fits    data/capers_cosmos_p1_prism_clear_51918_spec.fits \
    --z       7.13  --grating PRISM \
    --id      capers_cosmos_51918 \
    --out     output/spec_npz/capers_cosmos_51918.npz

# 2/3  spec_npz -> per-spectrum IGM LUT
python scripts/make_igm_lut.py \
    --mode    campfire --cfg scripts/cfg/cfg_campfire_bayes.yml \
    --specdir output/spec_npz --outdir output/igm_lut

# 3/3  MCMC damping-wing fit -> R_bub
python scripts/fit_single_spec.py \
    --spec    output/spec_npz/capers_cosmos_51918.npz \
    --cfg     scripts/cfg/cfg_campfire_bayes.yml \
    --igm_lut output/igm_lut \
    --outdir  output/inference/capers_cosmos_51918
```



---

## What each step does (and its I/O)

**1. `make_spec_npz.py` — spectrum in, `spec_npz` out.**
Reads the FITS (observed wavelength in µm, flux and error in µJy), de-redshifts,
and fits a rest-frame power-law continuum, `f_nu = A_1500 · (λ_rest / 1500 Å) ^ β`,
in a clean window (default rest 1400–1800 Å, redward of the damping wing). It
measures the wing-local S/N near rest 1400 Å and writes
`output/spec_npz/<id>.npz` plus a QA thumbnail. The continuum is held **fixed**
during the fit, so open the `.png` and check the continuum before trusting the
result.

**2. `make_igm_lut.py` (campfire mode) — `spec_npz` in, LUT out.**
Builds a lookup table of the neutral-IGM damping-wing transmission versus bubble
radius, on the spectrum's exact wavelength grid and redshift, using the physics
in the config (neutral fraction outside the bubble, IGM temperature, etc.).
Writes `output/igm_lut/<id>_lut.npz`.

**3. `fit_single_spec.py` — `spec_npz` + LUT in, posterior out.**
Runs an `emcee` MCMC over five parameters — Lyα equivalent width `EW`, velocity
offset `DV`, `log10 R_bub`, `log10 N_HI`, and DLA covering fraction `fcov` —
with the continuum fixed and the IGM LUT plugged in. Writes
`output/inference/<id>/` (samples, summary, plots).

---

## Outputs

```
output/
├── spec_npz/<id>.npz      canonical spectrum + meta (z, R_obs, A_1500, beta, …)
├── spec_npz/<id>.png      continuum QA — eyeball this
├── igm_lut/<id>_lut.npz   IGM model grid
└── inference/<id>/
    ├── summary.json       R_bub_cMpc (p16/p50/p84) + every parameter
    ├── corner.png         posterior corner plot
    ├── ppc.png            posterior model vs. data
    └── run_info.json      runtime, acceptance fraction, LUT path
```

Read the bubble size straight from `summary.json`:

```bash
python -c "import json; r=json.load(open('output/inference/capers_cosmos_51918/summary.json'))['R_bub_cMpc']; print(f\"R_bub = {r['p50']:.1f} +{r['p84']-r['p50']:.1f}/-{r['p50']-r['p16']:.1f} cMpc\")"
```

---

## Configuration

`scripts/cfg/cfg_campfire_bayes.yml` sets the rest-frame fit window (default
1180–1350 Å), the flat priors on the five parameters, the IGM physics, and the
MCMC sampler settings. Two rules:

- Use the **same** config for step 2 and step 3 — the LUT's physics is validated
  against the config at fit time, and the fit aborts if they disagree.
- If you change the `igm_model` block, **rebuild the LUT** (rerun step 2).

---

## Using your own spectrum

Drop a FITS file into `data/` and point `--fits` at it. The reader expects the
spectrum in the first extension with columns `wave` (µm), `fnu` (µJy), and
`fnu_err` (µJy). If your columns are named differently, edit
`read_campfire_fits` at the top of `make_spec_npz.py` — that is the only place it
matters.

Set `--grating` to the disperser (`PRISM` / `G140M` / `G140H`); it fixes the
spectral resolution used in the model. If the default continuum window overlaps
a line or falls off the edge of your spectrum, move it with `--cont_lo_A` /
`--cont_hi_A` (rest-frame Å).