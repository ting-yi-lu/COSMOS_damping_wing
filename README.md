# COSMOS damping-wing fitting

**Ionized bubble sizes from Lyα damping wings in JWST/NIRSpec spectra**

This repository provides a Python code that fits the Lyα damping wing in the rest-frame UV spectrum of a galaxy at z ≳ 6 and infers the size of the ionized bubble around it. The code models the galaxy continuum, the Lyα emission line, a local HI absorber, and the neutral intergalactic medium (IGM) outside the bubble, and samples all parameters together with nested sampling. It supports NIRSpec PRISM, G140M, and G140H spectra.

Throughout this repository, the bubble size *D* is the line-of-sight distance from the galaxy to the first neutral gas, in comoving Mpc (cMpc). Note that *D* is not the radius of the bubble.

> [!IMPORTANT]
> Bubble sizes derived with the July 2026 version of this code should not be used. See [Changes from the July 2026 version](#changes-from-the-july-2026-version).

**On this page**

- [Installation](#installation)
- [Quickstart](#quickstart)
- [Fitting a spectrum](#fitting-a-spectrum): [input format](#input-format), [step 1](#step-1-prepare-the-spectrum), [step 2](#step-2-fit-the-spectrum), [step 3](#step-3-summarize-the-results)
- [Interpreting the results](#interpreting-the-results)
- [Description of the model](#description-of-the-model)
- [Known issues and workarounds](#known-issues-and-workarounds)
- [Changes from the July 2026 version](#changes-from-the-july-2026-version)
- [Repository contents](#repository-contents)
- [References](#references)

## Installation

The code requires Python 3.10 or later. We recommend installing it in a new virtual or conda environment:

```bash
git clone https://github.com/ting-yi-lu/COSMOS_damping_wing.git
cd COSMOS_damping_wing
pip install -e ".[notebook]"
```

The `[notebook]` option also installs JupyterLab, which is needed only to run the example notebook.

## Quickstart

The `example/` folder demonstrates the full procedure on one NIRSpec PRISM spectrum, a galaxy at z = 7.13 from the CAPERS survey. To run all steps, use the following command from the top folder of the repository:

```bash
bash example/run_example.sh
```

The run takes about 4 minutes on a single CPU core, and the output files are written to `example/output/`. Then open the notebook [`example/example.ipynb`](example/example.ipynb), which plots and describes the output of each step. The notebook can also be viewed on GitHub without running the code.

## Fitting a spectrum

The procedure is divided into 3 steps, each with its own script. The commands below should be run from the top folder of the repository. To see all available arguments of a script, use the `-h` option.

### Input format

The input spectrum is a FITS file whose first extension is a table with 3 columns:

- `wave`: observed wavelength in µm
- `fnu`: flux density f_ν in µJy
- `fnu_err`: 1σ uncertainty of f_ν in µJy

If the columns have different names, they can be specified with `--cols WAVE FLUX ERR` in step 1. Pixels with non-finite values or with uncertainties that are zero or negative are excluded from the fit.

### Step 1: Prepare the spectrum

**Script:** `scripts/make_spec_npz.py`<br>
**Input:** 1-D spectrum (FITS table), redshift, disperser<br>
**Output:** input file for the fit (`my_galaxy.npz`), diagnostic figure (`my_galaxy.png`)

```bash
python scripts/make_spec_npz.py --fits my_spec.fits --z 7.13 --grating PRISM \
    --muv -20.3 --out output/my_galaxy.npz
```

This step converts the spectrum to the format used by the fit. It also fits a power law to the continuum at 1350–2300 Å and measures the signal-to-noise ratio (S/N) near 1400 Å. These values are used only to inspect the data; the continuum is fitted again in step 2.

The `--grating` argument is one of `PRISM`, `G140M`, or `G140H`. The following arguments are optional but recommended:

- `--muv`: absolute UV magnitude measured from photometry, which sets the priors on the Lyα line. By default, M_UV is measured from the spectrum, which underestimates the luminosity if slit losses are not corrected.
- `--z_err`: uncertainty of the redshift. By default, the values of σ in Table 2 are used. This argument should be set whenever the uncertainty is known, in particular if the redshift was measured from a higher-resolution spectrum.

Before continuing, inspect `my_galaxy.png` and check that the continuum is detected and free of artifacts.

### Step 2: Fit the spectrum

**Script:** `scripts/fit_spectrum.py`<br>
**Input:** `my_galaxy.npz`, configuration file (`configs/damping_wing_fit.yml`)<br>
**Output:** posterior samples, parameter summaries, and sampler diagnostics, in one folder per interior, e.g., `my_galaxy/transparent/`

```bash
python scripts/fit_spectrum.py --spec output/my_galaxy.npz \
    --cfg configs/damping_wing_fit.yml --interior transparent --outdir output/my_galaxy --no_plots
```

This step fits the [model](#description-of-the-model) to the spectrum with nested sampling. The `--interior` argument is required and sets the assumption about the [gas inside the bubble](#gas-inside-the-bubble):

- `transparent`: no neutral gas
- `absorbed`: enough neutral gas to absorb all flux blueward of Lyα
- `fitted`: the neutral fraction of the gas is a free parameter

To compare different assumptions, give more than one name, e.g., `--interior transparent absorbed fitted`. One fit is then run for each name, and step 3 shows the results together.

By default, a spectrum whose continuum is detected at less than 2σ is not fitted, and the reason is recorded in `my_galaxy/status.json`. The `--no_plots` option skips the diagnostic plots of the sampler, which are not needed for step 3.

### Step 3: Summarize the results

**Script:** `scripts/plot_fit.py`<br>
**Input:** `my_galaxy.npz`, configuration file, output folder of step 2<br>
**Output:** `result.txt`, `spectrum_fit.png`, `logD_posterior.png`, `corner.png`, in `my_galaxy/`

```bash
python scripts/plot_fit.py --spec output/my_galaxy.npz \
    --cfg configs/damping_wing_fit.yml --fitdir output/my_galaxy
```

This step writes the constraint on *D* to a text file and plots the fitted models, the residuals, and the posterior distributions.

## Interpreting the results

The file `result.txt` contains one line for each interior that was fitted. For the example spectrum, these are:

```
transparent  D < 24.1 cMpc (95%); chi2 = 35.9 for 55 pixels; ln evidence = 199.95; converged: True
absorbed     D < 4.15 cMpc (68% hint only, not a constraint); chi2 = 35.9 for 55 pixels; ln evidence = 200.07; converged: True
fitted       D < 52 cMpc (95%); chi2 = 35.9 for 55 pixels; ln evidence = 199.99; converged: True
```

Table 1 describes the types of constraints.

**Table 1. Types of constraints on the bubble size**

| Type | Reported value | Condition |
|---|---|---|
| Measurement | median and 68% interval | both very small and very large *D* are ruled out |
| Upper limit | 95% upper limit | only very large *D* is ruled out |
| Lower limit | 95% lower limit | only very small *D* is ruled out |
| Unconstrained | none | neither is ruled out |

Here, "ruled out" refers to the 95% level. If a value of *D* is ruled out only at the 68% level, the result is labeled "68% hint". Such results depend strongly on the prior and should not be used as constraints.

Note that all values assume a flat prior in log *D* between 0.1 and 316 cMpc. This prior should be stated when the results are published.

## Description of the model

### Model spectrum

The code models the spectrum at rest-frame wavelengths of 1100–2300 Å. The intrinsic spectrum of the galaxy consists of a power-law continuum and a Gaussian Lyα emission line. This spectrum is multiplied by the transmission of 2 absorbers: a local HI absorber at the redshift of the galaxy, which may cover only part of the source, and the neutral IGM beyond the distance *D*. The IGM is assumed to be fully neutral from the edge of the bubble down to z = 5.3. The model is then convolved with the line spread function of the instrument and averaged over each detector pixel.

### Parameters and priors

Table 2 lists the free parameters. The ranges and prior types can be changed in the configuration file.

**Table 2. Free parameters of the model**

| Parameter | Description | Units | Default prior |
|---|---|---|---|
| `logD` | log₁₀ of the bubble size *D* | cMpc | flat, −1 to 2.5 |
| `EW` | rest-frame equivalent width of the Lyα line | Å | log-normal that depends on M_UV (Tang et al. 2024) |
| `DV` | velocity offset of the Lyα line | km/s | log-normal that depends on M_UV and redshift (Mason et al. 2018) |
| `logNHI` | log₁₀ of the HI column density of the local absorber | cm⁻² | flat, 17 to 23.5 |
| `fcov` | covering fraction of the local absorber | – | flat, 0 to 1 |
| `A1500` | continuum flux density at 1500 Å | µJy | flat |
| `beta` | continuum slope in f_ν | – | flat, −1.5 to 1.5 |
| `dvsys` | offset from the input redshift | km/s | Gaussian; σ = 240 km/s for PRISM, 50 km/s for gratings |
| `logxHIbub` | log₁₀ of the neutral fraction of the gas inside the bubble (only with `--interior fitted`) | – | flat, −8 to −3 |

### Gas inside the bubble

Residual neutral gas inside the bubble affects the flux blueward of Lyα, but its amount is not known. Table 3 lists the available assumptions, one of which is chosen for each fit with the `--interior` argument. The assumption that is used should be stated with the result.

**Table 3. Assumptions about the gas inside the bubble**

| `--interior` | Description |
|---|---|
| `transparent` | The bubble contains no neutral gas. Part of the flux blueward of Lyα is transmitted. |
| `absorbed` | The bubble contains enough residual neutral gas to absorb all flux blueward of Lyα. |
| `fitted` | The bubble has a uniform neutral fraction, which is fitted together with the other parameters. At z ~ 7, the interior is transparent for values below about 10⁻⁷ and absorbs all flux blueward of Lyα for values above about 10⁻⁵. |

## Known issues and workarounds

Table 4 summarizes the issues that users are most likely to encounter.

**Table 4. Known issues**

| Symptom | Cause | Workaround |
|---|---|---|
| `converged: False` in `result.txt` | The sampler stopped before it reached the required number of samples. | Do not use the result. Increase `n_like_max` in the `sampler` section of the configuration file (default: 2,000,000) and rerun step 2. |
| χ² is much larger than the number of pixels | The uncertainties are underestimated, or the spectrum contains features that are not in the model. | Inspect the residuals in `spectrum_fit.png`. Do not use *D* until the cause is identified. |
| *D* is weakly constrained although the damping wing is strong, and log N_HI ≳ 22 | At PRISM resolution, a strong local absorber and neutral gas close to the galaxy have similar effects on the spectrum. | None for PRISM data alone. Check the `logD`–`logNHI` panel in `corner.png`. |
| Residuals at the wavelengths of other lines | Only the Lyα line is modeled. Other emission and absorption lines at 1100–2300 Å are not masked. | Set the uncertainties of the affected pixels to NaN in the FITS file and rerun from step 1. |
| The continuum turns over toward Lyα, e.g., due to two-photon nebular emission | The continuum is assumed to be a power law. The turnover is then attributed to HI absorption, and *D* can be underestimated. | Add `shape: turnover` to the `continuum` section of the configuration file, rerun step 2, and compare the results. |
| *D* is constrained more tightly than expected from the S/N | Pixels are treated as independent. Correlated noise is not included. | None at present. |

## Changes from the July 2026 version

This version replaces the scripts `final_utils.py`, `make_igm_lut.py`, and `fit_single_spec.py`. The main differences are:

- **Lyα cross section:** The cross section in the July version was too small by a factor of 1.8. This has been corrected.
- **Continuum:** The continuum is now fitted together with the other parameters. Previously, it was fixed before the fit.
- **Constraint on *D*:** The code now distinguishes between measurements, limits, and unconstrained results. Previously, the median was always reported.

## Repository contents

```
configs/damping_wing_fit.yml    configuration file, with a description of each setting
data/                           example spectrum
example/                        run_example.sh, example.ipynb
scripts/                        make_spec_npz.py, fit_spectrum.py, plot_fit.py
src/dampingwing/                Python package
    fit_spectrum.py             fits one spectrum with the assumption(s) of Table 3
    fit.py                      configuration, likelihood, and output
    model.py                    model spectrum
    igm.py                      damping wing of the neutral IGM
    dla.py                      local HI absorber
    cross_section.py            Lyα cross section
    lsf.py                      line spread function and pixel integration
    priors.py                   priors on the Lyα line
    halo.py                     halo mass and circular velocity
    sampling.py                 nested sampling (nautilus) and MCMC (emcee)
    stats.py                    classification of the constraint on D
    mock.py                     simulated spectra
    continuum.py, spectrum.py, io.py, constants.py
tests/                          unit tests
```

To run the tests, use `pip install -e ".[test]"` followed by `python -m pytest -q`.

## References

- Bach & Lee 2015: Lyα cross section
- Lange 2023: nested sampling with [nautilus](https://github.com/johannesulf/nautilus)
- Mason, Trenti & Treu 2015: relation between M_UV and halo mass
- Mason et al. 2018: prior on the Lyα velocity offset
- Tang et al. 2024: prior on the Lyα equivalent width
- [NIRSpec Dispersers and Filters](https://jwst-docs.stsci.edu/jwst-near-infrared-spectrograph/nirspec-instrumentation/nirspec-dispersers-and-filters): dispersion curves, obtained through [msaexp](https://github.com/gbrammer/msaexp)

## Contact

For questions or bug reports, please open an issue on GitHub or contact Ting-Yi Lu.
