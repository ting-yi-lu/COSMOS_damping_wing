#!/usr/bin/env bash
# Run all steps of the damping-wing fit on one JWST/NIRSpec PRISM spectrum
# (about 4 minutes on a single CPU core):
#   bash example/run_example.sh
# The notebook example/example.ipynb plots the output of each step.
set -euo pipefail
cd "$(dirname "$0")/.."                 # repository root
export OMP_NUM_THREADS=1                # the fit is fastest with a single thread

ID=capers_cosmos_51918
FITS=data/capers_cosmos_p1_prism_clear_51918_spec.fits
Z=7.13
CFG=configs/damping_wing_fit.yml
OUT=example/output

echo "Step 1: Prepare the spectrum"
python scripts/make_spec_npz.py --fits "$FITS" --z "$Z" --grating PRISM --id "$ID" --out "$OUT/$ID.npz"

echo "Step 2: Fit the spectrum (one fit for each of the 3 interiors)"
python scripts/fit_spectrum.py --spec "$OUT/$ID.npz" --cfg "$CFG" \
    --interior transparent absorbed fitted --outdir "$OUT/$ID" --no_plots

echo "Step 3: Summarize the results"
python scripts/plot_fit.py --spec "$OUT/$ID.npz" --cfg "$CFG" --fitdir "$OUT/$ID"
