





# 1/3  FITS -> spec_npz
python scripts/make_spec_npz.py \ 
    --fits    data/capers_cosmos_p1_prism_clear_51918_spec.fits \
    --z       7.13  --grating PRISM \
    --id      capers_cosmos_51918 \
    --out     output/spec_npz/capers_cosmos_51918.npz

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