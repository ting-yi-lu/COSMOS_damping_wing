"""Step 2: Fit the spectrum with the chosen assumption(s) about the gas inside the bubble.

    python scripts/fit_spectrum.py --spec output/X.npz --cfg configs/damping_wing_fit.yml \\
        --interior transparent --outdir output/X

--interior is transparent, absorbed, or fitted. If more than one name is given,
one fit is run for each. This script is equivalent to
``python -m dampingwing.fit_spectrum``, and the output files are described in
src/dampingwing/fit_spectrum.py. Each fit takes about 1 minute on a single CPU
core for a PRISM spectrum.
"""
from dampingwing.fit_spectrum import main

if __name__ == "__main__":
    raise SystemExit(main())
