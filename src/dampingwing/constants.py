"""Physical constants (cgs) and Lyman-alpha atomic data."""

import numpy as np
from astropy import constants as const

c_cms = const.c.cgs.value
c_kms = const.c.to("km/s").value
C_A_PER_S = c_cms * 1.0e8          # speed of light in Angstrom / s

k_B = const.k_B.cgs.value
m_p = const.m_p.cgs.value
m_e = const.m_e.cgs.value
e_esu = const.e.esu.value

LYA_LAMBDA_A = 1215.67
LYA_LAMBDA_CM = LYA_LAMBDA_A * 1.0e-8
LYA_NU = c_cms / LYA_LAMBDA_CM

# Atomic data as tabulated by Mortlock 2016 (arXiv:1511.01107), Table 2.
# NIST ASD lists f = 0.41641 and A(2p -> 1s) = 6.2648e8 s^-1.
F12 = 0.4162           # Lya oscillator strength
GAMMA_ALPHA = 6.265e8  # Lya damping constant, the 2p decay rate [s^-1]

# Frequency-integrated Lya cross section, pi e^2 f / (m_e c)  [cm^2 Hz].
# Every line profile in this package integrates to this value.
SIGMA_INT = np.pi * e_esu**2 / (m_e * c_cms) * F12

X_H_DEFAULT = 0.75     # hydrogen mass fraction
