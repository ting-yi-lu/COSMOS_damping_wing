"""Power-law continuum fit in linear flux.

    f_nu(lam_rest) = A_1500 * (lam_rest / 1500 A)**beta

fitted by weighted least squares on every valid pixel in a rest-frame window,
negative fluxes included. Fitting log(flux) on the positive pixels only (the
legacy inspector) is biased high at low S/N, because noise-negative pixels are
dropped: by a factor ~1.5 at S/N 1-2 per pixel.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar


def fit_powerlaw_linear(wl_rest_A, fnu, fnu_err, window_A, beta_bounds=(-6.0, 4.0), min_npix=5):
    """Weighted linear-flux fit of A_1500 and beta in the window (lo, hi) [A, rest].

    For a given beta the best amplitude is analytic; beta is found by a bounded
    1-D minimisation of chi^2. Returns a dict with A_1500, beta, their 1-sigma
    errors (from the chi^2 curvature), chi2, chi2_red, npix, and ok (False if
    too few pixels, or beta ran into a bound).
    """
    lam = np.asarray(wl_rest_A, float)
    f = np.asarray(fnu, float)
    e = np.asarray(fnu_err, float)
    m = (lam >= window_A[0]) & (lam <= window_A[1]) & np.isfinite(f) & np.isfinite(e) & (e > 0)
    out = dict(A_1500=np.nan, beta=np.nan, A_1500_err=np.nan, beta_err=np.nan,
               chi2=np.nan, chi2_red=np.nan, npix=int(m.sum()), ok=False)
    if m.sum() < min_npix:
        return out
    x, y, w = lam[m] / 1500.0, f[m], 1.0 / e[m] ** 2

    def amp(beta):
        t = x**beta
        return np.sum(w * y * t) / np.sum(w * t * t)

    def chi2(beta):
        return float(np.sum(w * (y - amp(beta) * x**beta) ** 2))

    res = minimize_scalar(chi2, bounds=beta_bounds, method="bounded", options=dict(xatol=1e-4))
    beta = float(res.x)
    A = float(amp(beta))
    # 2x2 Fisher matrix of (A, beta) at the best fit
    t = x**beta
    dA, dB = t, A * t * np.log(x)
    F = np.array([[np.sum(w * dA * dA), np.sum(w * dA * dB)], [np.sum(w * dA * dB), np.sum(w * dB * dB)]])
    try:
        cov = np.linalg.inv(F)
        A_err, beta_err = float(np.sqrt(cov[0, 0])), float(np.sqrt(cov[1, 1]))
    except np.linalg.LinAlgError:
        A_err = beta_err = np.nan
    c2 = chi2(beta)
    at_bound = min(abs(beta - beta_bounds[0]), abs(beta - beta_bounds[1])) < 1e-3
    out.update(A_1500=A, beta=beta, A_1500_err=A_err, beta_err=beta_err, chi2=c2,
               chi2_red=c2 / max(int(m.sum()) - 2, 1), ok=bool(not at_bound and np.isfinite(A)))
    return out
