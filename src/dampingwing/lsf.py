"""Instrumental line-spread function and detector-pixel integration.

Resolving power is R = lambda / FWHM, and the LSF is a Gaussian.

Default in the fit: one fixed R per disperser (``R_NOMINAL``).

For JWST/NIRSpec the tabulated PRISM value changes strongly with wavelength
(R ~ 30 at 1.1 um, ~300 at 5 um for a uniformly illuminated slit).
``resolution_curve`` returns that curve times a scale factor; compact sources
that underfill the slit are sharper than the table, by published factors of
1.3 to 2. The curve is an option of the fit (lsf.mode "curve"), not the default.
"""

from __future__ import annotations

from functools import lru_cache
from importlib import resources

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .spectrum import FWHM_TO_SIGMA

GRATINGS = ("prism", "g140m", "g140h")

# Fixed resolving power per disperser: the default of the fit (lsf.mode "constant").
R_NOMINAL = {"PRISM": 100.0, "G140M": 1000.0, "G140H": 2700.0}


@lru_cache(maxsize=None)
def load_dispersion(grating):
    """(wavelength_um, dlds_um_per_pix, R) for a NIRSpec disperser."""
    g = str(grating).lower()
    if g not in GRATINGS:
        raise ValueError(f"no dispersion table for grating {grating!r}; have {GRATINGS}")
    path = resources.files("dampingwing") / "data" / f"nirspec_disp_{g}.csv"
    with path.open() as fh:
        w, d, R = np.loadtxt(fh, delimiter=",", comments="#", skiprows=4, unpack=True)
    return w, d, R


def resolution_curve(grating, scale=1.0):
    """Callable R(lam_obs_A) from the tabulated curve, multiplied by scale."""
    w, _, R = load_dispersion(grating)

    def R_of_lam(lam_obs_A):
        return float(scale) * np.interp(np.asarray(lam_obs_A, float) * 1.0e-4, w, R)

    return R_of_lam


class LSF:
    """Gaussian LSF of FWHM = lambda / R on a fixed wavelength grid.

    R : scalar, array matching lam_A, or callable R(lam_A).

    The spectrum is mapped to the coordinate u = int R dlam / lam, in which
    the LSF has unit FWHM everywhere, filtered on a uniform grid in u, and
    mapped back. lam_A must be increasing and fine enough to resolve the
    unconvolved spectrum. Build once, then call with each flux array.

    Not used by the model, which needs a non-uniform grid and uses
    ``lsf_matrix``. Kept as an independent implementation for the tests and
    for one-off convolutions.
    """

    def __init__(self, lam_A, R):
        lam = np.asarray(lam_A, float)
        Rv = R(lam) if callable(R) else np.broadcast_to(np.asarray(R, float), lam.shape)
        self.ok = lam.size >= 4 and bool(np.all(np.isfinite(Rv)) and np.all(Rv > 0))
        if not self.ok:
            return
        du_dlam = Rv / lam
        self.u = np.concatenate(
            [[0.0], np.cumsum(0.5 * (du_dlam[1:] + du_dlam[:-1]) * np.diff(lam))])
        step = min(float(np.min(np.diff(self.u))), FWHM_TO_SIGMA / 4.0)
        n = int(np.ceil(self.u[-1] / step)) + 1
        self.u_uni = np.linspace(0.0, self.u[-1], n)
        self.sigma_pix = FWHM_TO_SIGMA / (self.u_uni[1] - self.u_uni[0])

    def __call__(self, flux):
        flux = np.asarray(flux, float)
        if not self.ok:
            return flux.copy()
        f_uni = gaussian_filter1d(np.interp(self.u_uni, self.u, flux), self.sigma_pix,
                                  mode="nearest")
        return np.interp(self.u, self.u_uni, f_uni)


def convolve_lsf(lam_A, flux, R):
    """One-off convolution; see ``LSF``."""
    return LSF(lam_A, R)(flux)


def lsf_matrix(lam_A, R):
    """Dense matrix K with (K @ flux) = flux convolved with the Gaussian LSF.

    Direct quadrature of the convolution in u = int R dlam / lam on the grid
    itself, so it is valid for a non-uniform grid (the model refines its grid
    around Lya). Row i holds the kernel centred on node i times the trapezoid
    weight of each node, normalised to unit sum. The grid must sample the LSF:
    node spacing well below lambda / R.
    """
    lam = np.asarray(lam_A, float)
    Rv = R(lam) if callable(R) else np.broadcast_to(np.asarray(R, float), lam.shape)
    du_dlam = Rv / lam
    u = np.concatenate([[0.0], np.cumsum(0.5 * (du_dlam[1:] + du_dlam[:-1]) * np.diff(lam))])
    w = np.empty_like(u)                      # trapezoid weights in u
    w[1:-1] = 0.5 * (u[2:] - u[:-2]); w[0] = 0.5 * (u[1] - u[0]); w[-1] = 0.5 * (u[-1] - u[-2])
    K = np.exp(-0.5 * ((u[:, None] - u[None, :]) / FWHM_TO_SIGMA) ** 2) * w[None, :]
    return K / K.sum(axis=1, keepdims=True)


def pixel_matrix(lam_fine, edges):
    """Matrix P with (P @ flux) = mean of flux over each pixel (see integrate_over_pixels)."""
    lam = np.asarray(lam_fine, float)
    return np.array([integrate_over_pixels(lam, col, edges) for col in np.eye(lam.size)]).T


def pixel_edges(lam_centres):
    """Pixel edges as midpoints between centres (outer pixels mirrored)."""
    c = np.asarray(lam_centres, float)
    if c.size == 1:
        raise ValueError("need at least two pixels to define edges")
    mid = 0.5 * (c[1:] + c[:-1])
    return np.concatenate([[c[0] - (mid[0] - c[0])], mid, [c[-1] + (c[-1] - mid[-1])]])


def integrate_over_pixels(lam_fine, flux_fine, edges):
    """Mean of flux_fine over each pixel [edges[i], edges[i+1]].

    The flux is taken as piecewise linear between the fine-grid nodes and
    integrated exactly, including the part of a grid cell cut by a pixel edge:
    inside cell k, at distance t from node k (cell width h),
        C(lam) = C_k + f_k t + (f_{k+1} - f_k) t^2 / (2 h).
    """
    lam = np.asarray(lam_fine, float)
    f = np.asarray(flux_fine, float)
    edges = np.asarray(edges, float)
    if edges[0] < lam[0] or edges[-1] > lam[-1]:
        raise ValueError("fine grid does not cover the pixel edges")
    h = np.diff(lam)
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (f[1:] + f[:-1]) * h)])
    k = np.clip(np.searchsorted(lam, edges, side="right") - 1, 0, lam.size - 2)
    t = edges - lam[k]
    at_edges = cum[k] + f[k] * t + 0.5 * (f[k + 1] - f[k]) * t * t / h[k]
    return np.diff(at_edges) / np.diff(edges)


LSF_CUT_SIGMA = 8.0      # sparse LSF: kernel dropped beyond 8 sigma (relative weight < 2e-14)


def lsf_matrix_sparse(lam_A, R, cut_sigma=LSF_CUT_SIGMA):
    """Sparse (CSR) version of ``lsf_matrix``: the same quadrature, with the kernel
    set to zero beyond cut_sigma LSF widths. Memory and time scale with the number
    of nodes times the nodes per LSF width instead of the number of nodes squared."""
    from scipy.sparse import csr_matrix
    lam = np.asarray(lam_A, float)
    Rv = R(lam) if callable(R) else np.broadcast_to(np.asarray(R, float), lam.shape)
    du_dlam = Rv / lam
    u = np.concatenate([[0.0], np.cumsum(0.5 * (du_dlam[1:] + du_dlam[:-1]) * np.diff(lam))])
    w = np.empty_like(u)
    w[1:-1] = 0.5 * (u[2:] - u[:-2]); w[0] = 0.5 * (u[1] - u[0]); w[-1] = 0.5 * (u[-1] - u[-2])
    half = cut_sigma * FWHM_TO_SIGMA
    lo = np.searchsorted(u, u - half, side="left")
    hi = np.searchsorted(u, u + half, side="right")
    counts = hi - lo
    indptr = np.concatenate([[0], np.cumsum(counts)])
    cols = np.concatenate([np.arange(a, b) for a, b in zip(lo, hi)])
    rows = np.repeat(np.arange(u.size), counts)
    vals = np.exp(-0.5 * ((u[rows] - u[cols]) / FWHM_TO_SIGMA) ** 2) * w[cols]
    sums = np.add.reduceat(vals, indptr[:-1])
    vals /= np.repeat(sums, counts)
    return csr_matrix((vals, cols, indptr), shape=(u.size, u.size))


def pixel_matrix_sparse(lam_fine, edges):
    """Sparse (CSR) version of ``pixel_matrix``: (P @ flux) = mean of the piecewise-linear
    flux over each pixel, exactly as ``integrate_over_pixels``."""
    from scipy.sparse import csr_matrix
    lam = np.asarray(lam_fine, float)
    edges = np.asarray(edges, float)
    if edges[0] < lam[0] or edges[-1] > lam[-1]:
        raise ValueError("fine grid does not cover the pixel edges")
    h = np.diff(lam)
    n = lam.size
    k = np.clip(np.searchsorted(lam, edges, side="right") - 1, 0, n - 2)
    t = edges - lam[k]
    rows, cols, vals = [], [], []
    # value at an edge e = cum[k] + f_k t + (f_{k+1} - f_k) t^2 / (2 h_k), cum[k] = sum_{i<k} h_i (f_i + f_{i+1}) / 2;
    # a pixel is the difference of its two edges divided by its width
    for p in range(edges.size - 1):
        k0, k1 = int(k[p]), int(k[p + 1])
        c = {}
        for i in range(k0, k1):                    # cum[k1] - cum[k0]
            c[i] = c.get(i, 0.0) + 0.5 * h[i]
            c[i + 1] = c.get(i + 1, 0.0) + 0.5 * h[i]
        for kk, tt, sgn in ((k1, t[p + 1], 1.0), (k0, t[p], -1.0)):
            a = 0.5 * tt * tt / h[kk]
            c[kk] = c.get(kk, 0.0) + sgn * (tt - a)
            c[kk + 1] = c.get(kk + 1, 0.0) + sgn * a
        width = edges[p + 1] - edges[p]
        for i, v in c.items():
            rows.append(p); cols.append(i); vals.append(v / width)
    return csr_matrix((vals, (rows, cols)), shape=(edges.size - 1, n))
