"""Forward model of a galaxy spectrum around Lyman-alpha.

Two sets of detector pixels are modelled.

Wing pixels (inside ``fit_window``, extended redward by ``lsf_extend_fwhm``
FWHM inside ``cont_window``), on a fine wavelength grid:
1. power-law continuum plus a Gaussian Lya emission line;
2. IGM transmission: damping wing of the neutral gas beyond the bubble edge,
   and the treatment chosen for gas inside the bubble on the blue side;
3. a local DLA with partial covering, T = (1 - fcov) + fcov exp(-tau_DLA);
4. convolution with the instrumental LSF;
5. average over each detector pixel.

Continuum pixels (inside ``cont_window``, beyond the wing pixels): the same
continuum, IGM and DLA transmission evaluated at the pixel centre. The
spectrum is smooth there (no line, wings only); 10 FWHM from the fit window
the centre value of a 10^23.5 absorber's wing is within 0.06 sigma per pixel
of the full treatment at S/N_1400 = 20 (PRISM at R ~ 45).

Parameters of one evaluation, in this order:
EW [A, rest], DV [km/s], logD [log10 cMpc], logNHI [log10 cm^-2], fcov,
optionally A1500 [uJy], beta (continuum amplitude at rest 1500 A and slope
in f_nu), and optionally dvsys [km/s], the offset of the true systemic
redshift from the one given at construction. With five parameters (or five
plus dvsys) the continuum given at construction is used. The length of
theta tells which are present: 5, 6 (with dvsys), 7 (with the continuum)
or 8 (both). A model built with ``layout`` (the names of the sampled parameters,
in order) reads theta by name instead; this is how the optional logxHIbub
(log10 of a constant x_HI inside the bubble, fitted) is passed, and the
optional continuum shape near Lya (cont_shape "turnover" or "dip"; free
cont_depth d and log_cont_width log10 w [A]). The intrinsic spectrum
(continuum and line) is multiplied by
    turnover: S = 1 - d exp(-(lambda - 1216 A) / w) redward of Lya, 1 - d blueward;
    dip:      S = 1 - d exp(-|lambda - 1216 A| / w)
(rest wavelengths), e.g. nebular two-photon emission that flattens the UV
continuum toward Lya, or stellar and interstellar Lya absorption. With
cont_shape "powerlaw" (default) S = 1.

Systemic-redshift offset. dvsys = c (z_true - z) / (1 + z). The galaxy's own
spectrum (continuum, line, local absorber) is computed in the frame of z and
shifted: a source at z_true emits f(lambda / s), s = 1 + dvsys / c. The IGM
and the gas inside the bubble are absorbers at fixed redshifts and are
evaluated at z_true (tables at a few source redshifts, see __init__). The
fine grid is built for |dvsys| <= dvsys_max_kms.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix

from .constants import LYA_LAMBDA_A, X_H_DEFAULT, c_cms, c_kms
from .cross_section import sigma_voigt
from .igm import COSMO, Z_END_DEFAULT, EdgeOffsetTable, tau_gunn_peterson
from .lsf import integrate_over_pixels, lsf_matrix, lsf_matrix_sparse, pixel_edges, pixel_matrix_sparse
from .spectrum import FWHM_TO_SIGMA

PARAM_NAMES = ("EW", "DV", "logD", "logNHI", "fcov")
CONT_NAMES = ("A1500", "beta")
BUB_NAMES = ("logxHIbub",)
ZOFF_NAMES = ("dvsys",)
SHAPE_NAMES = ("cont_depth", "log_cont_width")
CONT_SHAPES = ("powerlaw", "turnover", "dip")
# spacing of the IGM tables over the dvsys range (see DampingWingModel.__init__)
ZOFF_TABLE_STEP_KMS = 600.0


class DampingWingModel:
    """Model flux on the detector pixels of one spectrum.

    Parameters
    ----------
    lam_pix_A : observed pixel-centre wavelengths of the whole spectrum [A].
    z : systemic redshift.
    A_1500_uJy, beta_fnu : continuum used when an evaluation gives only the
        five line and absorber parameters.
    R : resolving power; scalar or callable R(lam_obs_A).
    fit_window : (min, max) rest wavelength [A] of the wing pixels.
    cont_window : (min, max) rest wavelength [A] of the continuum pixels, or
        None for no continuum pixels. Pixels inside fit_window stay wing pixels.
    xHI_out : neutral fraction outside the bubble (float or callable of z).
    z_end : redshift where the neutral IGM ends.
    profile : IGM cross-section form: "bach_lee2015" (default), "lorentzian",
        "lee2013" or "peebles".
    xHI_bubble : residual neutral fraction of the gas inside the bubble.
        0.0 (default) means none: the bubble interior is transparent, so flux
        blueward of systemic Lya is transmitted down to Lya at the bubble
        edge. A positive number adds the resonant (Gunn-Peterson) absorption
        of that gas. None means the blue side of systemic Lya is fully
        absorbed, the limit reached for xHI_bubble >~ 3e-5 at z ~ 7. A
        callable x(r) of the proper distance from the source r [pMpc] gives a
        profile, e.g. halo.equilibrium_xHI (each blue-side node uses x at the
        distance where it is at resonance, r = (chi(z) - chi(z_res)) / (1 + z_res)).
    line_absorbed_by_dla : True (default): the local absorber acts on continuum
        and line alike. False: the line is added after the local absorber, as
        if it escaped the galaxy's gas already (the equivalent width is then
        the emergent one), and only the IGM absorbs it.
    v_DLA_kms : velocity of the local absorber relative to systemic (positive
        = redshifted). Fixed, not fitted. Default 0.
    vcirc_kms : None (default) for no cut, or the circular velocity of the
        halo [km/s]: the line flux below this offset from systemic is removed
        and the rest of the line is rescaled to keep its equivalent width, as
        in Mason et al. 2018. EW is then the equivalent width after the cut
        (after the galaxy's own gas, before the IGM). The continuum is not cut.
        See halo.vcirc_from_Muv.
    dl_rest_A : upper limit on the fine-grid step in rest A.
    dv_max_kms : largest line offset the grid must resolve (the upper prior
        bound on DV).
    dvsys_max_kms : largest |dvsys| the model will be evaluated at (5 sigma of
        the redshift prior when the offset is marginalised; 0 when it is not).
        The fine zone around Lya is widened by this much on both sides, so the
        sharp features tied to systemic (the blue edge of the bubble interior,
        the core of a low-column absorber, the v_circ cut, the line) stay on
        fine nodes after the shift. An evaluation beyond it raises.
    lsf_extend_fwhm : the line-spread function and pixel average are applied
        out to this many FWHM redward of the fit window (inside cont_window);
        continuum pixels beyond take the value at their centre. Default 10.
    fine_step_A : node spacing [rest A] of the fine zone around Lya; twice that
        over the outer part of the line's range. Default min(0.01, FWHM/100):
        0.01 for PRISM and G140M, 0.003 at R = 4000, where a strong line cut at
        v_circ was off by 1 sigma per pixel at S/N_1400 = 20 with 0.01 (the
        error falls as the step squared).
    logD_range : range of log10(D_bub / cMpc) covered by the IGM table. Its
        upper end is lowered to the model limit, D_model_max_cMpc.

    Attributes
    ----------
    in_window : mask of the wing pixels in lam_pix_A.
    in_cont   : mask of the continuum pixels.
    in_fit    : their union; ``model(theta)`` returns one value per in_fit pixel,
                in order of wavelength.
    """

    def __init__(self, lam_pix_A, z, A_1500_uJy, beta_fnu, R,
                 fit_window=(1100.0, 1350.0), cont_window=None, line_fwhm_kms=250.0,
                 line_absorbed_by_dla=True, v_DLA_kms=0.0,
                 xHI_out=1.0, z_end=Z_END_DEFAULT, profile="bach_lee2015", xHI_bubble=0.0,
                 T_DLA=1.0e4, X_H=X_H_DEFAULT, D_eps=1.0e-3,
                 vcirc_kms=None, layout=None, dl_rest_A=0.2, margin_rest_A=None, dv_max_kms=1000.0,
                 dvsys_max_kms=0.0, fine_step_A=None, lsf_extend_fwhm=10.0,
                 logD_range=(-1.0, 2.5), n_R=120, n_z=600, cont_shape="powerlaw"):
        lam_pix = np.asarray(lam_pix_A, float)
        if lam_pix.ndim != 1 or lam_pix.size < 3 or np.any(np.diff(lam_pix) <= 0):
            raise ValueError("lam_pix_A must be 1-D, increasing, with at least 3 pixels")
        self.z = float(z)
        if self.z <= float(z_end):
            raise ValueError(f"source redshift {self.z} is not above z_end = {z_end}: "
                             "the model has no neutral IGM in front of it")
        self.A_1500_uJy, self.beta_fnu = float(A_1500_uJy), float(beta_fnu)
        self.cont_shape = str(cont_shape or "powerlaw").lower()
        if self.cont_shape not in CONT_SHAPES:
            raise ValueError(f"cont_shape {cont_shape!r} is not one of {CONT_SHAPES}")
        if self.cont_shape != "powerlaw" and (layout is None or not set(SHAPE_NAMES) <= set(layout)):
            raise ValueError(f"cont_shape {self.cont_shape!r} needs {SHAPE_NAMES} in the layout")
        self.line_fwhm_kms = float(line_fwhm_kms)
        self.line_absorbed_by_dla = bool(line_absorbed_by_dla)
        self.v_DLA_kms = float(v_DLA_kms)
        self.vcirc_kms = None if vcirc_kms is None else float(vcirc_kms)
        self.layout = None if layout is None else tuple(layout)
        if self.layout is not None and "logxHIbub" in self.layout and xHI_bubble is None:
            raise ValueError("a fitted x_HI inside the bubble needs xHI_bubble = 0 at construction")
        self.xHI_bubble = xHI_bubble
        self._igm_kw = dict(xHI_out=xHI_out, z_end=float(z_end), profile=profile,
                            n_z=int(n_z), D_eps=float(D_eps), X_H=float(X_H))
        opz = 1.0 + self.z

        # ---- detector pixels -------------------------------------------------
        rest_pix = lam_pix / opz
        # Pixels with the full treatment (line-spread function, pixel average): the
        # fit window, extended redward by lsf_extend_fwhm FWHM inside the continuum
        # window. Beyond, continuum pixels take the value at their centre, which is
        # right only where the spectrum is straight over the LSF: for PRISM at
        # R ~ 45 and a 10^23.5 absorber, the centre value was 0.5 sigma off at
        # 1360 A (S/N_1400 = 20) and 0.06 sigma at 1630 A, ~10 FWHM out.
        R_end = float(R(np.array([fit_window[1] * opz]))[0]) if callable(R) else float(R)
        lsf_max = float(fit_window[1])
        if cont_window is not None:
            lsf_max = min(lsf_max + float(lsf_extend_fwhm) * fit_window[1] / R_end, float(cont_window[1]))
        self.lsf_window_A = (float(fit_window[0]), lsf_max)
        self.in_window = (rest_pix >= fit_window[0]) & (rest_pix <= lsf_max)
        idx = np.flatnonzero(self.in_window)
        if idx.size == 0:
            raise ValueError("no pixels inside the fit window")
        edges_all = pixel_edges(lam_pix)
        self.edges = edges_all[idx[0]: idx[-1] + 2]
        self.lam_pix_window = lam_pix[idx]
        if cont_window is None:
            self.in_cont = np.zeros_like(self.in_window)
        else:
            self.in_cont = ((rest_pix >= cont_window[0]) & (rest_pix <= cont_window[1])
                            & ~self.in_window & (rest_pix > lsf_max))
        self.in_fit = self.in_window | self.in_cont
        self.lam_pix_cont = lam_pix[self.in_cont]
        self.lam_pix_fit = lam_pix[self.in_fit]
        self.n_wing = int(self.in_window.sum())

        # ---- fine grid for the wing pixels -----------------------------------
        lam_lya_obs = LYA_LAMBDA_A * opz
        R_lya = float(R(np.array([lam_lya_obs]))[0]) if callable(R) else float(R)
        fwhm_rest = LYA_LAMBDA_A / R_lya
        self.R_at_lya = R_lya
        step = min(float(dl_rest_A), fwhm_rest / 8.0)
        margin = max(60.0, 3.0 * fwhm_rest) if margin_rest_A is None else float(margin_rest_A)
        lo = self.edges[0] / opz - margin
        hi = self.edges[-1] / opz + margin
        coarse = np.arange(lo, hi + step, step)
        # Fine nodes around the line, on multiples of h = fine_step_A (0.01 A, finer at high R)
        # from systemic Lya:
        # - h within +/-(1.5 A + W), one node exactly on the line: the blue side
        #   can be a discontinuity there, and a low-column DLA core is 0.05 A wide;
        # - 2h over the rest of the range the emission line can occupy for
        #   any offset up to dv_max_kms (6 sigma each side; sigma = 0.43 A at
        #   FWHM 250 km/s), widened by W, so that the line is sampled the same
        #   way wherever it sits and whatever the phase of the coarse grid.
        # W = lambda_alpha dvsys_max / c. The model is computed at the catalogue
        # redshift and then shifted by dvsys (see _absorbed), which reads the
        # spectrum at lambda / s. Every sharp feature can then sit up to W from
        # where it is at dvsys = 0, and the nodes there must be as fine (with
        # 0.2 A nodes a shift of -900 km/s gave chi^2 = 3800 at S/N_1400 = 20).
        h = min(0.01, fwhm_rest / 100.0) if fine_step_A is None else float(fine_step_A)
        self.fine_step_A = h
        self.dvsys_max_kms = abs(float(dvsys_max_kms))
        W = LYA_LAMBDA_A * self.dvsys_max_kms / c_kms
        sig_line = self.line_fwhm_kms * FWHM_TO_SIGMA / c_kms * LYA_LAMBDA_A * (1.0 + float(dv_max_kms) / c_kms)
        k = np.arange(int(np.floor(-(max(1.5, 6.0 * sig_line) + W) / h)),
                      int(np.ceil((LYA_LAMBDA_A * float(dv_max_kms) / c_kms + 6.0 * sig_line + W) / h)) + 1)
        n_inner = int(round((1.5 + W) / h))
        near = LYA_LAMBDA_A + h * k[(np.abs(k) <= n_inner) | (k % 2 == 0)]
        near = near[(near >= lo) & (near <= hi)]
        if near.size:
            coarse = coarse[(coarse < near[0]) | (coarse > near[-1])]
        self.rest_fine = np.unique(np.concatenate([coarse, near]))
        self.lam_fine = self.rest_fine * opz
        n_fine = self.rest_fine.size

        # ---- fixed pieces: fine nodes first, then continuum pixels -------------
        self._n_fine = n_fine
        self._lam_all = np.concatenate([self.lam_fine, self.lam_pix_cont])
        rest_all = self._lam_all / opz
        self._rest_all = rest_all
        self._log_t_all = np.log(rest_all / 1500.0)
        # the absorber sees the galaxy-frame wavelength lambda as lambda / (1 + v/c)
        self._sigma_dla_all = sigma_voigt(c_cms * (1.0 + self.v_DLA_kms / c_kms) / (rest_all * 1.0e-8), T_DLA)
        self._log_t_fine, self._log_t_cont = self._log_t_all[:n_fine], self._log_t_all[n_fine:]
        self._sigma_dla, self._sigma_dla_cont = self._sigma_dla_all[:n_fine], self._sigma_dla_all[n_fine:]
        # Continuum pixels under a redshift offset are evaluated at lambda / s, not
        # interpolated between pixels: the slope d ln sigma / d ln lambda of the
        # absorber cross-section there (far wing, smooth) gives sigma(lambda / s).
        # Continuum pixels under a redshift offset are evaluated at lambda / s, not
        # interpolated between pixels. The absorber cross-section there (far wing,
        # smooth) comes from a table in ln(rest wavelength), step 1e-4 (error ~1e-6
        # in ln sigma), over the pixels' range widened by dvsys_max.
        self._lnsig_tab = None
        if self.lam_pix_cont.size and self.dvsys_max_kms > 0.0:
            w = 1.01 * self.dvsys_max_kms / c_kms + 1.0e-3
            xr = np.arange(np.log(rest_all[n_fine:].min()) - w, np.log(rest_all[n_fine:].max()) + w + 1.0e-4, 1.0e-4)
            nu = c_cms * (1.0 + self.v_DLA_kms / c_kms) / (np.exp(xr) * 1.0e-8)
            self._lnsig_tab = (xr, np.log(sigma_voigt(nu, T_DLA)))
        # Cell of each fine node (from the midpoints to its neighbours), for the
        # anti-aliased v_circ cut in _add_line.
        mid = 0.5 * (self.lam_fine[1:] + self.lam_fine[:-1])
        self._cell_lo = np.concatenate([[self.lam_fine[0]], mid])
        self._cell_hi = np.concatenate([mid, [self.lam_fine[-1]]])
        # LSF convolution and pixel averaging are both linear in the flux, so
        # each is a matrix and their product (n_pixels x n_fine) is built once.
        self._R = R
        # Each pixel only sees the grid nodes within a few LSF widths, so the
        # matrix is almost empty for the gratings (2% filled for G140M). Both
        # factors are built sparse (the LSF kernel cut at 8 sigma, below the
        # 1e-12 threshold), so memory scales with the number of nodes, not its
        # square (R = 4000 needs ~1e4 nodes). Entries below 1e-12 of the largest
        # are dropped and the product is stored sparse; for PRISM (25% filled) a
        # dense product is as fast and is kept. Same values as the dense
        # pixel_matrix @ lsf_matrix to ~1e-15 (tests/test_model.py).
        M = csr_matrix(pixel_matrix_sparse(self.lam_fine, self.edges) @ lsf_matrix_sparse(self.lam_fine, R))
        M.data[np.abs(M.data) < 1.0e-12 * np.abs(M.data).max()] = 0.0
        M.eliminate_zeros()
        self.matrix_fill = float(M.nnz) / (M.shape[0] * M.shape[1])
        self._to_pixels = M if self.matrix_fill < 0.15 else M.toarray()
        self._lsf_cache = None

        # ---- IGM: optical depth tabulated against the offset from the bubble edge
        # first node redward of systemic Lya; the node on the line counts as blue
        self._i_red = int(np.searchsorted(self.rest_fine, LYA_LAMBDA_A + 1.0e-9, side="right"))
        self._red = np.arange(n_fine) >= self._i_red
        self._lam_red_all = self._lam_all[self._i_red:]
        # With a redshift offset the source can sit up to dvsys_max lower, which
        # shortens the neutral path to z_end: the limit is set by the lowest redshift.
        z_lo = (1.0 + self.z) * (1.0 - self.dvsys_max_kms / c_kms) - 1.0
        if z_lo <= float(z_end):
            raise ValueError(f"source redshift {z_lo} (at -dvsys_max) is not above z_end = {z_end}")
        self.D_model_max_cMpc = float((COSMO.comoving_distance(z_lo)
                                       - COSMO.comoving_distance(float(z_end))).value)
        # The table stops just short of the model limit: at the limit itself no
        # neutral gas is left and the optical depth is zero.
        logD_hi = min(float(logD_range[1]), float(np.log10(0.999 * self.D_model_max_cMpc)))
        if logD_hi <= float(logD_range[0]):
            raise ValueError("logD_range lies above the model limit for this redshift")
        grid = np.logspace(float(logD_range[0]), logD_hi, int(n_R))
        # Close to the model limit the remaining neutral path D_max - D shrinks
        # several-fold between two nodes that are uniform in logD, and the
        # interpolation fails (transmission off by 0.04 at z = 6.0). Where the
        # table goes beyond 0.7 D_max, add nodes at steps of 25% in D_max - D.
        # For the default range this happens below z = 6.3; above it the grid is
        # unchanged.
        D_max, D_hi = self.D_model_max_cMpc, float(grid[-1])
        if D_hi > 0.7 * D_max:
            n = int(np.ceil(np.log(0.3 * D_max / (D_max - D_hi)) / np.log(1.25))) + 1
            extra = D_max - np.geomspace(0.3 * D_max, D_max - D_hi, n)
            grid = np.unique(np.concatenate([grid, extra[(extra > grid[0]) & (extra < D_hi)]]))
        self.D_grid = grid
        delta_max = 1.02 * self._lam_all.max() / (LYA_LAMBDA_A * (1.0 + float(z_end))) - 1.0
        self._igm = EdgeOffsetTable(self.z, self.D_grid, delta_max=delta_max, **self._igm_kw)
        # Redshift offset: the IGM and the bubble interior are absorbers at fixed
        # redshifts, so they are evaluated at the true source redshift, not shifted
        # with the galaxy (shifting them changed tau by ~2 dvsys/c: 6 sigma per
        # pixel for G140M at 1200 km/s and S/N_1400 = 20, 37 sigma at 7500 km/s).
        # Tables at source offsets dv_k (steps <= ZOFF_TABLE_STEP_KMS) on the same
        # D grid; between two, ln tau is interpolated linearly in dvsys at a fixed
        # offset delta from the true bubble edge, so the edge itself never blurs.
        self._zoff_dv, self._zoff_tables = None, None
        if self.dvsys_max_kms > 0.0:
            n_side = max(1, int(np.ceil(self.dvsys_max_kms / ZOFF_TABLE_STEP_KMS)))
            self._zoff_dv = self.dvsys_max_kms * np.arange(-n_side, n_side + 1) / n_side
            self._zoff_tables = [self._igm if v == 0.0 else
                                 EdgeOffsetTable(opz * (1.0 + v / c_kms) - 1.0, self.D_grid, delta_max=delta_max,
                                                 **self._igm_kw) for v in self._zoff_dv]
            zz = np.linspace(float(z_end) - 0.01, opz * (1.0 + self.dvsys_max_kms / c_kms) - 1.0 + 0.01, 4001)
            self._chi_z, self._chi_v = zz, COSMO.comoving_distance(zz).value
        # resonant Gunn-Peterson depth of fully neutral gas at the redshift where each
        # blue-side node is at resonance (scaled by xHI_bubble when that is set)
        self._z_res = self.lam_fine / LYA_LAMBDA_A - 1.0
        self._tau_gp_all = tau_gunn_peterson(self._z_res, X_H=float(X_H))
        self._tau_gp_res = np.where(self._red, 0.0, self._tau_gp_all)
        # proper distance from the source to the resonance point of each blue-side node
        zr = np.clip(self._z_res, 0.0, self.z)
        chi = COSMO.comoving_distance(np.concatenate([[self.z], zr])).value
        self._r_res_pMpc = np.where(self._red, 0.0, (chi[0] - chi[1:]) / (1.0 + zr))
        self._x_bub_nodes = None
        if callable(xHI_bubble):
            # x at the distance of each node's resonance point from the source at the
            # catalogue redshift (red nodes: at the source); not recomputed for dvsys
            r_all = (chi[0] - chi[1:]) / (1.0 + zr)
            self._x_bub_nodes = np.asarray(xHI_bubble(np.maximum(r_all, 1e-6)), float)

    # ------------------------------------------------------------------
    def _parse(self, theta):
        """theta as {name: value}: by ``layout`` when theta has its length, else by
        length (5, 6 = 5 + dvsys, 7 = 5 + continuum, 8 = all)."""
        n = len(theta)
        if self.layout is not None and n == len(self.layout):
            return {k: float(v) for k, v in zip(self.layout, theta)}
        if n not in (5, 6, 7, 8):
            raise ValueError(f"theta has {n} entries; expected 5, 6, 7 or 8, or the layout {self.layout}")
        d = {k: float(v) for k, v in zip(PARAM_NAMES, theta[:5])}
        if n >= 7:
            d["A1500"], d["beta"] = float(theta[5]), float(theta[6])
        if n in (6, 8):
            d["dvsys"] = float(theta[-1])
        return d

    def shape_factor(self, rest_A, depth, log_width):
        """Continuum shape near Lya, S(rest wavelength) (module docstring); 1 for "powerlaw"."""
        rest_A = np.asarray(rest_A, float)
        if self.cont_shape == "powerlaw" or depth == 0.0:
            return np.ones_like(rest_A)
        dl = rest_A - LYA_LAMBDA_A
        w = 10.0 ** float(log_width)
        if self.cont_shape == "dip":
            return 1.0 - float(depth) * np.exp(-np.abs(dl) / w)
        return 1.0 - float(depth) * np.exp(-np.maximum(dl, 0.0) / w)

    def _continuum(self, theta):
        d = self._parse(theta)
        return d.get("A1500", self.A_1500_uJy), d.get("beta", self.beta_fnu)

    @property
    def _lsf(self):
        """Dense LSF matrix on the fine grid (n_fine x n_fine). Only plots and
        checks need it, so it is built on first use and not at construction."""
        if self._lsf_cache is None:
            self._lsf_cache = lsf_matrix(self.lam_fine, self._R)
        return self._lsf_cache

    def _tau_igm(self, lam_obs_A, D_bub_cMpc, dvsys_kms=0.0):
        """IGM optical depth at lam_obs_A for a source at the catalogue redshift
        shifted by dvsys, and the redshift of the bubble edge."""
        if dvsys_kms == 0.0 or self._zoff_dv is None:
            return self._igm.tau(lam_obs_A, D_bub_cMpc), self._igm.z_edge(D_bub_cMpc)
        D = self._igm._clip(D_bub_cMpc)
        z_t = (1.0 + self.z) * (1.0 + dvsys_kms / c_kms) - 1.0
        chi_t = float(np.interp(z_t, self._chi_z, self._chi_v))
        z_e = float(np.interp(chi_t - D, self._chi_v, self._chi_z))
        lam = np.asarray(lam_obs_A, float)
        delta = lam * (1.0 / (LYA_LAMBDA_A * (1.0 + z_e))) - 1.0
        dv = self._zoff_dv
        hi = int(np.clip(np.searchsorted(dv, dvsys_kms, side="right"), 1, dv.size - 1))
        lo = hi - 1
        w = (dvsys_kms - dv[lo]) / (dv[hi] - dv[lo])
        out = np.full(lam.shape, np.inf)
        ok = delta > 0.0
        ld = np.log10(delta[ok])
        out[ok] = np.exp((1.0 - w) * self._zoff_tables[lo].log_tau_at_delta(ld, D)
                         + w * self._zoff_tables[hi].log_tau_at_delta(ld, D))
        return out, z_e

    def _transmission_igm_all(self, D_bub_cMpc, x_bub=None, dvsys_kms=0.0):
        """IGM transmission on the fine grid and at the continuum pixels, for a
        source at the catalogue redshift shifted by dvsys_kms. x_bub (fitted
        constant x_HI inside the bubble) replaces the xHI_bubble given at
        construction.

        The interior acts blueward of systemic Lya (at the true redshift). Its
        edge there is a step; the node whose cell contains it gets the mixture
        of the two sides in proportion, so the model moves smoothly with dvsys."""
        n = self._n_fine
        tau, z_e = self._tau_igm(self._lam_all, D_bub_cMpc, dvsys_kms)
        T = np.exp(-tau)                                    # zero blueward of the edge
        T_fine, T_cont = T[:n], T[n:]
        lam_sys = LYA_LAMBDA_A * (1.0 + self.z) * (1.0 + dvsys_kms / c_kms)
        fr = np.clip((self._cell_hi - lam_sys) / (self._cell_hi - self._cell_lo), 0.0, 1.0)   # red part
        if x_bub is not None:
            xb = float(x_bub)
        elif self.xHI_bubble is None:
            return fr * T_fine, T_cont                      # blue side fully absorbed
        elif self._x_bub_nodes is not None:
            xb = self._x_bub_nodes
        else:
            xb = float(self.xHI_bubble)
        if np.any(xb > 0.0):
            # resonant absorption of the gas inside the bubble (blue side; blueward
            # of the edge T is zero already)
            T_fine = fr * T_fine + (1.0 - fr) * T_fine * np.exp(-xb * self._tau_gp_all)
        return T_fine, T_cont

    def transmission_igm(self, D_bub_cMpc):
        """IGM transmission on the fine grid."""
        return self._transmission_igm_all(D_bub_cMpc)[0]

    def transmission_dla(self, logNHI, fcov):
        return (1.0 - float(fcov)) + float(fcov) * np.exp(-(10.0 ** float(logNHI)) * self._sigma_dla)

    def _add_line(self, f_fine, EW, DV, A, beta):
        """Add the Lya line to f_fine (f_nu on the fine grid), in place.

        The line is a Gaussian in observed f_lambda centred at
        lam0 = lambda_alpha (1 + DV/c)(1+z), with flux EW (1+z) f_lambda,cont(lam0).
        In f_nu that is EW (1+z) f_nu,cont(lam0) (lam/lam0)^2 G(lam), with G the
        unit-area Gaussian per Angstrom. Evaluated within 6 sigma of lam0 (the
        flux outside is 2e-9 of the line).

        With vcirc_kms set, the line flux below lam_c = lambda_alpha (1 + v_circ/c)(1+z)
        is removed (each node keeps the fraction of its cell above lam_c) and the
        rest is rescaled so that the line keeps its flux (Mason et al. 2018). The rescaling is the ratio of the trapezoid
        integrals over the fine grid before and after the cut, the same rule
        the pixel matrix integrates with, so the EW is kept on the detector.
        """
        if EW == 0.0:
            return f_fine
        lam0 = LYA_LAMBDA_A * (1.0 + float(DV) / c_kms) * (1.0 + self.z)
        sig = self.line_fwhm_kms * FWHM_TO_SIGMA * lam0 / c_kms
        i0, i1 = np.searchsorted(self.lam_fine, (lam0 - 6.0 * sig, lam0 + 6.0 * sig))
        lam = self.lam_fine[i0:i1]
        cont0 = A * (lam0 / (1.0 + self.z) / 1500.0) ** beta
        g = (float(EW) * (1.0 + self.z) * cont0 / (np.sqrt(2.0 * np.pi) * sig)
             * (lam / lam0) ** 2 * np.exp(-0.5 * ((lam - lam0) / sig) ** 2))
        if self.vcirc_kms is not None:
            lam_c = LYA_LAMBDA_A * (1.0 + self.vcirc_kms / c_kms) * (1.0 + self.z)
            full = np.trapezoid(g, lam)
            # Each node keeps the fraction of its cell above lam_c, so the cut
            # moves continuously with v_circ instead of in steps of one node
            # (0.01 A = 2.5 km/s, which changed chi^2 by ~100 for G140M at S/N 20).
            lo, hi = self._cell_lo[i0:i1], self._cell_hi[i0:i1]
            frac = np.clip((hi - lam_c) / np.maximum(hi - lo, 1.0e-30), 0.0, 1.0)
            g = g * frac
            kept = np.trapezoid(g, lam)
            if kept <= 1.0e-12 * full:
                # the whole line lies below v_circ: put its flux on the first
                # node above the cut (only for DV many sigma below v_circ)
                j = int(np.searchsorted(self.lam_fine, lam_c))
                dl = 0.5 * (self.lam_fine[min(j + 1, self.lam_fine.size - 1)] - self.lam_fine[max(j - 1, 0)])
                f_fine[j] += full / dl
                return f_fine
            g *= full / kept
        f_fine[i0:i1] += g
        return f_fine

    def intrinsic_fnu(self, EW, DV, A=None, beta=None):
        """Continuum plus Lya line in f_nu [uJy] on the fine grid, before absorption."""
        A = self.A_1500_uJy if A is None else float(A)
        beta = self.beta_fnu if beta is None else float(beta)
        return self._add_line(A * np.exp(beta * self._log_t_fine), EW, DV, A, beta)

    def _absorbed(self, theta):
        """Absorbed f_nu [uJy] on the fine grid (before the LSF) and at the continuum pixels."""
        p = self._parse(theta)
        EW, DV, logD, logNHI, fcov = (p[k] for k in PARAM_NAMES)
        A, beta = p.get("A1500", self.A_1500_uJy), p.get("beta", self.beta_fnu)
        n = self._n_fine
        fcov = float(fcov)
        f = A * np.exp(beta * self._log_t_all)                          # continuum, all nodes
        T_dla = (1.0 - fcov) + fcov * np.exp(-(10.0 ** float(logNHI)) * self._sigma_dla_all)
        if self.line_absorbed_by_dla:
            self._add_line(f[:n], EW, DV, A, beta)                      # line, fine nodes (in place)
            f *= T_dla
        else:
            f *= T_dla
            self._add_line(f[:n], EW, DV, A, beta)
        shape = None
        if self.cont_shape != "powerlaw" and "cont_depth" in p:        # continuum shape near Lya
            shape = (p["cont_depth"], p["log_cont_width"])            # (absent: S = 1, as for the
            f *= self.shape_factor(self._rest_all, *shape)            #  reference spectra of the checks)
        x_bub = 10.0 ** p["logxHIbub"] if "logxHIbub" in p else None
        dvs = p.get("dvsys", 0.0)
        f_fine, f_cont = f[:n], f[n:]
        if dvs != 0.0:
            if abs(dvs) > self.dvsys_max_kms * (1.0 + 1.0e-9) + 1.0e-6:
                raise ValueError(f"dvsys = {dvs:.1f} km/s is beyond dvsys_max_kms = {self.dvsys_max_kms:.1f}, "
                                 "the offset the fine grid was built for")
            # The galaxy's own spectrum (continuum, line, local absorber) moves with
            # the source: f_true(lambda) = f(lambda / s). Fine nodes: linear
            # interpolation between nodes, which are fine (0.01-0.02 A rest) wherever
            # a sharp feature can land (see __init__).
            s = 1.0 + dvs / c_kms
            f_fine = np.interp(self.lam_fine / s, self.lam_fine, f_fine)
            # Continuum pixels: evaluated at lambda / s (continuum and absorber wing).
            if f_cont.size:
                lns = np.log(s)
                xr, ls = self._lnsig_tab
                sig_c = np.exp(np.interp(np.log(self._lam_all[n:] / (1.0 + self.z)) - lns, xr, ls))
                T_dla_c = (1.0 - fcov) + fcov * np.exp(-(10.0 ** float(logNHI)) * sig_c)
                f_cont = A * np.exp(beta * (self._log_t_cont - lns)) * T_dla_c
                if shape is not None:
                    f_cont = f_cont * self.shape_factor(self._rest_all[n:] / s, *shape)
        # IGM and bubble interior at the true source redshift (not shifted)
        T_fine, T_cont = self._transmission_igm_all(10.0 ** float(logD), x_bub, dvs)
        return f_fine * T_fine, f_cont * T_cont

    def flux_fine(self, theta, convolved=True):
        """Model f_nu [uJy] on the fine grid (for plots and checks)."""
        f = self._absorbed(theta)[0]
        return self._lsf @ f if convolved else f

    def flux_cont_pixels(self, theta):
        """Model f_nu [uJy] at the centres of the continuum pixels."""
        return self._absorbed(theta)[1]

    def __call__(self, theta):
        """Model f_nu [uJy] for every in_fit pixel: wing pixels (LSF and pixel
        average applied), then continuum pixels, in order of wavelength."""
        f_fine, f_cont = self._absorbed(theta)
        wing = self._to_pixels @ f_fine
        return np.concatenate([wing, f_cont]) if f_cont.size else wing

    def pixels_direct(self, theta):
        """Wing pixels without the precomputed matrix (slow; used by the tests)."""
        return integrate_over_pixels(self.lam_fine, self.flux_fine(theta), self.edges)

    # ------------------------------------------------------------------
    # D_model_max_cMpc (set at construction): the largest distance the model can
    # represent. Beyond it no neutral gas is left between the bubble edge and
    # z_end, so the IGM term vanishes.

    def _no_igm_reference(self):
        """Model on the in_fit pixels with no neutral IGM at all (an infinitely large
        bubble), no line and no DLA, keeping the treatment of the bubble interior."""
        cont = self.intrinsic_fnu(0.0, 0.0)
        if self.xHI_bubble is None:
            T_ref = self._red.astype(float)
        elif self._x_bub_nodes is not None:
            T_ref = np.exp(-self._x_bub_nodes * self._tau_gp_res)
        else:
            T_ref = np.exp(-float(self.xHI_bubble) * self._tau_gp_res)
        wing = self._to_pixels @ (cont * T_ref)
        if self.lam_pix_cont.size == 0:
            return wing
        return np.concatenate([wing, self.A_1500_uJy * np.exp(self.beta_fnu * self._log_t_cont)])

    def delta_chi2_vs_no_igm(self, D_bub_cMpc, err):
        """chi^2 distance between a bubble of this size and no neutral IGM at all,
        with no line and no DLA, for per-pixel errors err (in_fit pixels)."""
        with_igm = self([0.0, 0.0, np.log10(D_bub_cMpc), 17.0, 0.0])
        good = np.isfinite(err) & (err > 0)
        return float(np.sum(((with_igm - self._no_igm_reference()) / err)[good] ** 2))

    def sensitivity_floor_cMpc(self, err, delta_chi2=4.0):
        """Smallest distance that differs from the prior floor (the smallest size in
        the table, 0.1 cMpc by default) by more than delta_chi2, with no line and
        no DLA. Below it a bubble cannot be told from no bubble. nan if no size
        in the table reaches the threshold."""
        good = np.isfinite(err) & (err > 0)
        ref = self([0.0, 0.0, np.log10(self.D_grid[0]), 17.0, 0.0])
        for D in self.D_grid:
            d = np.sum(((self([0.0, 0.0, np.log10(D), 17.0, 0.0]) - ref) / err)[good] ** 2)
            if d > delta_chi2:
                return float(D)
        return float("nan")

    def sensitivity_ceiling_cMpc(self, err, delta_chi2=1.0):
        """Distance above which the wing differs from 'no neutral IGM' by less than
        delta_chi2. Other parameters are held fixed, so this is an optimistic ceiling:
        degeneracies with the DLA, the line and the continuum can only lower the real one."""
        D = self.D_grid
        d = np.array([self.delta_chi2_vs_no_igm(x, err) for x in D])
        below = d < delta_chi2
        if not below.any():
            return float(D[-1])
        if below[0]:
            return float(D[0])
        i = int(np.argmax(below))            # first grid size already below the threshold
        x = np.interp(np.log(delta_chi2), np.log(d[i - 1:i + 1][::-1]), np.log10(D[i - 1:i + 1][::-1]))
        return float(10.0 ** x)
