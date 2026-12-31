"""Instrument model and end-to-end checks."""

import numpy as np
import pytest

from dampingwing.constants import LYA_LAMBDA_A
from dampingwing.lsf import (LSF, convolve_lsf, integrate_over_pixels, load_dispersion,
                                           lsf_matrix, pixel_edges, resolution_curve)
from dampingwing.model import DampingWingModel
from dampingwing.spectrum import (A1500_uJy_to_Muv, Muv_to_A1500_uJy,
                                                flam_A_to_uJy, uJy_to_flam_A)

Z = 7.0
PIX = np.arange(1100.0, 1700.0, 16.0) * (1 + Z)      # PRISM-like pixels, 16 A rest


def test_unit_round_trips():
    lam = np.array([9000.0, 12000.0])
    assert flam_A_to_uJy(uJy_to_flam_A(0.3, lam), lam) == pytest.approx(0.3)
    assert A1500_uJy_to_Muv(Muv_to_A1500_uJy(-20.0, Z), Z) == pytest.approx(-20.0)


def test_lsf_width_and_flux():
    lam = np.linspace(9000.0, 11000.0, 40001)
    line = np.exp(-0.5 * ((lam - 10000.0) / 0.5) ** 2)
    R = 50.0
    out = convolve_lsf(lam, line, R)
    assert np.trapezoid(out, lam) == pytest.approx(np.trapezoid(line, lam), rel=2e-3)
    half = lam[out >= out.max() / 2]
    assert half[-1] - half[0] == pytest.approx(10000.0 / R, rel=0.02)


def test_lsf_curve_matches_constant_when_flat():
    lam = np.linspace(9000.0, 11000.0, 5001)
    step = (lam > 10000.0).astype(float)
    a = convolve_lsf(lam, step, 40.0)
    b = convolve_lsf(lam, step, lambda x: np.full_like(x, 40.0))
    assert a == pytest.approx(b, abs=1e-9)


def test_prism_curve_is_low_resolution_near_one_micron():
    w, _, R = load_dispersion("prism")
    assert 25.0 < np.interp(1.0, w, R) < 40.0
    assert resolution_curve("prism", 1.3)(np.array([1.0e4]))[0] == pytest.approx(
        1.3 * np.interp(1.0, w, R))


def test_pixel_integration_is_exact_for_linear_flux():
    lam = np.linspace(0.0, 10.0, 1001)
    edges = np.array([1.0, 2.5, 4.0, 9.0])
    assert integrate_over_pixels(lam, 2.0 * lam, edges) == pytest.approx([3.5, 6.5, 13.0])


def _model(R=100.0, **kw):
    kw.setdefault("xHI_bubble", None)
    return DampingWingModel(PIX, Z, A_1500_uJy=0.1, beta_fnu=-2.0, R=R, **kw)


def test_no_absorption_returns_continuum():
    m = _model()
    theta = [0.0, 0.0, 2.5, 17.0, 0.0]            # huge bubble, no DLA, no line
    rest = m.lam_pix_window / (1 + Z)
    cont = 0.1 * (rest / 1500.0) ** -2.0
    red = rest > 1280.0
    assert m(theta)[red] == pytest.approx(cont[red], rel=0.03)


def test_blue_side_absorbed_when_bubble_interior_is_opaque():
    m = _model(R=1000.0, xHI_bubble=None)
    f = m.flux_fine([0.0, 0.0, 2.0, 17.0, 0.0], convolved=False)
    assert np.all(f[m.rest_fine < LYA_LAMBDA_A - 0.5] == 0.0)


def test_transparent_interior_transmits_down_to_the_bubble_edge():
    from dampingwing.igm import z_edge_from_D
    m = _model(R=1000.0, xHI_bubble=0.0)
    f = m.flux_fine([0.0, 0.0, 2.0, 17.0, 0.0], convolved=False)
    edge = LYA_LAMBDA_A * (1 + z_edge_from_D(100.0, Z)) / (1 + Z)
    assert f[np.argmin(np.abs(m.rest_fine - (edge + 8.0)))] > 0.0
    assert np.all(f[m.rest_fine < edge - 0.3] == 0.0)


def test_small_residual_fraction_already_absorbs_the_blue_side():
    clear = _model(R=1000.0, xHI_bubble=0.0).flux_fine([0.0, 0.0, 2.0, 17.0, 0.0], convolved=False)
    m = _model(R=1000.0, xHI_bubble=1.0e-4)
    f = m.flux_fine([0.0, 0.0, 2.0, 17.0, 0.0], convolved=False)
    i = np.argmin(np.abs(m.rest_fine - 1205.0))
    assert clear[i] > 0 and f[i] < 1e-10 * clear[i]          # tau_GP * 1e-4 ~ 45 at z = 7


@pytest.mark.parametrize("xb", [None, 0.0])
def test_igm_table_matches_direct_integral(xb):
    from dampingwing.igm import tau_igm_wing
    m = _model(R=100.0, xHI_bubble=xb)
    for D in (0.13, 2.7, 41.0, 250.0):
        T = m.transmission_igm(D)
        direct = np.exp(-tau_igm_wing(m.lam_fine, Z, D))
        if xb is None:
            # blue side absorbed; the node whose cell contains systemic Lya keeps its red fraction
            lam_sys = 1215.67 * (1 + Z)
            direct *= np.clip((m._cell_hi - lam_sys) / (m._cell_hi - m._cell_lo), 0.0, 1.0)
        assert T == pytest.approx(direct, abs=3e-3)


@pytest.mark.parametrize("z", [5.9, 6.0, 6.1, 6.4])
def test_igm_table_matches_direct_integral_near_the_model_limit(z):
    # at low redshift the largest sizes leave little neutral gas in front of z_end
    from dampingwing.igm import tau_igm_wing
    lam = np.linspace(1090.0, 1450.0, 60) * (1 + z)
    m = DampingWingModel(lam, z, 0.05, 0.0, R=100.0, fit_window=(1100.0, 1350.0), xHI_bubble=0.0)
    top = m.D_grid[-1]
    for D in np.concatenate([top * np.array([0.80, 0.90, 0.95, 0.975, 0.99, 0.999]),
                             np.sqrt(m.D_grid[-6:-1] * m.D_grid[-5:])]):
        direct = np.exp(-tau_igm_wing(m.lam_fine, z, D))
        assert m.transmission_igm(D) == pytest.approx(direct, abs=3e-3), (z, D)


def test_equivalent_width_is_recovered():
    m = _model(R=1000.0)
    lam, rest = m.lam_fine, m.rest_fine
    with_line = m.intrinsic_fnu(50.0, 300.0)        # the f_nu / f_lambda factor cancels in the ratio
    cont = m.intrinsic_fnu(0.0, 300.0)
    ew_rest = np.trapezoid((with_line - cont) / cont, lam) / (1 + Z)
    assert ew_rest == pytest.approx(50.0, rel=0.01)


def test_smaller_bubble_absorbs_more():
    m = _model()
    small = m([0.0, 0.0, 0.0, 17.0, 0.0])
    large = m([0.0, 0.0, 1.5, 17.0, 0.0])
    i = np.argmin(np.abs(m.lam_pix_window / (1 + Z) - 1232.0))
    assert small[i] < large[i]


def test_fit_recovers_bubble_size_on_a_mock():
    emcee = pytest.importorskip("emcee")
    from dampingwing.fit import run_fit

    truth = [20.0, 200.0, np.log10(8.0), 18.0, 0.0]
    meta = dict(z=Z, A_1500_uJy=0.1, beta_fnu=-2.0, R_obs=100.0)
    cfg = dict(
        fit_window=dict(rest_min_A=1180.0, rest_max_A=1350.0),
        priors=dict(EW=[0, 300], DV=[-200, 1000], logD=[-1, 2.5], logNHI=[17, 24], fcov=[0, 1],
                    EW_dist="flat", DV_dist="flat"),
        continuum=dict(mode="fixed"),
        line=dict(fwhm_kms=250.0), igm_model=dict(xHI_IGM=1.0, xHI_bubble=None),
        sampler=dict(kind="emcee", nwalkers=32, nsteps=1500, nburn=700, thin=5, seed=1),
    )
    wl_um = PIX * 1e-4
    flux = np.full(PIX.shape, np.nan)
    m = _model()
    flux[m.in_fit] = m(truth)
    err = np.full(PIX.shape, 0.1 * (1400.0 / 1500.0) ** -2.0 / 30.0)   # S/N = 30 at 1400 A
    rng = np.random.default_rng(3)
    noisy = flux + rng.normal(0, err)
    res = run_fit(wl_um, noisy, err, meta, cfg)
    s = res["summary"]["logD"]
    assert s["p16"] - 0.35 < truth[2] < s["p84"] + 0.35


def test_matrix_path_equals_direct_path():
    m = _model(R=resolution_curve("prism", 1.3))
    rng = np.random.default_rng(0)
    for _ in range(20):
        th = [rng.uniform(0, 300), rng.uniform(-200, 1000), rng.uniform(-1, 2.5),
              rng.uniform(17, 24), rng.uniform(0, 1)]
        assert m(th) == pytest.approx(m.pixels_direct(th), rel=1e-9, abs=1e-10)   # matrix entries below 1e-12 are dropped


def test_sensitivity_ceiling_rises_with_signal_to_noise():
    m = _model(R=resolution_curve("prism", 1.3))
    n = m.lam_pix_window.size
    cont = 0.1 * (1400.0 / 1500.0) ** -2.0
    low = m.sensitivity_ceiling_cMpc(np.full(n, cont / 5.0))
    high = m.sensitivity_ceiling_cMpc(np.full(n, cont / 30.0))
    assert low < high < m.D_model_max_cMpc


def test_model_limit_is_distance_to_end_of_reionization():
    from astropy.cosmology import Planck18
    m = _model()
    expect = (Planck18.comoving_distance(Z) - Planck18.comoving_distance(5.3)).value
    assert m.D_model_max_cMpc == pytest.approx(expect)


def test_mock_pixels_match_prism_sampling_and_noise_level():
    from dampingwing.mock import make_mock_spectrum
    from dampingwing.spectrum import measure_sn_pix_1400
    wl, fl, err, meta = make_mock_spectrum([0.0, 0.0, 1.0, 17.0, 0.0], z=7.66, Muv=-20.5, snr=15.0,
                                           rng=np.random.default_rng(0))
    assert meta["R_obs"] == 100.0                                  # fixed PRISM resolving power
    rest = wl * 1e4 / 8.66
    near = (rest > 1200) & (rest < 1260)
    assert 15.0 < np.median(np.diff(rest[near])) < 21.0          # real PRISM pixels are ~18 A rest here
    assert measure_sn_pix_1400(wl, fl, err, 7.66)["n_pix_1400"] >= 2
    cont_1400 = meta["A_1500_uJy"] * (1400.0 / 1500.0) ** meta["beta_fnu"]
    assert cont_1400 / err[0] == pytest.approx(15.0)


def test_lsf_matrix_against_analytic_step_response():
    # a unit step through a Gaussian LSF of constant R is an error function in ln(lambda)
    from scipy.special import erf
    R = 45.0
    sigma_ln = 1.0 / (R * 2.0 * np.sqrt(2.0 * np.log(2.0)))
    lam = np.linspace(9000.0, 11000.0, 1601)
    exact = 0.5 * (1.0 + erf(np.log(lam / 10000.0) / (np.sqrt(2.0) * sigma_ln)))
    # uniform grid: the step sits between two nodes, good to half a node (3e-3)
    assert lsf_matrix(lam, R) @ (lam > 10000.0).astype(float) == pytest.approx(exact, abs=4e-3)
    # grid refined around the step: much better
    fine = np.unique(np.concatenate([lam, np.linspace(9990.0, 10010.0, 2001)]))
    out = lsf_matrix(fine, R) @ (fine > 10000.0).astype(float)
    assert np.interp(lam, fine, out)[100:-100] == pytest.approx(exact[100:-100], abs=3e-4)


def test_line_flux_does_not_depend_on_grid_phase():
    # the transmission step at systemic Lya must not move with the pixel grid
    vals = []
    for shift in (0.0, 3.1, 7.7, 12.3):
        m = DampingWingModel(PIX + shift * (1 + Z), Z, 0.1, -2.0, R=1000.0)
        line = (m.flux_fine([50.0, 0.0, 1.5, 17.0, 0.0], convolved=False)
                - m.flux_fine([0.0, 0.0, 1.5, 17.0, 0.0], convolved=False))
        vals.append(np.trapezoid(line, m.lam_fine))          # transmitted line flux only
    assert np.ptp(vals) / np.mean(vals) < 1e-3


def test_tiny_bubbles_do_not_crash():
    from dampingwing.igm import tau_igm_wing, z_edge_from_D
    for zs in (6.0, 7.0, 10.0):
        assert z_edge_from_D(1e-3, zs) < zs
        assert np.isfinite(tau_igm_wing(np.array([1217.0 * (1 + zs)]), zs, 0.01)).all()


def test_linear_continuum_fit_is_unbiased_at_low_signal_to_noise():
    from dampingwing.continuum import fit_powerlaw_linear
    rng = np.random.default_rng(2)
    lam = np.arange(1400.0, 1800.0, 18.0)
    truth = 1.0 * (lam / 1500.0) ** -2.0
    amps = []
    for _ in range(600):
        f = truth + rng.normal(0, 0.5, lam.size)             # S/N = 2 per pixel
        amps.append(fit_powerlaw_linear(lam, f, np.full(lam.size, 0.5), (1400.0, 1800.0))["A_1500"])
    assert np.median(amps) == pytest.approx(1.0, abs=0.05)
    r = fit_powerlaw_linear(lam, truth, np.full(lam.size, 0.01), (1400.0, 1800.0))
    assert r["A_1500"] == pytest.approx(1.0, rel=1e-4) and r["beta"] == pytest.approx(-2.0, abs=1e-3)


def test_line_priors_match_the_papers():
    from dampingwing import priors as P
    # Tang et al. 2024 Table 2: median EW 10, 16, 27 A; sigma 1.75, 1.51, 0.99
    assert P.tang24_params(-20.0) == pytest.approx((np.log(10.0), 1.75))
    assert P.tang24_params(-18.5) == pytest.approx((np.log(16.0), 1.51))
    assert P.tang24_params(-17.0) == pytest.approx((np.log(27.0), 0.99))
    # Mason et al. 2018 Eq. 3 at z = 7: 146, 117, 94 km/s for M_UV = -20, -19, -18
    for Muv, dv in ((-20.0, 146.0), (-19.0, 117.0), (-18.0, 94.0)):
        assert 10 ** P.mason18_median_log_dv(Muv, 7.0) == pytest.approx(dv, rel=0.01)
    # the log-normal densities peak where they should (mode of a log-normal in x is exp(mu - sigma^2))
    ew = np.linspace(0.05, 60, 4000)
    lp = np.array([P.ln_prior_EW_tang24(x, -20.0) for x in ew])
    assert ew[np.argmax(lp)] == pytest.approx(np.exp(np.log(10.0) - 1.75**2), abs=0.05)
    assert P.ln_prior_EW_tang24(0.0, -20.0) == -np.inf and P.ln_prior_DV_mason18(-5.0, -20.0, 7.0) == -np.inf


def test_draws_follow_the_priors():
    from dampingwing import priors as P
    rng = np.random.default_rng(0)
    ew = np.array([P.draw_EW_tang24(rng, -20.0) for _ in range(20000)])
    dv = np.array([P.draw_DV_mason18(rng, -20.0, 7.0) for _ in range(20000)])
    assert np.median(ew) == pytest.approx(9.6, rel=0.06)        # 10 A, slightly lower after the cut at 300 A
    assert np.median(dv) == pytest.approx(146.0, rel=0.03)


def test_legacy_config_key_is_accepted():
    from dampingwing.fit import _bounds
    cfg = dict(priors=dict(EW=[0, 300], DV=[-200, 1000], logRbub=[-1, 2.5], logNHI=[17, 24], fcov=[0, 1]),
               continuum=dict(mode="fixed"))
    b = _bounds(cfg)
    assert b[2].tolist() == [-1.0, 2.5] and b[0, 0] == 1.0e-3 and b[1, 0] == 1.0
    # joint continuum adds the amplitude and slope ranges
    cfg["continuum"] = dict(mode="joint")
    bj = _bounds(cfg, cont0=dict(A_1500=0.1, A_1500_err=0.002))
    assert bj.shape == (7, 2) and bj[5].tolist() == [0.0, 1.0] and bj[6].tolist() == [-5.0, 3.0]


def test_mock_red_side_carries_the_dla_wing():
    from dampingwing.mock import make_mock_spectrum
    kw = dict(z=7.0, Muv=-20.0, snr=1e6, rng=np.random.default_rng(0), xHI_bubble=None)
    wl, clean, _, meta = make_mock_spectrum([0.0, 100.0, 2.4, 17.0, 0.0], **kw)
    _, dla, _, _ = make_mock_spectrum([0.0, 100.0, 2.4, 23.5, 1.0], **kw)
    rest = wl * 1e4 / 8.0
    i = np.argmin(np.abs(rest - 1500.0))
    assert dla[i] / clean[i] == pytest.approx(np.exp(-0.216), rel=0.03)     # tau_DLA(1500 A) = 0.216
    j = np.argmin(np.abs(rest - 1445.0)); k = np.argmin(np.abs(rest - 1460.0))
    assert abs(dla[j] / clean[j] - dla[k] / clean[k]) < 0.06                # no jump at the window edge
    assert rest.max() > 2300.0                                              # covers the real continuum window


def test_seven_parameters_reproduce_the_default_continuum_and_scale_with_it():
    m = DampingWingModel(PIX, Z, 0.1, -2.0, R=100.0, cont_window=(1350.0, 1690.0), xHI_bubble=None)
    th = [30.0, 200.0, 1.0, 21.0, 0.5]
    assert m(th + [0.1, -2.0]) == pytest.approx(m(th), rel=1e-12)
    assert m(th + [0.2, -2.0]) == pytest.approx(2.0 * m(th), rel=1e-12)       # linear in the amplitude
    assert m.in_fit.sum() == m.in_window.sum() + m.in_cont.sum() and not np.any(m.in_window & m.in_cont)


def test_continuum_pixels_match_the_wing_branch_where_both_apply():
    # A pixel far red of the line: the matrix branch (LSF + pixel average) and the
    # pixel-centre branch must agree, since the spectrum is smooth there.
    th = [0.0, 0.0, 0.7, 21.5, 1.0]
    wide = DampingWingModel(PIX, Z, 0.1, -2.0, R=100.0, fit_window=(1180.0, 1600.0), xHI_bubble=None)
    split = DampingWingModel(PIX, Z, 0.1, -2.0, R=100.0, fit_window=(1180.0, 1350.0),
                             cont_window=(1350.0, 1600.0), xHI_bubble=None)
    a, b = wide(th), split(th)
    assert a.size == b.size
    red = wide.lam_pix_fit / (1 + Z) > 1400.0
    assert b[red] == pytest.approx(a[red], rel=2e-3)


def test_joint_fit_recovers_the_continuum_and_the_bubble():
    emcee = pytest.importorskip("emcee")
    from dampingwing.fit import run_fit
    from dampingwing.mock import make_mock_spectrum

    truth = [8.0, 150.0, np.log10(60.0), 18.0, 0.2]
    wl, fl, err, meta = make_mock_spectrum(truth, 7.0, -20.5, 25.0, rng=np.random.default_rng(4), xHI_bubble=0.0)
    cfg = dict(
        fit_window=dict(rest_min_A=1100.0, rest_max_A=1350.0),
        priors=dict(EW=[0, 300], DV=[0, 1000], logD=[-1, 2.5], logNHI=[17, 24], fcov=[0, 1]),
        line=dict(fwhm_kms=250.0), igm_model=dict(xHI_IGM=1.0, xHI_bubble=0.0),
        sampler=dict(kind="emcee", nwalkers=32, nsteps=2500, nburn=1000, thin=5, seed=1),
    )
    res = run_fit(wl, fl, err, meta, cfg)
    assert res["names"][-2:] == ("A1500", "beta") and res["samples"].shape[1] == 7
    s = res["summary"]
    assert s["A1500"]["p50"] == pytest.approx(meta["A_1500_uJy"], rel=0.05)
    assert abs(s["beta"]["p50"] - meta["beta_fnu"]) < 0.25
    assert s["logD"]["p16"] - 0.3 < truth[2] < s["logD"]["p84"] + 0.3
    assert res["info"]["n_pix_fit"] > res["info"]["n_pix_wing"] > 5


# ---- checks added after the code audit of 2026-11-18 ----------------------

def test_pixel_integration_is_exact_when_an_edge_cuts_a_grid_cell():
    # triangle 0 -> 2 -> 0 on nodes 0, 1, 2; the mean over [0.5, 1.5] is 1.5
    assert integrate_over_pixels(np.array([0.0, 1.0, 2.0]), np.array([0.0, 2.0, 0.0]),
                                 np.array([0.5, 1.5])) == pytest.approx([1.5])


def test_bright_narrow_line_is_converged_on_the_default_grid():
    """G140M pixels are 0.8 A rest and the line has sigma = 0.43 A: the default
    grid must give the same pixel fluxes as a ten times finer one."""
    from dampingwing.mock import detector_pixel_grid
    lam = detector_pixel_grid("g140m", 1190.0 * (1 + Z) * 1e-4, 1260.0 * (1 + Z) * 1e-4) * 1e4
    kw = dict(R=1000.0, fit_window=(1195.0, 1255.0), xHI_bubble=0.0)
    m = DampingWingModel(lam, Z, 0.1, -2.0, **kw)
    ref = DampingWingModel(lam, Z, 0.1, -2.0, dl_rest_A=0.02, **kw)
    for th in ([300.0, 999.0, 2.0, 17.0, 0.0], [300.0, 0.0, 2.4, 17.0, 0.0], [50.0, 370.0, 1.5, 19.0, 0.3]):
        assert np.max(np.abs(m(th) - ref(th))) < 1e-4 * ref(th).max()


def test_table_stops_at_the_model_limit_at_low_redshift():
    lam = np.linspace(0.70, 1.70, 300) * 1e4
    m = DampingWingModel(lam, 5.9, 0.1, -2.0, R=100.0, cont_window=(1350.0, 2300.0))
    assert m.D_grid[-1] < m.D_model_max_cMpc < 10 ** 2.5
    assert np.all(np.isfinite(m._igm.log_tau))
    at_limit = m([0.0, 0.0, np.log10(m.D_model_max_cMpc), 17.0, 0.0])
    assert np.all(np.isfinite(at_limit)) and at_limit[-1] == pytest.approx(0.1 * (m.lam_pix_fit[-1] / 6.9 / 1500.0) ** -2.0, rel=2e-3)


def test_fit_is_reproducible_for_a_given_seed():
    pytest.importorskip("emcee")
    from dampingwing.fit import run_fit
    from dampingwing.mock import make_mock_spectrum

    wl, fl, err, meta = make_mock_spectrum([8.0, 150.0, 1.0, 18.0, 0.2], 7.0, -20.0, 10.0,
                                           rng=np.random.default_rng(2), xHI_bubble=0.0)
    cfg = dict(
        fit_window=dict(rest_min_A=1100.0, rest_max_A=1350.0),
        priors=dict(EW=[0, 300], DV=[0, 1000], logD=[-1, 2.5], logNHI=[17, 24], fcov=[0, 1]),
        line=dict(fwhm_kms=250.0), igm_model=dict(xHI_IGM=1.0, xHI_bubble=0.0),
        sampler=dict(kind="emcee", nwalkers=32, nsteps=150, nburn=50, thin=1, seed=3),
    )
    a, b = run_fit(wl, fl, err, meta, cfg), run_fit(wl, fl, err, meta, cfg)
    assert np.array_equal(a["samples"], b["samples"])
    assert np.isfinite(a["info"]["logD_split_half_shift_sigma"])


def test_line_survives_when_it_is_added_after_the_local_absorber():
    # a fully covering column of 1e21 removes a line at +150 km/s when it acts on
    # the line too, and leaves it untouched when the line is added after it
    kw = dict(R=1000.0, xHI_bubble=0.0)
    theta_abs = [50.0, 150.0, 2.4, 21.0, 1.0]
    theta_no_line = [0.0, 150.0, 2.4, 21.0, 1.0]
    both = _model(**kw)
    after = _model(line_absorbed_by_dla=False, **kw)
    lam = both.lam_fine
    lost = np.trapezoid(both.flux_fine(theta_abs, convolved=False) - both.flux_fine(theta_no_line, convolved=False), lam)
    kept = np.trapezoid(after.flux_fine(theta_abs, convolved=False) - after.flux_fine(theta_no_line, convolved=False), lam)
    assert kept > 50.0 * lost
    # without an absorber the two orders are the same model
    free = [50.0, 150.0, 2.4, 17.0, 0.0]
    assert after(free) == pytest.approx(both(free), rel=1e-12)


def test_local_absorber_velocity_moves_the_trough():
    at_rest = _model(R=1000.0, xHI_bubble=0.0)
    moving = _model(R=1000.0, xHI_bubble=0.0, v_DLA_kms=500.0)
    theta = [0.0, 0.0, 2.4, 19.0, 1.0]
    red = at_rest.rest_fine > LYA_LAMBDA_A + 0.5          # redward of the IGM cut
    t0 = at_rest.transmission_dla(12.5, 1.0)          # unsaturated: the minimum marks the centre
    t1 = moving.transmission_dla(12.5, 1.0)
    centre0 = at_rest.rest_fine[np.argmin(t0)]
    centre1 = moving.rest_fine[np.argmin(t1)]
    assert centre0 == pytest.approx(LYA_LAMBDA_A, abs=0.02)
    assert centre1 == pytest.approx(LYA_LAMBDA_A * (1 + 500.0 / 299792.458), abs=0.02)
    assert np.any(moving.flux_fine(theta, convolved=False)[red] < at_rest.flux_fine(theta, convolved=False)[red])


def test_fit_reports_sampler_checks_best_fit_and_quote():
    pytest.importorskip("emcee")
    from dampingwing.fit import run_fit_interiors
    from dampingwing.mock import make_mock_spectrum

    wl, fl, err, meta = make_mock_spectrum([8.0, 150.0, 1.7, 18.0, 0.2], 7.0, -20.0, 10.0,
                                           rng=np.random.default_rng(2), xHI_bubble=0.0)
    meta = dict(meta, spectrum_id="mock-a")
    cfg = dict(
        fit_window=dict(rest_min_A=1100.0, rest_max_A=1350.0),
        priors=dict(EW=[0, 300], DV=[0, 1000], logD=[-1, 2.5], logNHI=[17, 24], fcov=[0, 1]),
        line=dict(fwhm_kms=250.0), igm_model=dict(xHI_IGM=1.0),
        sampler=dict(kind="emcee", nwalkers=32, nsteps=600, nburn=300, thin=1, seed=3, max_nsteps=600),
    )
    out = run_fit_interiors(wl, fl, err, meta, cfg)
    for name in ("transparent", "absorbed"):
        info, summ = out[name]["info"], out[name]["summary"]
        for k in ("chi2_min", "rhat_max", "steps_per_autocorr_time", "walkers_dropped",
                  "walkers_restarted_in_burn_in", "converged", "seed"):
            assert k in info
        assert info["chi2_min"] <= min(  # the polished best fit is at least as good as any sample
            np.sum(((out[name]["data"][1] - out[name]["model"](t)[out[name]["data"][0]]) ** 2) * out[name]["data"][2])
            for t in out[name]["samples"][::200]) + 1e-6
        assert summ["logD_quote"]["kind"] == summ["logD_constraint"]["kind"]
        assert len(summ["logD_likelihood"]["logD"]) == len(summ["logD_likelihood"]["density"])
    c = out["comparison"]
    # the mock has a transparent interior and a 50 cMpc bubble at S/N 10: blue flux is there
    assert c["delta_chi2_absorbed_minus_transparent"] > 10.0
    # a different spectrum id gives a different random stream
    from dampingwing.fit import fit_seed
    assert fit_seed(meta, cfg) != fit_seed(dict(meta, spectrum_id="mock-b"), cfg)


def _small_fit_setup(snr=10.0, seed=2):
    from dampingwing.mock import make_mock_spectrum
    wl, fl, err, meta = make_mock_spectrum([8.0, 150.0, 1.7, 18.0, 0.2], 7.0, -20.0, snr,
                                           rng=np.random.default_rng(seed), xHI_bubble=0.0)
    cfg = dict(
        fit_window=dict(rest_min_A=1100.0, rest_max_A=1350.0),
        priors=dict(EW=[0, 300], DV=[0, 1000], logD=[-1, 2.5], logNHI=[17, 24], fcov=[0, 1]),
        line=dict(fwhm_kms=250.0), igm_model=dict(xHI_IGM=1.0),
        sampler=dict(n_live=300, n_eff=400, n_samples=4000, seed=3),      # no kind: the default
    )
    return wl, fl, err, dict(meta, spectrum_id="mock-a"), cfg


def test_default_sampler_is_nested_sampling_with_evidence_and_a_failure_flag():
    pytest.importorskip("nautilus")
    from dampingwing.fit import run_fit
    wl, fl, err, meta, cfg = _small_fit_setup()
    res = run_fit(wl, fl, err, meta, cfg)
    info = res["info"]
    assert info["sampler"]["sampler"] == "nautilus" and info["converged"] is True
    assert np.isfinite(info["log_evidence"]) and res["samples"].shape == (4000, 7)
    again = run_fit(wl, fl, err, meta, cfg)                              # same seed, same result
    assert np.array_equal(res["samples"], again["samples"])
    # a run stopped by the limit on likelihood calls says so
    cfg["sampler"]["n_like_max"] = 600
    assert run_fit(wl, fl, err, meta, cfg)["info"]["converged"] is False


def test_misspelt_prior_settings_raise():
    from dampingwing.fit import run_fit
    wl, fl, err, meta, cfg = _small_fit_setup()
    for bad in (dict(EW_dist="Tang-24"), dict(DV_dist="mason2018"), dict(EW_Dist="flat")):
        c = dict(cfg, priors=dict(cfg["priors"], **bad))
        with pytest.raises(ValueError):
            run_fit(wl, fl, err, meta, c)
    with pytest.raises(ValueError):
        run_fit(wl, fl, err, meta, dict(cfg, sampler=dict(kind="dynesty")))


def test_spectrum_without_continuum_is_not_fitted():
    from dampingwing.fit import NoContinuumError, run_fit
    wl, fl, err, meta, cfg = _small_fit_setup()
    rng = np.random.default_rng(0)
    noise_only = rng.normal(0.0, 1.0, fl.size) * err
    with pytest.raises(NoContinuumError):
        run_fit(wl, noise_only, err, meta, cfg)
    with pytest.raises(NoContinuumError):                                # a 5 sigma cut removes a weak continuum
        wl2, fl2, err2, meta2, _ = _small_fit_setup(snr=0.05, seed=5)
        run_fit(wl2, fl2, err2, meta2, dict(cfg, continuum=dict(min_snr=5.0)))


def test_driver_for_real_spectra_reports_a_spectrum_without_continuum(tmp_path):
    import json
    from dampingwing.fit_spectrum import fit_spectrum
    from dampingwing.io import save_spectrum
    wl, fl, err, meta, cfg = _small_fit_setup()
    noise_only = np.random.default_rng(0).normal(0.0, 1.0, fl.size) * err
    save_spectrum(tmp_path / "noise.npz", wl, noise_only, err, dict(meta, spectrum_id="noise"))
    status = fit_spectrum(tmp_path / "noise.npz", cfg, tmp_path / "out", plots=False)
    assert status["status"] == "no_continuum"
    assert json.load(open(tmp_path / "out" / "status.json"))["spectrum_id"] == "noise"
    assert not (tmp_path / "out" / "transparent").exists()


# ---------------------------------------------------------------- systemic-redshift offset and v_circ cut

def test_systemic_offset_matches_the_model_built_at_the_true_redshift():
    from dampingwing.constants import c_kms
    from dampingwing.mock import detector_pixel_grid
    zt, dv = 7.0, 300.0
    zc = (1.0 + zt) / (1.0 + dv / c_kms) - 1.0
    wl = detector_pixel_grid("g140m", 0.864, 1.88) * 1e4
    kw = dict(R=1000.0, fit_window=(1100.0, 1350.0), cont_window=(1350.0, 2300.0), xHI_bubble=None)
    mt, mc = DampingWingModel(wl, zt, 0.1, -0.3, **kw), DampingWingModel(wl, zc, 0.1, -0.3, dvsys_max_kms=dv, **kw)
    th = [30.0, 200.0, 0.5, 21.0, 0.8]
    a, b = np.zeros(wl.size), np.zeros(wl.size)
    a[mt.in_fit], b[mc.in_fit] = mt(th), mc(th + [dv])
    common = mt.in_fit & mc.in_fit
    assert np.max(np.abs(a - b)[common]) < 0.03 * 0.1 / 20.0       # < 0.03 sigma at S/N 20
    assert mc(th + [0.0]) == pytest.approx(mc(th), rel=1e-12)      # zero offset changes nothing
    assert mc(th + [0.1, -0.3, 0.0]) == pytest.approx(mc(th), rel=1e-12)


def test_vcirc_cut_removes_the_line_below_vcirc_and_keeps_its_flux():
    from dampingwing.constants import LYA_LAMBDA_A, c_kms
    from dampingwing.halo import vcirc_from_Muv
    assert float(vcirc_from_Muv(-20.0, 7.0)) == pytest.approx(170.0, abs=5.0)
    assert float(vcirc_from_Muv(-18.0, 7.0)) == pytest.approx(108.0, abs=5.0)
    m = DampingWingModel(PIX, Z, 0.1, -2.0, R=1000.0, vcirc_kms=170.0)
    m0 = DampingWingModel(PIX, Z, 0.1, -2.0, R=1000.0)
    v = (m.lam_fine / (LYA_LAMBDA_A * (1.0 + Z)) - 1.0) * c_kms
    for DV in (20.0, 150.0, 400.0):
        line = m.intrinsic_fnu(30.0, DV) - m.intrinsic_fnu(0.0, DV)
        line0 = m0.intrinsic_fnu(30.0, DV) - m0.intrinsic_fnu(0.0, DV)
        assert np.all(line[v < 168.5] == 0.0)          # the node cell straddling v_circ keeps a fraction
        assert np.trapezoid(line, m.lam_fine) == pytest.approx(np.trapezoid(line0, m0.lam_fine), rel=1e-6)


def test_zoffset_adds_a_parameter_with_a_gaussian_prior():
    from dampingwing.fit import _bounds, fit_names, log_prior, zoffset_sigma_kms
    cfg = dict(priors=dict(EW=[0, 300], DV=[0, 1000], logD=[-1, 2.5], logNHI=[17, 24], fcov=[0, 1]),
               continuum=dict(mode="joint"), z_offset=dict(fit=True))
    assert fit_names(cfg)[-1] == "dvsys" and len(fit_names(cfg)) == 8
    assert zoffset_sigma_kms(dict(z=7.0, grating="PRISM"), cfg) == 200.0
    assert zoffset_sigma_kms(dict(z=7.0, grating="G140M"), cfg) == 50.0
    assert zoffset_sigma_kms(dict(z=7.0, z_err=0.008), cfg) == pytest.approx(299.79, rel=1e-3)
    b = _bounds(cfg, cont0=dict(A_1500=0.1, A_1500_err=0.002), zoff_sigma=50.0)
    assert b.shape == (8, 2) and b[7].tolist() == [-250.0, 250.0]
    th = np.array([10.0, 100.0, 1.0, 20.0, 0.5, 0.1, -0.3, 0.0])
    th2 = th.copy(); th2[7] = 50.0
    assert log_prior(th, b, None, 50.0) - log_prior(th2, b, None, 50.0) == pytest.approx(0.5)
    th2[7] = 300.0
    assert log_prior(th2, b, None, 50.0) == -np.inf


def test_interim_prior_normalisation_integrates_to_one():
    from scipy.integrate import quad
    from dampingwing.fit import ln_prior_normalisation
    from dampingwing.priors import ln_prior_DV_mason18, ln_prior_EW_tang24
    names = ("EW", "DV", "logD", "dvsys")
    b = np.array([[1e-3, 300.0], [1.0, 1000.0], [-1.0, 2.5], [-250.0, 250.0]])
    lp = dict(EW_dist="tang24", DV_dist="mason18", Muv=-20.3, z=7.2)
    lnC = ln_prior_normalisation(b, names, lp, 50.0)
    ew = quad(lambda x: np.exp(ln_prior_EW_tang24(x, -20.3) - lnC["EW"]), *b[0], points=[1, 10, 50], limit=200)[0]
    dv = quad(lambda x: np.exp(ln_prior_DV_mason18(x, -20.3, 7.2) - lnC["DV"]), *b[1], points=[50, 150, 400], limit=200)[0]
    zs = quad(lambda x: np.exp(-0.5 * (x / 50.0) ** 2 - lnC["dvsys"]), *b[3])[0]
    assert ew == pytest.approx(1.0, rel=1e-6) and dv == pytest.approx(1.0, rel=1e-6) and zs == pytest.approx(1.0, rel=1e-9)
    assert lnC["logD"] == pytest.approx(np.log(3.5))


def test_fitted_xHI_bubble_matches_the_fixed_value_model():
    from dampingwing.fit import _bounds, fit_names
    th = [30.0, 200.0, 1.3, 20.0, 0.5]
    lay = ("EW", "DV", "logD", "logNHI", "fcov", "A1500", "beta", "logxHIbub", "dvsys")
    mf = DampingWingModel(PIX, Z, 0.1, -2.0, R=1000.0, xHI_bubble=0.0, layout=lay, dvsys_max_kms=40.0)
    for x in (1e-7, 1e-6, 1e-5):
        mx = DampingWingModel(PIX, Z, 0.1, -2.0, R=1000.0, xHI_bubble=x, dvsys_max_kms=40.0)
        assert mf(th + [0.1, -2.0, np.log10(x), 40.0]) == pytest.approx(mx(th + [0.1, -2.0, 40.0]), rel=1e-12, abs=1e-15)
    assert mf(th) == pytest.approx(DampingWingModel(PIX, Z, 0.1, -2.0, R=1000.0, xHI_bubble=0.0,
                                                    dvsys_max_kms=40.0)(th), rel=1e-12)
    cfg = dict(priors=dict(EW=[0, 300], DV=[0, 1000], logD=[-1, 2.5], logNHI=[17, 24], fcov=[0, 1]),
               continuum=dict(mode="joint"), z_offset=dict(fit=True), igm_model=dict(xHI_bubble="fit"))
    assert fit_names(cfg) == lay
    b = _bounds(cfg, cont0=dict(A_1500=0.1, A_1500_err=0.002), zoff_sigma=50.0)
    assert b[7].tolist() == [-8.0, -3.0] and b[8].tolist() == [-250.0, 250.0]


def test_Muv_comes_from_photometry_so_slit_losses_do_not_enter():
    from dampingwing.fit import fit_Muv
    A = Muv_to_A1500_uJy(-20.0, Z)
    slit = 10 ** (-0.4 * 0.42)                  # median NIRSpec slit loss, 0.42 mag
    meta = dict(z=Z, Muv=-20.0)
    assert fit_Muv(meta, {}, A * slit) == (-20.0, "photometry")
    assert fit_Muv(meta, dict(muv=dict(source="Photometry")), A * slit)[0] == -20.0
    M, src = fit_Muv(meta, dict(muv=dict(source="spectrum")), A * slit)
    assert src == "spectrum" and M == pytest.approx(-20.0 + 0.42)
    for m in (dict(z=Z), dict(z=Z, Muv=None), dict(z=Z, Muv=float("nan"))):
        M, src = fit_Muv(m, {}, A)
        assert src == "spectrum (no photometric M_UV)" and M == pytest.approx(-20.0)
    with pytest.raises(ValueError):
        fit_Muv(meta, dict(muv=dict(source="photo")), A)


# ---------------------------------------------------------------- spectral sampling (Dec 2026 fixes)

def _prism_case(dv, vcirc=170.0, **kw):
    from dampingwing.constants import c_kms
    from dampingwing.mock import detector_pixel_grid
    zt = 7.0
    zc = (1.0 + zt) / (1.0 + dv / c_kms) - 1.0
    wl = detector_pixel_grid("prism", 0.864, 1.88) * 1e4
    base = dict(R=100.0, fit_window=(1100.0, 1350.0), cont_window=(1350.0, 2300.0), vcirc_kms=vcirc,
                xHI_bubble=0.0, **kw)
    return wl, zt, zc, base


@pytest.mark.parametrize("dv", [-1200.0, -900.0, 600.0, 1200.0])
def test_large_systemic_offset_is_sampled_correctly(dv):
    """Shift by up to 5 sigma of the PRISM redshift prior, against the model built
    at the true redshift. With a bubble of 600 cMpc and x_HI = 1e-8 beyond it (edge
    outside the grid) the IGM plays no part, and
    the difference is the sampling of the features tied to systemic: a strong line
    with the v_circ cut, the core of a 1e18 absorber, and the blue-side edge of an
    x_HI = 1e-7 interior (whose depth, like the IGM's, is kept at the catalogue
    redshift). Measured 0.02-0.05 sigma; must be < 0.1 sigma per pixel at
    S/N_1400 = 20 (with the old 0.2 A nodes the shifted line was off by 61 sigma)."""
    wl, zt, zc, kw = _prism_case(dv)
    kw.update(xHI_bubble=1.0e-7, xHI_out=1.0e-8)
    mt = DampingWingModel(wl, zt, 0.1, -0.3, **kw)
    mc = DampingWingModel(wl, zc, 0.1, -0.3, dvsys_max_kms=abs(dv), **kw)
    th = [100.0, 200.0, np.log10(600.0), 18.0, 0.5]
    a, b = np.zeros(wl.size), np.zeros(wl.size)
    a[mt.in_fit], b[mc.in_fit] = mt(th), mc(th + [dv])
    common = mt.in_fit & mc.in_fit
    sigma = 0.1 / (20.0 * np.sqrt(4465.0 / 100.0))         # S/N_1400 = 20 per 100 km/s, PRISM pixel
    assert np.max(np.abs(a - b)[common]) < 0.1 * sigma


@pytest.mark.parametrize("dv", [-1200.0, 1200.0])
def test_large_systemic_offset_igm_approximation_is_bounded(dv):
    """With the IGM on, the shifted model keeps the optical depth of the catalogue
    redshift (tau changes by ~2 dvsys / c). At 5 sigma of the PRISM prior and a
    strong line this leaves < 1.2 sigma per pixel at S/N_1400 = 20."""
    wl, zt, zc, kw = _prism_case(dv)
    mt = DampingWingModel(wl, zt, 0.1, -0.3, **kw)
    mc = DampingWingModel(wl, zc, 0.1, -0.3, dvsys_max_kms=abs(dv), **kw)
    sigma = 0.1 / (20.0 * np.sqrt(4465.0 / 100.0))
    for th in ([100.0, 200.0, 1.5, 18.0, 0.0], [100.0, 200.0, 2.4, 18.0, 0.0]):
        a, b = np.zeros(wl.size), np.zeros(wl.size)
        a[mt.in_fit], b[mc.in_fit] = mt(th), mc(th + [dv])
        common = mt.in_fit & mc.in_fit
        assert np.max(np.abs(a - b)[common]) < 1.2 * sigma


def test_offset_beyond_the_grid_range_raises():
    wl, zt, zc, kw = _prism_case(0.0)
    m = DampingWingModel(wl, zt, 0.1, -0.3, dvsys_max_kms=100.0, **kw)
    th = [30.0, 200.0, 1.0, 18.0, 0.0]
    m(th + [99.0])
    with pytest.raises(ValueError, match="dvsys_max_kms"):
        m(th + [150.0])


def test_vcirc_cut_is_continuous_in_vcirc():
    """The cut moves smoothly with v_circ: before, the model jumped in steps of
    one fine node (2.5 km/s). (The model itself is steep in v_circ: for EW = 100 A
    at S/N_1400 = 20, 1 km/s moves a G140M pixel by ~3 sigma.)"""
    from dampingwing.mock import detector_pixel_grid
    wl = detector_pixel_grid("g140m", 0.864, 1.88) * 1e4
    kw = dict(R=1000.0, fit_window=(1100.0, 1350.0), xHI_bubble=0.0)
    th = [100.0, 200.0, 1.5, 18.0, 0.0]
    f = [DampingWingModel(wl, 7.0, 0.1, -0.3, vcirc_kms=v, **kw)(th) for v in (170.0, 170.5, 171.0)]
    d1, d2 = np.abs(f[1] - f[0]).max(), np.abs(f[2] - f[0]).max()
    assert d1 > 0.0                                          # the cut moves (no snapping to nodes)
    assert d2 == pytest.approx(2.0 * d1, rel=0.2)            # linearly in v_circ
    assert np.abs(f[1] - 0.5 * (f[0] + f[2])).max() < 0.05 * d2    # no steps in between


def test_continuum_shape_option():
    """continuum.shape (12 Dec 2026): depth 0 gives the power-law model; otherwise the
    continuum pixels carry S = 1 - d exp(-(lambda - 1216) / w)."""
    from dampingwing.model import PARAM_NAMES, CONT_NAMES, SHAPE_NAMES
    z = 7.0
    lam = np.linspace(0.95, 1.6, 400) * 1e4
    base = PARAM_NAMES + CONT_NAMES
    kw = dict(lam_pix_A=lam, z=z, A_1500_uJy=0.05, beta_fnu=-2.0, R=1000.0, cont_window=(1350.0, 1900.0))
    m0 = DampingWingModel(layout=base, **kw)
    th0 = [20.0, 150.0, 1.0, 20.0, 0.5, 0.05, -2.0]
    with pytest.raises(ValueError):
        DampingWingModel(layout=base, cont_shape="turnover", **kw)
    for shape in ("turnover", "dip"):
        m1 = DampingWingModel(layout=base + SHAPE_NAMES, cont_shape=shape, **kw)
        assert np.allclose(m1(th0 + [0.0, 1.5]), m0(th0))
        f0, f1 = m0(th0), m1(th0 + [0.3, 1.7])
        rest_c = m0.lam_pix_cont / (1 + z)
        S = 1.0 - 0.3 * np.exp(-(rest_c - LYA_LAMBDA_A) / 10 ** 1.7)
        assert np.allclose(f1[m0.n_wing:], f0[m0.n_wing:] * S)


def test_continuum_shape_sensitivity_checks_run():
    """The sensitivity checks evaluate the model with five parameters: no shape, S = 1."""
    from dampingwing.model import PARAM_NAMES, CONT_NAMES, SHAPE_NAMES
    lam = np.linspace(0.95, 1.6, 400) * 1e4
    m = DampingWingModel(lam, 7.0, 0.05, -2.0, R=1000.0, cont_window=(1350.0, 1900.0),
                         layout=PARAM_NAMES + CONT_NAMES + SHAPE_NAMES, cont_shape="turnover")
    err = np.full(len(m([0.0, 0.0, 1.0, 17.0, 0.0])), 0.01)
    assert np.isfinite(m.sensitivity_floor_cMpc(err, 4.0))


def test_fit_spectrum_runs_only_the_chosen_interiors(tmp_path):
    pytest.importorskip("emcee")
    from dampingwing.fit_spectrum import fit_spectrum, main
    from dampingwing.io import save_spectrum
    from dampingwing.mock import make_mock_spectrum

    wl, fl, err, meta = make_mock_spectrum([8.0, 150.0, 1.0, 18.0, 0.2], 7.0, -20.0, 10.0,
                                           rng=np.random.default_rng(2), xHI_bubble=0.0)
    spec = tmp_path / "s.npz"
    save_spectrum(spec, wl, fl, err, dict(meta, spectrum_id="mock-b"))
    cfg = dict(
        fit_window=dict(rest_min_A=1100.0, rest_max_A=1350.0),
        priors=dict(EW=[0, 300], DV=[0, 1000], logD=[-1, 2.5], logNHI=[17, 24], fcov=[0, 1]),
        line=dict(fwhm_kms=250.0), igm_model=dict(xHI_IGM=1.0),
        sampler=dict(kind="emcee", nwalkers=32, nsteps=100, nburn=50, thin=1, seed=3, max_nsteps=100),
    )
    s = fit_spectrum(spec, cfg, tmp_path / "out", plots=False, interiors=("fitted",))
    assert s["status"] == "fitted" and list(s["kind"]) == ["fitted"] and s["comparison"] is None
    assert "logxHIbub" in (tmp_path / "out" / "fitted" / "summary.json").read_text()
    assert not (tmp_path / "out" / "transparent").exists()
    with pytest.raises(SystemExit):          # the interior has no default
        main(["--spec", str(spec), "--cfg", "c.yml", "--outdir", str(tmp_path)])
