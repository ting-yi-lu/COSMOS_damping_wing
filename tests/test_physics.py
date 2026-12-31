"""Physics checks. Each test compares the code with an independent result."""

import numpy as np
import pytest

from dampingwing import constants as C
from dampingwing.cross_section import (bach_lee_correction, doppler_width_hz,
                                                     sigma_voigt, sigma_wing)
from dampingwing.dla import tau_dla
from dampingwing.igm import (tau_gunn_peterson, tau_igm_wing, tau_igm_wing_closed,
                                           z_edge_from_D, build_igm_lut, tau_from_lut)


def test_line_centre_cross_section():
    # Textbook value: 5.9e-14 cm^2 at 1e4 K
    assert sigma_voigt(C.LYA_NU, 1.0e4) == pytest.approx(5.90e-14, rel=5e-3)


def test_voigt_sum_rule():
    # integral sigma dnu = pi e^2 f / (m_e c)
    dnu = doppler_width_hz(1.0e4)
    nu = C.LYA_NU + np.linspace(-3000, 3000, 2_000_001) * dnu
    assert np.trapezoid(sigma_voigt(nu, 1.0e4, wing_correction=False), nu) == pytest.approx(C.SIGMA_INT, rel=2e-3)


def test_oscillator_strength_consistent_with_einstein_A():
    # pi e^2 f/(m c) = 3 lambda^2 A / (8 pi) for g2/g1 = 3
    assert C.SIGMA_INT == pytest.approx(3 * C.LYA_LAMBDA_CM**2 * C.GAMMA_ALPHA / (8 * np.pi), rel=2e-3)


def test_wing_forms_agree_near_line_and_with_voigt():
    nu = C.c_cms / (np.array([1217.0, 1220.0]) * 1e-8)
    lor = sigma_wing(nu, "lorentzian")
    assert sigma_wing(nu, "peebles") == pytest.approx(lor, rel=2e-2)
    assert sigma_voigt(nu, 1.0e4, wing_correction=False) == pytest.approx(lor, rel=1e-3)


def test_dla_wing_value():
    # N_HI = 1e21 at 1230 A rest: tau = N * (e^2 f / m c) * (Gamma / 4 pi) / dnu^2
    dnu = C.c_cms / (1230e-8) - C.LYA_NU
    expect = 1e21 * C.SIGMA_INT / np.pi * (C.GAMMA_ALPHA / (4 * np.pi)) / dnu**2
    expect *= bach_lee_correction(C.c_cms / 1230e-8)      # BL15 wing correction, +2% here
    assert tau_dla(1230.0 * 8.0, 21.0, 7.0) == pytest.approx(expect, rel=2e-3)


def test_gunn_peterson_value():
    # ~4.7e5 for a neutral IGM at z = 7 in Planck18
    assert float(tau_gunn_peterson(7.0)) == pytest.approx(4.7e5, rel=0.03)


@pytest.mark.parametrize("D_bub", [0.1, 1.0, 10.0, 100.0])
def test_igm_wing_matches_miralda_escude(D_bub):
    zs = 7.0
    lam = np.array([1216.5, 1218.0, 1222.0, 1230.0, 1250.0, 1300.0, 1350.0]) * (1 + zs)
    z_e = z_edge_from_D(D_bub, zs)
    # the closed forms assume H ~ (1+z)^1.5, good to better than 1% here
    for profile in ("peebles", "lorentzian"):         # ME98 Eq. 11-12; Mortlock 2016 Eq. 40
        num = tau_igm_wing(lam, zs, D_bub, z_end=5.3, profile=profile)
        ana = tau_igm_wing_closed(lam, z_e, z_end=5.3, profile=profile)
        assert num == pytest.approx(ana, rel=1e-2)


def test_lee_correction_strengthens_red_wing_and_peebles_weakens_it():
    nu = C.c_cms / (1230.0e-8)
    lor = sigma_wing(nu, "lorentzian")
    assert sigma_wing(nu, "lee2013") / lor == pytest.approx(1.0 + 1.792 * (1 - 1215.67 / 1230.0), rel=1e-3)
    assert sigma_wing(nu, "peebles") < lor < sigma_wing(nu, "lee2013")


def test_igm_integration_converged():
    lam = np.array([1216.0, 1218.0, 1250.0]) * 8.0
    a = tau_igm_wing(lam, 7.0, 0.1, n_z=600)
    b = tau_igm_wing(lam, 7.0, 0.1, n_z=20000)
    assert a == pytest.approx(b, rel=2e-3)


def test_blue_of_edge_is_opaque_and_larger_bubble_is_more_transparent():
    lam = np.array([1200.0, 1218.0]) * 8.0
    t1 = tau_igm_wing(lam, 7.0, 1.0)
    t10 = tau_igm_wing(lam, 7.0, 10.0)
    assert np.isinf(t1[0]) and np.isinf(t10[0])
    assert t10[1] < t1[1]


def test_lut_reproduces_direct_integral():
    zs = 7.3
    lam = np.linspace(1216.0, 1400.0, 300) * (1 + zs)
    lut = build_igm_lut(lam, zs, np.logspace(-1, 2.5, 120))
    for R in (0.13, 2.7, 41.0, 250.0):
        assert tau_from_lut(R, lut) == pytest.approx(tau_igm_wing(lam, zs, R), rel=5e-3)


def test_bach_lee_correction_limits():
    # unity at resonance; slope -1.79 near the line (Lee 2013); (4/3.x) Rayleigh-like fall far away
    assert bach_lee_correction(C.LYA_NU) == pytest.approx(1.0, abs=1e-12)
    eps = 1e-4
    slope = (bach_lee_correction(C.LYA_NU * (1 + eps)) - 1.0) / eps
    assert slope == pytest.approx(-1.792, abs=0.03)
    # red wing enhanced at 1230-1350 A, suppressed in the far red (BL15 Fig. 2)
    assert bach_lee_correction(C.c_cms / 1300e-8) > 1.0
    assert bach_lee_correction(C.c_cms / 5000e-8) < 1.0


def test_default_wing_is_bach_lee():
    nu = C.c_cms / (1250.0e-8)
    assert sigma_wing(nu) == pytest.approx(sigma_wing(nu, "lorentzian") * bach_lee_correction(nu))


def test_bach_lee_correction_never_negative():
    lam = np.linspace(900.0, 8000.0, 5000)
    assert np.all(bach_lee_correction(C.c_cms / (lam * 1e-8)) >= 0.0)
