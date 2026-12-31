"""Posterior classification: measurement, one-sided limit, or unconstrained."""

import numpy as np

from dampingwing.stats import classify_constraint, constraint_label, quote_constraint

BOUNDS = (-1.0, 2.5)
RNG = np.random.default_rng(1)


def test_peaked_posterior_is_a_measurement():
    c = classify_constraint(RNG.normal(0.8, 0.15, 40000), BOUNDS)
    assert c["kind"] == "measurement"


def test_flat_posterior_is_unconstrained():
    c = classify_constraint(RNG.uniform(*BOUNDS, 40000), BOUNDS)
    assert c["kind"] == "unconstrained"


def _plateau_above(x0, width, n=200000):
    """Likelihood that is flat above x0 and falls as a half-Gaussian below it."""
    x = RNG.uniform(*BOUNDS, n)
    like = np.where(x > x0, 1.0, np.exp(-0.5 * ((x - x0) / width) ** 2))
    return x[RNG.uniform(size=n) < like]


def test_plateau_to_upper_edge_is_a_lower_limit():
    c = classify_constraint(_plateau_above(0.5, 0.2), BOUNDS)
    assert c["kind"] == "lower_limit"
    # density falls to exp(-2) of the plateau 2 sigma below the knee: 0.5 - 0.4 = 0.1
    assert abs(c["lower_limit"] - 0.1) < 0.06


def test_lower_limit_does_not_move_with_the_prior_edge():
    s = _plateau_above(0.5, 0.2)
    a = classify_constraint(s, BOUNDS)["lower_limit"]
    b = classify_constraint(s[s < 1.8], (-1.0, 1.8), bins=64)["lower_limit"]
    assert abs(a - b) < 0.06


def test_two_modes_give_a_limit_flagged_two_peaks():
    # rule of 11 Dec: the shape is a flag, not a veto. The small-D edge is ruled out, the
    # plateau reaches the large-D edge, so it is a 95% lower limit with two peaks and a tail
    s = np.concatenate([RNG.normal(-0.3, 0.15, 30000), RNG.uniform(1.5, 2.5, 50000)])
    c = classify_constraint(s, BOUNDS)
    assert c["kind"] == "lower_limit" and c["level"] == 95
    assert "two_peaks" in c["flags"] and "tail" in c["flags"] and len(c["peaks"]) == 2


def test_rising_plateau_is_flagged():
    x = RNG.uniform(*BOUNDS, 400000)
    s = x[RNG.uniform(size=x.size) < np.clip((x + 1.0) / 3.5, 0, 1) ** 4]     # still rising at the edge
    c = classify_constraint(s, BOUNDS)
    assert c["kind"] == "lower_limit" and c["plateau_flat"] is False


def test_narrow_peak_close_to_the_upper_edge_is_a_measurement():
    # D_bub = 235 +- 1.5 cMpc on a prior that ends at 316 cMpc: resolved, 0.13 dex inside the edge
    for centre in (2.37, 2.33, 2.30, 2.44):
        c = classify_constraint(RNG.normal(centre, 0.003, 40000), BOUNDS)
        assert c["kind"] == "measurement", centre


def test_narrow_peak_close_to_the_lower_edge_is_a_measurement():
    c = classify_constraint(RNG.normal(-0.9, 0.01, 40000), BOUNDS)
    assert c["kind"] == "measurement"


def test_pile_up_against_the_upper_edge_is_a_lower_limit():
    # likelihood flat above logD = 2.40 (the edge of the bubble has left the window) and sharp below
    c = classify_constraint(_plateau_above(2.40, 0.01), BOUNDS)
    assert c["kind"] == "lower_limit"
    assert abs(c["lower_limit"] - 2.38) < 0.06


def test_broad_peak_near_the_edge_still_gives_a_limit():
    s = RNG.normal(2.3, 0.4, 400000)
    c = classify_constraint(s[(s > BOUNDS[0]) & (s < BOUNDS[1])], BOUNDS)
    assert c["kind"] == "lower_limit"


def test_spike_on_a_broad_component_is_a_measurement_with_a_tail():
    # 60% of the mass in a spike, 40% spread over the whole prior: both edges are far below
    # the spike, so it is a measurement; the broad component is flagged as a tail
    for centre in (2.3, 1.0):
        s = np.concatenate([RNG.normal(centre, 0.004, 60000), RNG.uniform(*BOUNDS, 40000)])
        c = classify_constraint(s, BOUNDS)
        assert c["kind"] == "measurement" and "tail" in c["flags"] and c["tail_frac"] > 0.3, centre
    # the earlier veto is still available
    assert classify_constraint(s, BOUNDS, max_mass_outside=0.16)["kind"] == "unconstrained"


def test_gaussian_measurement_keeps_its_tails():
    c = classify_constraint(RNG.normal(0.8, 0.15, 40000), BOUNDS)
    assert c["kind"] == "measurement" and c["level"] == 95 and c["tail_frac"] < 0.08 and c["flags"] == []


def test_edge_ratio_of_a_peak_near_the_upper_edge_follows_the_true_ratio():
    # Gaussian of width 0.15 dex moved towards the upper edge: the reported ratio rises
    # with the true one. The class goes 95% measurement -> 68% measurement (ratio past
    # exp(-2) = 0.135) -> 95% lower limit (past exp(-1/2) = 0.61), never back
    rng = np.random.default_rng(11)
    ratios, classes, true = [], [], []
    for centre in (2.00, 2.08, 2.12, 2.16, 2.20, 2.25, 2.35, 2.45):
        x = rng.normal(centre, 0.15, 200000)
        c = classify_constraint(x[(x > BOUNDS[0]) & (x < BOUNDS[1])][:40000], BOUNDS)
        ratios.append(c["ratio_high"]); classes.append((c["kind"], c["level"]))
        true.append(np.exp(-0.5 * ((BOUNDS[1] - centre) / 0.15) ** 2))
    assert all(b > a for a, b in zip(ratios, ratios[1:]))
    assert all(abs(r / t - 1.0) < 0.35 for r, t in zip(ratios[2:6], true[2:6]))     # true ratio 0.04 to 0.25
    order = [("measurement", 95), ("measurement", 68), ("lower_limit", 95)]
    assert classes[:3] == [order[0]] * 3 and classes[5] == order[1] and classes[-1] == order[2]
    steps = [order.index(k) for k in classes]
    assert steps == sorted(steps)                                                   # no switching back


def test_edge_ratio_of_a_flat_plateau_is_one():
    c = classify_constraint(_plateau_above(1.0, 0.1), BOUNDS)
    assert c["kind"] == "lower_limit" and abs(c["ratio_high"] - 1.0) < 0.15


# ---- rule of 11 Dec 2026: levels and flags ------------------------------------------------

def _gauss(centre, sigma, n=40000, seed=3):
    x = np.random.default_rng(seed).normal(centre, sigma, 4 * n)
    return x[(x > BOUNDS[0]) & (x < BOUNDS[1])][:n]


def test_edge_levels_follow_delta_chi2():
    c = classify_constraint(_gauss(1.0, 0.2), BOUNDS)
    assert (c["level_low"], c["level_high"]) == (95, 95)
    # upper edge 1.5 sigma from the peak: ratio exp(-1.125), ruled out at 68% only
    c = classify_constraint(_gauss(2.5 - 1.5 * 0.3, 0.3), BOUNDS)
    assert c["level_low"] == 95 and c["level_high"] == 68
    assert (c["kind"], c["level"]) == ("measurement", 68) and c["width68"] < 1.0


def test_broad_68_measurement_falls_back_to_the_95_limit():
    # sigma 0.6 dex: 68% interval of 1.2 dex; the upper edge 1.5 sigma away is ruled out at
    # 68% only, so only the 95% statement from the small-D side is kept: a lower limit
    c = classify_constraint(_gauss(2.5 - 1.5 * 0.6, 0.6, n=200000), BOUNDS)
    assert c["level_high"] == 68 and c["width68"] > 1.0
    assert (c["kind"], c["level"]) == ("lower_limit", 95)


def test_68_upper_limit_and_its_quote():
    # likelihood falling from the small-D edge to exp(-1.5) of its value at the large-D edge
    x = RNG.uniform(*BOUNDS, 400000)
    s = x[RNG.uniform(size=x.size) < np.exp(-1.5 * (x - BOUNDS[0]) / (BOUNDS[1] - BOUNDS[0]))]
    c = classify_constraint(s, BOUNDS)
    assert (c["kind"], c["level"]) == ("upper_limit", 68)
    q = quote_constraint(s, BOUNDS, c)
    assert q["credibility"] == 0.68 and abs(np.mean(s <= q["logD_upper"]) - 0.68) < 0.005
    assert quote_constraint(s, BOUNDS, c, level=0.95)["credibility"] == 0.95


def test_near_edge_and_broad_flags():
    c = classify_constraint(_gauss(-0.85, 0.08), BOUNDS)
    assert c["kind"] == "measurement" and "near_edge" in c["flags"]
    c = classify_constraint(_gauss(0.75, 0.55, n=200000), BOUNDS)
    assert (c["kind"], c["level"]) == ("measurement", 95) and "broad" in c["flags"]


def test_two_peaks_measurement_quotes_each_peak():
    s = np.concatenate([RNG.normal(0.3, 0.1, 20000), RNG.normal(1.6, 0.1, 30000)])
    c = classify_constraint(s, BOUNDS)
    assert c["kind"] == "measurement" and "two_peaks" in c["flags"]
    (a, b) = c["peaks"]
    assert abs(a["logD"] - 0.3) < 0.03 and abs(b["logD"] - 1.6) < 0.03 and abs(b["weight"] - 0.6) < 0.01
    q = quote_constraint(s, BOUNDS, c)
    assert len(q["peaks"]) == 2 and q["flags"] == c["flags"]


def test_rising_plateau_flag_is_open_slope():
    x = RNG.uniform(*BOUNDS, 400000)
    s = x[RNG.uniform(size=x.size) < np.clip((x + 1.0) / 3.5, 0, 1) ** 4]
    assert "open_slope" in classify_constraint(s, BOUNDS)["flags"]


def test_68_classes_are_labelled_hints():
    x = RNG.uniform(*BOUNDS, 400000)
    s = x[RNG.uniform(size=x.size) < np.exp(-1.5 * (x - BOUNDS[0]) / (BOUNDS[1] - BOUNDS[0]))]
    c = classify_constraint(s, BOUNDS)
    assert c["hint"] and c["label"] == "upper-limit hint (68%)"
    q = quote_constraint(s, BOUNDS, c)
    assert q["hint"] and q["label"] == c["label"]
    c95 = classify_constraint(RNG.normal(0.8, 0.15, 40000), BOUNDS)
    assert not c95["hint"] and c95["label"] == "measurement"
    assert constraint_label("measurement", 68) == "measurement hint (68%)"
    assert constraint_label("lower_limit", 95) == "lower limit"
    assert constraint_label("unconstrained", None) == "unconstrained"
