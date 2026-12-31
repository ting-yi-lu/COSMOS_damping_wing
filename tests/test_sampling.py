"""Sampler checks: stuck walkers, R-hat, restarts in burn-in, quoting."""
import numpy as np

from dampingwing.sampling import run_emcee, split_rhat, stuck_walkers
from dampingwing.stats import classify_constraint, quote_constraint


def _mixed_logprob(rng, steps=400, walkers=64, ndim=7):
    """ln P of a well-mixed ensemble on a seven-dimensional Gaussian."""
    return -0.5 * rng.chisquare(ndim, size=(steps, walkers))


def test_well_mixed_ensemble_has_no_stuck_walker():
    rng = np.random.default_rng(0)
    for _ in range(20):
        assert not stuck_walkers(_mixed_logprob(rng), 7).any()


def test_isolated_walkers_are_flagged_and_only_those():
    rng = np.random.default_rng(1)
    lp = _mixed_logprob(rng)
    lp[:, 5] -= 83.0
    lp[:, 40] -= 15.0
    stuck = stuck_walkers(lp, 7)
    assert set(np.flatnonzero(stuck)) == {5, 40}


def test_small_deficit_is_not_flagged():
    rng = np.random.default_rng(2)
    lp = _mixed_logprob(rng)
    lp[:, 3] -= 4.0                       # within what a posterior sample can have
    assert not stuck_walkers(lp, 7).any()


def test_broad_component_shared_by_many_walkers_is_kept():
    # a continuous sequence of ln P values has no gap: this is structure of the
    # posterior, not a trapped walker
    rng = np.random.default_rng(3)
    lp = _mixed_logprob(rng) - np.linspace(0.0, 40.0, 64)[None, :]
    assert not stuck_walkers(lp, 7).any()


def test_never_flags_most_of_the_ensemble():
    rng = np.random.default_rng(4)
    lp = _mixed_logprob(rng)
    lp[:, 10:] -= 100.0
    assert not stuck_walkers(lp, 7).any()


def test_split_rhat_near_one_for_agreeing_walkers_and_large_for_an_offset_one():
    rng = np.random.default_rng(5)
    chain = rng.normal(size=(600, 32, 3))
    assert np.all(split_rhat(chain) < 1.02)
    chain[:, :4, 1] += 5.0
    r = split_rhat(chain)
    assert r[1] > 1.1 and r[0] < 1.02


SIG = 0.01          # width of the main peak of the toy problem


def _two_mode_problem():
    """A narrow Gaussian peak plus a broader, far, negligible local maximum.

    As in the real fits, the trap is hard to leave because the main peak is
    narrow: a proposal from the trap almost never lands on it. The trap holds
    exp(-40) x (0.5 / 0.01)^3 = 5e-13 of the probability."""
    centre = np.array([30.0, 0.0, 0.0])

    def ln_like(t):
        main = -0.5 * float(np.dot(t, t)) / SIG ** 2
        trap = -40.0 - 0.5 * float(np.dot(t - centre, t - centre)) / 0.5 ** 2
        return float(np.logaddexp(main, trap))

    bounds = np.array([[-50.0, 50.0]] * 3)

    def ln_prior(t):
        return 0.0 if np.all((t > bounds[:, 0]) & (t < bounds[:, 1])) else -np.inf

    rng = np.random.default_rng(6)
    p0 = rng.normal(0.0, SIG, size=(32, 3))
    p0[:4] = centre + rng.normal(0.0, 0.5, size=(4, 3))           # four walkers start in the trap
    return ln_prior, ln_like, p0, bounds


def test_trapped_walkers_are_restarted_in_burn_in():
    ln_prior, ln_like, p0, bounds = _two_mode_problem()
    opts = dict(nsteps=1200, nburn=400, thin=2, moves="mixed")
    samples, extra = run_emcee(ln_prior, ln_like, p0, bounds, ("a", "b", "c"), opts, seed=3)
    d = extra["diagnostics"]
    assert d["walkers_restarted_in_burn_in"] == 4
    assert d["walkers_dropped"] == 0
    assert np.all(np.abs(samples[:, 0]) < 10.0)                   # nothing left in the trap
    assert abs(samples[:, 0].mean()) < 0.15 * SIG and abs(samples[:, 0].std() / SIG - 1.0) < 0.15
    assert d["rhat_max"] < 1.1 and d["converged"]


def test_without_restarts_the_trap_would_bias_the_samples():
    ln_prior, ln_like, p0, bounds = _two_mode_problem()
    opts = dict(nsteps=1200, nburn=400, thin=2, moves="mixed", burn_rounds=1, prune=False,
                min_steps_per_tau=0)
    # burn_rounds=1 still tests once and restarts; emulate the old behaviour by
    # checking the raw chain of the first burn-in round instead
    _, extra = run_emcee(ln_prior, ln_like, p0, bounds, ("a", "b", "c"), opts, seed=3)
    first_round = extra["chain"][:400]
    assert np.all(first_round[-1, :4, 0] > 25.0)                  # the four are still in the trap


def test_production_is_extended_to_the_requested_length():
    ln_prior, ln_like, p0, bounds = _two_mode_problem()
    opts = dict(nsteps=300, nburn=200, thin=1, moves="mixed", min_steps_per_tau=50, max_nsteps=6000)
    _, extra = run_emcee(ln_prior, ln_like, p0, bounds, ("a", "b", "c"), opts, seed=5)
    d = extra["diagnostics"]
    assert d["nsteps_production"] > 100                           # longer than the nominal 100
    assert d["steps_per_autocorr_time"] >= 50 or d["nsteps_production"] == 6000


def test_quote_of_a_measurement_is_median_and_central_interval():
    rng = np.random.default_rng(7)
    x = rng.normal(1.0, 0.1, 40000)
    q = quote_constraint(x, (-1.0, 2.5), classify_constraint(x, (-1.0, 2.5)))
    assert q["kind"] == "measurement"
    assert abs(q["logD"] - 1.0) < 0.01 and abs(q["err_plus"] - 0.1) < 0.01 and abs(q["err_minus"] - 0.1) < 0.01
    assert abs(q["interval_95"][1] - q["interval_95"][0] - 2 * 1.96 * 0.1) < 0.02


def test_quote_of_a_lower_limit_is_the_five_per_cent_quantile():
    rng = np.random.default_rng(8)
    x = rng.uniform(1.5, 2.5, 40000)
    q = quote_constraint(x, (-1.0, 2.5), classify_constraint(x, (-1.0, 2.5)))
    assert q["kind"] == "lower_limit" and q["credibility"] == 0.95
    assert abs(q["logD_lower"] - 1.55) < 0.01
    assert abs(np.mean(x >= q["logD_lower"]) - 0.95) < 0.005
    assert q["prior_logD"] == [-1.0, 2.5]
    assert q["logD_lower_likelihood_ratio"] <= q["logD_lower"] + 0.1   # the likelihood-ratio limit is beside it


def test_quote_of_an_upper_limit_is_the_ninety_five_per_cent_quantile():
    rng = np.random.default_rng(9)
    x = rng.uniform(-1.0, 0.5, 40000)
    q = quote_constraint(x, (-1.0, 2.5), classify_constraint(x, (-1.0, 2.5)))
    assert q["kind"] == "upper_limit"
    assert abs(q["logD_upper"] - 0.425) < 0.01


def test_unconstrained_posterior_quotes_nothing():
    rng = np.random.default_rng(10)
    x = rng.uniform(-1.0, 2.5, 40000)
    q = quote_constraint(x, (-1.0, 2.5), classify_constraint(x, (-1.0, 2.5)))
    assert q["kind"] == "unconstrained" and "logD" not in q and "logD_lower" not in q
