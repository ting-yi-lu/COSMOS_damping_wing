"""Samplers for the damping-wing fit, and the checks made on their output.

Two back ends share one interface (``SAMPLERS``): each takes the log-prior and
log-likelihood functions and returns equal-weight posterior samples plus a
dictionary of diagnostics. ``fit.run_fit`` picks one from ``sampler.kind``.

emcee (``sampler.kind: emcee``)
    Affine-invariant ensemble sampler. Three things are done on top of a plain
    run, because the posterior of this model can have isolated local maxima
    (a small bubble traded against a local absorber) in which single walkers
    get trapped:

    1. Burn-in in rounds. After each round the walkers are tested for being
       stuck (``stuck_walkers``); stuck ones restart from positions visited by
       the others, and another round follows. Burn-in is discarded, so this
       does not touch the samples that are kept.
    2. Production is extended until it is ``min_steps_per_tau`` integrated
       autocorrelation times long (default 50, the length emcee needs for a
       reliable estimate of that time), up to ``max_nsteps``.
    3. Walkers that still fail the test over the production run are left out
       of the samples, and their number is reported.

    Reported per fit: autocorrelation time, steps per autocorrelation time,
    split R-hat over walkers (``split_rhat``), walkers restarted and dropped,
    and ``converged``.

nautilus (``sampler.kind: nautilus``; the default and the setting of the pipeline)
    Nested sampling with importance weights. It gives separated modes their
    correct weight and returns the evidence, which is what a comparison of two
    models (e.g. the two bubble interiors) should use.

Which one. The posterior of this model has shallow local maxima (in the line
parameters and in the trade between a small bubble and a local absorber).
With emcee single walkers stay in them: after the restarts above the bubble
size agrees with nautilus, but about half of the G140M fits with an absorbed
blue side still fail the R-hat check, and one walker is 1.6% of the samples
whatever the true weight of its mode. nautilus has no such problem, repeats
to 0.03 of the 68% half-width in the median between seeds, and costs about
the same. emcee stays as the
fallback of old configs and as an independent check.

To add a sampler: write ``run_x(ln_prior, ln_like, p0, bounds, names, opts, seed)``
returning ``(samples, extra)`` like the two below, and add it to ``SAMPLERS``.
"""

from __future__ import annotations

import time

import numpy as np
from scipy.stats import chi2 as _chi2


# ----------------------------------------------------------------------
# Checks
# ----------------------------------------------------------------------

def stuck_walkers(logprob, ndim, gap_factor=100.0, p_tail=1.0e-2):
    """Walkers whose log-probability is separated from the rest of the ensemble.

    logprob : array (steps, walkers) of ln P over the window to test.

    Method of Hou et al. (2012, ApJ 745, 198, Sec. 3.3): order the walkers by
    their mean ln P, largest first, and look for the first gap between
    neighbours that is more than ``gap_factor`` times the average gap before
    it. Every walker after that gap is flagged. A walker trapped in an
    isolated local maximum shows up as such a gap; a broad low-probability
    region that many walkers explore does not, because their ln P values
    form a continuous sequence.

    A gap only counts if it also puts the walker at least
    0.5 * chi2.isf(p_tail, ndim) below the best walker (9.2 for seven
    parameters): for a single-peaked posterior a properly sampled point lies
    that low with probability ``p_tail`` (1%), so a walker whose *median* is
    there is not sampling the same distribution. This stops the rule from
    firing on tiny gaps when all walkers agree to a fraction of a unit.

    Returns a boolean array (walkers,), True = stuck.
    """
    lp = np.asarray(logprob, float)
    nw = lp.shape[1]
    med = np.nanmedian(np.where(np.isfinite(lp), lp, np.nan), axis=0)
    med = np.where(np.isfinite(med), med, -np.inf)
    order = np.argsort(-med)
    s = med[order]
    floor = 0.5 * float(_chi2.isf(float(p_tail), int(ndim)))
    stuck = np.zeros(nw, bool)
    for j in range(1, nw):
        gap = s[j - 1] - s[j]
        if not np.isfinite(gap):                       # -inf from here on
            stuck[order[j:]] = True
            break
        mean_gap = (s[0] - s[j - 1]) / (j - 1) if j > 1 else 0.0
        if gap > gap_factor * mean_gap and s[0] - s[j] > floor and gap > 0.5 * floor:
            stuck[order[j:]] = True
            break
    # never flag most of the ensemble: then the reference itself is in doubt
    if stuck.sum() > nw // 2:
        return np.zeros(nw, bool)
    return stuck


def split_rhat(chain):
    """Split R-hat (Gelman et al. 2013, BDA3 Sec. 11.4) of each parameter.

    chain : array (steps, walkers, ndim). Every walker is cut into two halves
    and the halves are treated as separate chains. Values near 1 mean the
    halves and the walkers agree; above about 1.1 they do not. The walkers of
    an ensemble sampler are not independent chains, so this is a check for
    walkers that sample different regions, not a proof of convergence.
    """
    x = np.asarray(chain, float)
    n = x.shape[0] // 2
    if n < 2:
        return np.full(x.shape[2], np.nan)
    halves = np.concatenate([x[:n], x[n:2 * n]], axis=1)          # (n, 2 walkers, ndim)
    means = halves.mean(axis=0)
    W = halves.var(axis=0, ddof=1).mean(axis=0)
    B = n * means.var(axis=0, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        rhat = np.sqrt(((n - 1) / n * W + B / n) / W)
    return np.where(W > 0, rhat, np.nan)


def autocorr_time(chain):
    """Integrated autocorrelation time of each parameter [steps], from emcee's
    estimator on the walker-averaged autocorrelation function (tol=0: return
    the estimate even when the chain is short; the caller checks the length)."""
    import emcee
    try:
        return np.asarray(emcee.autocorr.integrated_time(np.asarray(chain), tol=0, quiet=True), float)
    except Exception:
        return np.full(np.asarray(chain).shape[2], np.nan)


# ----------------------------------------------------------------------
# emcee
# ----------------------------------------------------------------------

def run_emcee(ln_prior, ln_like, p0, bounds, names, opts, seed, progress=False):
    """Ensemble MCMC with burn-in restarts and an adaptive length.

    opts (the ``sampler`` block of the config):
        nwalkers, nsteps, nburn, thin   nominal run: nburn steps of burn-in per
                                        round, then nsteps - nburn of production
        moves                 "mixed" (default: stretch + differential evolution)
                              or "stretch"
        burn_rounds           most burn-in rounds (default 3)
        min_steps_per_tau     production length in autocorrelation times (50)
        max_nsteps            cap on the production length (default 4 x nominal)
        prune                 leave out walkers stuck during production (True)

    Returns (samples, extra). samples: (n, ndim), production only, thinned,
    stuck walkers left out. extra: chain, logprob (all steps, all walkers) and
    the diagnostics.
    """
    import emcee

    nwalkers, ndim = p0.shape
    nsteps, nburn, thin = int(opts["nsteps"]), int(opts["nburn"]), int(opts.get("thin", 1))
    n_prod_nominal = max(nsteps - nburn, 1)
    target = float(opts.get("min_steps_per_tau", 50.0))
    max_prod = int(opts.get("max_nsteps", 4 * n_prod_nominal))
    burn_rounds = max(1, int(opts.get("burn_rounds", 3)))
    prune = bool(opts.get("prune", True))

    def ln_post(theta):
        lp = ln_prior(theta)
        if not np.isfinite(lp):
            return -np.inf
        ll = ln_like(theta)
        return lp + ll if np.isfinite(ll) else -np.inf

    if str(opts.get("moves", "mixed")) == "mixed":
        moves = [(emcee.moves.StretchMove(), 0.5), (emcee.moves.DEMove(), 0.4),
                 (emcee.moves.DESnookerMove(), 0.1)]
    else:
        moves = None
    sampler = emcee.EnsembleSampler(nwalkers, ndim, ln_post, moves=moves)
    # emcee draws its proposals from its own generator: seed it for a reproducible fit
    sampler.random_state = np.random.RandomState(int(seed) % 2**32).get_state()
    rng = np.random.default_rng(int(seed) + 7)

    t0 = time.time()
    # ---- burn-in, with restarts of stuck walkers -------------------------
    state, n_restarted, n_round = p0, 0, nburn
    for _ in range(burn_rounds):
        state = sampler.run_mcmc(state, n_round, progress=progress)
        tail = max(n_round // 4, 10)
        stuck = stuck_walkers(sampler.get_log_prob()[-tail:], ndim)
        if not stuck.any():
            break
        pool = sampler.get_chain()[-tail:][:, ~stuck].reshape(-1, ndim)
        pool = np.unique(pool, axis=0)
        k = int(stuck.sum())
        if len(pool) < k:
            break
        coords = np.array(state.coords)
        coords[stuck] = pool[rng.choice(len(pool), size=k, replace=False)]
        state = coords
        n_restarted += k
        n_round = max(nburn // 2, 50)
    else:
        # the last round ended with a restart: let those walkers decorrelate
        state = sampler.run_mcmc(state, n_round, progress=progress)
    n_burn = int(sampler.iteration)

    # ---- production, extended until long enough --------------------------
    n_prod = n_prod_nominal
    sampler.run_mcmc(state, n_prod, progress=progress)
    while True:
        tau = autocorr_time(sampler.get_chain(discard=n_burn))
        tau_max = float(np.nanmax(tau)) if np.any(np.isfinite(tau)) else np.nan
        if not np.isfinite(tau_max) or n_prod >= target * tau_max or n_prod >= max_prod:
            break
        extra_steps = int(min(max_prod, np.ceil(1.15 * target * tau_max))) - n_prod
        if extra_steps <= 0:
            break
        sampler.run_mcmc(None, extra_steps, progress=progress)
        n_prod += extra_steps
    runtime = time.time() - t0

    chain = sampler.get_chain()
    logprob = sampler.get_log_prob()
    prod, lp_prod = chain[n_burn:], logprob[n_burn:]
    dropped = stuck_walkers(lp_prod, ndim) if prune else np.zeros(nwalkers, bool)
    keep = ~dropped
    kept = prod[:, keep]
    tau = autocorr_time(kept)
    tau_max = float(np.nanmax(tau)) if np.any(np.isfinite(tau)) else float("nan")
    rhat = split_rhat(kept)
    steps_per_tau = float(n_prod / tau_max) if tau_max > 0 else float("nan")
    rhat_max = float(np.nanmax(rhat)) if np.any(np.isfinite(rhat)) else float("nan")
    converged = bool(np.isfinite(steps_per_tau) and steps_per_tau >= target
                     and np.isfinite(rhat_max) and rhat_max < 1.1)
    samples = kept[::thin].reshape(-1, ndim)
    extra = dict(
        kind="emcee", chain=chain, logprob=logprob, n_burn=n_burn, production=kept,
        logprob_production=lp_prod[:, keep],
        diagnostics=dict(
            sampler="emcee", nwalkers=int(nwalkers), nsteps_burn=n_burn, nsteps_production=int(n_prod),
            thin=thin, moves=str(opts.get("moves", "mixed")), runtime_sec=float(runtime),
            acceptance_fraction=float(np.mean(sampler.acceptance_fraction)),
            autocorr_time={n: float(t) for n, t in zip(names, tau)}, autocorr_time_max=tau_max,
            steps_per_autocorr_time=steps_per_tau,
            n_independent=float(keep.sum() * n_prod / tau_max) if tau_max > 0 else float("nan"),
            rhat={n: float(r) for n, r in zip(names, rhat)}, rhat_max=rhat_max,
            walkers_restarted_in_burn_in=int(n_restarted), walkers_dropped=int(dropped.sum()),
            min_steps_per_tau=target, converged=converged, n_samples=int(len(samples)),
        ))
    return samples, extra


# ----------------------------------------------------------------------
# nautilus
# ----------------------------------------------------------------------

def run_nautilus(ln_prior, ln_like, p0, bounds, names, opts, seed, progress=False):
    """Nested sampling with nautilus (Lange 2023, MNRAS 525, 3181).

    The flat prior ranges are the nautilus prior; the remaining (log-normal)
    prior terms multiply the likelihood. The evidence is then the integral of
    likelihood x prior with the priors as coded, which are not all normalised:
    only ratios of evidences between runs that share the priors are meaningful.

    opts: n_live (default 2000 since 12 Dec 2026, before 1000), n_eff (effective sample size to reach, default
    5000), n_networks (default 1), n_samples (equal-weight samples returned,
    default 40000), n_like_max (likelihood calls after which the run gives up,
    default 2,000,000; a normal fit needs 30,000 to 100,000) and timeout_sec
    (default none). ``converged`` is False when a run stopped at one of these
    two limits or ended below 90% of the requested effective sample size. On eight mocks the old defaults (n_live 1000) agree with n_live 1500,
    n_eff 10000, n_networks 4 to 0.04 of the 68% half-width in the median and
    0.09 in the 2.5th and 97.5th percentiles, and to 0.06 in ln Z, at a third
    of the run time.
    """
    from nautilus import Prior, Sampler

    prior = Prior()
    for n, (lo, hi) in zip(names, bounds):
        prior.add_parameter(str(n), dist=(float(lo), float(hi)))

    def like(theta):
        lp = ln_prior(theta)
        if not np.isfinite(lp):
            return -1.0e300
        ll = ln_like(theta)
        return float(lp + ll) if np.isfinite(ll) else -1.0e300

    t0 = time.time()
    n_live, n_eff_target = int(opts.get("n_live", 2000)), int(opts.get("n_eff", 5000))
    sampler = Sampler(prior, like, n_live=n_live, pass_dict=False,
                      n_networks=int(opts.get("n_networks", 1)), seed=int(seed) % 2**32)
    finished = sampler.run(n_eff=n_eff_target, n_like_max=int(opts.get("n_like_max", 2_000_000)),
                           timeout=float(opts.get("timeout_sec", np.inf)), verbose=bool(progress))
    runtime = time.time() - t0
    n_out = int(opts.get("n_samples", 40000))
    pts, log_w, log_l = sampler.posterior()
    w = np.exp(log_w - np.max(log_w))
    w /= w.sum()
    rng = np.random.default_rng(int(seed) + 11)
    samples = pts[rng.choice(len(pts), size=n_out, replace=True, p=w)]
    n_eff = float(1.0 / np.sum(w ** 2))
    log_z = float(sampler.log_z) if hasattr(sampler, "log_z") else float(sampler.evidence())
    extra = dict(
        kind="nautilus", chain=None, logprob=None, n_burn=0, production=None, logprob_production=None,
        points=pts, log_weights=log_w, log_post=log_l,
        diagnostics=dict(sampler="nautilus", runtime_sec=float(runtime), n_live=n_live,
                         n_networks=int(opts.get("n_networks", 1)),
                         n_eff=n_eff, n_likelihood=int(sampler.n_like), log_evidence=log_z,
                         finished=bool(finished), converged=bool(finished and n_eff >= 0.9 * n_eff_target),
                         n_samples=int(len(samples))))
    return samples, extra


SAMPLERS = {"emcee": run_emcee, "nautilus": run_nautilus}
