"""Posterior summaries."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d


def highest_density_interval(samples, mass=0.68):
    x = np.sort(np.asarray(samples, float)[np.isfinite(samples)])
    if x.size == 0:
        return np.nan, np.nan
    if x.size == 1:
        return float(x[0]), float(x[0])
    m = max(1, int(np.floor(float(np.clip(mass, 1e-6, 0.999999)) * x.size)))
    j = int(np.argmin(x[m:] - x[:-m]))
    return float(x[j]), float(x[j + m])


def estimate_mode_1d(samples, bounds=None, bins=80, smooth_sigma=1.25):
    x = np.asarray(samples, float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return np.nan
    lo, hi = np.nanpercentile(x, [0.5, 99.5]) if bounds is None else map(float, bounds)
    if not (np.isfinite(lo) and np.isfinite(hi)) or hi <= lo:
        return float(np.nanmedian(x))
    hist, edges = np.histogram(x, bins=int(bins), range=(lo, hi), density=True)
    if smooth_sigma and smooth_sigma > 0:
        hist = gaussian_filter1d(hist.astype(float), float(smooth_sigma), mode="nearest")
    return float(0.5 * (edges[:-1] + edges[1:])[int(np.argmax(hist))])


def classify_boundary_pileup(samples, bounds, frac=0.15, edge_frac=0.05):
    """(low, high): True if more than frac of the samples sit within edge_frac of that bound."""
    x = np.asarray(samples, float)
    x = x[np.isfinite(x)]
    lo, hi = map(float, bounds)
    if x.size == 0 or hi <= lo:
        return False, False
    edge = edge_frac * (hi - lo)
    return bool(np.mean(x <= lo + edge) >= frac), bool(np.mean(x >= hi - edge) >= frac)


def prior_width_ratio(samples, bounds):
    """Width of the central 68% interval divided by that of a flat prior on bounds.

    Near 1 means the data did not constrain the parameter.
    """
    lo, hi = map(float, bounds)
    p16, p84 = np.percentile(samples, [16, 84])
    return float((p84 - p16) / (0.68 * (hi - lo)))


def _edge_level(ratio, threshold, threshold_68):
    """95 if the edge is ruled out at 95% (ratio <= threshold), 68 if at 68% only, else 0."""
    return 95 if ratio <= threshold else 68 if ratio <= threshold_68 else 0


def _dip_between_peaks(raw, threshold):
    """Bin of the deepest dip between two maxima above threshold x peak that falls below
    half the lower of the two (on the raw histogram smoothed by 1.5 bins), or None."""
    s = gaussian_filter1d(raw, 1.5, mode="nearest")
    pk = s.max()
    mx = [i for i in range(1, len(s) - 1) if s[i] >= s[i - 1] and s[i] >= s[i + 1] and s[i] >= threshold * pk]
    best = None
    for a in range(len(mx)):
        for b in range(a + 1, len(mx)):
            i, j = mx[a], mx[b]
            k = i + int(np.argmin(s[i:j + 1]))
            if s[k] < 0.5 * min(s[i], s[j]) and (best is None or s[k] < s[best]):
                best = k
    return best


def _walk(dens, start, level, step):
    """Bins (i, j) reached from ``start`` in direction ``step`` (both ways if 0) while dens >= level."""
    i = j = start
    if step <= 0:
        while i > 0 and dens[i - 1] >= level:
            i -= 1
    if step >= 0:
        while j < len(dens) - 1 and dens[j + 1] >= level:
            j += 1
    return i, j


HINT_LEVEL = 68
_LABEL = {"measurement": "measurement", "upper_limit": "upper limit", "lower_limit": "lower limit",
          "unconstrained": "unconstrained"}
_HINT_LABEL = {"measurement": "measurement hint", "upper_limit": "upper-limit hint",
               "lower_limit": "lower-limit hint"}


def constraint_label(kind, level):
    """How a class is reported (decided 12 Dec 2026): a 95% class by its name ("upper
    limit"); a 68% class as a hint ("upper-limit hint (68%)"), not as a constraint.

    A 68% class rests on a prior edge ruled out with dchi2 of only 1 to 4, so the
    prior decides much of it and whether it is right depends on the true
    population of the parameter (for log D: 68% limits right in 38-91% of cases for
    simulated bubble-size populations, 95% limits in 87-98%).
    Report sizes at 95%; give 68% classes as hints; never count them as measurements.
    """
    if level == HINT_LEVEL and kind in _HINT_LABEL:
        return f"{_HINT_LABEL[kind]} ({HINT_LEVEL}%)"
    return _LABEL.get(kind, kind)


def classify_constraint(samples, bounds, threshold=np.exp(-2.0), threshold_68=np.exp(-0.5), width_cut=1.0,
                        tail_cut=0.16, edge_zone=0.25, edge_width=0.05, bins=80, smooth_sigma=1.0,
                        max_mass_outside=None):
    """Decide what a posterior on a parameter with a flat prior on [lo, hi] supports.

    With a flat prior the posterior density is proportional to the likelihood
    marginalised over the other parameters. The density at each prior edge
    divided by the peak, r = p_edge / p_peak, is therefore a likelihood ratio,
    r = exp(-dchi2 / 2), that does not depend on where the edge was put as long
    as the likelihood has flattened there. Each edge is judged on its own:

        r <= threshold     (exp(-2), dchi2 >= 4)    ruled out at 95%
        r <= threshold_68  (exp(-1/2), dchi2 >= 1)  ruled out at 68% only
        otherwise                                   allowed

    kind and level (rule adopted 11 Dec 2026)
        both edges ruled out at 95%                   "measurement", 95
        both ruled out, one or both at 68% only, and
            a 68% interval narrower than width_cut    "measurement", 68
        both ruled out, one at 95% and one at 68%
            only, 68% interval of width_cut or more   a 95% limit from the edge ruled out at 95%
        both ruled out at 68% only, that broad        "unconstrained"
        only the upper edge ruled out                 "upper_limit" at that edge's level
        only the lower edge ruled out                 "lower_limit" at that edge's level
        neither edge ruled out                        "unconstrained"

    Reporting (decided 12 Dec 2026): only the 95% classes are constraints. A
    class at level 68 is a hint (``hint`` True; ``label`` e.g. "upper-limit hint
    (68%)"); see ``constraint_label``. The kind and level are returned unchanged.

    Flags (``flags``; they describe the shape and never change the kind):
        tail        more than ``tail_cut`` of the samples (``tail_frac``) lie
                    outside the main region: the contiguous range around the
                    peak in which the smoothed density stays at or above
                    threshold x peak; for a limit, the range reached from the
                    open edge while the density stays at or above threshold x
                    the open-edge density.
        two_peaks   two maxima above threshold x peak separated by a dip below
                    half the lower one. ``peaks`` holds the median, 16th and
                    84th percentile and weight of the samples on each side.
        near_edge   a measurement whose 16th or 84th percentile lies within
                    ``edge_zone`` of a prior edge.
        broad       a 95% measurement with a 68% interval wider than width_cut.
        open_slope  a limit whose density in the outer ``edge_width`` of the
                    open side differs by more than 25% from the band of the
                    same width three widths further in (``plateau_flat`` is
                    False): the limit still depends on the prior edge. As in the
                    rule of 11 Dec, this is tested only when exactly one edge
                    has r > threshold.

    ``lower_limit`` / ``upper_limit`` are the likelihood-ratio limits: walking in
    from the open edge, where the smoothed density falls to threshold x the
    open-edge density (NaN if it never does). They do not depend on the prior
    range but have no fixed credibility; ``quote_constraint`` gives the
    posterior quantile that is quoted.

    ``max_mass_outside`` (default None) restores the veto of the earlier rule:
    a measurement or limit whose ``tail_frac`` exceeds it is "unconstrained".

    Edge densities come from the raw histogram, by one rule for every
    posterior: a straight line through the log density of the outer three bins,
    evaluated at the edge itself, and never above the highest of those three
    bins. An empty outermost bin gives zero. For posteriors that fall towards
    the edge with a width of 0.15 dex or more (Gaussian sigma, 80 bins on a
    range of 3.5 dex) the estimate is within 10% of the true density ratio; for
    a peak of width 0.08 dex pressed against the edge it is high by a factor of
    1.5, because the smoothed peak is lower than the true one. The error is
    always towards "allowed", that is towards quoting a limit.
    """
    lo, hi = map(float, bounds)
    x = np.asarray(samples, float)
    x = x[np.isfinite(x)]
    raw, edges = np.histogram(x, bins=int(bins), range=(lo, hi), density=True)
    raw = raw.astype(float)
    dens = gaussian_filter1d(raw, float(smooth_sigma), mode="nearest")
    centres = 0.5 * (edges[:-1] + edges[1:])
    n_edge = max(1, int(round(edge_width * bins)))
    peak = float(dens.max())
    i_peak = int(np.argmax(dens))

    def edge_density(from_high):
        a = raw[-3:][::-1] if from_high else raw[:3]           # a[0] is the outermost bin
        ok = a > 0
        if a[0] <= 0 or ok.sum() < 2:
            return float(a[0])
        d = np.arange(a.size) + 0.5                            # bin centres, in bin widths from the edge
        slope, at_edge = np.polyfit(d[ok], np.log(a[ok]), 1)
        return float(min(np.exp(at_edge), a.max()))

    def crossing(level, from_high):
        """Walking inward from one edge, the point where the density first drops below level."""
        idx = list(range(len(dens) - 1, -1, -1) if from_high else range(len(dens)))
        for k, i in enumerate(idx):
            if dens[i] < level:
                if k == 0:
                    return float(centres[i])
                j = idx[k - 1]                       # previous bin, still above the level
                w = (dens[j] - level) / (dens[j] - dens[i])
                return float(centres[j] + w * (centres[i] - centres[j]))
        return float("nan")

    def flat(from_high):
        a = raw[-n_edge:] if from_high else raw[:n_edge]
        b = raw[-4 * n_edge:-3 * n_edge] if from_high else raw[3 * n_edge:4 * n_edge]
        return bool(abs(a.mean() - b.mean()) <= 0.25 * max(a.mean(), b.mean()))

    d_lo, d_hi = edge_density(False), edge_density(True)
    r_lo, r_hi = d_lo / peak, d_hi / peak
    open_lo, open_hi = r_lo > threshold, r_hi > threshold          # allowed at 95%
    lev_lo, lev_hi = _edge_level(r_lo, threshold, threshold_68), _edge_level(r_hi, threshold, threshold_68)
    p16, p50, p84 = (float(v) for v in np.percentile(x, [16, 50, 84]))
    width = p84 - p16

    if lev_lo and lev_hi:
        if min(lev_lo, lev_hi) == 95:
            kind, level = "measurement", 95
        elif width < width_cut:
            kind, level = "measurement", 68
        elif max(lev_lo, lev_hi) == 95:                    # broad: keep the edge ruled out at 95%
            kind, level = ("upper_limit", 95) if lev_hi == 95 else ("lower_limit", 95)
        else:
            kind, level = "unconstrained", None
    elif lev_hi:
        kind, level = "upper_limit", lev_hi
    elif lev_lo:
        kind, level = "lower_limit", lev_lo
    else:
        kind, level = "unconstrained", None

    out = dict(kind=kind, level=level, open_low=bool(open_lo), open_high=bool(open_hi),
               ratio_low=r_lo, ratio_high=r_hi, level_low=lev_lo, level_high=lev_hi, width68=width,
               lower_limit=float("nan"), upper_limit=float("nan"), plateau_flat=True,
               tail_frac=float("nan"), mass_outside=float("nan"), peaks=[], flags=[])
    if open_hi and not open_lo:
        out["lower_limit"] = crossing(threshold * d_hi, from_high=True)
        out["plateau_flat"] = flat(True)
    elif open_lo and not open_hi:
        out["upper_limit"] = crossing(threshold * d_lo, from_high=False)
        out["plateau_flat"] = flat(False)

    if kind != "unconstrained":
        if kind == "measurement":
            i, j = _walk(dens, i_peak, threshold * peak, 0)
        elif kind == "upper_limit":                         # open at the lower edge
            i, j = _walk(dens, 0, threshold * max(r_lo, 1e-12) * peak, +1)
        else:
            i, j = _walk(dens, len(dens) - 1, threshold * max(r_hi, 1e-12) * peak, -1)
        out["tail_frac"] = out["mass_outside"] = float(np.mean((x < edges[i]) | (x > edges[j + 1])))
        if out["tail_frac"] > tail_cut:
            out["flags"].append("tail")
    k = _dip_between_peaks(raw, threshold)
    if k is not None:
        out["flags"].append("two_peaks")
        for part in (x[x < edges[k]], x[x >= edges[k]]):
            q = np.percentile(part, [16, 50, 84])
            out["peaks"].append(dict(logD=float(q[1]), lo68=float(q[0]), hi68=float(q[2]),
                                     weight=float(len(part) / len(x))))
    if kind == "measurement":
        if p16 < lo + edge_zone or p84 > hi - edge_zone:
            out["flags"].append("near_edge")
        if level == 95 and width > width_cut:
            out["flags"].append("broad")
    if kind in ("upper_limit", "lower_limit") and not out["plateau_flat"]:
        out["flags"].append("open_slope")
    if max_mass_outside is not None and kind != "unconstrained" and out["tail_frac"] > max_mass_outside:
        out["kind"], out["level"] = "unconstrained", None
    out["hint"] = out["level"] == HINT_LEVEL
    out["label"] = constraint_label(out["kind"], out["level"])
    return out


def marginal_density(samples, bounds, bins=80):
    """(bin centres, density) of the samples on [lo, hi], normalised to unit area.
    For a parameter with a flat prior this is its marginal likelihood up to a constant."""
    lo, hi = map(float, bounds)
    x = np.asarray(samples, float)
    dens, edges = np.histogram(x[np.isfinite(x)], bins=int(bins), range=(lo, hi), density=True)
    return 0.5 * (edges[:-1] + edges[1:]), dens.astype(float)


def quote_constraint(samples, bounds, constraint, level=None):
    """The numbers to quote for a posterior, given its kind (``classify_constraint``).

    All of them are posterior quantiles under the flat prior on [lo, hi], so
    each has a stated credibility:

    measurement    median, the central 68% interval (16th to 84th percentile)
                   and the central 95% interval; with the flag two_peaks,
                   ``peaks`` gives each peak (median, 68% interval, weight).
    lower_limit    the value above which the limit's credibility of the
                   posterior lies: the 5th percentile for a 95% limit, the
                   32nd for a 68% limit.
    upper_limit    the 95th or 68th percentile.
    unconstrained  nothing.

    The credibility is the level of the edge that was ruled out
    (``constraint["level"]``); pass ``level`` (e.g. 0.95) to force one.
    ``hint`` is True and ``label`` says "... hint (68%)" for a 68% class: report
    it as a hint, not as a constraint (``constraint_label``).

    A limit defined this way depends on the prior range, weakly when the
    posterior is flat up to a sharp cut: it is the statement "with a prior flat
    in log D between lo and hi, the probability that D is beyond this value is
    the credibility". The prior range is returned with it and must be quoted
    with it. The likelihood-ratio limit of ``classify_constraint`` is returned
    beside it when it exists: it does not depend on the prior range but has no
    fixed credibility.
    """
    lo, hi = map(float, bounds)
    x = np.asarray(samples, float)
    x = x[np.isfinite(x)]
    kind = constraint["kind"]
    cred = float(level) if level is not None else (constraint.get("level") or 95) / 100.0
    tail = 100.0 * (1.0 - cred)
    p025, p16, p50, p84, p975, p_lo, p_hi = (float(v) for v in
                                             np.percentile(x, [2.5, 16, 50, 84, 97.5, tail, 100.0 - tail]))
    out = dict(kind=kind, level=constraint.get("level"), hint=constraint.get("level") == HINT_LEVEL,
               label=constraint_label(kind, constraint.get("level")), flags=list(constraint.get("flags", [])),
               prior="flat in log10(D_bub / cMpc)", prior_logD=[lo, hi])
    if kind == "measurement":
        out.update(logD=p50, err_minus=p50 - p16, err_plus=p84 - p50,
                   interval_68=[p16, p84], interval_95=[p025, p975],
                   D_cMpc=10.0 ** p50, D_cMpc_interval_68=[10.0 ** p16, 10.0 ** p84])
        if constraint.get("peaks"):
            out["peaks"] = [dict(q) for q in constraint["peaks"]]
    elif kind == "lower_limit":
        out.update(logD_lower=p_lo, D_lower_cMpc=10.0 ** p_lo, credibility=cred,
                   logD_lower_likelihood_ratio=float(constraint["lower_limit"]),
                   plateau_flat=bool(constraint["plateau_flat"]))
    elif kind == "upper_limit":
        out.update(logD_upper=p_hi, D_upper_cMpc=10.0 ** p_hi, credibility=cred,
                   logD_upper_likelihood_ratio=float(constraint["upper_limit"]),
                   plateau_flat=bool(constraint["plateau_flat"]))
    return out
