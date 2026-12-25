"""Bootstrap intervals with the rollout as the unit of analysis."""

import numpy as np


def bootstrap_ci(per_rollout, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% interval for the mean, resampling rollouts (one value each) with replacement.

    A fresh generator per call keeps each result independent of call order.
    """
    per_rollout = np.asarray(per_rollout, dtype=float)
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(per_rollout), size=(n_boot, len(per_rollout)))
    low, high = np.percentile(per_rollout[picks].mean(axis=1), [2.5, 97.5])
    return low, high


def finding_after_change(mean: float, low: float, high: float, side: str, min_shift: float = 0.08) -> str:
    """How a percentile finding fares when the comparison group is changed
    (step 17, fixed before running). side = "below" or "above" 0.5, as
    published. "stands", "weaker" (closer than min_shift to 0.5), "depends on
    the rule" (the interval contains 0.5) or "reversed"."""
    if side not in ("below", "above"):
        raise ValueError(side)
    if low <= 0.5 <= high:
        return "depends on the rule"
    if (side == "below") != (high < 0.5):
        return "reversed"
    return "stands" if abs(mean - 0.5) >= min_shift else "weaker"


def rate_ci(events, exposure, n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """(rate, low, high): pooled events per unit of exposure and its 95%
    interval, resampling rollouts (one value of each per rollout), as for the
    takeover rates in analysis/14."""
    events, exposure = np.asarray(events, dtype=float), np.asarray(exposure, dtype=float)
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(n_boot):
        i = rng.integers(0, len(events), len(events))
        boot.append(events[i].sum() / exposure[i].sum() if exposure[i].sum() else np.nan)
    low, high = np.nanpercentile(boot, [2.5, 97.5])
    return events.sum() / exposure.sum(), low, high


def stage_matched_shares(
    flags,
    stage_bins,
    labels,
    rollout_ids,
    n_bins: int,
    min_ordinary: int = 50,
    n_boot: int = 2000,
    seed: int = 0,
) -> tuple[float, float, np.ndarray]:
    """Share of pre_takeover frames with a flag vs ordinary frames at the same stages.

    Ordinary frames are reweighted to the pre_takeover stage mix: their share
    is computed per stage bin and averaged with the pre_takeover frames' bin
    proportions as weights. Bins with fewer than `min_ordinary` ordinary
    frames are dropped (for both groups). Returns (pre_share, ordinary_share,
    bootstrap differences pre - ordinary), resampling rollouts. A resample with
    no pre_takeover (or matching ordinary) frames gives NaN; this only happens
    with very few rollouts.
    """
    flags = np.asarray(flags, dtype=float)
    stage_bins = np.asarray(stage_bins)
    labels = np.asarray(labels)
    rollout_ids = np.asarray(rollout_ids)

    is_ordinary = labels == "ordinary"
    ordinary_count = np.bincount(stage_bins[is_ordinary], minlength=n_bins)
    keep = ordinary_count[stage_bins] >= min_ordinary
    flags, stage_bins, labels, rollout_ids = (
        flags[keep], stage_bins[keep], labels[keep], rollout_ids[keep]
    )
    rollouts = np.sort(np.unique(rollout_ids))
    shape = (len(rollouts), n_bins)

    def counts(label: str) -> tuple[np.ndarray, np.ndarray]:
        sel = labels == label
        r = np.searchsorted(rollouts, rollout_ids[sel])
        n, hit = np.zeros(shape), np.zeros(shape)
        np.add.at(n, (r, stage_bins[sel]), 1)
        np.add.at(hit, (r, stage_bins[sel]), flags[sel])
        return n, hit

    pre_n, pre_hit = counts("pre_takeover")
    ord_n, ord_hit = counts("ordinary")

    def shares(weights: np.ndarray) -> tuple[float, float]:
        pn, ph = weights @ pre_n, weights @ pre_hit
        on, oh = weights @ ord_n, weights @ ord_hit
        if pn.sum() == 0:  # a resample without pre_takeover frames (tiny data only)
            return np.nan, np.nan
        pre_share = ph.sum() / pn.sum()
        mix = pn / pn.sum()
        with np.errstate(invalid="ignore", divide="ignore"):
            ord_bin = np.where(on > 0, oh / on, np.nan)
        used = (mix > 0) & ~np.isnan(ord_bin)
        if not used.any():  # no ordinary frames at the pre_takeover stages (tiny data only)
            return pre_share, np.nan
        ord_share = np.sum(mix[used] * ord_bin[used]) / mix[used].sum()
        return pre_share, ord_share

    pre_share, ord_share = shares(np.ones(len(rollouts)))
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        w = np.bincount(rng.integers(0, len(rollouts), len(rollouts)), minlength=len(rollouts))
        p, o = shares(w.astype(float))
        diffs.append(p - o)
    return pre_share, ord_share, np.array(diffs)


def wilson_interval(successes: int, trials: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a success rate (successes out of trials).

    Unlike p +- z*sqrt(p(1-p)/n) it stays inside 0-1 and behaves well for small n.
    """
    p = successes / trials
    denom = 1 + z**2 / trials
    centre = (p + z**2 / (2 * trials)) / denom
    half = z * np.sqrt(p * (1 - p) / trials + z**2 / (4 * trials**2)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)  # clip float rounding at k = 0 or n
