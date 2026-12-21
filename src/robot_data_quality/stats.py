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
