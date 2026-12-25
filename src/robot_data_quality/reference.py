"""Rank frames against a pool of comparison frames at the same task stage."""

from typing import NamedTuple

import numpy as np

from robot_data_quality.placing import midrank_percentile


class Ranked(NamedTuple):
    percentile: float  # mean over the ranked frames, nan if none
    pool_size: float  # median pool size of the ranked frames, nan if none
    unranked: int  # frames whose pool was smaller than min_size


class StagePool:
    """Comparison frames with a value (e.g. speed), a stage bin and an episode each."""

    def __init__(self, values, bins, episodes, min_size: int):
        values, bins, episodes = np.asarray(values, dtype=float), np.asarray(bins), np.asarray(episodes)
        self._bins = {b: (values[bins == b], episodes[bins == b]) for b in np.unique(bins)}
        self._min_size = min_size

    def rank(self, values, bins, leave_out=None) -> Ranked:
        """Mean mid-rank percentile of `values`, each among the pool frames of
        its own bin. `leave_out` removes one episode from the pool."""
        percentiles, sizes = [], []
        for value, b in zip(values, bins):
            pool, episodes = self._bins.get(b, (np.array([]), np.array([])))
            if leave_out is not None:
                pool = pool[episodes != leave_out]
            if len(pool) >= self._min_size:
                percentiles.append(midrank_percentile(value, pool))
                sizes.append(len(pool))
        if not percentiles:
            return Ranked(np.nan, np.nan, len(values))
        return Ranked(float(np.mean(percentiles)), float(np.median(sizes)), len(values) - len(percentiles))


def flip_reading(low: float, high: float) -> str:
    """Step 13 against steps 7/8: what makes the answer flip? Fixed before
    running, from the interval against all policy frames at the same stage."""
    if high < 0.5:
        return "leaving frames out flips the answer"
    if low > 0.5:
        return "the stage matching flips the answer, not the frames left out"
    return "leaving frames out explains part of it, the stage matching the rest"
