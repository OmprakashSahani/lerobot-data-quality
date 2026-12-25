"""Rank frames against a pool of comparison frames at the same task stage."""

from typing import NamedTuple

import numpy as np

from robot_data_quality.placing import midrank_percentile


def weighted_midrank_percentile(value: float, reference, weights) -> float:
    """Mid-rank percentile where each reference value counts with its weight:
    (weight below + 0.5 * weight equal) / total weight. Equal weights give
    midrank_percentile()."""
    reference, weights = np.asarray(reference, dtype=float), np.asarray(weights, dtype=float)
    return float((weights[reference < value].sum() + 0.5 * weights[reference == value].sum()) / weights.sum())


class Ranked(NamedTuple):
    percentile: float  # mean over the ranked frames, nan if none
    pool_size: float  # median pool size of the ranked frames, nan if none
    unranked: int  # frames whose pool was smaller than min_size
    attempts: float  # median number of episodes in the pools, nan if none


class StagePool:
    """Comparison frames with a value (e.g. speed), a stage bin and an episode each."""

    def __init__(self, values, bins, episodes, min_size: int):
        values, bins, episodes = np.asarray(values, dtype=float), np.asarray(bins), np.asarray(episodes)
        self._bins = {b: (values[bins == b], episodes[bins == b]) for b in np.unique(bins)}
        self._min_size = min_size

    def rank(self, values, bins, leave_out=None, equal_episodes: bool = False) -> Ranked:
        """Mean mid-rank percentile of `values`, each among the pool frames of
        its own bin. `leave_out` removes one episode from the pool. With
        equal_episodes every episode in a bin has the same total weight: each
        of its frames weighs 1 / (its number of frames in that bin)."""
        percentiles, sizes, attempts = [], [], []
        for value, b in zip(values, bins):
            pool, episodes = self._bins.get(b, (np.array([]), np.array([])))
            if leave_out is not None:
                pool, episodes = pool[episodes != leave_out], episodes[episodes != leave_out]
            if len(pool) >= self._min_size:
                _, which, count = np.unique(episodes, return_inverse=True, return_counts=True)
                percentiles.append(weighted_midrank_percentile(value, pool, 1 / count[which]) if equal_episodes
                                   else midrank_percentile(value, pool))
                sizes.append(len(pool))
                attempts.append(len(count))
        if not percentiles:
            return Ranked(np.nan, np.nan, len(values), np.nan)
        return Ranked(float(np.mean(percentiles)), float(np.median(sizes)), len(values) - len(percentiles),
                      float(np.median(attempts)))


def flip_reading(low: float, high: float) -> str:
    """Step 13 against steps 7/8: what makes the answer flip? Fixed before
    running, from the interval against all policy frames at the same stage."""
    if high < 0.5:
        return "leaving frames out flips the answer"
    if low > 0.5:
        return "the stage matching flips the answer, not the frames left out"
    return "leaving frames out explains part of it, the stage matching the rest"


def equal_weight_reading(low: float, high: float) -> str:
    """Counting frames or matching by stage? Fixed before running, from the
    interval with every other attempt weighted equally."""
    if high < 0.5:
        return "counting frames is the main cause; slow attempts fill the comparison"
    if low > 0.5:
        return "matching by stage is the main cause"
    return "no clear difference at the same stage; the two causes cannot be fully separated"


def coverage_reading(distance: tuple[float, float], support: tuple[float, float],
                     band: tuple[float, float] = (0.42, 0.58)) -> str:
    """Step 18's reading of the two 95% intervals (low, high), fixed before
    running and applied in this order. Less covered = further from the demos
    (distance above 0.5) or fewer demos nearby (support below 0.5)."""
    def side(interval, less_covered_is_above: bool) -> int:
        """1 = entirely less covered, -1 = entirely better covered, 0 = contains 0.5."""
        above, below = interval[0] > 0.5, interval[1] < 0.5
        return (int(above) - int(below)) * (1 if less_covered_is_above else -1)

    if all(band[0] <= low and high <= band[1] for low, high in (distance, support)):
        return "no difference that matters"
    sides = {side(distance, True), side(support, False)}
    if sides == {1, -1}:
        return "mixed"
    if 1 in sides:
        return "less covered"
    if -1 in sides:
        return "better covered"
    return "inconclusive"


def least_covered(support: dict[str, float], distance: dict[str, float]) -> tuple[list[str], list[str]]:
    """(phases with the lowest median support, phases with the highest median
    distance); more than one name means a tie."""
    low, high = min(support.values()), max(distance.values())
    return [k for k, v in support.items() if v == low], [k for k, v in distance.items() if v == high]


def thinness_reading(policy_support: float, demo_support: float) -> str:
    """Why few demos are near the policy in a phase (step 18 f, fixed before
    running). demo_support = the same median for the demos themselves, each
    compared with the other demos."""
    if demo_support > policy_support and demo_support >= 2 * policy_support:
        return "the policy goes where the demos do not"
    return "the demos themselves are spread out there"
