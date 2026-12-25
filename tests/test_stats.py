import numpy as np
import pytest

from robot_data_quality.stats import bootstrap_ci, stage_matched_shares, wilson_interval


def test_bootstrap_ci_brackets_the_mean_and_is_reproducible():
    values = np.linspace(0.3, 0.7, 50)
    low, high = bootstrap_ci(values, n_boot=500, seed=1)
    assert low < values.mean() < high
    assert (low, high) == bootstrap_ci(values, n_boot=500, seed=1)


def test_bootstrap_ci_constant_values():
    assert bootstrap_ci([0.5] * 10, n_boot=100) == (0.5, 0.5)


def test_stage_matched_shares_reweights_ordinary_to_pre_stage_mix():
    # Bin 0: ordinary flag share 0.1; bin 1: ordinary flag share 0.5 (60 frames each).
    # pre_takeover: 3 frames in bin 0 (1 flagged), 1 frame in bin 1 (flagged).
    flags = [1] * 6 + [0] * 54 + [1] * 30 + [0] * 30 + [1, 0, 0, 1]
    bins = [0] * 60 + [1] * 60 + [0, 0, 0, 1]
    labels = ["ordinary"] * 120 + ["pre_takeover"] * 4
    rollouts = [0] * 60 + [1] * 60 + [2, 2, 3, 3]
    pre, ordinary, diffs = stage_matched_shares(flags, bins, labels, rollouts, n_bins=2,
                                                n_boot=200)
    assert pre == pytest.approx(2 / 4)
    assert ordinary == pytest.approx(0.75 * 0.1 + 0.25 * 0.5)  # pre mix: 3/4 bin 0, 1/4 bin 1
    assert len(diffs) == 200


def test_stage_matched_shares_drops_thin_bins():
    # Bin 1 has only 10 ordinary frames: its pre_takeover frame is dropped too.
    flags = [0] * 60 + [1] * 10 + [0, 1]
    bins = [0] * 60 + [1] * 10 + [0, 1]
    labels = ["ordinary"] * 70 + ["pre_takeover"] * 2
    rollouts = [0] * 70 + [1, 1]
    pre, ordinary, _ = stage_matched_shares(flags, bins, labels, rollouts, n_bins=2, n_boot=10)
    assert pre == 0.0
    assert ordinary == 0.0


def test_wilson_interval():
    low, high = wilson_interval(5, 10)
    assert np.isclose(low, 0.2366, atol=1e-4) and np.isclose(high, 0.7634, atol=1e-4)
    assert wilson_interval(0, 40)[0] == 0.0
    assert np.isclose(wilson_interval(40, 40)[1], 1.0)


def test_rate_ci():
    from robot_data_quality.stats import rate_ci

    # Every rollout has the same rate: no spread at all.
    assert rate_ci([1, 2, 3], [2, 4, 6]) == (0.5, 0.5, 0.5)
    # Pooled rate, not the mean of the per-rollout rates; the interval contains it.
    rate, low, high = rate_ci([0, 1, 4, 0, 1], [1, 1, 2, 5, 1])
    assert rate == 0.6
    assert 0 <= low < rate < high


def test_finding_after_change():
    from robot_data_quality.stats import finding_after_change as reading

    assert reading(0.40, 0.35, 0.45, "below") == "stands"
    assert reading(0.60, 0.55, 0.65, "above") == "stands"
    assert reading(0.45, 0.41, 0.49, "below") == "weaker"
    assert reading(0.40, 0.29, 0.51, "below") == "depends on the rule"
    assert reading(0.60, 0.55, 0.65, "below") == "reversed"
    with pytest.raises(ValueError):
        reading(0.4, 0.3, 0.45, "left")
