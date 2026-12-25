import numpy as np

from robot_data_quality.placing import midrank_percentile
from robot_data_quality.reference import (StagePool, coverage_reading, equal_weight_reading, flip_reading,
                                          least_covered, thinness_reading, weighted_midrank_percentile)


def test_stage_pool_ranks_within_the_bin_and_can_leave_an_episode_out():
    pool = StagePool(values=[1, 2, 3, 4, 100, 200], bins=[0, 0, 0, 0, 1, 1], episodes=[7, 7, 8, 8, 7, 8], min_size=2)
    out = pool.rank([2.5, 150], [0, 1])
    assert out.percentile == 0.5 and out.pool_size == 3 and out.unranked == 0
    out = pool.rank([2.5, 150], [0, 1], leave_out=7)  # bin 1 keeps one frame: too few
    assert out.percentile == 0.0 and out.pool_size == 2 and out.unranked == 1
    out = pool.rank([1.0], [5])  # no such bin
    assert np.isnan(out.percentile) and out.unranked == 1


def test_flip_reading():
    assert flip_reading(0.40, 0.49).startswith("leaving frames out flips")
    assert flip_reading(0.45, 0.55).startswith("leaving frames out explains part")
    assert flip_reading(0.51, 0.60).startswith("the stage matching flips")


def test_weighted_midrank_percentile():
    rng = np.random.default_rng(1)
    reference = rng.integers(0, 10, 200).astype(float)  # many ties
    for value in (-1.0, 0.0, 4.0, 4.5, 9.0, 20.0):  # equal weights give the old value
        assert np.isclose(weighted_midrank_percentile(value, reference, np.full(200, 0.3)),
                          midrank_percentile(value, reference))
    assert np.isclose(weighted_midrank_percentile(2, [1, 2, 3], [2, 1, 1]), (2 + 0.5) / 4)


def test_stage_pool_with_equal_episodes():
    # Episode 1 is slow and has 8 frames, episode 2 is fast and has 2.
    pool = StagePool([1.0] * 8 + [9.0] * 2, [0] * 10, [1] * 8 + [2] * 2, min_size=2)
    assert pool.rank([5.0], [0]).percentile == 0.8
    out = pool.rank([5.0], [0], equal_episodes=True)
    assert np.isclose(out.percentile, 0.5) and out.pool_size == 10 and out.attempts == 2
    # One frame per episode: both ways agree.
    even = StagePool([1, 2, 3, 4], [0] * 4, [1, 2, 3, 4], min_size=2)
    assert np.isclose(even.rank([2.5], [0]).percentile, even.rank([2.5], [0], equal_episodes=True).percentile)


def test_equal_weight_reading():
    assert equal_weight_reading(0.30, 0.49).startswith("counting frames")
    assert equal_weight_reading(0.45, 0.55).startswith("no clear difference")
    assert equal_weight_reading(0.51, 0.60).startswith("matching by stage")


def test_coverage_reading_in_its_fixed_order():
    assert coverage_reading((0.51, 0.57), (0.43, 0.49)) == "no difference that matters"  # band comes first
    assert coverage_reading((0.60, 0.70), (0.55, 0.65)) == "mixed"  # further, but more demos nearby
    assert coverage_reading((0.30, 0.40), (0.35, 0.45)) == "mixed"  # closer, but fewer demos nearby
    assert coverage_reading((0.60, 0.70), (0.45, 0.55)) == "less covered"
    assert coverage_reading((0.45, 0.55), (0.30, 0.40)) == "less covered"
    assert coverage_reading((0.30, 0.40), (0.45, 0.55)) == "better covered"
    assert coverage_reading((0.45, 0.55), (0.60, 0.70)) == "better covered"
    assert coverage_reading((0.45, 0.60), (0.45, 0.55)) == "inconclusive"


def test_least_covered_and_thinness_reading():
    assert least_covered({"a": 1, "b": 3}, {"a": 0.4, "b": 0.3}) == (["a"], ["a"])
    assert least_covered({"a": 1, "b": 1}, {"a": 0.3, "b": 0.4}) == (["a", "b"], ["b"])
    assert thinness_reading(1.0, 2.0) == "the policy goes where the demos do not"
    assert thinness_reading(1.0, 1.9) == "the demos themselves are spread out there"
    assert thinness_reading(0.0, 0.0) == "the demos themselves are spread out there"
