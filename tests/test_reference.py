import numpy as np

from robot_data_quality.reference import StagePool, flip_reading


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
