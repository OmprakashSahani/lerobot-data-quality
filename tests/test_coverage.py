import numpy as np
import pytest

from robot_data_quality.coverage import DemoIndex


def _three_lines():
    """Three straight 2-D demos along x, at heights y = 0, 1 and 3."""
    xs = np.arange(5.0)
    states = np.concatenate([np.column_stack([xs, np.full(5, y)]) for y in (0.0, 1.0, 3.0)])
    episodes = np.repeat([0, 1, 2], 5)
    frames = np.tile(np.arange(0, 25, 5), 3)  # subsampled frame indices 0, 5, ..., 20
    return states, episodes, frames


def test_standardise():
    states, episodes, frames = _three_lines()
    index = DemoIndex(states, episodes, frames)
    np.testing.assert_allclose(index.z.mean(axis=0), 0, atol=1e-12)
    np.testing.assert_allclose(index.z.std(axis=0), 1)


def test_constant_dimension_is_safe():
    states = np.array([[0.0, 7.0], [1.0, 7.0], [2.0, 7.0]])
    index = DemoIndex(states, [0, 1, 1], [0, 0, 1])
    assert np.all(np.isfinite(index.z))


def test_nearest():
    states, episodes, frames = _three_lines()
    index = DemoIndex(states, episodes, frames)
    distance, row = index.nearest(states[[7, 13]])
    np.testing.assert_allclose(distance, 0)
    assert row.tolist() == [7, 13]

    # Half-way between y=1 and y=3 at x=2: nearest is one of rows 7 or 12.
    distance, row = index.nearest([[2.0, 2.0]])
    assert row[0] in (7, 12)
    np.testing.assert_allclose(distance, 1.0 / states[:, 1].std())


def test_leave_one_episode_out_ignores_own_episode():
    states, episodes, frames = _three_lines()
    loo = DemoIndex(states, episodes, frames).leave_one_episode_out()
    y_std = states[:, 1].std()
    # Own-episode neighbours are 1 step away in x; other episodes are 1 or 2 away in y.
    np.testing.assert_allclose(loo[episodes == 0], 1.0 / y_std)
    np.testing.assert_allclose(loo[episodes == 1], 1.0 / y_std)
    np.testing.assert_allclose(loo[episodes == 2], 2.0 / y_std)


def test_leave_one_episode_out_needs_two_demos():
    with pytest.raises(ValueError):
        DemoIndex([[0.0], [1.0]], [0, 0], [0, 1]).leave_one_episode_out()


def test_support_counts_demos_not_frames():
    lingering = np.column_stack([np.zeros(10), np.linspace(0, 0.09, 10)])  # demo 0: 10 frames
    states = np.vstack([lingering, [[0.05, 0.0]], np.full((5, 2), 10.0)])
    episodes = np.array([0] * 10 + [1] + [2] * 5)
    index = DemoIndex(states, episodes, np.arange(len(states)))
    support = index.support([[0.0, 0.0], [10.0, 10.0], [5.0, -10.0]], radius=0.5)
    assert support.tolist() == [2, 1, 0]


def test_task_progress():
    states, episodes, frames = _three_lines()
    index = DemoIndex(states, episodes, frames)
    progress = index.task_progress([[0.0, 0.0], [2.1, 1.0], [4.0, 3.0]])
    np.testing.assert_allclose(progress, [0.0, 0.5, 1.0])
