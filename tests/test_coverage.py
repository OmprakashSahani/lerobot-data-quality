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


def test_task_progress_n_demos_1_unchanged():
    states, episodes, frames = _three_lines()
    index = DemoIndex(states, episodes, frames)
    queries = [[0.0, 0.0], [2.1, 1.0], [4.0, 3.0], [1.4, 2.2]]
    np.testing.assert_allclose(
        index.task_progress(queries, n_demos=1), index.task_progress(queries)
    )


def test_task_progress_uses_distinct_demos():
    # Demo 0 lingers near the query with many frames, late in its episode.
    # Demos 1 and 2 pass the query at their very start (progress 0).
    # Demo 3 is far away, so it is not among the 3 closest demos.
    xs = np.linspace(0, 1, 11)
    lingering = np.column_stack([np.zeros(11), np.linspace(-0.05, 0.05, 11)])
    states = np.vstack([
        np.column_stack([xs + 5, np.zeros(11)]),   # demo 0, frames 0..10: far ...
        lingering,                                  # ... then frames 11..21 near the query
        np.column_stack([xs * 10, np.full(11, 0.1)]),   # demo 1
        np.column_stack([xs * 5, np.full(11, -0.1)]),   # demo 2
        np.full((11, 2), 50.0),                         # demo 3
    ])
    episodes = np.repeat([0, 1, 2, 3], [22, 11, 11, 11])
    frames = np.concatenate([np.arange(22), np.tile(np.arange(11), 3)])
    index = DemoIndex(states, episodes, frames)

    # Nearest frames: demo 0 -> frame 16 of 21 (0.762), demo 1 -> frame 0 (0.0),
    # demo 2 -> frame 0 (0.0); median of the 3 closest demos is 0.0.
    assert index.task_progress([[0.0, 0.0]], n_demos=3)[0] == pytest.approx(0.0)
    # With 1 demo the single nearest frame (in lingering demo 0) decides.
    assert index.task_progress([[0.0, 0.0]], n_demos=1)[0] == pytest.approx(16 / 21)


def test_task_progress_too_many_demos():
    states, episodes, frames = _three_lines()
    with pytest.raises(ValueError):
        DemoIndex(states, episodes, frames).task_progress([[0.0, 0.0]], n_demos=4)
