import numpy as np
import pytest

from robot_data_quality.placing import (backward_speed, comparison_group, fit_grid, grid_position,
                                        leave_one_out_median, leave_one_out_slots, midrank_percentile, progress,
                                        slot_row_column, window_measures)

ORIGIN, U, V = np.array([0.3, -0.2, 0.05]), np.array([0.0, 0.02, 0.0]), np.array([0.03, 0.0, 0.001])


def _grid_points(position, noise, seed=0):
    rows, cols = slot_row_column(position)
    points = ORIGIN + cols[:, None] * U + rows[:, None] * V
    return points + np.random.default_rng(seed).normal(0, noise, points.shape), rows, cols


def test_slot_row_column():
    rows, cols = slot_row_column([0, 14, 15, 31])
    assert rows.tolist() == [0, 0, 1, 2]
    assert cols.tolist() == [0, 14, 0, 1]


def test_fit_grid_recovers_a_noisy_grid():
    points, rows, cols = _grid_points(np.arange(40), noise=0.001)
    params = fit_grid(points, rows, cols)
    np.testing.assert_allclose(params, [ORIGIN, U, V], atol=0.002)
    np.testing.assert_allclose(grid_position(params, [2], [5]), [ORIGIN + 5 * U + 2 * V], atol=0.002)


def test_leave_one_out_leaves_out_the_right_item():
    points, rows, cols = _grid_points(np.arange(40), noise=0.0)
    groups = np.zeros(40, dtype=int)
    moved = points.copy()
    moved[7] += [0.5, 0.5, 0.5]  # a wild release: must not affect its own slot
    slots = leave_one_out_slots(moved, rows, cols, groups)
    np.testing.assert_allclose(slots[7], points[7], atol=1e-9)
    assert np.abs(slots[8] - points[8]).max() > 1e-3  # others do see it


def test_leave_one_out_per_group_and_missing_points():
    a, rows_a, cols_a = _grid_points(np.arange(40), noise=0.0)
    b = a + [0.0, 0.0, 0.1]  # second round: tray 0.1 m higher
    points = np.vstack([a, b])
    rows, cols = np.concatenate([rows_a, rows_a]), np.concatenate([cols_a, cols_a])
    groups = np.repeat([0, 1], 40)
    points[45] = np.nan  # no release: still gets a slot
    slots = leave_one_out_slots(points, rows, cols, groups)
    np.testing.assert_allclose(slots[:40], a, atol=1e-9)
    np.testing.assert_allclose(slots[40:], b, atol=1e-9)


def test_backward_speed_uses_only_earlier_frames():
    xyz = np.zeros((10, 3))
    xyz[:, 0] = np.arange(10) * 0.01  # 0.01 m per frame
    speed = backward_speed(xyz, lag=2, fps=50)
    assert np.isnan(speed[:2]).all()
    np.testing.assert_allclose(speed[2:], 0.5)
    changed = xyz.copy()
    changed[6:] = 99.0
    np.testing.assert_array_equal(backward_speed(changed, 2, 50)[:6], speed[:6])


def test_measures_ignore_frames_at_and_after_the_onset():
    rng = np.random.default_rng(1)
    xyz = rng.normal(size=(100, 3))
    slot = np.array([0.1, 0.2, -0.3])
    end, n, lag = 60, 25, 5
    before = window_measures(xyz, backward_speed(xyz, lag, 50), slot, end, n)
    changed = xyz.copy()
    changed[end:] = rng.normal(size=(100 - end, 3)) * 50
    after = window_measures(changed, backward_speed(changed, lag, 50), slot, end, n)
    np.testing.assert_array_equal(before, after)


def test_window_measures_values():
    xyz = np.zeros((10, 3))
    xyz[:, 0] = 3.0  # 3 m from the slot horizontally ...
    xyz[:, 1] = 4.0  # ... (3-4-5) ...
    xyz[:, 2] = 0.2  # ... and 0.2 m above it, not moving
    out = window_measures(xyz, np.zeros(10), np.zeros(3), end=8, n_frames=4)
    np.testing.assert_allclose(out, [5.0, 0.2, 0.0])
    with pytest.raises(ValueError):
        window_measures(xyz, np.zeros(10), np.zeros(3), end=3, n_frames=4)


def test_comparison_group():
    phase = [100, 100, 40, 100, 100]
    policy = [60, np.inf, np.inf, 30, 56]
    # Takeover of rollout 0 at frame 30, ahead 25 -> others need phase and policy beyond 55.
    assert comparison_group(0, 30, phase, policy, ahead=25).tolist() == [1, 4]
    # Rollout 4 at frame 31: others need beyond 56; rollout 4 itself is never in its own group.
    assert comparison_group(4, 31, phase, policy, ahead=25).tolist() == [0, 1]


def test_midrank_percentile():
    assert midrank_percentile(2.0, [1, 2, 3, 4]) == pytest.approx(0.375)
    assert midrank_percentile(9.0, [1, 2]) == 1.0


def test_leave_one_out_median():
    points = np.array([[0, 0, 0], [1, 10, 0], [2, 20, 0], [100, 30, 0], [np.nan] * 3])
    targets = leave_one_out_median(points)
    assert targets[3].tolist() == [1, 10, 0]  # its own outlier is left out
    assert targets[0].tolist() == [2, 20, 0]
    assert targets[4].tolist() == [1.5, 15, 0]  # no point of its own: median of all four


def test_progress():
    xyz = np.zeros((10, 3))
    xyz[:, 0] = np.arange(10)  # moves 1 m per frame along x
    assert progress(xyz, np.array([20.0, 0, 0]), end=8, n_frames=5) == pytest.approx(4)  # frames 3 and 7
    assert progress(xyz, np.array([-5.0, 0, 0]), end=8, n_frames=5) == pytest.approx(-4)
    with pytest.raises(ValueError):
        progress(xyz, np.zeros(3), end=3, n_frames=5)


def test_progress_ignores_frames_at_and_after_the_onset():
    xyz = np.random.default_rng(2).normal(size=(100, 3))
    changed = xyz.copy()
    changed[60:] = 99.0
    target = np.array([0.1, 0.2, 0.3])
    assert progress(xyz, target, 60, 50) == progress(changed, target, 60, 50)


def test_comparison_group_with_separate_policy_time():
    from robot_data_quality.placing import comparison_group

    phase = [100, 60, 100, 60, 45]
    policy = [100, np.inf, 60, 60, np.inf]
    group = lambda ahead, policy_ahead=None: comparison_group(0, 50, phase, policy, ahead, policy_ahead).tolist()
    assert group(25) == group(25, 25) == []
    assert group(0, 25) == [1]  # phase needed at t only
    assert group(25, 0) == [2]  # policy control needed at t only
    assert group(0) == group(0, 0) == [1, 2, 3]  # rollout 4's phase is already over at t
