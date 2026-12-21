import numpy as np
import pytest

from robot_data_quality.motion import joint_speed


def test_joint_speed_constant_velocity_two_episodes():
    fps = 10
    t = np.arange(6) / fps
    # Episode 0: joint 0 moves at 2 units/s, joint 1 at 0. Episode 1: joint 1 at 1 unit/s.
    ep0 = np.column_stack([2 * t, np.zeros(6)])
    ep1 = np.column_stack([np.full(6, 5.0), 1 * t])
    states = np.vstack([ep0, ep1])
    episodes = np.repeat([0, 1], 6)

    speed = joint_speed(states, episodes, scale=[1.0, 1.0], fps=fps, lag_frames=2)

    assert np.isnan(speed[[0, 1, 6, 7]]).all()  # first lag frames of each episode
    np.testing.assert_allclose(speed[2:6], 2.0)
    np.testing.assert_allclose(speed[8:12], 1.0)


def test_joint_speed_scaling():
    states = np.column_stack([np.arange(5.0) * 3, np.arange(5.0) * 4])  # per frame: 3 and 4
    speed = joint_speed(states, np.zeros(5), scale=[3.0, 2.0], fps=1, lag_frames=1)
    np.testing.assert_allclose(speed[1:], np.hypot(1.0, 2.0))  # scaled steps: 1 and 2


def test_joint_speed_rejects_bad_input():
    with pytest.raises(ValueError):
        joint_speed(np.zeros(5), np.zeros(5), scale=[1.0], fps=1, lag_frames=1)
    with pytest.raises(ValueError):
        joint_speed(np.zeros((5, 1)), np.zeros(5), scale=[1.0], fps=1, lag_frames=0)
