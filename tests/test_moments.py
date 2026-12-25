import numpy as np
import pytest

from robot_data_quality.moments import (Event, Matcher, Moment, Speeds, Track, confirmed, find_moment,
                                        gripper_threshold, gripper_track, history, speed_percentile,
                                        start_pose_share)

LEFT_UP, RIGHT_UP, LEFT_DOWN = (0, True), (1, True), (0, False)


def _track(policy: int, *events: tuple[int, tuple[int, bool]], first=(False, False)) -> Track:
    return Track(first, [Event(f, *what) for f, what in events], policy)


def _signal(*spans: tuple[float, int]) -> np.ndarray:
    return np.concatenate([np.full(n, v) for v, n in spans])


def test_gripper_threshold():
    threshold, low, high = gripper_threshold(_signal((0.2, 50), (0.8, 50)))
    assert (threshold, low, high) == pytest.approx((0.5, 0.2, 0.8))
    assert gripper_threshold(_signal((0.50, 50), (0.55, 50)))[0] is None  # unused gripper


def test_gripper_track_ignores_short_flickers_and_frames_after_policy_control():
    left = _signal((0, 20), (1, 2), (0, 8), (1, 30))  # flicker at 20, real event at 30
    right = _signal((1, 45), (0, 15))
    track = gripper_track(left, right, (0.5, 0.5), 60, min_frames=5)
    assert track == Track((False, True), [Event(30, 0, True), Event(45, 1, False)], 60)
    assert gripper_track(left, right, (0.5, 0.5), 45, 5).events == [Event(30, 0, True)]
    assert gripper_track(left, right, (0.5, 0.5), 33, 5).events == []  # only 3 frames at the new level
    assert gripper_track(left, right, (0.5, None), 60, 5) == Track((False, False), [Event(30, 0, True)], 60)


def test_confirmed_equals_looking_only_at_earlier_frames():
    """A blank moment in a full episode is treated like a takeover, where the data stops at t."""
    rng = np.random.default_rng(3)
    for _ in range(20):
        level = np.repeat(rng.integers(0, 2, (2, 40)), rng.integers(1, 12, 40), axis=1).astype(float)
        n = level.shape[1]
        full = gripper_track(*level, (0.5, 0.5), n, 5)
        for t in range(1, n):
            cut = gripper_track(*level, (0.5, 0.5), t, 5)
            assert full.events[:confirmed(full, t, 5)] == cut.events


def test_find_moment():
    tracks = [_track(200, (50, LEFT_UP), (100, RIGHT_UP))]
    find = lambda t, reach=20: find_moment(tracks, 0, t, 5, reach, 3)
    assert find(54) == "before_first_event"  # only 4 frames at the new level so far
    assert find(60) == "window_crosses_event"
    assert find(70) == Moment(0, 1, 20)  # window starts exactly at the event
    assert find(104, reach=20) == Moment(0, 1, 54)  # the event at 100 is not known yet
    assert find(130) == Moment(0, 2, 30)


def test_matcher_same_history_same_time_still_running():
    tracks = [_track(90, (50, LEFT_UP)),  # the takeover, at frame 90: 40 frames after the event
              _track(300, (100, LEFT_UP), (200, RIGHT_UP)),  # match at frame 140
              _track(300, (20, LEFT_UP), (69, RIGHT_UP)),  # next event at 49 frames: too early
              _track(65, (10, LEFT_UP)),  # policy control ends at 55 frames: match at frame 50
              _track(300, (50, RIGHT_UP)),  # another history
              _track(300, (50, LEFT_UP), first=(False, True)),  # another starting level
              _track(300, (5, RIGHT_UP), (50, LEFT_UP))]  # an extra event before
    m = find_moment(tracks, 0, 90, 5, 20, 3)
    matcher = Matcher(tracks, range(len(tracks)))
    episodes, frames = matcher.group(m, ahead=10, reach=20, lag=3)
    assert episodes.tolist() == [1, 3] and frames.tolist() == [140, 50]
    assert matcher.group(m, ahead=0, reach=20, lag=3)[0].tolist() == [1, 2, 3]
    assert Matcher(tracks, [0, 1]).group(m, 10, 20, 3)[0].tolist() == [1]  # pool respected
    assert len(Matcher(tracks, [4]).group(m, 10, 20, 3)[0]) == 0


def test_history_has_levels_and_order_but_no_times():
    a, b = _track(99, (5, LEFT_UP), (9, LEFT_DOWN)), _track(50, (20, LEFT_UP), (40, LEFT_DOWN))
    assert history(a, 2) == history(b, 2) != history(a, 1)


def test_speed_percentile_and_blocked_episodes():
    values = [np.arange(100.0), np.zeros(100), np.full(100, 1000.0), np.r_[np.zeros(50), np.nan * np.ones(50)]]
    speeds = Speeds(values, blocked=[2])
    # Frames 60..69 of episode 0; episode 3 has no valid frame there and is not touched.
    assert speeds.window_mean(0, 80, reach=20, n_frames=10) == pytest.approx(64.5)
    group = (np.array([1]), np.array([80]))
    assert speed_percentile(speeds, Moment(0, 1, 30), 80, group, 20, 10) == 1.0
    with pytest.raises(PermissionError):
        speeds.window_mean(2, 80, 20, 10)
    with pytest.raises(PermissionError):
        speed_percentile(speeds, Moment(0, 1, 30), 80, (np.array([1, 2]), np.array([80, 80])), 20, 10)
    with pytest.raises(ValueError):
        speeds.window_mean(0, 10, 20, 10)


def test_start_pose_share():
    first = np.zeros((10, 12))
    first[3, 7], first[4, 2] = 0.3, -0.1
    share, worst = start_pose_share(first, 0.2)
    assert share == 0.9
    assert worst[3] == pytest.approx(0.3) and worst[4] == pytest.approx(0.1)
