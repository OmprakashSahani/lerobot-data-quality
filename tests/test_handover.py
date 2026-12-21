import numpy as np

from robot_data_quality.handover import debounce, gripper_releases, handover_events


def _signal(spans: list[tuple[int, float]]) -> np.ndarray:
    """Concatenate (n_frames, value) spans."""
    return np.concatenate([np.full(n, v) for n, v in spans])


def test_debounce_removes_short_runs():
    closed = np.array([0, 0, 1, 0, 0, 1, 1, 1, 0, 1, 1, 1], dtype=bool)
    # The single 1 at position 2 and the single 0 at position 8 are too short.
    expected = [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1]
    assert debounce(closed, min_frames=2).astype(int).tolist() == expected


def test_debounce_keeps_first_run_and_empty_input():
    assert debounce([1, 0, 0, 0], min_frames=3).astype(int).tolist() == [1, 0, 0, 0]
    assert len(debounce([], min_frames=3)) == 0


def test_handover_events():
    # left: open 10, closed 40, open 30; right: open 30, closed 40, open 10.
    left = _signal([(10, 0.0), (40, 0.9), (30, 0.0)])
    right = _signal([(30, 0.0), (40, 0.82), (10, 0.0)])
    assert handover_events(left, right, 0.45, 0.41, min_frames=5) == (30, 50)


def test_handover_events_ignores_a_brief_flicker():
    left = _signal([(10, 0.0), (40, 0.9), (30, 0.0)])
    right = _signal([(20, 0.0), (2, 0.8), (8, 0.0), (40, 0.82), (10, 0.0)])
    assert handover_events(left, right, 0.45, 0.41, min_frames=5) == (30, 50)


def test_handover_events_missing_pattern():
    # Left opens before the right closes: no handover with both closed.
    left = _signal([(10, 0.0), (20, 0.9), (50, 0.0)])
    right = _signal([(40, 0.0), (30, 0.82), (10, 0.0)])
    assert handover_events(left, right, 0.45, 0.41, min_frames=5) is None


def test_gripper_releases():
    # closed 10, open 2 (dip), closed 10, open 10, closed 3 at the end.
    signal = _signal([(10, 0.86), (2, 0.0), (10, 0.86), (10, 0.0), (3, 0.86)])
    # The dip at 10 is too short to count; the release at 22 is real.
    assert gripper_releases(signal, 0.412, min_frames=5).tolist() == [22]


def test_gripper_releases_needs_full_windows_on_both_sides():
    signal = _signal([(3, 0.86), (10, 0.0)])  # closed for only 3 frames before
    assert len(gripper_releases(signal, 0.412, min_frames=5)) == 0
    signal = _signal([(10, 0.86), (4, 0.0)])  # open for only 4 frames after
    assert len(gripper_releases(signal, 0.412, min_frames=5)) == 0
    assert len(gripper_releases([0.86] * 6, 0.412, min_frames=5)) == 0
