import numpy as np

import pytest

from robot_data_quality.handover import (PHASES, boundaries, debounce, first_phase, gripper_releases,
                                         handover_events, policy_handover, thresholds)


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


def _signal(spans):
    return np.concatenate([np.full(n, v) for n, v in spans])


def test_gripper_phases_normal_pick_handover_place():
    from robot_data_quality.handover import PHASES, gripper_phases
    #            open  L only    both    R only   open
    left = _signal([(5, 0.0), (10, 0.9), (5, 0.9), (10, 0.0), (5, 0.0)])
    right = _signal([(5, 0.0), (10, 0.0), (5, 0.9), (10, 0.9), (5, 0.0)])
    phase, repeat = gripper_phases(left, right, 0.45, 0.41, min_frames=2)
    names = [PHASES[p] for p in phase]
    assert names[:5] == ["before_pick"] * 5
    assert names[5:15] == ["left_holding"] * 10
    assert names[15:20] == ["both_holding"] * 5
    assert names[20:30] == ["right_alone"] * 10
    assert names[30:] == ["after_release"] * 5
    assert not repeat.any()


def test_gripper_phases_failed_pick_and_repeat_grasp():
    from robot_data_quality.handover import PHASES, gripper_phases
    #              open    L (fails)  open      L again
    left = _signal([(3, 0.0), (6, 0.9), (4, 0.0), (6, 0.9)])
    right = np.zeros(len(left))
    phase, repeat = gripper_phases(left, right, 0.45, 0.41, min_frames=2)
    names = [PHASES[p] for p in phase]
    assert names[9:13] == ["open_mid_task"] * 4
    assert names[13:] == ["left_holding"] * 6
    assert not repeat[3:9].any() and repeat[13:].all()


def test_gripper_phases_drop_after_handover_is_open_mid_task():
    from robot_data_quality.handover import PHASES, gripper_phases
    # left holds, both hold, then both open (part dropped during the handover)
    left = _signal([(5, 0.9), (5, 0.9), (5, 0.0)])
    right = _signal([(5, 0.0), (5, 0.9), (5, 0.0)])
    phase, _ = gripper_phases(left, right, 0.45, 0.41, min_frames=2)
    assert [PHASES[p] for p in phase[10:]] == ["open_mid_task"] * 5


def _phases(*spans: tuple[str, int]) -> np.ndarray:
    return np.concatenate([np.full(n, PHASES.index(name)) for name, n in spans])


def test_boundaries_are_the_first_frame_of_each_stage_and_the_length():
    phase = _phases(("before_pick", 3), ("left_holding", 4), ("both_holding", 2), ("right_alone", 5),
                    ("after_release", 6))
    assert boundaries(phase).tolist() == [0, 3, 7, 9, 14, 20]


def test_boundaries_with_a_failed_pick_and_a_second_release():
    # The failed pick stays inside the left_holding stage; only the first release counts.
    phase = _phases(("before_pick", 3), ("left_holding", 2), ("open_mid_task", 4), ("left_holding", 2),
                    ("both_holding", 1), ("right_alone", 3), ("after_release", 2), ("right_alone", 2),
                    ("after_release", 1))
    assert boundaries(phase).tolist() == [0, 3, 11, 12, 15, 20]


def test_boundaries_raises_if_a_stage_is_missing():
    with pytest.raises(ValueError, match="after_release"):
        boundaries(_phases(("before_pick", 1), ("left_holding", 1), ("both_holding", 1), ("right_alone", 1)))


def _human(n: int, *spans: tuple[int, int]) -> np.ndarray:
    human = np.zeros(n, dtype=bool)
    for a, b in spans:
        human[a:b] = True
    return human


def test_thresholds_are_half_the_holding_level():
    state = np.zeros((10, 14))
    state[5:, 6], state[5:, 13] = 0.9, 0.8
    assert thresholds(state) == pytest.approx((0.45, 0.4))


CARRY = _phases(("before_pick", 5), ("left_holding", 10), ("both_holding", 4), ("right_alone", 6))


def test_first_phase_with_a_takeover_inside():
    p = first_phase(CARRY, _human(25, (12, 20)), "left_holding")
    assert (p.start, p.length, p.policy, p.onset, p.earlier) == (5, 10, 7, 7, False)


def test_first_phase_human_already_in_control_at_the_start():
    # Control began before the phase, returned, and a second takeover starts inside it.
    p = first_phase(CARRY, _human(25, (3, 7), (12, 14)), "left_holding")
    assert (p.policy, p.onset, p.earlier) == (0, 7, True)


def test_first_phase_ignores_later_phases():
    phase = _phases(("before_pick", 5), ("left_holding", 3), ("open_mid_task", 2), ("left_holding", 5))
    p = first_phase(phase, _human(15, (12, 15)), "left_holding")
    assert (p.start, p.length, p.policy) == (5, 3, 7)
    assert np.isnan(p.onset)  # the takeover is in the second grasp
    assert first_phase(phase, _human(15), "right_alone") is None
    assert first_phase(phase, _human(15), "left_holding").policy == np.inf


def test_policy_handover():
    assert policy_handover(CARRY, _human(25)) == 17  # right closes at 15, left opens at 19
    assert policy_handover(CARRY, _human(25, (0, 5))) == 17  # human only before the phase
    assert policy_handover(CARRY, _human(25, (20, 25))) == 17  # human only after the handover
    assert policy_handover(CARRY, _human(25, (19, 25))) is None  # human as the left opens
    failed = _phases(("left_holding", 3), ("open_mid_task", 2), ("left_holding", 3), ("both_holding", 2),
                     ("right_alone", 2))
    assert policy_handover(failed, _human(12)) is None  # first grasp did not lead to the handover
    assert policy_handover(CARRY[:19], _human(19)) is None  # left never opens
