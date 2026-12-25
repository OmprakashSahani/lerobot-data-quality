"""Detect the left-to-right handover from the two gripper signals.

Gripper state: 0 = open, high = closed (holding level ~0.90 left, ~0.82 right
in the 1h_HQ demos).
"""

from typing import NamedTuple

import numpy as np

from robot_data_quality.takeovers import intervals

LEFT_GRIP, RIGHT_GRIP = 6, 13  # state columns


def thresholds(demo_state) -> tuple[float, float]:
    """(left, right) closed thresholds: half the demo holding level, as in analysis/06 and 14."""
    left, right = demo_state[:, LEFT_GRIP], demo_state[:, RIGHT_GRIP]
    return np.median(left[left > 0.7]) / 2, np.median(right[right > 0.7]) / 2


def debounce(closed, min_frames: int) -> np.ndarray:
    """Remove on/off runs shorter than `min_frames` by merging them into the run before.

    A run at the very start is kept as is, since there is no earlier run to merge into.
    """
    closed = np.asarray(closed, dtype=bool).copy()
    if len(closed) == 0:
        return closed
    change = np.flatnonzero(np.diff(closed.astype(int))) + 1
    starts = np.concatenate([[0], change])
    stops = np.concatenate([change, [len(closed)]])
    current = closed[0]
    for start, stop in zip(starts, stops):
        if start > 0 and stop - start < min_frames:
            closed[start:stop] = current  # too short: keep the previous state
        current = closed[start]
    return closed


def handover_events(
    left, right, left_threshold: float, right_threshold: float, min_frames: int
) -> tuple[int, int] | None:
    """Positions of (right closes while left is closed, left opens after that), or None.

    Both signals are thresholded into closed/open and debounced first.
    """
    left_closed = debounce(np.asarray(left) > left_threshold, min_frames)
    right_closed = debounce(np.asarray(right) > right_threshold, min_frames)

    right_rises = np.flatnonzero(right_closed[1:] & ~right_closed[:-1]) + 1
    right_rises = right_rises[left_closed[right_rises]]
    if len(right_rises) == 0:
        return None
    right_close = int(right_rises[0])

    left_falls = np.flatnonzero(left_closed[:-1] & ~left_closed[1:]) + 1
    left_falls = left_falls[left_falls > right_close]
    if len(left_falls) == 0:
        return None
    return right_close, int(left_falls[0])


def gripper_releases(signal, threshold: float, min_frames: int) -> np.ndarray:
    """Positions c where a gripper releases: closed for the `min_frames` frames
    before c (signal > threshold) and open from c for `min_frames` frames
    (signal <= threshold).

    Unlike debounce(), this uses no frames after c + min_frames - 1, so a
    release counted before a takeover is confirmed by pre-onset frames only
    as long as c + min_frames <= onset.
    """
    closed = np.asarray(signal, dtype=float) > threshold
    n = len(closed)
    if n < 2 * min_frames:
        return np.array([], dtype=int)
    windows = np.lib.stride_tricks.sliding_window_view(closed, min_frames)
    all_closed = windows.all(axis=1)  # all_closed[i]: frames i .. i+min-1 closed
    all_open = (~windows).all(axis=1)
    c = np.arange(min_frames, n - min_frames + 1)
    return c[all_closed[c - min_frames] & all_open[c]]


PHASES = ("before_pick", "left_holding", "both_holding", "right_alone", "after_release", "open_mid_task")


def gripper_phases(left, right, left_threshold: float, right_threshold: float,
                   min_frames: int) -> tuple[np.ndarray, np.ndarray]:
    """Task phase of every frame of one episode, from the grippers only.

    Both signals are thresholded into closed/open and debounced. Then, frame
    by frame: left only closed = left_holding, both = both_holding, right
    only = right_alone. Neither closed = before_pick if nothing has closed
    yet, after_release if the last closed phase was right_alone (the part was
    put down), and open_mid_task otherwise (a failed pick or a drop).
    Returns (phase index into PHASES, repeat flag); repeat marks left_holding
    frames of a second or later left grasp.
    """
    left_closed = debounce(np.asarray(left) > left_threshold, min_frames)
    right_closed = debounce(np.asarray(right) > right_threshold, min_frames)
    phase = np.empty(len(left_closed), dtype=int)
    repeat = np.zeros(len(left_closed), dtype=bool)
    last_closed, grasps, was_left = None, 0, False
    for t, (lc, rc) in enumerate(zip(left_closed, right_closed)):
        if lc and not was_left:
            grasps += 1
        was_left = lc
        if lc and rc:
            name = "both_holding"
        elif lc:
            name = "left_holding"
            repeat[t] = grasps > 1
        elif rc:
            name = "right_alone"
        elif last_closed is None:
            name = "before_pick"
        elif last_closed == "right_alone":
            name = "after_release"
        else:
            name = "open_mid_task"
        if lc or rc:
            last_closed = name
        phase[t] = PHASES.index(name)
    return phase, repeat


def boundaries(phase) -> np.ndarray:
    """Frames where the five stages of one rollout begin, then its length.

    `phase` is the phase index per frame from gripper_phases(). The stages
    begin at frame 0, the first left_holding, both_holding and right_alone
    frame, and the first after_release frame after that right_alone frame.
    open_mid_task is not a stage: such frames stay in the stage around them.
    Raises ValueError if a stage never occurs. The order is not checked.
    """
    phase = np.asarray(phase)

    def first(name: str, after: int = -1) -> int:
        frames = np.flatnonzero(phase == PHASES.index(name))
        frames = frames[frames > after]
        if len(frames) == 0:
            raise ValueError(f"no {name} frame")
        return int(frames[0])

    alone = first("right_alone")
    return np.array([0, first("left_holding"), first("both_holding"), alone,
                     first("after_release", after=alone), len(phase)])


class FirstPhase(NamedTuple):
    """The first run of one phase in a rollout. All frames after `start` count from it."""

    start: int  # frame in the rollout
    length: int
    policy: float  # frames until the first human-controlled frame at or after the start, inf if none
    onset: float  # frames until the first takeover that begins inside the phase, nan if none
    earlier: bool  # a takeover began before the phase


def first_phase(phase, human, name: str) -> FirstPhase | None:
    """First run of phase `name` in one rollout, or None if it never occurs.

    `phase` comes from gripper_phases(); `human` is True where a person is in
    control. If policy < onset, a person was already in control in the phase
    before that takeover began.
    """
    runs = intervals(np.asarray(phase) == PHASES.index(name))
    if not runs:
        return None
    start, end = runs[0]
    takeovers = [a for a, _ in intervals(human)]
    human_frames = np.flatnonzero(np.asarray(human, dtype=bool)[start:])
    inside = [a - start for a in takeovers if start <= a < end]
    return FirstPhase(start=start, length=end - start,
                      policy=float(human_frames[0]) if len(human_frames) else np.inf,
                      onset=float(inside[0]) if inside else np.nan,
                      earlier=any(a < start for a in takeovers))


def policy_handover(phase, human) -> int | None:
    """Handover midpoint of a rollout, or None if the policy did not do it in one go.

    Counts only if the first left_holding phase leads straight into
    both_holding and then right_alone, with no human-controlled frame from
    the start of left_holding up to and including the frame where the left
    gripper opens. Midpoint = halfway between the right closing and the left
    opening.
    """
    left, both, alone = (PHASES.index(n) for n in ("left_holding", "both_holding", "right_alone"))
    phase = np.asarray(phase)
    runs = intervals(phase == left)
    if not runs:
        return None
    start, right_close = runs[0]
    passing = [end for a, end in intervals(phase == both) if a == right_close]
    if not passing:
        return None
    left_open = passing[0]
    if left_open >= len(phase) or phase[left_open] != alone or np.asarray(human)[start:left_open + 1].any():
        return None
    return (right_close + left_open) // 2
