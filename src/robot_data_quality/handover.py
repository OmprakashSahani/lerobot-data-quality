"""Detect the left-to-right handover from the two gripper signals.

Gripper state: 0 = open, high = closed (holding level ~0.90 left, ~0.82 right
in the 1h_HQ demos).
"""

import numpy as np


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
