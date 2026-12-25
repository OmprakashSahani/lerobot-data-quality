"""Movement before a takeover: tray slot grid (step 13), leave-one-out target
point (step 15), pre-onset measures and the comparison group.

Tray grid: 3 rows x 15 columns. The slot of a rollout is its position in
its tray round (0-39; the tray is filled in a fixed order): row =
position // 15, column = position % 15. Each release position is modelled
as origin + column * u + row * v (u, v = the steps from slot to slot); the
nine numbers (origin, u, v) are chosen by least squares, i.e. to make the
sum of squared misses smallest.
"""

import numpy as np

COLUMNS = 15


def slot_row_column(position) -> tuple[np.ndarray, np.ndarray]:
    """(row, column) of a rollout's slot, from its position in the tray round (0-39)."""
    position = np.asarray(position, dtype=int)
    return position // COLUMNS, position % COLUMNS


def _design(rows, columns) -> np.ndarray:
    rows, columns = np.asarray(rows, dtype=float), np.asarray(columns, dtype=float)
    return np.column_stack([np.ones_like(rows), columns, rows])


def fit_grid(points, rows, columns) -> np.ndarray:
    """Least-squares grid (3, 3): rows are origin, column step u, row step v."""
    params, *_ = np.linalg.lstsq(_design(rows, columns), np.asarray(points, dtype=float), rcond=None)
    return params


def grid_position(params, rows, columns) -> np.ndarray:
    """Positions (n, 3) of the given slots on a fitted grid."""
    return _design(rows, columns) @ params


def leave_one_out_slots(points, rows, columns, groups) -> np.ndarray:
    """Target slot position (n, 3) of every item, from a grid fitted to the
    other items of its group (tray round). Items with a NaN point (no release)
    are left out of every fit but still get a slot."""
    points = np.asarray(points, dtype=float)
    rows, columns, groups = np.asarray(rows), np.asarray(columns), np.asarray(groups)
    has_point = ~np.isnan(points).any(axis=1)
    slots = np.full(points.shape, np.nan)
    for i in range(len(points)):
        use = has_point & (groups == groups[i])
        use[i] = False
        params = fit_grid(points[use], rows[use], columns[use])
        slots[i] = grid_position(params, rows[i:i + 1], columns[i:i + 1])[0]
    return slots


def leave_one_out_median(points) -> np.ndarray:
    """Target (n, 3) of every item: the median per coordinate of the OTHER
    items' points. Items with a NaN point are never used but still get a target."""
    points = np.asarray(points, dtype=float)
    has_point = ~np.isnan(points).any(axis=1)
    targets = np.full(points.shape, np.nan)
    for i in range(len(points)):
        use = has_point.copy()
        use[i] = False
        if use.any():
            targets[i] = np.median(points[use], axis=0)
    return targets


def progress(xyz, target, end: int, n_frames: int) -> float:
    """How much closer to `target` the point got before `end`: distance at
    frame end - n_frames minus distance at frame end - 1. Uses no frame at or
    after `end`. Positive = got closer."""
    if end - n_frames < 0:
        raise ValueError("window starts before the episode")
    first, last = np.asarray(xyz, dtype=float)[[end - n_frames, end - 1]]
    return float(np.linalg.norm(first - target) - np.linalg.norm(last - target))


def backward_speed(xyz, lag: int, fps: float) -> np.ndarray:
    """Speed (n,) of a point at each frame from frame i - lag to frame i, so
    it uses no later frame. NaN for the first `lag` frames."""
    xyz = np.asarray(xyz, dtype=float)
    speed = np.full(len(xyz), np.nan)
    speed[lag:] = np.linalg.norm(xyz[lag:] - xyz[:-lag], axis=1) * fps / lag
    return speed


def window_measures(xyz, speed, slot, end: int, n_frames: int) -> np.ndarray:
    """Means over frames end - n_frames .. end - 1 (strictly before `end`) of
    (horizontal distance to `slot`, height above `slot`, speed)."""
    window = slice(end - n_frames, end)
    if end - n_frames < 0:
        raise ValueError("window starts before the episode")
    offset = np.asarray(xyz, dtype=float)[window] - np.asarray(slot, dtype=float)
    horizontal = np.linalg.norm(offset[:, :2], axis=1)
    return np.array([horizontal.mean(), offset[:, 2].mean(), np.asarray(speed)[window].mean()])


def comparison_group(i: int, t: int, phase_frames, policy_frames, ahead: int,
                     policy_ahead: int | None = None) -> np.ndarray:
    """Rollouts other than i whose first phase of the studied kind
    (right_alone in step 13, left_holding in step 15) is still running and
    still under policy control at frame t + ahead of that phase.

    phase_frames[j] = length of rollout j's phase;
    policy_frames[j] = frames from that phase's start to the first
    human-controlled frame (inf if none). All counted from the phase start.
    With policy_ahead, policy control is needed at t + policy_ahead instead.
    """
    phase_frames = np.asarray(phase_frames, dtype=float)
    policy_frames = np.asarray(policy_frames, dtype=float)
    policy_ahead = ahead if policy_ahead is None else policy_ahead
    keep = (phase_frames > t + ahead) & (policy_frames > t + policy_ahead)
    keep[i] = False
    return np.flatnonzero(keep)


def midrank_percentile(value: float, reference) -> float:
    """(n_below + 0.5 * n_equal) / n of `value` among `reference`."""
    reference = np.asarray(reference, dtype=float)
    return float(((reference < value).sum() + 0.5 * (reference == value).sum()) / len(reference))
