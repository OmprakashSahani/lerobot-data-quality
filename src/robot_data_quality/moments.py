"""Find the same moment in other episodes, from the gripper events alone.

Works for any two-arm robot whose gripper signal has two levels. Each
gripper is only "above" or "below" its threshold; which of the two means
closed is not needed for matching.

An event counts at a moment t only if the new level has lasted `min_frames`
frames before t, so nothing at or after t is used.
"""

from typing import NamedTuple

import numpy as np

from robot_data_quality.handover import debounce
from robot_data_quality.placing import midrank_percentile


def gripper_threshold(policy_signal, min_spread: float = 0.1) -> tuple[float | None, float, float]:
    """(threshold, 5th, 95th percentile). The threshold is the midpoint of the
    two, or None if they are less than min_spread apart: an unused gripper,
    which then gives no events."""
    low, high = np.percentile(np.asarray(policy_signal, dtype=float), [5, 95])
    return (None if high - low < min_spread else float((low + high) / 2)), float(low), float(high)


class Event(NamedTuple):
    frame: int  # first frame at the new level
    arm: int  # 0 left, 1 right
    above: bool  # the new level


class Track(NamedTuple):
    """The first stretch of policy control of one episode."""

    first: tuple[bool, bool]  # level of each gripper at the start
    events: list[Event]
    policy: int  # frames under policy control from the episode start


def gripper_track(left, right, thresholds, policy: int, min_frames: int) -> Track:
    """Gripper events of frames [0, policy) only; later frames are never looked at.
    A threshold of None gives no events for that arm."""
    first, events = [], []
    for arm, (signal, threshold) in enumerate(zip((left, right), thresholds)):
        signal = np.asarray(signal, dtype=float)[:policy]
        level = np.zeros(len(signal), dtype=bool) if threshold is None else debounce(signal > threshold, min_frames)
        first.append(bool(level[0]) if len(level) else False)
        events += [Event(int(c), arm, bool(level[c])) for c in np.flatnonzero(level[1:] != level[:-1]) + 1]
    return Track(tuple(first), sorted(events), policy)


def confirmed(track: Track, t: int, min_frames: int) -> int:
    """Number of events known from frames before t alone."""
    return sum(e.frame + min_frames <= t for e in track.events)


def history(track: Track, n_events: int) -> tuple:
    """Starting levels and the order of the first n_events events, without times."""
    return track.first, tuple((e.arm, e.above) for e in track.events[:n_events])


class Moment(NamedTuple):
    episode: int  # index into the list of tracks
    n_events: int
    since: int  # frames since the last event


def find_moment(tracks: list[Track], i: int, t: int, min_frames: int, reach: int, lag: int) -> Moment | str:
    """The moment t of episode i, or why it is dropped: "before_first_event"
    or "window_crosses_event" (the window starts `reach` frames before t, and
    must not start before the last event, nor in the first `lag` frames,
    where speed is undefined)."""
    n = confirmed(tracks[i], t, min_frames)
    if n == 0:
        return "before_first_event"
    last = tracks[i].events[n - 1].frame
    if t - reach < max(last, lag):
        return "window_crosses_event"
    return Moment(i, n, t - last)


class Matcher:
    """Comparison groups among `pool` (indices into tracks)."""

    def __init__(self, tracks: list[Track], pool):
        by_history: dict[tuple, list[tuple[int, int, float]]] = {}
        for j in pool:
            track = tracks[j]
            for n in range(1, len(track.events) + 1):
                start = track.events[n - 1].frame
                end = track.events[n].frame if n < len(track.events) else np.inf
                by_history.setdefault(history(track, n), []).append((j, start, min(end, track.policy)))
        self.tracks = tracks
        self.stretches = {k: np.array(v, dtype=float).T for k, v in by_history.items()}

    def group(self, m: Moment, ahead: int, reach: int, lag: int) -> tuple[np.ndarray, np.ndarray]:
        """(episodes, their matching frame): every other episode with the same
        history whose stretch since the last event, under policy control, is
        still running `ahead` frames after the same time since that event."""
        found = self.stretches.get(history(self.tracks[m.episode], m.n_events))
        if found is None:
            return np.array([], dtype=int), np.array([], dtype=int)
        j, start, end = found
        frame = start + m.since
        keep = (j != m.episode) & (frame + ahead < end) & (frame - reach >= lag)
        return j[keep].astype(int), frame[keep].astype(int)


class Speeds:
    """Speed of each episode, refused for the episodes in `blocked`."""

    def __init__(self, speeds: list, blocked=()):
        self._speeds, self._blocked = speeds, frozenset(int(i) for i in blocked)

    def window_mean(self, i: int, frame: int, reach: int, n_frames: int) -> float:
        """Mean over the n_frames frames that start `reach` frames before `frame`."""
        if int(i) in self._blocked:
            raise PermissionError(f"the speed of episode {i} may not be used in this part")
        if frame - reach < 0:
            raise ValueError("window starts before the episode")
        return float(np.mean(self._speeds[i][frame - reach:frame - reach + n_frames]))


def speed_percentile(speeds: Speeds, m: Moment, frame: int, group: tuple[np.ndarray, np.ndarray],
                     reach: int, n_frames: int) -> float:
    """Mid-rank percentile of the moment's window speed in its comparison group."""
    own = speeds.window_mean(m.episode, frame, reach, n_frames)
    return midrank_percentile(own, [speeds.window_mean(j, f, reach, n_frames) for j, f in zip(*group)])


def start_pose_share(first_joints, limit: float) -> tuple[float, np.ndarray]:
    """(share of episodes that start with every joint within `limit` of the
    median start pose, each episode's largest joint difference)."""
    first_joints = np.asarray(first_joints, dtype=float)
    worst = np.abs(first_joints - np.median(first_joints, axis=0)).max(axis=1)
    return float((worst <= limit).mean()), worst
