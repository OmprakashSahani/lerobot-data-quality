"""Find where a person takes over control during a DAgger rollout.

The data is human-gated DAgger (HG-DAgger): the person intervenes only when
the policy is about to make a mistake, so a takeover marks a predicted
failure, not the failure itself.
"""

import numpy as np
import pandas as pd

PRE_TAKEOVER_S = 1.0  # pre_takeover: at most this long before an onset (default)
ORDINARY_GAP_S = 3.0  # ordinary: more than this long before the next onset
ORDINARY_SETTLE_S = 2.0  # ordinary: at least this long after control returned


def _check_sorted(frames: pd.DataFrame) -> None:
    order = frames[["episode_index", "frame_index"]].to_numpy()
    is_sorted = np.all(
        (order[1:, 0] > order[:-1, 0])
        | ((order[1:, 0] == order[:-1, 0]) & (order[1:, 1] > order[:-1, 1]))
    )
    if not is_sorted:
        raise ValueError("frames must be sorted by episode_index, then frame_index")


def _previous_active(frames: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    active = frames["intervention"].astype(bool)
    previous = active.groupby(frames["episode_index"]).shift(1, fill_value=False)
    return active, previous


def takeover_onsets(frames: pd.DataFrame) -> np.ndarray:
    """Row positions of the first frame of each run of intervention == True.

    `frames` needs columns episode_index, frame_index and intervention, sorted
    by episode then frame (as returned by data.load). A run never continues
    across an episode boundary, and a run may start on an episode's first frame.
    """
    _check_sorted(frames)
    active, previous = _previous_active(frames)
    return np.flatnonzero((active & ~previous).to_numpy())


def episode_bounds(episode) -> list[tuple[int, int]]:
    """[start, end) row positions of every episode; rows sorted by episode."""
    episode = np.asarray(episode)
    starts = np.flatnonzero(np.r_[True, episode[1:] != episode[:-1]])
    return list(zip(starts, np.r_[starts[1:], len(episode)]))


def intervals(flags) -> list[tuple[int, int]]:
    """[start, end) positions of every run of True, e.g. of human control."""
    change = np.diff(np.r_[0, np.asarray(flags, dtype=bool).astype(int), 0])
    return [(int(a), int(b)) for a, b in zip(np.flatnonzero(change == 1), np.flatnonzero(change == -1))]


def _frames_to_next_onset(frames: pd.DataFrame, active, previous) -> np.ndarray:
    """Frames until the next takeover onset in the same episode (inf if none)."""
    t = frames["frame_index"].to_numpy(dtype=float)
    next_onset = pd.Series(np.where(active & ~previous, t, np.nan))
    next_onset = next_onset.groupby(frames["episode_index"].to_numpy()).bfill().to_numpy()
    return np.where(np.isnan(next_onset), np.inf, next_onset - t)


def time_to_onset(frames: pd.DataFrame, fps: float) -> np.ndarray:
    """Seconds until the next takeover onset in the same episode; inf if none follows.

    0 at an onset frame itself. Same input rules as takeover_onsets.
    """
    _check_sorted(frames)
    active, previous = _previous_active(frames)
    return _frames_to_next_onset(frames, active.to_numpy(), previous.to_numpy()) / fps


def label_frames(
    frames: pd.DataFrame, fps: float, pre_takeover_s: float = PRE_TAKEOVER_S
) -> pd.Series:
    """Label each frame pre_takeover, ordinary, clean_rollout or other.

    pre_takeover:  policy in control, at most `pre_takeover_s` (default 1 s)
                   before a takeover onset.
    ordinary:      policy in control, in a rollout with a takeover, more than
                   3 s before the next onset (or none follows) and at least
                   2 s after control last returned to the policy (or never left).
    clean_rollout: any frame of a rollout without a takeover.
    other:         everything else, including all human-controlled frames.
    Time is measured with frame_index / fps. Same input rules as takeover_onsets.
    """
    if not 0 < pre_takeover_s <= ORDINARY_GAP_S:
        raise ValueError(f"pre_takeover_s must be in (0, {ORDINARY_GAP_S}] so it cannot overlap ordinary")
    _check_sorted(frames)
    active, previous = _previous_active(frames)
    active, previous = active.to_numpy(), previous.to_numpy()
    episode = frames["episode_index"].to_numpy()
    # Work in frames (exact integers), not seconds, so boundaries are not lost to rounding.
    t = frames["frame_index"].to_numpy(dtype=float)

    # Frames to the next onset and since the last return to the policy, per episode.
    to_onset = _frames_to_next_onset(frames, active, previous)
    last_return = pd.Series(np.where(~active & previous, t, np.nan))
    last_return = last_return.groupby(episode).ffill().to_numpy()
    since_return = np.where(np.isnan(last_return), np.inf, t - last_return)

    has_takeover = pd.Series(active).groupby(episode).transform("any").to_numpy()
    policy = ~active

    labels = np.full(len(frames), "other", dtype=object)
    labels[~has_takeover] = "clean_rollout"
    labels[has_takeover & policy & (to_onset <= pre_takeover_s * fps)] = "pre_takeover"
    ordinary = (
        has_takeover
        & policy
        & (to_onset > ORDINARY_GAP_S * fps)
        & (since_return >= ORDINARY_SETTLE_S * fps)
    )
    labels[ordinary] = "ordinary"
    return pd.Series(labels, index=frames.index, name="label")


def stage_matched_percentile(
    values, stage_bins, labels, rollout_ids, min_ordinary: int = 50
) -> pd.Series:
    """Mean per rollout of each pre_takeover frame's percentile among ordinary frames.

    Each pre_takeover frame is ranked against the ordinary frames (of all
    rollouts) in its own stage bin, using the mid-rank percentile
    (n_below + 0.5 * n_equal) / n_ordinary. Bins with fewer than
    `min_ordinary` ordinary frames are skipped. 0.5 means "no different from
    ordinary driving at that stage". Rollouts with no ranked frame are absent.
    """
    values = np.asarray(values, dtype=float)
    stage_bins = np.asarray(stage_bins)
    labels = np.asarray(labels)
    rollout_ids = np.asarray(rollout_ids)

    is_pre = labels == "pre_takeover"
    is_ordinary = labels == "ordinary"
    percentile = np.full(len(values), np.nan)
    for b in np.unique(stage_bins[is_pre]):
        reference = np.sort(values[is_ordinary & (stage_bins == b)])
        if len(reference) < min_ordinary:
            continue
        sel = is_pre & (stage_bins == b)
        below = np.searchsorted(reference, values[sel], side="left")
        up_to = np.searchsorted(reference, values[sel], side="right")
        percentile[sel] = (below + 0.5 * (up_to - below)) / len(reference)

    ranked = ~np.isnan(percentile)
    return pd.Series(percentile[ranked]).groupby(rollout_ids[ranked]).mean()


def ordinary_exclusions(frames: pd.DataFrame, fps: float) -> pd.DataFrame:
    """Why label_frames() does not call a policy-controlled frame ordinary.

    Boolean columns, which can overlap: before_takeover (at most 3 s before the
    next onset), after_return (less than 2 s after control returned to the
    policy) and no_takeover (the rollout has none). A policy-controlled frame
    is ordinary exactly when all three are False. Same input rules as
    takeover_onsets.
    """
    _check_sorted(frames)
    active, previous = _previous_active(frames)
    active, previous = active.to_numpy(), previous.to_numpy()
    episode = frames["episode_index"].to_numpy()
    t = frames["frame_index"].to_numpy(dtype=float)
    last_return = pd.Series(np.where(~active & previous, t, np.nan)).groupby(episode).ffill().to_numpy()
    return pd.DataFrame({
        "before_takeover": _frames_to_next_onset(frames, active, previous) <= ORDINARY_GAP_S * fps,
        "after_return": t - last_return < ORDINARY_SETTLE_S * fps,  # False where control never returned (nan)
        "no_takeover": ~pd.Series(active).groupby(episode).transform("any").to_numpy(),
    }, index=frames.index)
