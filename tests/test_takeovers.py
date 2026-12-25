import numpy as np
import pandas as pd
import pytest

from robot_data_quality.takeovers import (
    episode_bounds,
    intervals,
    label_frames,
    stage_matched_percentile,
    takeover_onsets,
    time_to_onset,
)


def _table(episodes: dict[int, list[int]]) -> pd.DataFrame:
    rows = [
        (ep, i, bool(v)) for ep, flags in episodes.items() for i, v in enumerate(flags)
    ]
    return pd.DataFrame(rows, columns=["episode_index", "frame_index", "intervention"])


def test_takeover_onsets():
    frames = _table(
        {
            0: [1, 1, 0, 0, 1, 0],  # starts with a takeover, second one later: rows 0, 4
            1: [0, 0, 0],           # no takeover: rows 6-8
            2: [0, 1, 1],           # takeover lasting to the end: row 10
            3: [1, 0],              # follows a run that ended True: row 12 must count
        }
    )
    assert takeover_onsets(frames).tolist() == [0, 4, 10, 12]


def test_takeover_onsets_requires_sorted_frames():
    frames = _table({0: [0, 1], 1: [1, 0]}).iloc[[2, 3, 0, 1]]
    with pytest.raises(ValueError):
        takeover_onsets(frames)


def test_takeover_onsets_empty_result():
    assert takeover_onsets(_table({0: [0, 0]})).dtype.kind == "i"
    assert len(takeover_onsets(_table({0: [0, 0]}))) == 0
    assert np.array_equal(takeover_onsets(_table({0: [1, 1, 1]})), [0])


def _expected(spans: list[tuple[int, int, str]]) -> list[str]:
    """Expand (start, stop, label) spans, stop exclusive, into one label per frame."""
    return [label for start, stop, label in spans for _ in range(start, stop)]


def test_label_frames():
    fps = 10  # 1 s = 10 frames
    ep0 = np.zeros(140, dtype=int)
    ep0[40:50] = 1  # takeover 1: onset 40, control returns at 50
    ep0[120:125] = 1  # takeover 2: onset 120, control returns at 125
    ep2 = np.zeros(45, dtype=int)
    ep2[0:5] = 1  # starts with a takeover, control returns at 5
    frames = _table({0: list(ep0), 1: [0] * 30, 2: list(ep2)})

    labels = label_frames(frames, fps)

    assert labels.index.equals(frames.index)
    expected = _expected([
        # rollout 0
        (0, 10, "ordinary"),        # > 3 s before onset 40, no earlier takeover
        (10, 30, "other"),          # 1-3 s before onset
        (30, 40, "pre_takeover"),   # <= 1 s before onset
        (40, 50, "other"),          # human in control
        (50, 70, "other"),          # < 2 s after control returned
        (70, 90, "ordinary"),       # >= 2 s after return, > 3 s before onset 120
        (90, 110, "other"),
        (110, 120, "pre_takeover"),
        (120, 140, "other"),        # human, then < 2 s after return until the end
        # rollout 1
        (0, 30, "clean_rollout"),
        # rollout 2
        (0, 25, "other"),           # human, then < 2 s after return
        (25, 45, "ordinary"),       # no onset follows
    ])
    assert labels.tolist() == expected


def test_stage_matched_percentile():
    # Bin 0: 100 ordinary values 0..99. Bin 1: 60 ties at 1.0. Bin 2: only 10 -> skipped.
    values = list(range(100)) + [1.0] * 60 + [0.0] * 10
    bins = [0] * 100 + [1] * 60 + [2] * 10
    labels = ["ordinary"] * 170
    rollouts = [9] * 170
    # pre_takeover frames: (value, bin, rollout)
    pre = [(49.5, 0, "A"), (99.0, 0, "A"), (10.0, 0, "B"), (1.0, 1, "B"), (0.0, 2, "C")]
    # An "other" frame must be ignored.
    pre_labels = ["pre_takeover"] * len(pre) + ["other"]
    pre.append((0.0, 0, "A"))
    values += [v for v, _, _ in pre]
    bins += [b for _, b, _ in pre]
    labels += pre_labels
    rollouts += [r for _, _, r in pre]

    result = stage_matched_percentile(values, bins, labels, rollouts)

    # A: 49.5 -> 50/100 = 0.5; 99 -> (99 + 0.5)/100 = 0.995.
    # B: 10 -> 10.5/100 = 0.105; 1.0 among 60 ties -> 0.5. C: bin skipped.
    assert sorted(result.index) == ["A", "B"]
    assert result["A"] == pytest.approx((0.5 + 0.995) / 2)
    assert result["B"] == pytest.approx((0.105 + 0.5) / 2)


def test_label_frames_longer_pre_takeover_window():
    fps = 10
    ep0 = np.zeros(100, dtype=int)
    ep0[60:70] = 1  # onset at 60
    frames = _table({0: list(ep0)})

    labels = label_frames(frames, fps, pre_takeover_s=2.0)

    expected = _expected([
        (0, 30, "ordinary"),      # > 3 s before onset
        (30, 40, "other"),        # 2-3 s before onset
        (40, 60, "pre_takeover"), # <= 2 s before onset
        (60, 90, "other"),        # human, then < 2 s after return at 70
        (90, 100, "ordinary"),    # >= 2 s after return, no onset follows
    ])
    assert labels.tolist() == expected
    # The default is unchanged: 1 s.
    assert (label_frames(frames, fps) == "pre_takeover").sum() == 10


def test_label_frames_rejects_overlapping_window():
    frames = _table({0: [0, 0, 1]})
    with pytest.raises(ValueError):
        label_frames(frames, 10, pre_takeover_s=3.5)


def test_time_to_onset():
    frames = _table({0: [0, 0, 1, 1, 0, 0, 1], 1: [0, 0]})
    expected = [0.2, 0.1, 0.0, 0.3, 0.2, 0.1, 0.0, np.inf, np.inf]
    np.testing.assert_allclose(time_to_onset(frames, fps=10), expected)


def test_intervals():
    # Runs at the very start and the very end are closed too; ends are exclusive.
    assert intervals([1, 1, 0, 0, 1, 0, 1]) == [(0, 2), (4, 5), (6, 7)]
    assert intervals(np.array([True, True])) == [(0, 2)]
    assert intervals([0, 0]) == []
    assert intervals([]) == []


def test_episode_bounds():
    assert episode_bounds(np.array([0, 0, 0, 1, 2, 2])) == [(0, 3), (3, 4), (4, 6)]


def test_ordinary_exclusions_explain_exactly_the_policy_frames_that_are_not_ordinary():
    from robot_data_quality.takeovers import label_frames, ordinary_exclusions

    rng = np.random.default_rng(0)
    human = [np.repeat(rng.integers(0, 2, 8), rng.integers(5, 80, 8)).astype(bool) for _ in range(20)]
    human.append(np.zeros(60, dtype=bool))
    frames = pd.DataFrame({"episode_index": np.repeat(np.arange(21), [len(h) for h in human]),
                           "frame_index": np.concatenate([np.arange(len(h)) for h in human]),
                           "intervention": np.concatenate(human)})
    why = ordinary_exclusions(frames, fps=10)
    policy = ~frames["intervention"].to_numpy()
    ordinary = (label_frames(frames, fps=10, pre_takeover_s=2.0) == "ordinary").to_numpy()
    assert ordinary.any()
    assert (ordinary[policy] == ~why.any(axis=1).to_numpy()[policy]).all()
    assert why["no_takeover"].to_numpy()[-60:].all()
    assert (why["before_takeover"] & why["after_return"]).any()  # reasons can overlap
