import numpy as np
import pandas as pd
import pytest

from robot_data_quality.takeovers import takeover_onsets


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
