import numpy as np
import pandas as pd

from robot_data_quality.data import read_frames


def _write(path, episode, frames):
    pd.DataFrame(
        {
            "episode_index": [episode] * len(frames),
            "frame_index": frames,
            "action": [np.full(2, f, dtype=np.float32) for f in frames],
            "unwanted": ["x"] * len(frames),
        }
    ).to_parquet(path)


def test_read_frames_selects_columns_and_sorts(tmp_path):
    # Files and rows deliberately out of order.
    _write(tmp_path / "b.parquet", episode=1, frames=[1, 0])
    _write(tmp_path / "a.parquet", episode=0, frames=[2, 0, 1])

    df = read_frames(tmp_path.glob("*.parquet"), ["episode_index", "frame_index", "action"])

    assert list(df.columns) == ["episode_index", "frame_index", "action"]
    assert list(zip(df["episode_index"], df["frame_index"])) == [
        (0, 0), (0, 1), (0, 2), (1, 0), (1, 1),
    ]
    assert df["action"].iloc[2][0] == 2.0  # values travel with their rows
