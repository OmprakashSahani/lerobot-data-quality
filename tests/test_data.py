import numpy as np
import pandas as pd

from robot_data_quality.data import read_arrays, read_frames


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


def test_read_arrays_matches_read_frames(tmp_path):
    for name, episodes, frames in [("b.parquet", [1, 1, 0], [1, 0, 1]), ("a.parquet", [0], [0])]:
        pd.DataFrame({
            "episode_index": episodes,
            "frame_index": frames,
            "observation.state": [np.array([10.0 * e + f, -f], dtype=np.float32)
                                  for e, f in zip(episodes, frames)],
        }).to_parquet(tmp_path / name)
    paths = list(tmp_path.glob("*.parquet"))
    episode, frame, values = read_arrays(paths, "observation.state")
    expected = read_frames(paths, ["episode_index", "frame_index", "observation.state"])
    np.testing.assert_array_equal(episode, expected["episode_index"])
    np.testing.assert_array_equal(frame, expected["frame_index"])
    np.testing.assert_array_equal(values, np.stack(expected["observation.state"].to_numpy()))
    assert values.shape == (4, 2)
