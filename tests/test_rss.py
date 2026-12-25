import numpy as np
import pandas as pd
import pytest

from robot_data_quality.rss import (MODE, NO_LABEL, STATE, Run, Takeover, commander_takeovers, label_runs, mask_path,
                                    path_dates, path_versions, read_episode, read_motion, run_start, verdict)


def _mode(*spans: tuple[str, int]) -> np.ndarray:
    return np.concatenate([np.full(n, name, dtype=object) for name, n in spans])


def _write(tmp_path):
    path = tmp_path / "episode_000000.parquet"
    pd.DataFrame({"observation.state": [[1.0], [2.0], [3.0]], "action": [[1.0], [2.0], [3.0]],
                  "frame_index": [2, 0, 1], MODE: ["teleop", "inference", "inference"],
                  "subtask": ["pick", None, ""]}).to_parquet(path)
    return path


def test_read_episode_sorts_fills_and_never_returns_state_or_action(tmp_path):
    out = read_episode(_write(tmp_path))
    assert set(out) == {"frame_index", MODE, "subtask"}  # no reward column: simply absent
    assert out["frame_index"].tolist() == [0, 1, 2]
    assert out["subtask"].tolist() == [NO_LABEL, NO_LABEL, "pick"]


@pytest.mark.parametrize("column", ["observation.state", "action", "task_index"])
def test_read_episode_refuses_other_columns(tmp_path, column):
    with pytest.raises(ValueError, match="not allowed"):
        read_episode(_write(tmp_path), ["frame_index", column])


def test_read_motion_sorts_the_state_and_never_returns_the_action(tmp_path):
    path = tmp_path / "e.parquet"
    pd.DataFrame({STATE: [[2.0, 20.0], [0.0, 0.5], [1.0, 10.0]], "action": [[9.0]] * 3, "episode_index": [4] * 3,
                  "frame_index": [2, 0, 1], MODE: ["teleop", "inference", "inference"]}).to_parquet(path)
    out = read_motion(path)
    assert set(out) == {"episode_index", "frame_index", MODE, STATE}
    assert out[STATE].tolist() == [[0.0, 0.5], [1.0, 10.0], [2.0, 20.0]]
    assert out[MODE].tolist() == ["inference", "inference", "teleop"]


def test_label_runs_and_run_start():
    labels = _mode(("a", 2), ("b", 3), ("a", 1))
    assert label_runs(labels) == [Run("a", 0, 2), Run("b", 2, 5), Run("a", 5, 6)]
    assert [run_start(labels, i) for i in (0, 1, 4, 5)] == [0, 0, 2, 5]
    assert label_runs([]) == []


def test_commander_takeovers():
    mode = _mode(("inference", 10), ("pre_teleop", 3), ("teleop", 5), ("inference", 4), ("teleop", 2))
    assert commander_takeovers(mode) == [Takeover(0, 10, 13), Takeover(18, 22, 22)]


def test_commander_takeovers_ignores_other_patterns():
    assert commander_takeovers(_mode(("teleop", 5), ("inference", 5))) == []  # starts under human control
    assert commander_takeovers(_mode(("inference", 5), ("pre_teleop", 2), ("inference", 5))) == []
    assert commander_takeovers(_mode(("inference", 5), ("restore", 2), ("teleop", 5))) == []
    assert commander_takeovers(_mode(("inference", 5), ("pre_teleop", 2))) == []


def test_path_dates_and_versions():
    path = "/x/pi05_v2/ckpt_30000/2026-03-14/run_20260315_101112.mcap"
    assert path_dates(path) == {"2026-03-14", "2026-03-15"}
    assert path_versions(path) == {"v2", "ckpt30000"}
    assert path_versions("/x/eve2/dev3/a.mcap") == set()  # not a separate version part


def test_mask_path_hides_names_and_numbers():
    masked = mask_path("/home/jane/Data/pi05_jane2/2026-03-14/failure_12.mcap")
    assert masked == "/<word>/<word>/data/pi05_<word>/<date>/failure_<num>.mcap"


def test_verdict():
    good, bad = {"a": True, "b": True}, {"a": True, "b": False}
    assert verdict(good, "same") == "USABLE"
    assert verdict(good, "unclear") == "UNCLEAR"
    assert verdict(good, "different") == "NOT USABLE"
    assert verdict(bad, "same") == verdict(bad, "unclear") == "NOT USABLE"
    with pytest.raises(ValueError):
        verdict(good, "maybe")
