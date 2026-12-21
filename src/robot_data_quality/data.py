"""Load the tabular part of a LeRobot v3 dataset from the Hugging Face Hub.

Only meta/info.json and data/*/*.parquet are downloaded; videos never are.
"""

import json
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfApi, snapshot_download

BASE_COLUMNS = ("episode_index", "frame_index", "observation.state", "action")
SORT_COLUMNS = ["episode_index", "frame_index"]


def read_frames(paths: Iterable[str | Path], columns: Sequence[str]) -> pd.DataFrame:
    """Read only `columns` from each parquet file, concatenate, sort by episode and frame."""
    frames = [pd.read_parquet(p, columns=list(columns)) for p in sorted(paths)]
    if not frames:
        raise FileNotFoundError("no parquet files given")
    df = pd.concat(frames, ignore_index=True)
    return df.sort_values(SORT_COLUMNS, kind="stable").reset_index(drop=True)


def load(
    repo_id: str, extra_columns: Sequence[str] = (), revision: str = "main"
) -> tuple[dict, pd.DataFrame, str]:
    """Download and read a LeRobot v3 dataset's tables.

    Returns (info, frames, commit_hash). `revision` may be a branch, tag or
    commit hash; it is resolved to an exact commit hash before downloading,
    so the returned hash names exactly the files that were read.
    """
    root, commit = _download(repo_id, revision)
    info = json.loads((root / "meta" / "info.json").read_text())
    columns = list(BASE_COLUMNS) + [c for c in extra_columns if c not in BASE_COLUMNS]
    frames = read_frames(root.glob("data/*/*.parquet"), columns)
    return info, frames, commit


def _download(repo_id: str, revision: str) -> tuple[Path, str]:
    commit = HfApi().dataset_info(repo_id, revision=revision).sha
    root = Path(
        snapshot_download(
            repo_id,
            repo_type="dataset",
            revision=commit,
            allow_patterns=["meta/info.json", "data/*/*.parquet"],
        )
    )
    return root, commit


def read_arrays(paths: Iterable[str | Path], column: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(episode_index, frame_index, values) sorted by episode and frame; values is
    one float array of shape (frames, dims). Much lighter than read_frames for
    large datasets, which keeps one Python object per frame."""
    tables = [pq.read_table(p, columns=["episode_index", "frame_index", column]) for p in sorted(paths)]
    if not tables:
        raise FileNotFoundError("no parquet files given")
    table = pa.concat_tables(tables)
    episode = table["episode_index"].to_numpy()
    frame = table["frame_index"].to_numpy()
    values = np.asarray(table[column].combine_chunks().flatten(), dtype=float).reshape(len(table), -1)
    order = np.lexsort((frame, episode))
    return episode[order], frame[order], values[order]


def load_arrays(
    repo_id: str, column: str = "observation.state", revision: str = "main"
) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray, str]:
    """Like load(), for one vector column: (info, episode, frame, values, commit_hash)."""
    root, commit = _download(repo_id, revision)
    info = json.loads((root / "meta" / "info.json").read_text())
    episode, frame, values = read_arrays(root.glob("data/*/*.parquet"), column)
    return info, episode, frame, values, commit


def rollout_sessions(repo_id: str, revision: str) -> tuple[pd.DataFrame, dict]:
    """Recording session and original episode number ("segment") of each
    exported episode, from meta/info.json -> dm_export_selection, plus the
    export options. Exported episode i is taken to be the i-th list entry."""
    root = Path(snapshot_download(repo_id, repo_type="dataset", revision=revision,
                                  allow_patterns=["meta/info.json"]))
    selection = json.loads((root / "meta" / "info.json").read_text())["dm_export_selection"]
    df = pd.DataFrame(selection["episodes"])
    df["session"] = df["dataset"].str.extract(r"(\d{8}_\d{6})$")[0]
    df["segment"] = df["segment"].str.removeprefix("episode-").astype(int)
    df.index.name = "episode_index"
    return df[["session", "segment"]], selection["options"]
