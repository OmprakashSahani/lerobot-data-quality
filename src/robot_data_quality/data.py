"""Load the tabular part of a LeRobot v3 dataset from the Hugging Face Hub.

Only meta/info.json and data/*/*.parquet are downloaded; videos never are.
"""

import json
from collections.abc import Iterable, Sequence
from pathlib import Path

import pandas as pd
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
    commit = HfApi().dataset_info(repo_id, revision=revision).sha
    root = Path(
        snapshot_download(
            repo_id,
            repo_type="dataset",
            revision=commit,
            allow_patterns=["meta/info.json", "data/*/*.parquet"],
        )
    )
    info = json.loads((root / "meta" / "info.json").read_text())
    columns = list(BASE_COLUMNS) + [c for c in extra_columns if c not in BASE_COLUMNS]
    frames = read_frames(root.glob("data/*/*.parquet"), columns)
    return info, frames, commit
