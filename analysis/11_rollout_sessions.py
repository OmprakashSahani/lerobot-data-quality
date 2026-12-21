"""Recording sessions of the rollouts, from the export metadata (no videos).

meta/info.json -> dm_export_selection records how the rollout dataset was
exported: the source sessions (named by date and time), the original episode
number ("segment") of each exported episode, and the export options. Only
rollouts rated 3-5 were kept (include_qualities), so original segments are
missing inside sessions. Prints per session: episodes kept, segment range and
missing segments, counted from segment 0 (where every session's numbering
starts) to the last kept; any after the last kept cannot be seen, so this is
a lower bound.

Assumes exported episode i is the i-th entry of the episode list; segments
rise within each session in that order, which is consistent with it.
"""

import json
from pathlib import Path

import pandas as pd
from huggingface_hub import snapshot_download

from robot_data_quality.datasets import ROLLOUTS


def sessions() -> pd.DataFrame:
    """One row per exported rollout episode: session, segment."""
    root = Path(snapshot_download(ROLLOUTS.repo_id, repo_type="dataset", revision=ROLLOUTS.revision,
                                  allow_patterns=["meta/info.json"]))
    selection = json.loads((root / "meta" / "info.json").read_text())["dm_export_selection"]
    df = pd.DataFrame(selection["episodes"])
    df["session"] = df["dataset"].str.extract(r"(\d{8}_\d{6})$")[0]
    df["segment"] = df["segment"].str.removeprefix("episode-").astype(int)
    df.index.name = "episode_index"
    return df[["session", "segment"]], selection["options"]


def main() -> None:
    df, options = sessions()
    print(f"export kept qualities {options['include_qualities']}, unrated included: "
          f"{options['include_unrated']}")
    print(f"{'session':16s} {'kept':>4s} {'segments':>9s} {'missing':>7s}")
    missing_total = 0
    for session, g in df.groupby("session", sort=False):
        missing = g["segment"].max() + 1 - len(g)  # segments 0..max, minus those kept
        missing_total += missing
        print(f"{session:16s} {len(g):4d} {g['segment'].min():4d}-{g['segment'].max():<4d} {missing:7d}")
    print(f"{len(df)} episodes in {df['session'].nunique()} sessions; at least {missing_total} "
          f"rollouts missing from inside sessions")


if __name__ == "__main__":
    main()
