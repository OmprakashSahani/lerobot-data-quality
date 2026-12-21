"""Explore human takeovers in the DAgger rollouts."""

import numpy as np
import pandas as pd

from robot_data_quality.data import load
from robot_data_quality.datasets import ROLLOUTS
from robot_data_quality.takeovers import takeover_onsets

REPO_ID = ROLLOUTS.repo_id


def main() -> None:
    info, df, commit = load(
        REPO_ID, extra_columns=("intervention", "control_phase"), revision=ROLLOUTS.revision
    )
    fps = info["fps"]
    n_rollouts = df["episode_index"].nunique()
    print(f"== {REPO_ID} @ {commit}  ({n_rollouts} rollouts, {fps} fps)\n")

    print("control_phase vs intervention (frames):")
    print(pd.crosstab(df["control_phase"], df["intervention"], margins=True), "\n")

    onsets = takeover_onsets(df)
    is_onset = np.zeros(len(df), dtype=bool)
    is_onset[onsets] = True

    per_rollout = (
        pd.Series(is_onset).groupby(df["episode_index"]).sum()  # includes rollouts with 0
    )
    with_takeover = int((per_rollout > 0).sum())
    print(f"rollouts with >= 1 takeover: {with_takeover} / {n_rollouts}")
    print(f"total takeovers:             {len(onsets)}")
    print(f"takeovers per rollout:       mean {per_rollout.mean():.2f}, max {per_rollout.max()}\n")

    # Number each run by its onset; every intervention frame belongs to the latest onset.
    run_id = np.cumsum(is_onset)
    active = df["intervention"].to_numpy(dtype=bool)
    durations_s = pd.Series(run_id[active]).value_counts().to_numpy() / fps
    p10, p50, p90 = np.percentile(durations_s, [10, 50, 90])
    print("takeover duration (s):")
    print(f"  median {p50:.2f}   10th pct {p10:.2f}   90th pct {p90:.2f}")
    print(f"  (min {durations_s.min():.2f}, max {durations_s.max():.2f}, n {len(durations_s)})")


if __name__ == "__main__":
    main()
