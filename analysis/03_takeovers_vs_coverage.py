"""Are frames just before a takeover farther from the demos than ordinary driving?

Compares pre_takeover frames (<= 1 s before a takeover) with ordinary policy
frames, first naively, then matched by task stage, with one value per rollout.
Writes results/stage_shares.csv (share of frames per 5% task-stage bin).
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from robot_data_quality.coverage import DemoIndex
from robot_data_quality.data import load
from robot_data_quality.datasets import DEMOS, ROLLOUTS
from robot_data_quality.takeovers import label_frames, stage_matched_percentile

STEP = 5  # 50 Hz -> 10 Hz
RADIUS = 0.45  # demos' median leave-one-episode-out distance (analysis/02_check_coverage.py)
N_BINS = 20
KEEP = ["pre_takeover", "ordinary"]
RESULTS = Path(__file__).resolve().parents[1] / "results"


def main() -> None:
    info_r, rollouts, commit_r = load(
        ROLLOUTS.repo_id,
        extra_columns=("intervention", "control_phase"),
        revision=ROLLOUTS.revision,
    )
    rollouts["label"] = label_frames(rollouts, info_r["fps"])
    kept = rollouts[
        (rollouts["frame_index"] % STEP == 0) & rollouts["label"].isin(KEEP)
    ].reset_index(drop=True)

    _, demos, commit_d = load(DEMOS.repo_id, revision=DEMOS.revision)
    demos = demos[demos["frame_index"] % STEP == 0]
    index = DemoIndex(
        np.stack(demos["observation.state"].to_numpy()),
        demos["episode_index"],
        demos["frame_index"],
    )

    states = np.stack(kept["observation.state"].to_numpy())
    kept["distance"], _ = index.nearest(states)
    kept["support"] = index.support(states, RADIUS)
    kept["progress"] = index.task_progress(states)
    kept["stage_bin"] = np.minimum((kept["progress"] * N_BINS).astype(int), N_BINS - 1)

    print(f"demos    {DEMOS.repo_id} @ {commit_d}")
    print(f"rollouts {ROLLOUTS.repo_id} @ {commit_r}")
    counts = kept.groupby("label")["episode_index"].agg(["size", "nunique"])
    print("kept frames at 10 Hz:")
    for label in KEEP:
        print(f"  {label:13s} {counts.loc[label, 'size']:6d} frames "
              f"in {counts.loc[label, 'nunique']} rollouts")

    # 1. Naive: per rollout, mean distance before takeover vs in ordinary driving.
    per_rollout = kept.groupby(["episode_index", "label"])["distance"].mean().unstack()
    both = per_rollout.dropna(subset=KEEP)
    higher = (both["pre_takeover"] > both["ordinary"]).mean()
    print("\n1. NAIVE (no stage matching), mean distance per rollout:")
    print(f"   rollouts with both kinds of frames: {len(both)}")
    for stat in ["mean", "median"]:
        print(f"   {stat:6s} over rollouts: pre_takeover {both['pre_takeover'].agg(stat):.3f}, "
              f"ordinary {both['ordinary'].agg(stat):.3f}")
    print(f"   share of rollouts where pre_takeover is farther: {higher:.1%}")

    # 2. Stage-matched percentile, one value per rollout, Wilcoxon against 0.5.
    ordinary_per_bin = kept.loc[kept["label"] == "ordinary", "stage_bin"].value_counts()
    pre = kept["label"] == "pre_takeover"
    usable = pre & kept["stage_bin"].map(ordinary_per_bin).fillna(0).ge(50)
    print("\n2. STAGE-MATCHED percentile among ordinary frames in the same stage bin")
    print(f"   pre_takeover frames in bins with >= 50 ordinary frames: "
          f"{usable.sum()} / {pre.sum()}")
    for column in ["distance", "support"]:
        pct = stage_matched_percentile(
            kept[column], kept["stage_bin"], kept["label"], kept["episode_index"]
        )
        test = wilcoxon(pct - 0.5)  # two-sided; rollouts exactly at 0.5 are dropped
        print(f"   {column:8s}: {len(pct)} rollouts, median {pct.median():.3f}, "
              f"mean {pct.mean():.3f}, at exactly 0.5: {(pct == 0.5).sum()}, "
              f"Wilcoxon W = {test.statistic:.0f}, p = {test.pvalue:.2g}")

    # 3. Where in the task do the two kinds of frames sit?
    in_band = kept["stage_bin"].between(10, 14)
    share = in_band.groupby(kept["label"]).mean()
    print("\n3. share of frames in stage bins 10-14 (50-75% of the task):")
    for label in KEEP:
        print(f"   {label:13s} {share[label]:.1%}")
    print("\n   share of frames per stage bin:")
    table = pd.crosstab(kept["stage_bin"], kept["label"], normalize="columns")[KEEP]
    print((table * 100).round(1).to_string())

    table = table.reindex(range(N_BINS), fill_value=0.0)
    table.index.name = "stage_bin"
    table.insert(0, "stage_start_pct", table.index * 100 // N_BINS)
    table.insert(1, "stage_end_pct", (table.index + 1) * 100 // N_BINS)
    RESULTS.mkdir(exist_ok=True)
    table.to_csv(RESULTS / "stage_shares.csv", float_format="%.6f")
    print(f"\n   wrote {RESULTS / 'stage_shares.csv'}")


if __name__ == "__main__":
    main()
