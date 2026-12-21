"""Robustness of the stage-matched takeover test (analysis/03) to its two caveats.

Caveat 1: the task stage comes from the same nearest-neighbour lookup as the
distance, so it is least reliable for states far from every demo.
  A. stage = median task progress over the nearest frames of the 10 closest
     DIFFERENT demos, instead of the single nearest demo frame.
  B. keep only frames closer to the demos than the 90th percentile of the
     demos' leave-one-episode-out distance, where the nearest demo is a good
     match. Note: frames are filtered by distance and then distance is tested,
     so the distance range is narrowed by construction for both groups; the
     support row is the cleaner check here.
Caveat 2: the ordinary reference pool in the takeover-heavy stages is small
and may hold the easier moments of those stages.
  C. add the frames of rollouts with no takeover (clean_rollout) to the
     ordinary reference pool. This tests the pool's size and source; clean
     frames are also uninterrupted policy frames, so it does not remove a
     possible bias toward easier moments.
Each variation changes one thing relative to the baseline (= analysis/03).
The 95% CI of the mean percentile is a bootstrap over rollouts, not frames.
Writes results/robustness.csv (one row per variation and measure).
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
RADIUS = 0.45  # as in analysis/03
N_BINS = 20
MIN_ORDINARY = 50  # stage_matched_percentile's default
N_BOOT = 2000
SEED = 0
N_DEMOS_A = 10
FAR_PERCENTILE_B = 90
KEEP = ["pre_takeover", "ordinary"]
RESULTS = Path(__file__).resolve().parents[1] / "results"


def stage_bin(progress: np.ndarray) -> np.ndarray:
    return np.minimum((progress * N_BINS).astype(int), N_BINS - 1)


def bootstrap_ci(per_rollout: np.ndarray) -> tuple[float, float]:
    """95% interval for the mean, resampling rollouts (one value each) with replacement.

    The ordinary reference pool is held fixed, so this covers rollout-to-rollout
    variation only. A fresh generator per call keeps each row independent of row order.
    """
    rng = np.random.default_rng(SEED)
    picks = rng.integers(0, len(per_rollout), size=(N_BOOT, len(per_rollout)))
    low, high = np.percentile(per_rollout[picks].mean(axis=1), [2.5, 97.5])
    return low, high


def variation_rows(variant: str, name: str, df: pd.DataFrame, stage_column: str) -> list[dict]:
    """Stage-matched test for distance and support on one variation's frames."""
    is_pre = df["label"] == "pre_takeover"
    ordinary_per_bin = df.loc[df["label"] == "ordinary", stage_column].value_counts()
    ranked = is_pre & df[stage_column].map(ordinary_per_bin).fillna(0).ge(MIN_ORDINARY)
    rows = []
    for measure in ["distance", "support"]:
        pct = stage_matched_percentile(
            df[measure], df[stage_column], df["label"], df["episode_index"], MIN_ORDINARY
        )
        ci_low, ci_high = bootstrap_ci(pct.to_numpy())
        rows.append({
            "variant": variant,
            "variation": name,
            "measure": measure,
            "rollouts": len(pct),
            "mean_pct": pct.mean(),
            "ci_low": ci_low,
            "ci_high": ci_high,
            "median_pct": pct.median(),
            "wilcoxon_p": wilcoxon(pct - 0.5).pvalue,
            "pre_frames_ranked": int(ranked.sum()),
            "pre_frames": int(is_pre.sum()),
        })
    return rows


def main() -> None:
    info_r, rollouts, commit_r = load(
        ROLLOUTS.repo_id,
        extra_columns=("intervention", "control_phase"),
        revision=ROLLOUTS.revision,
    )
    rollouts["label"] = label_frames(rollouts, info_r["fps"])
    frames = rollouts[
        (rollouts["frame_index"] % STEP == 0)
        & rollouts["label"].isin(KEEP + ["clean_rollout"])
    ].reset_index(drop=True)

    _, demos, commit_d = load(DEMOS.repo_id, revision=DEMOS.revision)
    demos = demos[demos["frame_index"] % STEP == 0]
    index = DemoIndex(
        np.stack(demos["observation.state"].to_numpy()),
        demos["episode_index"],
        demos["frame_index"],
    )
    far_cut = np.percentile(index.leave_one_episode_out(), FAR_PERCENTILE_B)

    states = np.stack(frames["observation.state"].to_numpy())
    frames["distance"], _ = index.nearest(states)
    frames["support"] = index.support(states, RADIUS)
    frames["stage"] = stage_bin(index.task_progress(states))
    frames["stage_A"] = stage_bin(index.task_progress(states, n_demos=N_DEMOS_A))

    print(f"demos    {DEMOS.repo_id} @ {commit_d}")
    print(f"rollouts {ROLLOUTS.repo_id} @ {commit_r}")

    base = frames[frames["label"].isin(KEEP)]
    near = base[base["distance"] < far_cut]
    pooled = frames.assign(label=frames["label"].replace({"clean_rollout": "ordinary"}))

    moved = (base["stage_A"] - base["stage"]).abs().groupby(base["label"]).agg(
        lambda d: (d > 1).mean()
    )
    print(f"\nA: frames whose stage bin moves by more than 1 bin: "
          f"pre_takeover {moved['pre_takeover']:.1%}, ordinary {moved['ordinary']:.1%}")
    kept_b = near["label"].value_counts() / base["label"].value_counts()
    print(f"B: cut-off = {FAR_PERCENTILE_B}th pct of demo leave-one-out distance = {far_cut:.3f}; "
          f"frames kept: pre_takeover {kept_b['pre_takeover']:.1%}, "
          f"ordinary {kept_b['ordinary']:.1%}")
    band = pooled["stage"].between(11, 14) & (pooled["label"] == "ordinary")
    print(f"C: ordinary reference frames in stage bins 11-14: "
          f"{(base['stage'].between(11, 14) & (base['label'] == 'ordinary')).sum()} "
          f"-> {band.sum()}  (all bins: {(base['label'] == 'ordinary').sum()} "
          f"-> {(pooled['label'] == 'ordinary').sum()})")

    rows = (
        variation_rows("baseline", "baseline (= 03)", base, "stage")
        + variation_rows("A", f"A. stage from {N_DEMOS_A} demos", base, "stage_A")
        + variation_rows("B", f"B. distance < {far_cut:.3f}", near, "stage")
        + variation_rows("C", "C. + clean rollouts", pooled, "stage")
    )
    table = pd.DataFrame(rows)
    shown = pd.DataFrame({
        "variation": table["variation"],
        "measure": table["measure"],
        "rollouts": table["rollouts"],
        "mean pct": table["mean_pct"].map("{:.3f}".format),
        "95% CI (mean)": [f"[{lo:.3f}, {hi:.3f}]" for lo, hi in zip(table["ci_low"], table["ci_high"])],
        "median pct": table["median_pct"].map("{:.3f}".format),
        "Wilcoxon p": table["wilcoxon_p"].map("{:.2g}".format),
        "pre frames ranked": [f"{r}/{n}" for r, n in zip(table["pre_frames_ranked"], table["pre_frames"])],
    })
    print("\nStage-matched percentile of pre_takeover frames (0.5 = like ordinary driving):")
    print(shown.to_string(index=False))

    RESULTS.mkdir(exist_ok=True)
    table.to_csv(RESULTS / "robustness.csv", index=False, float_format="%.6g")
    print(f"\nwrote {RESULTS / 'robustness.csv'}")


if __name__ == "__main__":
    main()
