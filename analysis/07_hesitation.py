"""Does the policy slow down or hover just before a human takeover?

Right-arm speed = change in right_joint_1..6 (state indices 7-12) per second,
each joint scaled by the demos' standard deviation (as in DemoIndex), as a
backward difference over 0.1 s. Compared with ordinary policy driving at the
same task stage (nearest demo frame, 20 bins, as in analysis/03).

Main test (declared before running): the stage-matched percentile of right-arm
speed in the 2 s before a takeover, one mean per rollout, Wilcoxon against
0.5 at a Bonferroni level of 0.05 / 9 (nine tests so far in this project).
Supporting numbers (intervals only, no test): the share of "hovering" frames
(speed below the 10th percentile of demo speed at the same stage), and the
longest hovering stretch in the 5 s before onset vs matched ordinary moments.

Hover measure FAILED its sanity check: episode 8 (onset 18.78 s), which hovered
above the tray slot for about 3 s in the video, scores 0.0 s. Its speed there
(about 0.13-0.6 sd/s) is not below the demo 10th percentile at that stage
(0.08-0.12), because the demos are just as slow at the slot (median 0.29-0.37).
What stands out is the length of the slow phase, not its speed. Treat the
hover numbers as unvalidated; a duration-based measure is planned.

Stage caveat (as in 06): the stage comes from the nearest demo frame.
Writes results/hesitation.csv.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from robot_data_quality.coverage import DemoIndex
from robot_data_quality.data import load
from robot_data_quality.datasets import DEMOS, ROLLOUTS
from robot_data_quality.motion import joint_speed
from robot_data_quality.stats import bootstrap_ci, stage_matched_shares
from robot_data_quality.takeovers import (
    label_frames,
    stage_matched_percentile,
    takeover_onsets,
)

RESULTS = Path(__file__).resolve().parents[1] / "results"
RIGHT_JOINTS = list(range(7, 13))  # right_joint_1..6
LAG_S = 0.1
PRE_TAKEOVER_S = 2.0
STEP, N_BINS, MIN_ORDINARY = 5, 20, 50  # 10 Hz, as in analysis/03
HOVER_PERCENTILE = 10
WINDOW_S = 5.0  # for the longest hovering stretch
K_MATCH = 5
N_BOOT, SEED = 2000, 0
N_TESTS = 9
ALPHA = 0.05 / N_TESTS
EXAMPLE = (8, 18.78)  # episode 8 hovered above the tray slot (seen in the video)


def stage_bin(progress) -> np.ndarray:
    return np.minimum((np.asarray(progress) * N_BINS).astype(int), N_BINS - 1)


def longest_run(flags: np.ndarray) -> int:
    best = run = 0
    for f in flags:
        run = run + 1 if f else 0
        best = max(best, run)
    return best


def main() -> None:
    info_d, demos, commit_d = load(DEMOS.repo_id, revision=DEMOS.revision)
    info_r, rollouts, commit_r = load(ROLLOUTS.repo_id, extra_columns=("intervention", "control_phase"),
                                      revision=ROLLOUTS.revision)
    fps = info_r["fps"]
    lag = int(round(LAG_S * fps))
    print(f"demos    {DEMOS.repo_id} @ {commit_d}")
    print(f"rollouts {ROLLOUTS.repo_id} @ {commit_r}")
    rows: list[dict] = []

    # Demo index (10 Hz) for the stage lookup and the per-joint scale.
    demos10_mask = (demos["frame_index"] % STEP == 0).to_numpy()
    demos10 = demos[demos10_mask]
    index = DemoIndex(np.stack(demos10["observation.state"].to_numpy()),
                      demos10["episode_index"], demos10["frame_index"])
    scale = index.std[RIGHT_JOINTS]

    # Hover thresholds: 10th percentile of demo speed per stage bin (own progress).
    demo_speed = joint_speed(np.stack(demos["observation.state"].to_numpy())[:, RIGHT_JOINTS],
                             demos["episode_index"], scale, info_d["fps"], lag)[demos10_mask]
    demo_bin = stage_bin(index.progress)
    hover_threshold = np.array([
        np.nanpercentile(demo_speed[demo_bin == b], HOVER_PERCENTILE) for b in range(N_BINS)
    ])
    for b, thr in enumerate(hover_threshold):
        rows.append(dict(section="demo_hover_threshold", metric=f"p{HOVER_PERCENTILE}_speed",
                         group=f"bin {b} ({b * 5}-{b * 5 + 5}%)", value=thr,
                         n=int(np.sum((demo_bin == b) & ~np.isnan(demo_speed)))))

    # Rollouts: labels, speed at 50 Hz, then 10 Hz frames with a stage.
    rollouts["label"] = label_frames(rollouts, fps, pre_takeover_s=PRE_TAKEOVER_S)
    rollouts["speed"] = joint_speed(np.stack(rollouts["observation.state"].to_numpy())[:, RIGHT_JOINTS],
                                    rollouts["episode_index"], scale, fps, lag)
    rollouts["row"] = np.arange(len(rollouts))
    r10 = rollouts[rollouts["frame_index"] % STEP == 0].copy()
    r10["stage_bin"] = stage_bin(index.task_progress(np.stack(r10["observation.state"].to_numpy())))
    r10["hover"] = r10["speed"] < hover_threshold[r10["stage_bin"]]

    # Ordinary and pre_takeover frames must be policy control only.
    for label in ["ordinary", "pre_takeover"]:
        sub = rollouts[rollouts["label"] == label]
        assert not sub["intervention"].any() and (sub["control_phase"] == 0).all(), label
        print(f"{label:13s}: {len(sub)} frames at 50 Hz, all control_phase 0 "
              f"(intervention False): {(sub['control_phase'] == 0).all()}")

    kept = r10[r10["label"].isin(["pre_takeover", "ordinary"]) & r10["speed"].notna()]
    counts = kept.groupby("label")["episode_index"].agg(["size", "nunique"])
    print(f"\nkept at 10 Hz: pre_takeover {counts.loc['pre_takeover', 'size']} frames in "
          f"{counts.loc['pre_takeover', 'nunique']} rollouts, ordinary "
          f"{counts.loc['ordinary', 'size']} frames in {counts.loc['ordinary', 'nunique']} rollouts")

    # Main test: stage-matched percentile of speed.
    pct = stage_matched_percentile(kept["speed"], kept["stage_bin"], kept["label"],
                                   kept["episode_index"], MIN_ORDINARY)
    ci_low, ci_high = bootstrap_ci(pct.to_numpy(), n_boot=N_BOOT, seed=SEED)
    p_value = wilcoxon(pct - 0.5).pvalue
    rows.append(dict(section="main", metric="speed_stage_matched_percentile", group="mean",
                     value=pct.mean(), ci_low=ci_low, ci_high=ci_high, n=len(pct),
                     note="ci = bootstrap over rollouts"))
    rows.append(dict(section="main", metric="speed_stage_matched_percentile", group="median",
                     value=pct.median(), n=len(pct)))
    rows.append(dict(section="main", metric="speed_wilcoxon_p", group="vs 0.5", value=p_value,
                     note=f"Bonferroni alpha = 0.05/{N_TESTS} = {ALPHA:.4f}"))

    # Supporting: hover share, stage-matched.
    pre_share, ord_share, diffs = stage_matched_shares(
        kept["hover"], kept["stage_bin"], kept["label"], kept["episode_index"],
        n_bins=N_BINS, min_ordinary=MIN_ORDINARY, n_boot=N_BOOT, seed=SEED,
    )
    h_low, h_high = np.nanpercentile(diffs, [2.5, 97.5])
    rows.append(dict(section="supporting", metric="hover_share", group="pre_takeover", value=pre_share))
    rows.append(dict(section="supporting", metric="hover_share", group="ordinary_stage_matched",
                     value=ord_share))
    rows.append(dict(section="supporting", metric="hover_share", group="difference",
                     value=pre_share - ord_share, ci_low=h_low, ci_high=h_high,
                     note="bootstrap over rollouts"))

    # Supporting: longest hovering stretch in the WINDOW_S before onset (10 Hz,
    # policy frames only), vs matched ordinary moments at the same stage.
    onsets = takeover_onsets(rollouts)
    pre10 = r10[r10["label"] == "pre_takeover"]
    ordinary10 = kept[kept["label"] == "ordinary"]
    by_episode = {ep: g for ep, g in r10.groupby("episode_index")}
    window = int(round(WINDOW_S * fps))
    rng = np.random.default_rng(SEED)

    def stretch_s(ep: int, anchor_row: int) -> float:
        g = by_episode[ep]
        w = g[(g["row"] >= anchor_row - window) & (g["row"] < anchor_row)]
        w = w[~w["intervention"]]
        return longest_run(w["hover"].to_numpy()) * STEP / fps

    take_s, match_s, event_ep, example_s = [], [], [], None
    for onset in onsets:
        ep = int(rollouts["episode_index"].iat[onset])
        before = pre10[(pre10["episode_index"] == ep) & (pre10["row"] < onset)]
        if before.empty:
            continue
        pool = ordinary10[ordinary10["stage_bin"] == before["stage_bin"].iat[-1]]
        if pool.empty:
            continue
        take_s.append(stretch_s(ep, onset))
        event_ep.append(ep)
        picks = pool.iloc[rng.choice(len(pool), size=K_MATCH, replace=len(pool) < K_MATCH)]
        match_s.append([stretch_s(int(e), int(r)) for e, r in zip(picks["episode_index"], picks["row"])])
        if ep == EXAMPLE[0] and abs(rollouts["frame_index"].iat[onset] / fps - EXAMPLE[1]) < 0.05:
            example_s = take_s[-1]
    take_s, match_s, event_ep = np.array(take_s), np.array(match_s), np.array(event_ep)
    groups = [np.flatnonzero(event_ep == r) for r in np.unique(event_ep)]
    boot = []
    for _ in range(N_BOOT):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        boot.append(np.median(take_s[idx]) - np.median(match_s[idx]))
    s_low, s_high = np.percentile(boot, [2.5, 97.5])
    rows.append(dict(section="supporting", metric="longest_hover_s_in_5s", group="takeover",
                     value=np.median(take_s), n=len(take_s), note="median"))
    rows.append(dict(section="supporting", metric="longest_hover_s_in_5s", group="matched_ordinary",
                     value=np.median(match_s), n=match_s.size, note="median"))
    rows.append(dict(section="supporting", metric="longest_hover_s_in_5s", group="difference",
                     value=np.median(take_s) - np.median(match_s), ci_low=s_low, ci_high=s_high,
                     note="bootstrap over rollouts"))
    rows.append(dict(section="example", metric="longest_hover_s_in_5s",
                     group=f"episode {EXAMPLE[0]} onset {EXAMPLE[1]} s", value=example_s))

    # Short table.
    print(f"\nMAIN  right-arm speed, last {PRE_TAKEOVER_S:.0f} s before takeover vs ordinary, same stage")
    print(f"      stage-matched percentile: mean {pct.mean():.3f} [{ci_low:.3f}, {ci_high:.3f}], "
          f"median {pct.median():.3f}, {len(pct)} rollouts")
    print(f"      Wilcoxon vs 0.5: p = {p_value:.2g}   (Bonferroni level 0.05/{N_TESTS} = {ALPHA:.4f})")
    print("      below 0.5 = slower before takeovers")
    print("\nsupporting (intervals only):")
    print(f"  hover share (speed < demo p{HOVER_PERCENTILE} at stage): pre_takeover {pre_share:.1%}, "
          f"ordinary {ord_share:.1%}, difference {pre_share - ord_share:+.1%} "
          f"[{h_low:+.1%}, {h_high:+.1%}]")
    print(f"  longest hover in the {WINDOW_S:.0f} s before: takeovers median {np.median(take_s):.1f} s "
          f"(n {len(take_s)}), matched ordinary {np.median(match_s):.1f} s (n {match_s.size}), "
          f"difference {np.median(take_s) - np.median(match_s):+.1f} s [{s_low:+.1f}, {s_high:+.1f}]")
    print(f"  episode {EXAMPLE[0]}, onset {EXAMPLE[1]} s: longest hover {example_s} s")

    RESULTS.mkdir(exist_ok=True)
    pd.DataFrame(rows, columns=["section", "metric", "group", "value", "ci_low", "ci_high", "n", "note"]
                 ).to_csv(RESULTS / "hesitation.csv", index=False, float_format="%.6g")
    print(f"\nwrote {RESULTS / 'hesitation.csv'}")


if __name__ == "__main__":
    main()
