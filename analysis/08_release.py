"""Does the right gripper release the part just before a human takeover?

Release rule (right gripper state, index 13): at frame c the gripper was
closed (state > threshold) for the 0.2 s before c and is open (state <=
threshold) for the 0.2 s from c. The threshold is half the demos' right
holding level (about 0.41): the demo gripper sits at 0 or at its holding
plateau and passes the midpoint within a fraction of a second, and the
midpoint stays clear of both holding levels (about 0.82 in the demos, 0.87 in
the rollouts, a calibration difference). A moment "has a release" if such a c
lies in the 2 s before it AND its 0.2 s confirmation also ends before it, so
only frames before the takeover onset are used; the same rule applies to
ordinary moments. The release frame c must be under policy control.

Sanity gate (before any test): episode 8, takeover at 18.78 s, released the
part about 1 s before onset (seen in analysis/07). If it does not count as a
release, the script stops.

Main test (declared before running): per rollout, the share of its takeovers
with a release minus the expected share, where the expected rate for a
takeover is the share of ALL ordinary 10 Hz moments in the same stage bin that
have a release by the same rule. Wilcoxon signed-rank against 0, Bonferroni
level 0.05 / 10 (ten tests in this project so far).

Supporting numbers (intervals only, no test):
- Where the extra speed of analysis/07 sits: stage-matched speed percentile in
  0-0.5 s vs 0.5-2 s before onset, and in 0.25 s steps. If it is only in the
  last tenths of a second, the intervention flag may lag behind the moment the
  human started moving the robot.
- Duration-based hover: the longest stretch below the demo MEDIAN speed at the
  stage in the 5 s before onset. Checked on episode 8 first (declared pass:
  at least 1.5 s, half the ~3 s seen in the video); the comparison is only
  computed if it passes.

Stage caveat (as in 06): the stage comes from the nearest demo frame.
Writes results/release.csv.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from robot_data_quality.coverage import DemoIndex
from robot_data_quality.data import load
from robot_data_quality.datasets import DEMOS, ROLLOUTS
from robot_data_quality.handover import gripper_releases
from robot_data_quality.motion import joint_speed
from robot_data_quality.stats import bootstrap_ci
from robot_data_quality.takeovers import (
    label_frames,
    stage_matched_percentile,
    takeover_onsets,
    time_to_onset,
)

RESULTS = Path(__file__).resolve().parents[1] / "results"
RIGHT_GRIPPER = 13
RIGHT_JOINTS = list(range(7, 13))
MIN_S = 0.2  # closed before / open after the release
PRE_S = 2.0  # window before onset
STEP, N_BINS, MIN_ORDINARY = 5, 20, 50  # 10 Hz, as in analysis/03
LAG_S = 0.1  # speed, as in analysis/07
HOVER_WINDOW_S = 5.0
HOVER_PASS_S = 1.5
N_BOOT, SEED = 2000, 0
N_TESTS = 10
ALPHA = 0.05 / N_TESTS
EXAMPLE = (8, 18.78)


def stage_bin(progress) -> np.ndarray:
    return np.minimum((np.asarray(progress) * N_BINS).astype(int), N_BINS - 1)


def longest_run(flags) -> int:
    best = run = 0
    for f in flags:
        run = run + 1 if f else 0
        best = max(best, run)
    return best


def rollout_bootstrap(groups: list[np.ndarray], stat, rng) -> np.ndarray:
    """stat(idx) over N_BOOT resamples of rollouts (each group = one rollout's rows)."""
    out = []
    for _ in range(N_BOOT):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        out.append(stat(idx))
    return np.array(out)


def main() -> None:
    info_d, demos, commit_d = load(DEMOS.repo_id, revision=DEMOS.revision)
    info_r, rollouts, commit_r = load(ROLLOUTS.repo_id, extra_columns=("intervention", "control_phase"),
                                      revision=ROLLOUTS.revision)
    fps = info_r["fps"]
    print(f"demos    {DEMOS.repo_id} @ {commit_d}")
    print(f"rollouts {ROLLOUTS.repo_id} @ {commit_r}")
    rows: list[dict] = []

    demo_right = np.stack(demos["observation.state"].to_numpy())[:, RIGHT_GRIPPER]
    threshold = np.median(demo_right[demo_right > 0.7]) / 2
    min_frames = int(round(MIN_S * fps))
    window = int(round(PRE_S * fps))
    print(f"release threshold (half the demo right holding level): {threshold:.3f}; "
          f"closed {MIN_S} s before, open {MIN_S} s after")
    rows.append(dict(section="setup", metric="release_threshold", group="right", value=threshold))

    # All releases in the rollouts, as global row positions, under policy control.
    state = np.stack(rollouts["observation.state"].to_numpy())
    episode = rollouts["episode_index"].to_numpy()
    human = rollouts["intervention"].to_numpy(dtype=bool)
    starts = np.flatnonzero(np.r_[True, episode[1:] != episode[:-1]])
    stops = np.r_[starts[1:], len(episode)]
    releases = np.concatenate([
        start + gripper_releases(state[start:stop, RIGHT_GRIPPER], threshold, min_frames)
        for start, stop in zip(starts, stops)
    ])
    releases = np.sort(releases[~human[releases]])

    def has_release(anchor: int) -> bool:
        """A release c with anchor - window <= c and c + min_frames <= anchor, same episode."""
        lo = np.searchsorted(releases, anchor - window, side="left")
        hi = np.searchsorted(releases, anchor - min_frames, side="right")
        return bool(np.any(episode[releases[lo:hi]] == episode[anchor]))

    # Labels, stage at 10 Hz, takeovers with their stage.
    rollouts["label"] = label_frames(rollouts, fps, pre_takeover_s=PRE_S)
    rollouts["to_onset_s"] = time_to_onset(rollouts, fps)
    rollouts["row"] = np.arange(len(rollouts))
    demos10_mask = (demos["frame_index"] % STEP == 0).to_numpy()
    demos10 = demos[demos10_mask]
    index = DemoIndex(np.stack(demos10["observation.state"].to_numpy()),
                      demos10["episode_index"], demos10["frame_index"])
    r10 = rollouts[rollouts["frame_index"] % STEP == 0].copy()
    r10["stage_bin"] = stage_bin(index.task_progress(np.stack(r10["observation.state"].to_numpy())))

    onsets = takeover_onsets(rollouts)
    pre10 = r10[r10["label"] == "pre_takeover"]
    takeovers = []
    for onset in onsets:
        before = pre10[(pre10["episode_index"] == episode[onset]) & (pre10["row"] < onset)]
        if before.empty:
            continue
        takeovers.append(dict(row=onset, episode=int(episode[onset]),
                              t_s=rollouts["frame_index"].iat[onset] / fps,
                              stage_bin=int(before["stage_bin"].iat[-1]),
                              release=has_release(onset)))
    takeovers = pd.DataFrame(takeovers)

    # ---- sanity gate: episode 8 must count as a release.
    ex = takeovers[(takeovers["episode"] == EXAMPLE[0]) & ((takeovers["t_s"] - EXAMPLE[1]).abs() < 0.05)]
    ex_release = bool(len(ex) == 1 and ex["release"].iat[0])
    ex_rows = releases[episode[releases] == EXAMPLE[0]]
    ex_times = [rollouts["frame_index"].iat[c] / fps for c in ex_rows]
    print(f"\nsanity: episode {EXAMPLE[0]}, onset {EXAMPLE[1]} s: release counted = {ex_release} "
          f"(releases in this episode at {', '.join(f'{t:.2f}' for t in ex_times) or 'none'} s)")
    rows.append(dict(section="sanity", metric="release_counted", group=f"episode {EXAMPLE[0]}",
                     value=float(ex_release), note=f"onset {EXAMPLE[1]} s"))
    if not ex_release:
        print("STOP: episode 8 does not count as a release; the release measure is not valid.")
        sys.exit(1)

    # ---- main test.
    ordinary10 = r10[r10["label"] == "ordinary"]
    ordinary_release = np.array([has_release(int(a)) for a in ordinary10["row"]])
    per_bin = pd.DataFrame({"bin": ordinary10["stage_bin"].to_numpy(), "release": ordinary_release})
    per_bin = per_bin.groupby("bin")["release"].agg(["mean", "size"]).reindex(range(N_BINS))
    ok = per_bin["size"].fillna(0) >= MIN_ORDINARY
    takeovers["expected"] = per_bin["mean"].reindex(takeovers["stage_bin"]).to_numpy()
    used = takeovers[ok.reindex(takeovers["stage_bin"]).to_numpy()]
    per_rollout = used.groupby("episode")[["release", "expected"]].mean()
    diff = per_rollout["release"] - per_rollout["expected"]
    test = wilcoxon(diff)
    observed, expected = used["release"].mean(), used["expected"].mean()

    rng = np.random.default_rng(SEED)
    rel = used["release"].to_numpy(dtype=float)
    exp_ = used["expected"].to_numpy()
    groups = [np.flatnonzero(used["episode"].to_numpy() == e) for e in np.unique(used["episode"])]
    boot = rollout_bootstrap(groups, lambda i: rel[i].mean() - exp_[i].mean(), rng)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    for b in range(N_BINS):
        if per_bin["size"].iat[b] > 0:
            rows.append(dict(section="ordinary_release_rate", metric="share_with_release",
                             group=f"bin {b} ({b * 5}-{b * 5 + 5}%)", value=per_bin["mean"].iat[b],
                             n=int(per_bin["size"].iat[b])))
    rows += [
        dict(section="main", metric="release_share", group="takeovers", value=observed, n=len(used)),
        dict(section="main", metric="release_share", group="expected_same_stage", value=expected,
             n=len(ordinary10), note="all ordinary 10 Hz moments in the same stage bin"),
        dict(section="main", metric="release_share", group="difference", value=observed - expected,
             ci_low=lo, ci_high=hi, n=len(groups), note="bootstrap over rollouts"),
        dict(section="main", metric="wilcoxon_p", group="per-rollout difference vs 0",
             value=test.pvalue, n=len(diff), note=f"Bonferroni alpha = 0.05/{N_TESTS} = {ALPHA:.4f}"),
    ]

    # ---- supporting 1: where the extra speed sits.
    scale = index.std[RIGHT_JOINTS]
    rollouts["speed"] = joint_speed(state[:, RIGHT_JOINTS], episode, scale, fps, int(round(LAG_S * fps)))
    r10["speed"] = rollouts["speed"].to_numpy()[r10["row"].to_numpy()]
    r10["to_onset_s"] = rollouts["to_onset_s"].to_numpy()[r10["row"].to_numpy()]
    kept = r10[r10["label"].isin(["pre_takeover", "ordinary"]) & r10["speed"].notna()]

    def speed_percentile(t_lo: float, t_hi: float):
        in_window = (kept["label"] == "pre_takeover") & (kept["to_onset_s"] > t_lo) & (kept["to_onset_s"] <= t_hi)
        labels = np.where(kept["label"] == "ordinary", "ordinary", np.where(in_window, "pre_takeover", "other"))
        pct = stage_matched_percentile(kept["speed"], kept["stage_bin"], labels, kept["episode_index"],
                                       MIN_ORDINARY)
        return pct.mean(), *bootstrap_ci(pct.to_numpy(), n_boot=N_BOOT, seed=SEED), len(pct)

    speed_rows = []
    for t_lo, t_hi in [(0, 0.5), (0.5, 2.0)] + [(k * 0.25, (k + 1) * 0.25) for k in range(8)]:
        mean, c_lo, c_hi, n = speed_percentile(t_lo, t_hi)
        speed_rows.append((t_lo, t_hi, mean, c_lo, c_hi, n))
        rows.append(dict(section="speed_by_time_to_onset", metric="stage_matched_percentile",
                         group=f"{t_lo:.2f}-{t_hi:.2f} s", value=mean, ci_low=c_lo, ci_high=c_hi, n=n,
                         note="mean over rollouts, ci = bootstrap over rollouts"))

    # ---- supporting 2: duration-based hover, episode 8 first.
    demo_speed = joint_speed(np.stack(demos["observation.state"].to_numpy())[:, RIGHT_JOINTS],
                             demos["episode_index"], scale, info_d["fps"],
                             int(round(LAG_S * fps)))[demos10_mask]
    demo_bin = stage_bin(index.progress)
    demo_median = np.array([np.nanmedian(demo_speed[demo_bin == b]) for b in range(N_BINS)])
    r10["hover"] = r10["speed"] < demo_median[r10["stage_bin"]]
    by_episode = {e: g for e, g in r10.groupby("episode_index")}
    hover_window = int(round(HOVER_WINDOW_S * fps))

    def hover_s(ep: int, anchor: int) -> float:
        g = by_episode[ep]
        w = g[(g["row"] >= anchor - hover_window) & (g["row"] < anchor) & ~g["intervention"]]
        return longest_run(w["hover"].to_numpy()) * STEP / fps

    ex_hover = hover_s(EXAMPLE[0], int(ex["row"].iat[0]))
    hover_pass = ex_hover >= HOVER_PASS_S
    rows.append(dict(section="sanity", metric="longest_hover_below_demo_median_s",
                     group=f"episode {EXAMPLE[0]}", value=ex_hover,
                     note=f"pass if >= {HOVER_PASS_S} s: {hover_pass}"))
    hover_result = None
    if hover_pass:
        take_h = np.array([hover_s(e, r) for e, r in zip(used["episode"], used["row"])])
        ord_h = np.array([hover_s(int(e), int(r)) for e, r in zip(ordinary10["episode_index"], ordinary10["row"])])
        bin_mean = pd.Series(ord_h).groupby(ordinary10["stage_bin"].to_numpy()).mean()
        exp_h = bin_mean.reindex(used["stage_bin"]).to_numpy()
        boot_h = rollout_bootstrap(groups, lambda i: take_h[i].mean() - exp_h[i].mean(), rng)
        h_lo, h_hi = np.percentile(boot_h, [2.5, 97.5])
        hover_result = (take_h.mean(), exp_h.mean(), h_lo, h_hi)
        rows += [
            dict(section="hover", metric="longest_below_median_s_in_5s", group="takeovers",
                 value=take_h.mean(), n=len(take_h), note="mean"),
            dict(section="hover", metric="longest_below_median_s_in_5s", group="expected_same_stage",
                 value=exp_h.mean(), note="mean of ordinary moments in the same stage bin"),
            dict(section="hover", metric="longest_below_median_s_in_5s", group="difference",
                 value=take_h.mean() - exp_h.mean(), ci_low=h_lo, ci_high=h_hi,
                 note="bootstrap over rollouts"),
        ]

    # ---- short table.
    print(f"\nMAIN  right-gripper release in the {PRE_S:.0f} s before a takeover vs ordinary moments, same stage")
    print(f"      takeovers with a release: {observed:.1%} (n {len(used)}); expected at the same stage: "
          f"{expected:.1%}; difference {observed - expected:+.1%} [{lo:+.1%}, {hi:+.1%}]")
    print(f"      Wilcoxon on {len(diff)} per-rollout differences: p = {test.pvalue:.2g}   "
          f"(Bonferroni level 0.05/{N_TESTS} = {ALPHA:.4f})")
    print(f"      ordinary moments used for the expected rate: {len(ordinary10)}; "
          f"takeovers in thin stage bins dropped: {len(takeovers) - len(used)}")
    print("\nsupporting: stage-matched speed percentile by time before onset (0.5 = like ordinary)")
    for t_lo, t_hi, mean, c_lo, c_hi, n in speed_rows:
        print(f"  {t_lo:4.2f}-{t_hi:4.2f} s   {mean:.3f} [{c_lo:.3f}, {c_hi:.3f}]  ({n} rollouts)")
    print(f"\nsupporting: longest stretch below demo median speed in the {HOVER_WINDOW_S:.0f} s before onset")
    print(f"  episode {EXAMPLE[0]}: {ex_hover:.1f} s -> sanity check "
          f"{'passed' if hover_pass else 'FAILED'} (pass if >= {HOVER_PASS_S} s)")
    if hover_result:
        t_m, e_m, h_lo, h_hi = hover_result
        print(f"  takeovers mean {t_m:.2f} s, expected at the same stage {e_m:.2f} s, "
              f"difference {t_m - e_m:+.2f} s [{h_lo:+.2f}, {h_hi:+.2f}]")
    else:
        print("  comparison not computed (sanity check failed)")

    RESULTS.mkdir(exist_ok=True)
    pd.DataFrame(rows, columns=["section", "metric", "group", "value", "ci_low", "ci_high", "n", "note"]
                 ).to_csv(RESULTS / "release.csv", index=False, float_format="%.6g")
    print(f"\nwrote {RESULTS / 'release.csv'}")


if __name__ == "__main__":
    main()
