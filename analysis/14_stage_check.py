"""Does the main claim hold without the nearest-demo stage estimate?

Validity check, intervals only, no new test (the project's test count stays
at 11). Task phases come from the grippers alone
(robot_data_quality.handover.gripper_phases, step 7 thresholds: half the demo
holding level, 0.2 s debounce): before_pick, left_holding, both_holding,
right_alone (carrying and placing), after_release, and open_mid_task (neither
closed after a grasp that did not end in right_alone: failed pick or drop).
The phase history uses every frame, human-controlled ones included.

0. Reference, reproduced first (stop if it differs): 10 Hz, all 240
   rollouts, stage at the onset frame: 19.2% of policy frames are in the
   50-75% band; 15.5 takeovers per policy minute in the band vs 2.3 outside
   (ratio 6.9, 95% CI 5.5-8.7, bootstrap over rollouts). "Ordinary" frames
   exclude the 3 s before each onset, so the 6.6% of ordinary frames in the
   band (analysis/03) is too low by construction; rates per policy minute
   avoid that.

Declared before running (the stage-based ratio above was already known
when these rules were set):
(a) Concentration holds if the takeover rate per policy minute in
    both_holding or in right_alone (each against all other phases) is at
    least twice the rate in the rest, with the ratio's 95% interval entirely
    above 1. It fails if neither phase meets this.
(b) "Coverage within a stage makes little difference" holds if the
    phase-matched mean percentile of distance and of support (matching on
    phase AND time since the phase began, 0.5 s bins, at least 50 ordinary
    frames per bin) both have 95% intervals inside [0.42, 0.58]; it fails if
    either interval lies entirely outside that band; otherwise weakened.

Also: pre-takeover (last 1 s) vs ordinary frame shares per phase; the
neither-closed frames of analysis/06 (17.6% vs 16.5%, recomputed first) by
phase, rollout and earlier takeover; and 10 of them listed for a camera
check. Planned: 10 at mid-task stages (50-75% band); only 1 neither-closed
frame lies there, so the sample was changed after the first run to 5
pre_takeover and 5 ordinary neither-closed frames at any stage (seed 0, one
per rollout).

Writes results/stage_check.csv and results/stage_check_camera_sample.csv.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from robot_data_quality.coverage import DemoIndex
from robot_data_quality.data import load
from robot_data_quality.datasets import DEMOS, ROLLOUTS
from robot_data_quality.handover import PHASES, gripper_phases
from robot_data_quality.stats import bootstrap_ci, stage_matched_shares
from robot_data_quality.takeovers import label_frames, stage_matched_percentile, takeover_onsets

RESULTS = Path(__file__).resolve().parents[1] / "results"
LEFT, RIGHT = 6, 13
STEP, N_BINS, MIN_ORDINARY = 5, 20, 50
BAND = range(10, 15)  # stage bins 10-14 = 50-75% of the task
RADIUS = 0.45  # as in analysis/03
MIN_HOLD_S = 0.2
TIME_BIN_S, MAX_TIME_BINS = 0.5, 40  # time since phase start; >= 20 s pooled
CANDIDATES = ("both_holding", "right_alone")
REFERENCE = dict(band_share=(0.192, 3), rate_in=(15.5, 1), rate_out=(2.3, 1), ratio=(6.9, 1),
                 ratio_low=(5.5, 1), ratio_high=(8.7, 1))  # value, decimals as stated
N_CAMERA = 10
N_BOOT, SEED = 2000, 0


def stage_bin(progress) -> np.ndarray:
    return np.minimum((np.asarray(progress) * N_BINS).astype(int), N_BINS - 1)


def boot_rate_ratio(t_a, f_a, t_b, f_b, rng) -> tuple[float, float]:
    """95% interval of (sum t_a / sum f_a) / (sum t_b / sum f_b), resampling rollouts."""
    n, out = len(t_a), []
    for _ in range(N_BOOT):
        i = rng.integers(0, n, n)
        out.append((t_a[i].sum() / f_a[i].sum()) / (t_b[i].sum() / f_b[i].sum()))
    return tuple(np.percentile(out, [2.5, 97.5]))


def boot_share(flags, groups, rng) -> tuple[float, float]:
    """95% interval of a pooled share, resampling rollouts (groups = rollout id per frame)."""
    ids, inv = np.unique(groups, return_inverse=True)
    k, n = np.bincount(inv, weights=flags.astype(float)), np.bincount(inv)
    out = []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(ids), len(ids))
        out.append(k[i].sum() / n[i].sum())
    return tuple(np.percentile(out, [2.5, 97.5]))


def main() -> None:
    info, rollouts, commit_r = load(ROLLOUTS.repo_id, extra_columns=("intervention",), revision=ROLLOUTS.revision)
    _, demos, commit_d = load(DEMOS.repo_id, revision=DEMOS.revision)
    fps = info["fps"]
    print(f"demos    {DEMOS.repo_id} @ {commit_d}")
    print(f"rollouts {ROLLOUTS.repo_id} @ {commit_r}")
    rng = np.random.default_rng(SEED)
    rows: list[dict] = []

    demo_state = np.stack(demos["observation.state"].to_numpy())
    threshold = {side: np.median(v[v > 0.7]) / 2
                 for side, v in (("left", demo_state[:, LEFT]), ("right", demo_state[:, RIGHT]))}
    demos10 = demos[demos["frame_index"] % STEP == 0]
    index = DemoIndex(np.stack(demos10["observation.state"].to_numpy()),
                      demos10["episode_index"], demos10["frame_index"])

    # Phases, time since phase start, earlier takeover, at 50 Hz.
    state = np.stack(rollouts["observation.state"].to_numpy())
    episode = rollouts["episode_index"].to_numpy()
    human = rollouts["intervention"].to_numpy(dtype=bool)
    min_frames = int(round(MIN_HOLD_S * fps))
    phase = np.empty(len(rollouts), dtype=int)
    since = np.empty(len(rollouts))
    starts = np.flatnonzero(np.r_[True, episode[1:] != episode[:-1]])
    for a, b in zip(starts, np.r_[starts[1:], len(episode)]):
        p, _ = gripper_phases(state[a:b, LEFT], state[a:b, RIGHT], threshold["left"], threshold["right"], min_frames)
        phase[a:b] = p
        change = np.r_[0, np.flatnonzero(np.diff(p)) + 1]
        since[a:b] = (np.arange(b - a) - np.repeat(change, np.diff(np.r_[change, b - a]))) / fps
    onsets = takeover_onsets(rollouts)
    first_onset = pd.Series(onsets).groupby(episode[onsets]).min()
    earlier_takeover = np.arange(len(rollouts)) > first_onset.reindex(episode).fillna(np.inf).to_numpy()
    rollouts["label"] = label_frames(rollouts, fps)
    print(f"closed thresholds: left {threshold['left']:.3f}, right {threshold['right']:.3f}; debounce {MIN_HOLD_S} s")

    # ---- 0. reference, reproduced first.
    pol = np.flatnonzero(~human & (rollouts["frame_index"].to_numpy() % STEP == 0))
    pol_band = np.isin(stage_bin(index.task_progress(state[pol])), BAND)
    on_band = np.isin(stage_bin(index.task_progress(state[onsets])), BAND)
    n_ep = episode.max() + 1
    f_in, f_out = (np.bincount(episode[pol][m], minlength=n_ep) / (fps / STEP * 60) for m in (pol_band, ~pol_band))
    t_in, t_out = (np.bincount(episode[onsets][m], minlength=n_ep) for m in (on_band, ~on_band))
    ref = dict(band_share=pol_band.mean(), rate_in=t_in.sum() / f_in.sum(), rate_out=t_out.sum() / f_out.sum())
    ref["ratio"] = ref["rate_in"] / ref["rate_out"]
    ref["ratio_low"], ref["ratio_high"] = boot_rate_ratio(t_in, f_in, t_out, f_out, rng)
    print(f"\n0. reference: {pol_band.mean():.1%} of {len(pol)} policy frames in the 50-75% band; "
          f"{ref['rate_in']:.1f} vs {ref['rate_out']:.1f} takeovers per policy minute, ratio "
          f"{ref['ratio']:.2f} [{ref['ratio_low']:.2f}, {ref['ratio_high']:.2f}]")
    for key, value in ref.items():
        rows.append(dict(section="reference", metric=key, group="stage band 50-75%", value=value))
    differs = [k for k, (v, d) in REFERENCE.items() if round(ref[k], d) != round(v, d)]
    if differs:
        print(f"STOP: reference not reproduced ({', '.join(differs)})")
        sys.exit(1)
    print("   reproduced")

    # ---- 1. takeovers per policy minute by gripper phase.
    pol_phase, on_phase = phase[pol], phase[onsets]
    print("\n1. takeovers per policy minute by gripper phase (phase at the onset frame)")
    minutes = {}
    for k, name in enumerate(PHASES):
        f = np.bincount(episode[pol][pol_phase == k], minlength=n_ep) / (fps / STEP * 60)
        t = np.bincount(episode[onsets][on_phase == k], minlength=n_ep)
        minutes[name] = (t, f)
        rate = t.sum() / f.sum() if f.sum() else np.nan
        print(f"   {name:14s} {f.sum():6.1f} policy min ({f.sum() / (len(pol) / (fps / STEP * 60)):5.1%}), "
              f"{t.sum():3d} takeovers, {rate:5.1f} per min")
        rows.append(dict(section="phase_rate", metric="takeovers_per_policy_minute", group=name, value=rate,
                         n=int(t.sum()), note=f"{f.sum():.2f} policy minutes"))
        rows.append(dict(section="phase_time", metric="share_of_policy_time", group=name,
                         value=f.sum() / (len(pol) / (fps / STEP * 60))))
    # 95% intervals of each phase's rate, with their own generator so the
    # intervals below stay as first computed.
    rng_rates = np.random.default_rng(SEED)
    for name, (t, f) in minutes.items():
        if f.sum() == 0:
            continue
        boot = []
        for _ in range(N_BOOT):
            i = rng_rates.integers(0, n_ep, n_ep)
            boot.append(t[i].sum() / f[i].sum() if f[i].sum() else np.nan)
        lo, hi = np.nanpercentile(boot, [2.5, 97.5])
        rows.append(dict(section="phase_rate_ci", metric="takeovers_per_policy_minute", group=name,
                         value=t.sum() / f.sum(), ci_low=lo, ci_high=hi, n=int(t.sum()),
                         note="bootstrap over rollouts"))
    verdict_a = False
    for group in [(c,) for c in CANDIDATES] + [CANDIDATES]:
        t_a = sum(minutes[g][0] for g in group); f_a = sum(minutes[g][1] for g in group)
        rest = [p for p in PHASES if p not in group]
        t_b = sum(minutes[g][0] for g in rest); f_b = sum(minutes[g][1] for g in rest)
        ratio = (t_a.sum() / f_a.sum()) / (t_b.sum() / f_b.sum())
        lo, hi = boot_rate_ratio(t_a, f_a, t_b, f_b, rng)
        label = " + ".join(group)
        passes = ratio >= 2 and lo > 1
        if len(group) == 1:
            verdict_a |= passes
        print(f"   ratio {label} vs rest: {ratio:.2f} [{lo:.2f}, {hi:.2f}]"
              + ("" if len(group) > 1 else f"  -> {'meets' if passes else 'does not meet'} rule (a)"))
        rows.append(dict(section="phase_rate", metric="rate_ratio_vs_rest", group=label, value=ratio,
                         ci_low=lo, ci_high=hi, note="bootstrap over rollouts"
                         + ("; supporting only" if len(group) > 1 else "")))
    print(f"   (a) concentration: {'HOLDS' if verdict_a else 'FAILS'}")
    rows.append(dict(section="verdict", metric="a_concentration", group="rule (a)", value=float(verdict_a)))

    # Cross-table: policy frames by phase and stage band.
    print("   policy frames in the 50-75% band, by phase: " + ", ".join(
        f"{name} {np.mean(pol_band[pol_phase == k]):.0%}" for k, name in enumerate(PHASES) if (pol_phase == k).any()))
    for k, name in enumerate(PHASES):
        if (pol_phase == k).any():
            rows.append(dict(section="phase_vs_band", metric="share_in_50_75_band", group=name,
                             value=np.mean(pol_band[pol_phase == k]), n=int((pol_phase == k).sum())))

    # ---- 2. pre-takeover vs ordinary frame shares by phase (10 Hz, as analysis/03).
    kept_rows = np.flatnonzero((rollouts["frame_index"].to_numpy() % STEP == 0)
                               & rollouts["label"].isin(["pre_takeover", "ordinary"]).to_numpy())
    kept = pd.DataFrame({"row": kept_rows, "episode": episode[kept_rows], "label": rollouts["label"].to_numpy()[kept_rows],
                         "phase": phase[kept_rows], "since": since[kept_rows],
                         "earlier": earlier_takeover[kept_rows]})
    print("\n2. share of frames by phase (10 Hz; pre_takeover = last 1 s; 95% CI over rollouts)")
    for label in ["pre_takeover", "ordinary"]:
        sub = kept[kept["label"] == label]
        parts = []
        for k, name in enumerate(PHASES):
            flags = (sub["phase"] == k).to_numpy()
            lo, hi = boot_share(flags, sub["episode"].to_numpy(), rng)
            parts.append(f"{name} {flags.mean():.1%} [{lo:.1%}, {hi:.1%}]")
            rows.append(dict(section="frame_share", metric=label, group=name, value=flags.mean(), ci_low=lo,
                             ci_high=hi, n=len(sub), note="bootstrap over rollouts"))
        print(f"   {label:12s} " + "; ".join(parts))
    for label, split in [("pre_takeover", "earlier"), ("ordinary", "earlier")]:
        for flag, name in [(False, "no earlier takeover"), (True, "after an earlier takeover")]:
            sub = kept[(kept["label"] == label) & (kept[split] == flag)]
            shares = sub["phase"].value_counts(normalize=True).reindex(range(len(PHASES)), fill_value=0)
            print(f"   {label}, {name} (n {len(sub)}): " + ", ".join(
                f"{PHASES[k]} {s:.0%}" for k, s in shares.items()))
            for k, s in shares.items():
                rows.append(dict(section=f"frame_share_{label}", metric=name, group=PHASES[k], value=s, n=len(sub)))
                rows.append(dict(section=f"frame_count_{label}", metric=name, group=PHASES[k],
                                 value=int((sub["phase"] == k).sum())))

    # ---- 3. neither-closed frames (analysis/06 definition, raw thresholds).
    st = state[kept_rows]
    kept["neither"] = (st[:, LEFT] <= threshold["left"]) & (st[:, RIGHT] <= threshold["right"])
    kept["stage_bin"] = stage_bin(index.task_progress(st))
    pre_share, ord_share, _ = stage_matched_shares(kept["neither"].to_numpy(), kept["stage_bin"].to_numpy(),
                                                   kept["label"].to_numpy(), kept["episode"].to_numpy(),
                                                   N_BINS, MIN_ORDINARY, N_BOOT, SEED)
    print(f"\n3. neither gripper closed (stage-matched, as analysis/06): pre_takeover {pre_share:.1%}, "
          f"ordinary {ord_share:.1%}")
    rows += [dict(section="neither", metric="stage_matched_share", group="pre_takeover", value=pre_share),
             dict(section="neither", metric="stage_matched_share", group="ordinary", value=ord_share)]
    neither = kept[kept["neither"]]
    for label in ["pre_takeover", "ordinary"]:
        sub = neither[neither["label"] == label]
        shares = sub["phase"].value_counts(normalize=True).reindex(range(len(PHASES)), fill_value=0)
        per_rollout = sub["episode"].value_counts()
        top10 = per_rollout.head(10).sum() / len(sub)
        print(f"   {label}: {len(sub)} frames in {sub['episode'].nunique()} rollouts (top 10 rollouts: {top10:.0%}); "
              f"after an earlier takeover {sub['earlier'].mean():.0%}; by phase: "
              + ", ".join(f"{PHASES[k]} {s:.0%}" for k, s in shares.items() if s > 0))
        rows.append(dict(section="neither", metric="rollouts", group=label, value=sub["episode"].nunique(), n=len(sub)))
        rows.append(dict(section="neither", metric="top10_rollout_share", group=label, value=top10, n=len(sub)))
        rows.append(dict(section="neither", metric="after_earlier_takeover", group=label, value=sub["earlier"].mean()))
        for k, s in shares.items():
            rows.append(dict(section="neither_by_phase", metric=label, group=PHASES[k], value=s, n=len(sub)))
    mid = neither[neither["stage_bin"].isin(BAND)]
    rows.append(dict(section="neither", metric="frames_in_50_75_band", group="pre_takeover + ordinary",
                     value=len(mid), n=len(neither)))
    picks = []
    for label in ["pre_takeover", "ordinary"]:
        one_each = neither[neither["label"] == label].groupby("episode").sample(1, random_state=SEED)
        picks.append(one_each.sample(N_CAMERA // 2, random_state=SEED))
    sample = pd.concat(picks)
    sample = sample[~sample["episode"].duplicated()].sort_values("episode")
    sample = sample.assign(frame_index=rollouts["frame_index"].to_numpy()[sample["row"]],
                           t_s=rollouts["frame_index"].to_numpy()[sample["row"]] / fps,
                           phase_name=[PHASES[p] for p in sample["phase"]])
    print(f"   neither-closed frames in the 50-75% band: {len(mid)} of {len(neither)}")
    print(f"   camera sample ({len(sample)} frames, 5 pre_takeover + 5 ordinary, one per rollout, seed {SEED}):")
    for s in sample.itertuples():
        print(f"     episode {s.episode:3d}  t {s.t_s:6.2f} s  {s.label:12s} {s.phase_name:13s} "
              f"stage bin {s.stage_bin:2d}  earlier takeover: {bool(s.earlier)}")

    # ---- 4. part (b): coverage percentile matched on phase and time since phase start.
    kept["distance"], _ = index.nearest(st)
    kept["support"] = index.support(st, RADIUS)
    kept["match_bin"] = kept["phase"] * MAX_TIME_BINS + np.minimum(
        (kept["since"] / TIME_BIN_S).astype(int), MAX_TIME_BINS - 1)
    ordinary_per_bin = kept[kept["label"] == "ordinary"]["match_bin"].value_counts()
    pre = kept["label"] == "pre_takeover"
    usable = pre & kept["match_bin"].map(ordinary_per_bin).fillna(0).ge(MIN_ORDINARY)
    print(f"\n4. (b) coverage matched on phase and time since phase start ({TIME_BIN_S} s bins): "
          f"{int(usable.sum())} of {int(pre.sum())} pre_takeover frames in bins with >= {MIN_ORDINARY} "
          f"ordinary frames ({int(pre.sum() - usable.sum())} left out)")
    rows.append(dict(section="b_matching", metric="pre_takeover_frames_left_out", group="phase x time",
                     value=int(pre.sum() - usable.sum()), n=int(pre.sum())))
    verdict_b = "holds"
    for column in ["distance", "support"]:
        pct = stage_matched_percentile(kept[column], kept["match_bin"], kept["label"], kept["episode"], MIN_ORDINARY)
        lo, hi = bootstrap_ci(pct.to_numpy(), n_boot=N_BOOT, seed=SEED)
        inside = 0.42 <= lo and hi <= 0.58
        outside = hi < 0.42 or lo > 0.58
        verdict_b = "fails" if outside else ("weakened" if not inside and verdict_b == "holds" else verdict_b)
        print(f"   {column:8s} mean percentile {pct.mean():.3f} [{lo:.3f}, {hi:.3f}] over {len(pct)} rollouts")
        rows.append(dict(section="b_percentile", metric=column, group="phase x time since start", value=pct.mean(),
                         ci_low=lo, ci_high=hi, n=len(pct), note="bootstrap over rollouts"))
    print(f"   (b) coverage within a stage: {verdict_b.upper()}")
    rows.append(dict(section="verdict", metric="b_coverage", group=verdict_b, value=float(verdict_b == "holds")))

    RESULTS.mkdir(exist_ok=True)
    pd.DataFrame(rows, columns=["section", "metric", "group", "value", "ci_low", "ci_high", "n", "note"]
                 ).to_csv(RESULTS / "stage_check.csv", index=False, float_format="%.6g")
    sample[["episode", "frame_index", "t_s", "label", "phase_name", "stage_bin", "earlier"]].to_csv(
        RESULTS / "stage_check_camera_sample.csv", index=False, float_format="%.6g")
    print(f"\nwrote {RESULTS / 'stage_check.csv'} and {RESULTS / 'stage_check_camera_sample.csv'}")


if __name__ == "__main__":
    main()
