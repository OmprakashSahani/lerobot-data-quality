"""At the placing stage, does the robot's movement look different just before
a human takeover, compared with other rollouts still under policy control at
the same moment?

Only the first right_alone phase of each rollout is used
(robot_data_quality.handover.gripper_phases, step 12 thresholds: half the
demo holding level, 0.2 s debounce). A placing takeover is a takeover onset
inside that phase; t = its time after the phase starts.

Already seen before these rules were set: only the timing numbers of
section 0. None of the three measures was looked at for this question.
Steps 7 and 8 (analysis/07, analysis/08) already showed an exploratory joint
speed pattern before takeovers, which bears on measure 3.

0. Reproduce first; stop if anything differs: 194 placing takeovers in 194
   rollouts, 46 rollouts without one; takeover time after right_alone starts,
   quartiles 1.86 / 2.28 / 2.815 s (IQR 0.955 s); the policy's own time to
   release in the 46, quartiles 4.585 / 4.81 / 5.08 s (IQR 0.495 s); numpy's
   default (linear) quartiles. Corrected after the first run: the reference
   first said 2.82 and 5.10 s (IQR 0.95 and 0.51 s) because it was computed
   with the right threshold rounded to 0.412 instead of 0.41214, which moves
   episode 209's release by one frame. Conclusion recorded: regular takeover
   timing is NOT evidence of habit, because the policy's own pace is even
   more regular (IQR 0.50 s vs 0.96 s).

Gripper point: tool0 of the TRLC-DK1 follower URDF (fixed joint
gripper_tool0, 0.158 m beyond link6-7; robot_data_quality.kinematics),
each arm in its own base frame.

Validity gates before any measure (stop if one fails):
G1. Forward kinematics: in the 198 demos, halfway between the right gripper
    closing and the left gripper opening (the handover), left tool0 minus
    right tool0 should be nearly constant. An independent check gave about
    (0.003, -0.652, 0.000) m with about 3 mm standard deviation per axis.
    Stop if any standard deviation is above 10 mm.
G2. Slot grid: per tray round (analysis/13 rounds; each has exactly 40
    rollouts), a 3 x 15 grid fitted by least squares to the release positions
    (right tool0 on the last frame of the first right_alone phase, when it
    ends in a release). Slot = position of the rollout in its round (0-39):
    row = position // 15, column = position % 15. The demo dataset card
    says the tray is filled in a fixed order (left to right, bottom to top,
    15 per row). Leave-one-out: a rollout's target slot comes from the grid
    fitted to the other rollouts of its round. Stop unless, in every round,
    the median leave-one-out HORIZONTAL (xy) residual is below a quarter of
    the round's smaller slot spacing. The 3D and height residuals and the
    largest residual are reported too.
    Changed after the first version of G2 failed, before any of the three
    measures was computed. The first version used the camera parts count
    (results/tray_counts.csv) as the slot and the 3D residual; it failed in
    all six rounds (median 53-115 mm against limits of 2-5 mm), because the
    camera count is sometimes wrong (e.g. 13 for episodes 13-15), which
    shifts every later slot.

1. Comparison group of a takeover at t: every other rollout still in its
   first right_alone phase and under policy control (no human frame since
   the phase began) at t + 0.5 s. All measures use frames strictly before t
   on each rollout's own phase clock: the mean over [t - 0.5 s, t).
2. Measures, right gripper tool0, declared now:
   (1) horizontal distance to its target slot
   (2) height above the target slot
   (3) speed, backward difference over 0.1 s (no frame at or after t)
   Percentile above 0.5 = further from the slot / higher / faster than the
   comparison group.
3. Each takeover's mid-rank percentile in its comparison group. Per measure:
   mean percentile, 95% bootstrap interval over rollouts, two-sided Wilcoxon
   signed-rank test of (percentile - 0.5). Tests 12 to 14 of this project,
   Bonferroni level 0.05 / 14 = 0.0036.
   Dropped (counts reported): takeovers with t < 0.5 s, and takeovers with
   fewer than 10 rollouts in their comparison group.
4. Rules, fixed before running:
   - "Visible in the movement": at least one measure has p < 0.0036 AND a
     mean percentile at least 0.08 away from 0.5.
   - "Not visible in the movement": all three 95% intervals lie inside
     [0.42, 0.58].
   - Otherwise "inconclusive".
5. Checks, intervals only, no tests: comparison group without rollouts that
   had an earlier takeover; comparison group limited to rollouts whose
   target column is within 3 of the takeover's (slot distance as an
   explanation); results per tray round (exploratory).

Added after the main result was seen (intervals only, no new tests; the
verdict does not change):
6. Same tray round only: comparison group limited to rollouts of the
   takeover's round, minimum group size 5; n and count per round reported.
7. Lead time: same comparison groups, but the 0.5 s window ends 13, 25, 38
   and 50 frames before the onset; takeovers whose window would start before
   the phase are dropped; n reported.
8. Size in real units: the median over takeovers of each measure, and the
   median over takeovers of their comparison group's median.
9. Why steps 7/8 found the arm faster and this step slower, in a window
   0.5-1.0 s before the onset: the step 7 joint speed (right joints scaled
   by the demo SD, backward difference over 0.1 s, analysis/07) compared
   (a) time matched, with the step 13 comparison group, and (b) stage
   matched, with the step 7 "ordinary" frames (nearest-demo stage, 20 bins,
   10 Hz reference, at least 50 frames per bin; every 50 Hz window frame
   ranked, averaged per takeover).

Limits (stated, not tested): a takeover prevents the mistake, so the data
cannot show whether it was needed; joint data cannot show a tilted part
(cameras could); takeovers share comparison rollouts, so their percentiles
are not fully independent; the target height carries about 6 mm of noise
(release heights vary by about 1 cm), so a small height difference could be
missed.

Writes results/before_takeover.csv (section, metric, group, value; the
"direction" rows say what a percentile above 0.5 means).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from robot_data_quality.coverage import DemoIndex
from robot_data_quality.data import load
from robot_data_quality.datasets import DEMOS, ROLLOUTS
from robot_data_quality.handover import PHASES, gripper_phases, handover_events
from robot_data_quality.kinematics import URDF_COMMIT, Chain, urdf_path
from robot_data_quality.placing import (backward_speed, comparison_group, fit_grid, leave_one_out_slots,
                                        midrank_percentile, slot_row_column, window_measures)
from robot_data_quality.stats import bootstrap_ci
from robot_data_quality.motion import joint_speed
from robot_data_quality.takeovers import label_frames, takeover_onsets

RESULTS = Path(__file__).resolve().parents[1] / "results"
LEFT_JOINTS, LEFT_GRIP = slice(0, 6), 6
RIGHT_JOINTS, RIGHT_GRIP = slice(7, 13), 13
MIN_HOLD_S = 0.2
EMPTIED = 1  # a drop to at most this many parts = new tray round (analysis/12, 13)
RIGHT_ALONE, AFTER_RELEASE = PHASES.index("right_alone"), PHASES.index("after_release")
REFERENCE = dict(placing=(194, 0), rollouts_with=(194, 0), rollouts_without=(46, 0),
                 t_q1=(1.86, 3), t_q2=(2.28, 3), t_q3=(2.815, 3), t_iqr=(0.955, 3),
                 release_q1=(4.585, 3), release_q2=(4.81, 3), release_q3=(5.08, 3),
                 release_iqr=(0.495, 3))  # value, decimals
FK_EXPECTED, FK_MAX_SD = np.array([0.003, -0.652, 0.000]), 0.010
GRID_MAX_SHARE = 0.25  # median leave-one-out horizontal residual / smaller slot spacing
WINDOW_S, AHEAD_S, LAG_S = 0.5, 0.5, 0.1
MIN_GROUP = 10
COLUMN_NEAR = 3
MEASURES = ("horizontal_distance", "height", "speed")
DIRECTION = dict(horizontal_distance="above 0.5 = further from the slot than the comparison group",
                 height="above 0.5 = higher above the slot than the comparison group",
                 speed="above 0.5 = faster than the comparison group")
N_TESTS = 14
ALPHA = 0.05 / N_TESTS  # 0.0036
VISIBLE_SHIFT, BAND = 0.08, (0.42, 0.58)


def episode_bounds(episode) -> list[tuple[int, int]]:
    starts = np.flatnonzero(np.r_[True, episode[1:] != episode[:-1]])
    return list(zip(starts, np.r_[starts[1:], len(episode)]))


def thresholds(demo_state) -> tuple[float, float]:
    """Closed thresholds: half the demo holding level, as in analysis/06 and 14."""
    left, right = demo_state[:, LEFT_GRIP], demo_state[:, RIGHT_GRIP]
    return np.median(left[left > 0.7]) / 2, np.median(right[right > 0.7]) / 2


def main() -> None:
    info, rollouts, commit_r = load(ROLLOUTS.repo_id, extra_columns=("intervention",), revision=ROLLOUTS.revision)
    _, demos, commit_d = load(DEMOS.repo_id, revision=DEMOS.revision)
    fps = info["fps"]
    chain = Chain.from_file(urdf_path())
    print(f"demos    {DEMOS.repo_id} @ {commit_d}")
    print(f"rollouts {ROLLOUTS.repo_id} @ {commit_r}")
    print(f"URDF     robot-learning-co/trlc-dk1 @ {URDF_COMMIT}, tip {chain.joint_names[-1]} -> tool0")
    min_frames = int(round(MIN_HOLD_S * fps))
    demo_state = np.stack(demos["observation.state"].to_numpy())
    left_t, right_t = thresholds(demo_state)
    print(f"closed thresholds: left {left_t:.3f}, right {right_t:.3f}; debounce {MIN_HOLD_S} s")
    rows: list[dict] = []

    # ---- Per rollout: first right_alone phase, placing takeover, release.
    state = np.stack(rollouts["observation.state"].to_numpy())
    episode = rollouts["episode_index"].to_numpy()
    human = rollouts["intervention"].to_numpy(dtype=bool)
    onsets = takeover_onsets(rollouts)
    right_xyz = chain.positions(state[:, RIGHT_JOINTS])
    per = []
    for a, b in episode_bounds(episode):
        phase, _ = gripper_phases(state[a:b, LEFT_GRIP], state[a:b, RIGHT_GRIP], left_t, right_t, min_frames)
        inside = np.flatnonzero(phase == RIGHT_ALONE)
        before = onsets[(onsets >= a) & (onsets < b)]
        rec = dict(episode=int(episode[a]), first=a, start=np.nan, length=np.nan, policy=np.nan, onset=np.nan,
                   n_onsets=0, released=False, release_xyz=np.full(3, np.nan), earlier=False)
        if len(inside):
            s = int(inside[0])
            e = s + int(np.argmax(np.r_[phase[s:] != RIGHT_ALONE, True]))  # first frame after the phase
            human_after = np.flatnonzero(human[a + s:b])
            in_phase = onsets[(onsets >= a + s) & (onsets < a + e)] - a - s
            released = e < b - a and phase[e] == AFTER_RELEASE
            rec.update(start=s, length=e - s, policy=human_after[0] if len(human_after) else np.inf,
                       onset=in_phase[0] if len(in_phase) else np.nan, n_onsets=len(in_phase), released=bool(released),
                       release_xyz=right_xyz[a + e - 1] if released else np.full(3, np.nan),
                       earlier=bool((before < a + s).any()))
        per.append(rec)
    per = pd.DataFrame(per).set_index("episode")

    # ---- 0. Reproduce the timing numbers first.
    with_t = per[per["onset"].notna()]
    without = per[per["onset"].isna()]
    t = with_t["onset"] / fps
    rel = without[without["released"]]["length"] / fps
    ref = dict(placing=int(per["n_onsets"].sum()), rollouts_with=with_t.index.nunique(), rollouts_without=len(without),
               t_q1=t.quantile(0.25), t_q2=t.quantile(0.5), t_q3=t.quantile(0.75),
               release_q1=rel.quantile(0.25), release_q2=rel.quantile(0.5), release_q3=rel.quantile(0.75))
    ref["t_iqr"], ref["release_iqr"] = ref["t_q3"] - ref["t_q1"], ref["release_q3"] - ref["release_q1"]
    print(f"\n0. placing takeovers (onsets inside the first right_alone phase): {ref['placing']} in "
          f"{with_t.index.nunique()} rollouts; {len(without)} rollouts without one "
          f"({int(per['start'].isna().sum())} with no right_alone phase, "
          f"{int((without['released']).sum())} released in it)")
    print(f"   takeover time after right_alone starts: quartiles "
          f"{ref['t_q1']:.3f} / {ref['t_q2']:.3f} / {ref['t_q3']:.3f} s (IQR {ref['t_iqr']:.3f})")
    print(f"   policy's own time to release in the {len(rel)} released: quartiles "
          f"{ref['release_q1']:.3f} / {ref['release_q2']:.3f} / {ref['release_q3']:.3f} s "
          f"(IQR {ref['release_iqr']:.3f})")
    e8 = per.loc[8]
    print(f"   episode 8: first right_alone {e8['start'] / fps:.2f}-{(e8['start'] + e8['length']) / fps:.2f} s, "
          f"released {e8['released']}, placing takeover: {not np.isnan(e8['onset'])} "
          f"(its 18.78 s takeover comes after the release; a comparison rollout)")
    for k, v in ref.items():
        rows.append(dict(section="0_reproduce", metric=k, group="", value=v))
    differs = [k for k, (v, d) in REFERENCE.items() if round(ref[k], d) != round(v, d)]
    if differs:
        print(f"STOP: differs from the reference: {differs}")
        sys.exit(1)
    print("   reproduced. Regular takeover timing is not evidence of habit: the policy's own pace is "
          "even more regular.")

    # ---- G1. Forward kinematics: left tool0 - right tool0 at the demo handover midpoint.
    d_state, d_episode = demo_state, demos["episode_index"].to_numpy()
    diffs = []
    for a, b in episode_bounds(d_episode):
        ev = handover_events(d_state[a:b, LEFT_GRIP], d_state[a:b, RIGHT_GRIP], left_t, right_t, min_frames)
        if ev is None:
            continue
        mid = a + (ev[0] + ev[1]) // 2
        diffs.append(chain.positions(d_state[mid:mid + 1, LEFT_JOINTS])[0]
                     - chain.positions(d_state[mid:mid + 1, RIGHT_JOINTS])[0])
    diffs = np.array(diffs)
    mean, sd = diffs.mean(axis=0), diffs.std(axis=0, ddof=1)
    print(f"\nG1. left tool0 - right tool0 at the handover midpoint, {len(diffs)} demos: "
          f"mean ({mean[0]:.3f}, {mean[1]:.3f}, {mean[2]:.3f}) m, "
          f"SD ({sd[0] * 1000:.1f}, {sd[1] * 1000:.1f}, {sd[2] * 1000:.1f}) mm "
          f"(independent check about ({', '.join(f'{v:.3f}' for v in FK_EXPECTED)}) m, about 3 mm)")
    for ax, m, s in zip("xyz", mean, sd):
        rows += [dict(section="G1_fk", metric=f"mean_{ax}_m", group="", value=m),
                 dict(section="G1_fk", metric=f"sd_{ax}_m", group="", value=s)]
    rows.append(dict(section="G1_fk", metric="demos", group="", value=len(diffs)))
    if (sd > FK_MAX_SD).any():
        print(f"STOP: an SD is above {FK_MAX_SD * 1000:.0f} mm")
        sys.exit(1)
    print("   passed")

    # ---- G2. Slot grid per tray round, leave-one-out; slot = position in the round.
    counts = pd.read_csv(RESULTS / "tray_counts.csv", index_col="episode_index")
    new_round = (counts["parts"] <= EMPTIED) & (counts["parts"].shift(1, fill_value=EMPTIED + 1) > EMPTIED)
    per["round"] = (new_round.cumsum() - 1).reindex(per.index)
    per["position"] = per.groupby("round").cumcount()
    per["row"], per["column"] = slot_row_column(per["position"])
    points = np.stack(per["release_xyz"].to_numpy())
    slots = leave_one_out_slots(points, per["row"], per["column"], per["round"])
    per[["slot_x", "slot_y", "slot_z"]] = slots
    has = per["released"].to_numpy()
    miss = points - slots
    per["res_xy"] = np.where(has, np.linalg.norm(miss[:, :2], axis=1), np.nan)
    per["res_3d"] = np.where(has, np.linalg.norm(miss, axis=1), np.nan)
    per["res_z"] = np.where(has, np.abs(miss[:, 2]), np.nan)
    print(f"\nG2. slot grid, {int(has.sum())} releases in {per['round'].nunique()} rounds of sizes "
          f"{per.groupby('round').size().tolist()}; slot = position in the round; leave-one-out residual = "
          f"distance from a release to its slot fitted without it")
    failed = []
    for r, g in per[per["released"]].groupby("round"):
        params = fit_grid(np.stack(g["release_xyz"].to_numpy()), g["row"], g["column"])
        u, v = np.linalg.norm(params[1]), np.linalg.norm(params[2])
        limit = GRID_MAX_SHARE * min(u, v)
        ok = g["res_xy"].median() < limit
        failed += [] if ok else [r]
        print(f"   round {r}: {len(g):2d} releases, spacing column {u * 1000:.1f} / row {v * 1000:.1f} mm; "
              f"horizontal median {g['res_xy'].median() * 1000:.1f} mm (limit {limit * 1000:.1f}) "
              f"largest {g['res_xy'].max() * 1000:.1f} (episode {g['res_xy'].idxmax()}); "
              f"3D median {g['res_3d'].median() * 1000:.1f} largest {g['res_3d'].max() * 1000:.1f}; "
              f"height median {g['res_z'].median() * 1000:.1f} mm  {'ok' if ok else 'FAIL'}")
        values = dict(releases=len(g), column_spacing_m=u, row_spacing_m=v, limit_m=limit,
                      res_xy_median_m=g["res_xy"].median(), res_xy_max_m=g["res_xy"].max(),
                      res_xy_max_episode=g["res_xy"].idxmax(), res_3d_median_m=g["res_3d"].median(),
                      res_3d_max_m=g["res_3d"].max(), res_z_median_m=g["res_z"].median(),
                      res_z_max_m=g["res_z"].max())
        rows += [dict(section="G2_grid", metric=k, group=f"round {r}", value=v_) for k, v_ in values.items()]
    for col in ("res_xy", "res_3d", "res_z"):
        rows += [dict(section="G2_grid", metric=f"{col}_median_m", group="all", value=per[col].median()),
                 dict(section="G2_grid", metric=f"{col}_max_m", group="all", value=per[col].max())]
    print(f"   all rounds: horizontal median {per['res_xy'].median() * 1000:.1f} mm, largest "
          f"{per['res_xy'].max() * 1000:.1f}; 3D median {per['res_3d'].median() * 1000:.1f}, largest "
          f"{per['res_3d'].max() * 1000:.1f}; height median {per['res_z'].median() * 1000:.1f}, largest "
          f"{per['res_z'].max() * 1000:.1f} mm; release height SD {np.nanstd(points[:, 2], ddof=1) * 1000:.1f} mm")
    rows.append(dict(section="G2_grid", metric="release_height_sd_m", group="all",
                     value=np.nanstd(points[:, 2], ddof=1)))
    # For the record: the first version of G2 (slot = camera count, 3D residual), which failed.
    first_rows, first_cols = slot_row_column(counts["parts"].reindex(per.index))
    first_slots = leave_one_out_slots(points, first_rows, first_cols, per["round"])
    first_res = pd.Series(np.linalg.norm(points - first_slots, axis=1), index=per.index)
    first = []
    for r in sorted(per["round"].unique()):
        sel = (per["round"] == r).to_numpy() & has
        params = fit_grid(points[sel], first_rows[sel], first_cols[sel])
        limit = GRID_MAX_SHARE * min(np.linalg.norm(params[1]), np.linalg.norm(params[2]))
        first.append((r, first_res[sel].median(), limit))
        rows += [dict(section="G2_first_version", metric="res_3d_median_m", group=f"round {r}",
                      value=first_res[sel].median()),
                 dict(section="G2_first_version", metric="limit_m", group=f"round {r}", value=limit)]
    print("   first version (slot = camera count, 3D residual; failed, for the record): medians "
          + ", ".join(f"{m * 1000:.1f}" for _, m, _ in first) + " mm against limits "
          + ", ".join(f"{lim * 1000:.1f}" for _, _, lim in first) + " mm")
    if failed:
        print(f"STOP: median horizontal residual not below a quarter of the smaller spacing in rounds {failed}")
        sys.exit(1)
    print("   passed")

    # ---- 1-3. Measures before each placing takeover, against its comparison group.
    n_win, ahead, lag = int(round(WINDOW_S * fps)), int(round(AHEAD_S * fps)), int(round(LAG_S * fps))
    speed = np.full(len(episode), np.nan)
    for a, b in episode_bounds(episode):
        speed[a:b] = backward_speed(right_xyz[a:b], lag, fps)  # never crosses into another episode
    ids = per.index.to_numpy()
    phase_frames, policy_frames = per["length"].to_numpy(), per["policy"].to_numpy()
    abs_start = (per["first"] + per["start"]).to_numpy().astype(int)
    slot = per[["slot_x", "slot_y", "slot_z"]].to_numpy()

    def measures(j: int, k: int) -> np.ndarray:
        """The three measures of rollout j over frames [k - n_win, k) of its first right_alone phase."""
        return window_measures(right_xyz, speed, slot[j], abs_start[j] + k, n_win)

    takeovers = [(i, int(per["onset"].iat[i])) for i in range(len(per)) if not np.isnan(per["onset"].iat[i])]
    short = [(i, k) for i, k in takeovers if k < n_win]
    mixed = [(i, k) for i, k in takeovers if policy_frames[i] < k]  # a human frame earlier in the phase
    print(f"\n1. {len(takeovers)} placing takeovers; dropped {len(short)} with t < {WINDOW_S} s; "
          f"{len(mixed)} with a human frame in the phase before the onset (kept, as declared)")
    variants = dict(main=lambda i, g: g,
                    no_earlier=lambda i, g: g[~per["earlier"].to_numpy()[g]],
                    column_within_3=lambda i, g: g[np.abs(per["column"].to_numpy()[g] - per["column"].iat[i])
                                                   <= COLUMN_NEAR])
    results = {}
    for name, restrict in variants.items():
        out, small, sizes = [], 0, []
        for i, k in takeovers:
            if k < n_win:
                continue
            group = restrict(i, comparison_group(i, k, phase_frames, policy_frames, ahead))
            if len(group) < MIN_GROUP:
                small += 1
                continue
            own = measures(i, k)
            ref = np.array([measures(j, k) for j in group])
            out.append(dict(episode=ids[i], round=per["round"].iat[i], group_size=len(group),
                            **{m: midrank_percentile(own[c], ref[:, c]) for c, m in enumerate(MEASURES)}))
            sizes.append(len(group))
        results[name] = pd.DataFrame(out)
        rows += [dict(section=name, metric="takeovers_ranked", group="", value=len(out)),
                 dict(section=name, metric="dropped_group_below_10", group="", value=small),
                 dict(section=name, metric="group_size_median", group="", value=float(np.median(sizes)))]
        print(f"   {name}: {len(out)} takeovers ranked, {small} dropped (comparison group < {MIN_GROUP}); "
              f"group size median {np.median(sizes):.0f}, range {min(sizes)}-{max(sizes)}")
    rows += [dict(section="main", metric="dropped_t_below_0.5s", group="", value=len(short)),
             dict(section="main", metric="human_frame_before_onset_in_phase", group="", value=len(mixed))]
    rows += [dict(section="direction", metric="percentile", group=m, value=DIRECTION[m]) for m in MEASURES]

    def summarise(df: pd.DataFrame, section: str, test: bool) -> dict:
        summary = {}
        for m in MEASURES:
            pct = df[m].to_numpy()
            lo, hi = bootstrap_ci(pct, seed=0)
            line = dict(mean=pct.mean(), low=lo, high=hi, n=len(pct))
            if test:
                line["p"] = wilcoxon(pct - 0.5, alternative="two-sided").pvalue
            summary[m] = line
            rows.extend(dict(section=section, metric=f"{stat}", group=m, value=v) for stat, v in line.items())
        return summary

    print(f"\n3. MAIN  mean percentile [95% bootstrap interval over rollouts], Wilcoxon signed-rank vs 0.5 "
          f"(level 0.05/{N_TESTS} = {ALPHA:.4f})")
    main_summary = summarise(results["main"], "main", test=True)
    for m, line in main_summary.items():
        print(f"   {m:20s} {line['mean']:.3f} [{line['low']:.3f}, {line['high']:.3f}]  p = {line['p']:.2g}  "
              f"n = {line['n']}   ({DIRECTION[m]})")

    # ---- 4. Verdict by the declared rule.
    visible = [m for m, x in main_summary.items() if x["p"] < ALPHA and abs(x["mean"] - 0.5) >= VISIBLE_SHIFT]
    inside = all(BAND[0] <= x["low"] and x["high"] <= BAND[1] for x in main_summary.values())
    verdict = ("VISIBLE in the movement (" + ", ".join(visible) + ")" if visible
               else "NOT VISIBLE in the movement" if inside else "INCONCLUSIVE")
    rows.append(dict(section="verdict", metric="rule", group="", value=verdict))
    print(f"\n4. verdict: {verdict}")

    # ---- 5. Checks, intervals only.
    print("\n5. checks (intervals only, no tests)")
    for name in ("no_earlier", "column_within_3"):
        for m, line in summarise(results[name], name, test=False).items():
            print(f"   {name:16s} {m:20s} {line['mean']:.3f} [{line['low']:.3f}, {line['high']:.3f}]  n = {line['n']}")
    print("   per tray round of the takeover (exploratory):")
    for r, g in results["main"].groupby("round"):
        summary = summarise(g, f"round {r}", test=False)
        print(f"   round {r}: n = {len(g):2d}  " + "  ".join(
            f"{m} {x['mean']:.3f} [{x['low']:.3f}, {x['high']:.3f}]" for m, x in summary.items()))

    # Episode 8 (no placing takeover) as a comparison rollout.
    i8 = int(np.flatnonzero(ids == 8)[0])
    in_groups = sum(i8 in comparison_group(i, k, phase_frames, policy_frames, ahead) for i, k in takeovers if k >= n_win)
    k_med = int(round(np.median([k for _, k in takeovers])))
    m8 = measures(i8, k_med)
    print(f"\n   episode 8 as a comparison rollout: in {in_groups} of {len(takeovers) - len(short)} comparison "
          f"groups; over [{(k_med - n_win) / fps:.2f}, {k_med / fps:.2f}) s of its phase: horizontal distance "
          f"{m8[0] * 1000:.1f} mm, height {m8[1] * 1000:.1f} mm, speed {m8[2] * 1000:.1f} mm/s")
    rows += [dict(section="episode_8", metric="comparison_groups", group="", value=in_groups)]
    rows += [dict(section="episode_8", metric=f"{m}_at_median_t", group="", value=v) for m, v in zip(MEASURES, m8)]

    # ---- Added after the main result was seen: intervals only, the verdict does not change.
    print("\nAdded after the main result was seen (intervals only, no new tests)")
    rounds = per["round"].to_numpy()

    def ranked(restrict, min_group: int, lead: int) -> tuple[pd.DataFrame, int, int]:
        """Percentiles with the window ending `lead` frames before the onset."""
        out, small, early = [], 0, 0
        for i, k in takeovers:
            if k < n_win:
                continue
            group = restrict(i, comparison_group(i, k, phase_frames, policy_frames, ahead))
            if len(group) < min_group:
                small += 1
                continue
            end = k - lead
            if end - n_win < 0:
                early += 1
                continue
            own = measures(i, end)
            ref = np.array([measures(j, end) for j in group])
            out.append(dict(episode=ids[i], round=rounds[i],
                            **{m: midrank_percentile(own[c], ref[:, c]) for c, m in enumerate(MEASURES)}))
        return pd.DataFrame(out), small, early

    # 6. Same tray round only.
    same, small, _ = ranked(lambda i, g: g[rounds[g] == rounds[i]], 5, 0)
    per_round = same.groupby("round").size()
    print(f"6. same tray round only (minimum group 5): n = {len(same)}, {small} dropped; per round "
          + ", ".join(f"{r}: {n}" for r, n in per_round.items()))
    rows += [dict(section="added_same_round", metric="takeovers_ranked", group="", value=len(same)),
             dict(section="added_same_round", metric="dropped_group_below_5", group="", value=small)]
    rows += [dict(section="added_same_round", metric="takeovers_ranked", group=f"round {r}", value=int(n))
             for r, n in per_round.items()]
    for m, line in summarise(same, "added_same_round", test=False).items():
        print(f"   {m:20s} {line['mean']:.3f} [{line['low']:.3f}, {line['high']:.3f}]")

    # 7. Lead time.
    print("7. lead time: window ends L frames before the onset (main comparison groups)")
    for lead in (13, 25, 38, 50):
        df, small, early = ranked(lambda i, g: g, MIN_GROUP, lead)
        section = f"added_lead_{lead}_frames"
        rows += [dict(section=section, metric="takeovers_ranked", group="", value=len(df)),
                 dict(section=section, metric="dropped_window_before_phase", group="", value=early)]
        summary = summarise(df, section, test=False)
        print(f"   L = {lead:2d} ({lead / fps:.2f} s): n = {len(df)} ({early} dropped)  " + "  ".join(
            f"{m} {x['mean']:.3f} [{x['low']:.3f}, {x['high']:.3f}]" for m, x in summary.items()))

    # 8. Size in real units.
    own_values, group_medians = [], []
    for i, k in takeovers:
        if k < n_win:
            continue
        group = comparison_group(i, k, phase_frames, policy_frames, ahead)
        if len(group) < MIN_GROUP:
            continue
        own_values.append(measures(i, k))
        group_medians.append(np.median([measures(j, k) for j in group], axis=0))
    own_med, group_med = np.median(own_values, axis=0), np.median(group_medians, axis=0)
    print("8. size in real units: median over takeovers vs median of the comparison group medians")
    for c, (m, unit) in enumerate(zip(MEASURES, ("mm", "mm", "mm/s"))):
        print(f"   {m:20s} {own_med[c] * 1000:.1f} vs {group_med[c] * 1000:.1f} {unit}")
        rows += [dict(section="added_real_units", metric="takeover_median", group=m, value=own_med[c]),
                 dict(section="added_real_units", metric="comparison_median_of_medians", group=m,
                      value=group_med[c])]

    # 9. Step 7 joint speed 0.5-1.0 s before the onset: time matched vs stage matched.
    step7, bins7, min7 = 5, 20, 50  # as in analysis/07
    demos10 = demos[demos["frame_index"] % step7 == 0]
    index = DemoIndex(np.stack(demos10["observation.state"].to_numpy()),
                      demos10["episode_index"], demos10["frame_index"])
    jspeed = joint_speed(state[:, RIGHT_JOINTS], episode, index.std[RIGHT_JOINTS], fps, lag)
    late, early_end = n_win, 2 * n_win  # window [k - 50, k - 25) frames
    # (a) time matched, step 13 comparison groups.
    out_a = []
    for i, k in takeovers:
        if k < n_win:
            continue
        group = comparison_group(i, k, phase_frames, policy_frames, ahead)
        if len(group) < MIN_GROUP or k - early_end < 0:
            continue
        def mean_speed(j: int) -> float:
            return float(np.mean(jspeed[abs_start[j] + k - early_end:abs_start[j] + k - late]))
        out_a.append(midrank_percentile(mean_speed(i), [mean_speed(j) for j in group]))
    # (b) stage matched, step 7 ordinary frames (10 Hz reference).
    labels = label_frames(rollouts, fps, pre_takeover_s=2.0).to_numpy()
    is10 = rollouts["frame_index"].to_numpy() % step7 == 0
    ref_rows = np.flatnonzero(is10 & (labels == "ordinary") & ~np.isnan(jspeed))
    ref_bin = np.minimum((index.task_progress(state[ref_rows]) * bins7).astype(int), bins7 - 1)
    reference = {b: np.sort(jspeed[ref_rows][ref_bin == b]) for b in range(bins7)}
    out_b = []
    for i, k in takeovers:
        onset = abs_start[i] + k
        frames = np.arange(onset - early_end, onset - late)
        frame_bin = np.minimum((index.task_progress(state[frames]) * bins7).astype(int), bins7 - 1)
        pct = [midrank_percentile(v, reference[b]) for v, b in zip(jspeed[frames], frame_bin)
               if len(reference[b]) >= min7 and not np.isnan(v)]
        if pct:
            out_b.append(np.mean(pct))
    print("9. step 7 joint speed, 0.5-1.0 s before the onset (above 0.5 = faster)")
    for name, values in (("time_matched", out_a), ("stage_matched", out_b)):
        values = np.array(values)
        lo, hi = bootstrap_ci(values, seed=0)
        print(f"   {name:14s} {values.mean():.3f} [{lo:.3f}, {hi:.3f}]  n = {len(values)}")
        rows += [dict(section="added_step7_speed_0.5_1.0s", metric=stat, group=name, value=v)
                 for stat, v in (("mean", values.mean()), ("low", lo), ("high", hi), ("n", len(values)))]

    pd.DataFrame(rows).to_csv(RESULTS / "before_takeover.csv", index=False)
    print(f"\nwrote {RESULTS / 'before_takeover.csv'}")


if __name__ == "__main__":
    main()
