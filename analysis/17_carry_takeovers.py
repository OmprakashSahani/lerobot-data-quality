"""Step 15: does the LEFT gripper also move more slowly just before a CARRY
takeover (onset in the left_holding phase) than in other rollouts at the
same moment?

Already seen before these rules were set:
- Step 13's result for placing takeovers: the right gripper is slower just
  before them (speed percentile 0.336, analysis/15).
- Steps 7 and 8 looked at RIGHT-arm speed only.
- Step 14's onset times and durations of the carry takeovers.
- Left-arm movement before carry takeovers has not been looked at.

Setup: step 13's pinned data, gripper thresholds, 0.2 s debounce, forward
kinematics (its gate G1 checks both arms) and statistics functions. Only
each rollout's FIRST left_holding phase. t = time from its start to the
first takeover, with the policy in control from the phase start until t.
Comparison group: every other rollout still in its first left_holding phase
and under policy control since the phase began, at t + 0.5 s. Only frames
strictly before t are used, on each rollout's own phase clock.

PART A, timing and gates only (no speed, progress or distance before t):
1. Reproduce 59 carry takeovers; report how many are kept and why any drop.
2. Quartiles of t, how many have t >= 1.0 s, group sizes. Dropped:
   takeovers with t < 1.0 s or fewer than 10 rollouts in the group.
3. Target point: left tool0 at the handover midpoint (halfway between the
   right gripper closing and the left opening). Each rollout's target is the
   median per coordinate over the OTHER rollouts where the policy was in
   control from the start of left_holding through the left opening, and the
   first left_holding phase led straight into that handover.
   Gate: the median distance of those handover points from their target must
   be below a quarter of the median straight-line distance from the start of
   left_holding to the handover. If it fails, drop the progress measure and
   run only the speed test.
4. If fewer than 40 takeovers are left, stop.

PART B, run only after Part A was reviewed. Measures, left tool0:
- Speed: mean over [t - 0.5 s, t), backward difference over 0.1 s.
  Below 0.5 = slower than the comparison group.
- Progress: distance to the target 1.0 s before t, minus distance at the
  last frame before t. Below 0.5 = less progress than the comparison group.
Each takeover's mid-rank percentile in its group; mean, 95% bootstrap
interval over rollouts, two-sided Wilcoxon signed-rank test against 0.5.
Tests 15 and 16 of this project, level 0.05 / 16 = 0.0031. If only speed is
run it is test 15, level 0.05 / 15 = 0.0033.

Rules, fixed before running, for each measure:
- HOLDS: p below the level AND mean percentile 0.42 or lower.
- DOES NOT HOLD: the whole 95% interval is above 0.42.
- Otherwise INCONCLUSIVE.

Checks, intervals only, no tests:
- speed window ending 0.5 s earlier
- comparison group from the same tray round only (minimum 5)
- without comparison rollouts that had an earlier takeover
- real units: medians in mm/s and mm

Extra check, interval only, no test, does not change the verdicts: distance
to the target at the last frame before t, as a mid-rank percentile in the
same comparison group. Below 0.5 = already closer to the handover point.
If the progress gate fails this check is skipped too, because it uses the
same target; then waiting cannot be separated from hesitation, and the
write-up says so plainly.
How it is read, fixed now, if speed or progress HOLDS:
- whole interval below 0.5: "slower, but may already be waiting at the
  handover". Not to be called hesitation.
- whole interval above 0.5: "slower and behind the others".
- otherwise: "slower; waiting cannot be ruled out".

Limits: speed and progress are not independent (a slower arm also makes less
progress); a takeover does not show it was needed; about 59 takeovers, so a
small effect can be missed; the left arm may stand still near the handover
while it waits for the right arm, so slow there does not always mean
hesitation; one task, one policy, and filtered rollouts.

Writes results/carry_takeovers.csv.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from robot_data_quality.data import load
from robot_data_quality.datasets import DEMOS, ROLLOUTS
from robot_data_quality.handover import (LEFT_GRIP, PHASES, RIGHT_GRIP, first_phase, gripper_phases,
                                         policy_handover, thresholds)
from robot_data_quality.kinematics import URDF_COMMIT, Chain, urdf_path
from robot_data_quality.placing import comparison_group, leave_one_out_median
from robot_data_quality.takeovers import episode_bounds, takeover_onsets

RESULTS = Path(__file__).resolve().parents[1] / "results"
LEFT_JOINTS = slice(0, 6)
MIN_HOLD_S = 0.2
AHEAD_S, MIN_T_S = 0.5, 1.0
MIN_GROUP, MIN_TAKEOVERS = 10, 40
EXPECTED_CARRY = 59  # analysis/14 and 16
GATE_SHARE = 0.25


def main() -> None:
    info, rollouts, commit_r = load(ROLLOUTS.repo_id, extra_columns=("intervention",), revision=ROLLOUTS.revision)
    _, demos, commit_d = load(DEMOS.repo_id, revision=DEMOS.revision)
    fps = info["fps"]
    chain = Chain.from_file(urdf_path())
    print(f"demos    {DEMOS.repo_id} @ {commit_d}")
    print(f"rollouts {ROLLOUTS.repo_id} @ {commit_r}")
    print(f"URDF     robot-learning-co/trlc-dk1 @ {URDF_COMMIT}, left arm, tool0")
    left_t, right_t = thresholds(np.stack(demos["observation.state"].to_numpy()))
    min_frames, ahead = int(round(MIN_HOLD_S * fps)), int(round(AHEAD_S * fps))
    state = np.stack(rollouts["observation.state"].to_numpy())
    episode = rollouts["episode_index"].to_numpy()
    human = rollouts["intervention"].to_numpy(dtype=bool)
    onsets = takeover_onsets(rollouts)
    rows: list[dict] = []

    def add(section: str, metric: str, value, group: str = "") -> None:
        rows.append(dict(section=section, metric=metric, group=group, value=value))

    # ---- Per rollout: first left_holding phase and the policy's own handover.
    carry_onsets, placing_t, per = 0, [], []
    for a, b in episode_bounds(episode):
        phase, _ = gripper_phases(state[a:b, LEFT_GRIP], state[a:b, RIGHT_GRIP], left_t, right_t, min_frames)
        own_onsets = onsets[(onsets >= a) & (onsets < b)] - a
        carry_onsets += int((phase[own_onsets] == PHASES.index("left_holding")).sum())
        placing = first_phase(phase, human[a:b], "right_alone")
        if placing is not None and not np.isnan(placing.onset):
            placing_t.append(placing.onset / fps)
        p = first_phase(phase, human[a:b], "left_holding")
        if p is None:
            print(f"STOP: rollout {episode[a]} has no left_holding phase")
            sys.exit(1)
        mid = policy_handover(phase, human[a:b])
        per.append(dict(episode=int(episode[a]), first=a, **p._asdict(), handover=np.nan if mid is None else mid))
    per = pd.DataFrame(per).set_index("episode")
    print(f"\n0. first_phase() check on step 13: {len(placing_t)} placing takeovers, quartiles "
          + " / ".join(f"{q:.3f}" for q in np.quantile(placing_t, [0.25, 0.5, 0.75])) + " s")

    # ---- 1. The carry takeovers.
    in_first = per["onset"].notna()
    clean = in_first & (per["policy"] == per["onset"])
    print(f"\n1. carry takeovers: {carry_onsets} (expected {EXPECTED_CARRY})")
    print(f"   dropped, onset in a later left_holding phase or not the first in it: {carry_onsets - int(in_first.sum())}")
    print(f"   dropped, a person in control earlier in the phase: {int((in_first & ~clean).sum())}")
    add("A1_takeovers", "carry_takeovers", carry_onsets)
    add("A1_takeovers", "dropped_not_first_phase", carry_onsets - int(in_first.sum()))
    add("A1_takeovers", "dropped_human_earlier_in_phase", int((in_first & ~clean).sum()))
    if carry_onsets != EXPECTED_CARRY:
        print("STOP: the count differs from analysis/14")
        sys.exit(1)

    # ---- 2. Timing and comparison groups.
    candidates = [(i, int(per["onset"].iat[i])) for i in np.flatnonzero(clean.to_numpy())]
    t = np.array([k for _, k in candidates]) / fps
    print(f"\n2. t over {len(t)} takeovers: quartiles "
          + " / ".join(f"{q:.3f}" for q in np.quantile(t, [0.25, 0.5, 0.75]))
          + f" s, range {t.min():.2f}-{t.max():.2f}; t >= {MIN_T_S} s: {int((t >= MIN_T_S).sum())}")
    for name, q in (("t_q1_s", 0.25), ("t_q2_s", 0.5), ("t_q3_s", 0.75), ("t_min_s", 0), ("t_max_s", 1)):
        add("A2_timing", name, np.quantile(t, q))
    long_enough = [(i, k) for i, k in candidates if k >= MIN_T_S * fps]
    sizes = np.array([len(comparison_group(i, k, per["length"], per["policy"], ahead)) for i, k in long_enough])
    kept = [c for c, n in zip(long_enough, sizes) if n >= MIN_GROUP]
    kept_sizes = sizes[sizes >= MIN_GROUP]
    print(f"   group sizes before the group rule: median {np.median(sizes):.0f}, minimum {sizes.min()}, "
          f"maximum {sizes.max()}")
    print(f"   dropped: {len(candidates) - len(long_enough)} with t < {MIN_T_S} s, "
          f"{len(long_enough) - len(kept)} with a group below {MIN_GROUP}")
    for i, k in candidates:
        if (i, k) not in kept:
            n = len(comparison_group(i, k, per["length"], per["policy"], ahead))
            print(f"     dropped episode {per.index[i]}: t = {k / fps:.2f} s, group {n}")
    print(f"   kept: {len(kept)} takeovers; group size median {np.median(kept_sizes):.0f}, minimum {kept_sizes.min()}")
    add("A2_timing", "t_at_least_1s", len(long_enough))
    add("A2_timing", "dropped_t_below_1s", len(candidates) - len(long_enough))
    add("A2_timing", "dropped_group_below_10", len(long_enough) - len(kept))
    add("A2_timing", "group_size_median_all", np.median(sizes))
    add("A2_timing", "group_size_min_all", sizes.min())
    add("A2_timing", "takeovers_kept", len(kept))
    add("A2_timing", "group_size_median_kept", np.median(kept_sizes))
    add("A2_timing", "group_size_min_kept", kept_sizes.min())

    # ---- 3. Target point and gate; only the rollouts where the policy did the handover.
    has = per["handover"].notna().to_numpy()
    first = per["first"].to_numpy()
    points, begin = np.full((len(per), 3), np.nan), np.full((len(per), 3), np.nan)
    points[has] = chain.positions(state[(first + per["handover"].to_numpy())[has].astype(int), LEFT_JOINTS])
    begin[has] = chain.positions(state[(first + per["start"].to_numpy())[has], LEFT_JOINTS])
    targets = leave_one_out_median(points)
    miss = np.linalg.norm(points - targets, axis=1)[has]
    travelled = np.linalg.norm(points - begin, axis=1)[has]
    limit = GATE_SHARE * np.median(travelled)
    passed = bool(np.median(miss) < limit)
    print(f"\n3. policy handovers from the start of left_holding: {int(has.sum())} of {len(per)} rollouts")
    print(f"   distance of the handover point from its target: median {np.median(miss) * 1000:.1f} mm, "
          f"90th percentile {np.percentile(miss, 90) * 1000:.1f}, largest {miss.max() * 1000:.1f}")
    print(f"   straight line from phase start to handover: median {np.median(travelled) * 1000:.1f} mm; "
          f"limit (a quarter) {limit * 1000:.1f} mm")
    print(f"   gate {'PASSED' if passed else 'FAILED: progress and the distance check are dropped'}")
    add("A3_target", "policy_handovers", int(has.sum()))
    add("A3_target", "miss_median_m", np.median(miss))
    add("A3_target", "miss_p90_m", np.percentile(miss, 90))
    add("A3_target", "miss_max_m", miss.max())
    add("A3_target", "travelled_median_m", np.median(travelled))
    add("A3_target", "limit_m", limit)
    add("A3_target", "gate_passed", int(passed))

    # ---- 4. Enough takeovers?
    enough = len(kept) >= MIN_TAKEOVERS
    print(f"\n4. {len(kept)} takeovers left, at least {MIN_TAKEOVERS} needed: {'enough' if enough else 'STOP, too few'}")
    pd.DataFrame(rows).to_csv(RESULTS / "carry_takeovers.csv", index=False)
    print(f"\nPART A done, wrote {RESULTS / 'carry_takeovers.csv'}. Part B waits for review.")


if __name__ == "__main__":
    main()
