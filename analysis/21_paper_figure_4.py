"""Paper figure 4: why the same speed measure, 0.5-1.0 s before a placing
takeover, gives opposite answers: 0.377 against attempts at the same moment
(step 13), 0.584 against "ordinary" frames at the same task stage (step 7).

PART A CHECKS THE REASON FIRST. Descriptive, intervals only, no test (the
project stays at 14). README says "ordinary" leaves out most of the early,
fast part of placing. Is that true, and does it flip the answer?

Definitions, as in the earlier steps:
- Speed: step 7's right-arm joint speed (six joints scaled by the demos'
  standard deviation, backward difference over 0.1 s), in demo SD per second.
- Placing: the first phase with only the right gripper closed (step 13).
- "Ordinary": step 7's labels (takeovers.label_frames), policy frames that
  are more than 3 s before the next takeover, at least 2 s after control
  returned to the policy, and in an attempt with at least one takeover.

A. For each 0.25 s since placing began, 0 to 5 s, all 50 Hz policy frames:
   - number of attempts and of frames
   - each attempt's mean speed in the bin: median and quartiles over attempts
   - share of the frames that are ordinary
   - of the ordinary frames, the share that come after an earlier takeover
     (one that began earlier in the same attempt)
   - share of the frames left out for each reason, and in total: within 3 s
     before a takeover, less than 2 s after control returned, attempt without
     any takeover. The reasons can overlap.
   - of the ordinary frames, the share from attempts without a placing takeover
B. RULE, fixed before running: README's reason is supported only if,
   comparing the frames before and after the median takeover time of step 13
   (2.28 s, read from the CSV; after = up to 5 s), BOTH are true:
   1. "ordinary" keeps a smaller share of the frames before than after
   2. the median speed of all policy frames is higher before than after
   Known before running: this can pass although the reason is incomplete,
   because "ordinary" may differ mainly in WHICH attempts it keeps.
C. WHICH DIFFERENCE FLIPS THE ANSWER? Same takeovers, speed, 0.5-1.0 s
   window and stage matching (nearest demo frame, 20 bins, pool frames at
   10 Hz, at least 50 per bin) as the 0.584 result. Only the pool changes:
   1. "ordinary" frames, as published; stop if 0.584 is not reproduced
   2. "ordinary" frames without the takeover's own attempt
   3. all policy-controlled frames at the same stage, from all 240 attempts,
      without the takeover's own attempt
   Reported: mean, 95% interval, n, median pool size, takeovers dropped.
   READING, fixed before running, from pool 3:
   - interval entirely below 0.5: leaving frames out flips the answer
   - interval contains 0.5: leaving frames out explains part of it, and the
     stage matching the rest
   - interval entirely above 0.5: the stage matching flips it, not the frames
     left out, and README's reason must be corrected
   If pool 2 differs from pool 1 by more than 0.02, the takeover's own
   attempt matters too, and this is reported.
If B and C disagree, C decides what README and the paper say.

ADDED AFTER A, B AND C WERE SEEN. Outcome so far: B passed, but pool 3 gave
0.534 [0.505, 0.564], entirely above 0.5, so README's reason is wrong. The
step from 0.377 to 0.534 still mixes stage matching with counting single
frames, where an attempt that is slow in a stage has more frames there.
D. Pool 4: as pool 3, but every other attempt gets the same total weight in a
   stage bin: each of its frames there weighs 1 / (its number of frames in
   that bin), in a weighted mid-rank percentile. Nothing else changes.
   Reported: mean, 95% interval, n, median number of other attempts per
   stage, and the paired difference pool 4 minus pool 3 with its interval.
   READING, fixed before running, from pool 4:
   - entirely below 0.5: counting frames is the main cause; slow attempts
     fill the comparison
   - contains 0.5: at the same stage there is no clear difference, and the
     two causes cannot be fully separated
   - entirely above 0.5: matching by stage is the main cause
   This is the last check for this question, whatever it shows.
   Outcome: 0.491 [0.461, 0.522], contains 0.5. No single cause explains the
   gap; README and RESEARCH.md were corrected.

Limits: the split in B compares different attempts too, because those still
placing after 2.28 s are the ones without an early takeover. B describes time
since placing began, while step 7 matched frames by task stage.

THE FIGURE is drawn from the CSV by analysis/22_paper_figure_4_plot.py.

Writes results/paper_figure_4.csv (section, group, metric, value).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from robot_data_quality.coverage import DemoIndex
from robot_data_quality.data import load
from robot_data_quality.datasets import DEMOS, ROLLOUTS
from robot_data_quality.handover import LEFT_GRIP, RIGHT_GRIP, first_phase, gripper_phases, thresholds
from robot_data_quality.motion import joint_speed
from robot_data_quality.reference import StagePool, equal_weight_reading, flip_reading
from robot_data_quality.stats import bootstrap_ci
from robot_data_quality.takeovers import episode_bounds, label_frames, ordinary_exclusions

RESULTS = Path(__file__).resolve().parents[1] / "results"
RIGHT_JOINTS = slice(7, 13)
MIN_HOLD_S, LAG_S, WINDOW_S = 0.2, 0.1, 0.5
STEP, N_BINS, MIN_POOL, PRE_TAKEOVER_S = 5, 20, 50, 2.0  # as in analysis/07 and 15
BIN_S, END_S = 0.25, 5.0
OWN_ATTEMPT_LIMIT = 0.02
rows: list[dict] = []


def add(section: str, group: str, values: dict) -> None:
    rows.extend(dict(section=section, group=group, metric=k, value=v) for k, v in values.items())


def save() -> None:
    pd.DataFrame(rows).to_csv(RESULTS / "paper_figure_4.csv", index=False)
    print(f"\nwrote {RESULTS / 'paper_figure_4.csv'}")


def describe(f: pd.DataFrame) -> dict:
    """Part A's numbers for a set of policy-controlled placing frames."""
    ordinary = f[f["ordinary"]]
    of_ordinary = lambda column: float(ordinary[column].mean()) if len(ordinary) else np.nan
    q1, q2, q3 = f.groupby("episode")["speed"].mean().quantile([0.25, 0.5, 0.75])
    return dict(attempts=f["episode"].nunique(), frames=len(f), speed_median=q2, speed_q1=q1, speed_q3=q3,
                frame_speed_median=f["speed"].median(), ordinary_share=f["ordinary"].mean(),
                ordinary_frames=len(ordinary), ordinary_attempts=ordinary["episode"].nunique(),
                ordinary_after_earlier_takeover=of_ordinary("after_earlier"),
                ordinary_from_attempts_without_placing_takeover=of_ordinary("no_placing_takeover"),
                left_out_before_takeover=f["before_takeover"].mean(), left_out_after_return=f["after_return"].mean(),
                left_out_no_takeover_in_attempt=f["no_takeover"].mean(), left_out_total=1 - f["ordinary"].mean())


def main() -> None:
    info, rollouts, commit_r = load(ROLLOUTS.repo_id, extra_columns=("intervention",), revision=ROLLOUTS.revision)
    _, demos, commit_d = load(DEMOS.repo_id, revision=DEMOS.revision)
    fps = info["fps"]
    print(f"demos    {DEMOS.repo_id} @ {commit_d}\nrollouts {ROLLOUTS.repo_id} @ {commit_r}")
    step13 = pd.read_csv(RESULTS / "before_takeover.csv", keep_default_na=False)
    published = {(r.section, r.metric, r.group): r.value for r in step13.itertuples()}
    split_s = float(published["0_reproduce", "t_q2", ""])

    demo_state = np.stack(demos["observation.state"].to_numpy())
    left_t, right_t = thresholds(demo_state)
    at10 = (demos["frame_index"] % STEP == 0).to_numpy()
    index = DemoIndex(demo_state[at10], demos["episode_index"][at10], demos["frame_index"][at10])
    state = np.stack(rollouts["observation.state"].to_numpy())
    human = rollouts["intervention"].to_numpy(dtype=bool)
    episode = rollouts["episode_index"].to_numpy()
    speed = joint_speed(state[:, RIGHT_JOINTS], episode, index.std[RIGHT_JOINTS], fps, int(round(LAG_S * fps)))
    ordinary = (label_frames(rollouts, fps, pre_takeover_s=PRE_TAKEOVER_S) == "ordinary").to_numpy()
    why = ordinary_exclusions(rollouts, fps)
    if not (ordinary[~human] == ~why.any(axis=1).to_numpy()[~human]).all():
        raise SystemExit("STOP: the three reasons do not explain which frames are ordinary")

    # ---- Placing frames under policy control, and the placing takeovers.
    since = np.full(len(state), -1)
    after_earlier, no_placing = np.zeros(len(state), dtype=bool), np.zeros(len(state), dtype=bool)
    takeovers = []  # row of every placing takeover
    for a, b in episode_bounds(episode):
        phase, _ = gripper_phases(state[a:b, LEFT_GRIP], state[a:b, RIGHT_GRIP], left_t, right_t,
                                  int(round(MIN_HOLD_S * fps)))
        p = first_phase(phase, human[a:b], "right_alone")
        onsets = np.flatnonzero(human[a:b] & ~np.r_[False, human[a:b - 1]])
        after_earlier[a:b] = np.arange(b - a) > (onsets[0] if len(onsets) else np.inf)
        if p is None:
            continue
        since[a + p.start:a + p.start + p.length] = np.arange(p.length)
        no_placing[a:b] = np.isnan(p.onset)
        if not np.isnan(p.onset):
            takeovers.append(a + p.start + int(p.onset))
    if len(takeovers) != 194:
        raise SystemExit(f"STOP: {len(takeovers)} placing takeovers instead of 194")
    frames = pd.DataFrame(dict(episode=episode, since=since, speed=speed, ordinary=ordinary, after_earlier=after_earlier,
                               no_placing_takeover=no_placing, **{c: why[c].to_numpy() for c in why}))
    frames = frames[(since >= 0) & (since < END_S * fps) & ~human]

    # ---- A. Per 0.25 s since placing began.
    print(f"\nA. policy frames of the first placing phase, per {BIN_S} s (speed in demo SD/s; shares in %)")
    print("   seconds    att. frames  speed median [quartiles]  ordinary  of ordinary: after    without    "
          "left out: <3 s   <2 s after  no takeover  total")
    print("                                                     share     earlier takeover  placing t.   "
          "before t.  return      in attempt")
    pct = lambda v: "   -" if np.isnan(v) else f"{100 * v:4.0f}"

    def line(name: str, d: dict) -> str:
        return (f"   {name:9s} {d['attempts']:5d} {d['frames']:6d}  {d['speed_median']:5.2f} [{d['speed_q1']:.2f}, "
                f"{d['speed_q3']:.2f}]        {pct(d['ordinary_share'])}      "
                f"{pct(d['ordinary_after_earlier_takeover'])}              "
                f"{pct(d['ordinary_from_attempts_without_placing_takeover'])}         {pct(d['left_out_before_takeover'])}"
                f"       {pct(d['left_out_after_return'])}        {pct(d['left_out_no_takeover_in_attempt'])}         "
                f"{pct(d['left_out_total'])}")

    for b, f in frames.groupby(np.floor(frames["since"] / fps / BIN_S).astype(int)):
        d = describe(f)
        add("A_time_bin", f"{b * BIN_S:.2f}", d)
        print(line(f"{b * BIN_S:.2f}-{(b + 1) * BIN_S:.2f}", d))

    # ---- B. The fixed rule.
    early = frames["since"] < round(split_s * fps)
    before, after = describe(frames[early]), describe(frames[~early])
    add("B_rule", "before", before)
    add("B_rule", "after", after)
    smaller, faster = (before["ordinary_share"] < after["ordinary_share"],
                       before["frame_speed_median"] > after["frame_speed_median"])
    add("B_rule", "", dict(split_s=split_s, ordinary_keeps_less_before=int(smaller), faster_before=int(faster),
                           supported=int(smaller and faster)))
    print(f"\nB. before and after {split_s} s (after = up to {END_S:.0f} s)\n{line('before', before)}\n{line('after', after)}")
    for name, d in (("before", before), ("after", after)):
        print(f"   {name}: {d['ordinary_frames']} ordinary frames from {d['ordinary_attempts']} attempts")
    print(f"   1. ordinary keeps {before['ordinary_share']:.1%} before, {after['ordinary_share']:.1%} after: "
          f"{'yes' if smaller else 'NO'}")
    print(f"   2. median speed of all policy frames {before['frame_speed_median']:.3f} before, "
          f"{after['frame_speed_median']:.3f} after: {'yes' if faster else 'NO'}")
    print(f"   README's reason by this rule: {'supported' if smaller and faster else 'NOT supported'}")

    # ---- C. Same measurement, three pools.
    stage = lambda r: np.minimum((index.task_progress(state[r]) * N_BINS).astype(int), N_BINS - 1)
    usable = (rollouts["frame_index"].to_numpy() % STEP == 0) & ~np.isnan(speed)
    pools = {}
    for name, keep in (("ordinary", ordinary), ("all policy", ~human)):
        r = np.flatnonzero(usable & keep)
        pools[name] = StagePool(speed[r], stage(r), episode[r], MIN_POOL)
    n_win = int(round(WINDOW_S * fps))
    windows = [np.arange(t - 2 * n_win, t - n_win) for t in takeovers]
    stages = [stage(w) for w in windows]
    print("\nC. speed percentile 0.5-1.0 s before placing takeovers, same task stage, three pools")
    result, per_takeover = {}, {}
    for name, pool, own, equal in (("1 ordinary, as published", "ordinary", False, False),
                                   ("2 ordinary, without own attempt", "ordinary", True, False),
                                   ("3 all policy frames, without own attempt", "all policy", True, False),
                                   ("4 as 3, every attempt weighted equally", "all policy", True, True)):
        ranked = [pools[pool].rank(speed[w], s, episode[w[0]] if own else None, equal) for w, s in zip(windows, stages)]
        per_takeover[name[0]] = np.array([r.percentile for r in ranked])
        kept = [r for r in ranked if not np.isnan(r.percentile)]
        values = np.array([r.percentile for r in kept])
        low, high = bootstrap_ci(values, seed=0)
        result[name[0]] = (values.mean(), low, high)
        d = dict(mean=values.mean(), low=low, high=high, n=len(values), dropped=len(ranked) - len(kept),
                 takeovers_with_some_frames_unranked=sum(r.unranked > 0 for r in kept),
                 pool_size_median=float(np.median([r.pool_size for r in kept])),
                 pool_attempts_median=float(np.median([r.attempts for r in kept])))
        add("C_pools", name, d)
        print(f"   {name:42s} {d['mean']:.3f} [{low:.3f}, {high:.3f}]  n = {d['n']}, dropped {d['dropped']}; median pool "
              f"{d['pool_size_median']:.0f} frames from {d['pool_attempts_median']:.0f} attempts; {d['takeovers_with_some_frames_unranked']} takeovers with some "
              f"frames unranked (pool below {MIN_POOL})")
        if name.startswith("1"):
            old = [float(published["added_step7_speed_0.5_1.0s", k, "stage_matched"]) for k in ("mean", "low", "high")]
            if not np.allclose(old, result["1"]):
                print(f"STOP: the published {old[0]:.3f} is not reproduced")
                add("C_pools", "", dict(reproduced=0))
                save()
                sys.exit(1)
            add("C_pools", "", dict(reproduced=1))
            print("      reproduced: same as results/before_takeover.csv")
    shift = result["2"][0] - result["1"][0]
    reading = flip_reading(*result["3"][1:])
    add("C_pools", "", dict(own_attempt_shift=shift, own_attempt_matters=int(abs(shift) > OWN_ATTEMPT_LIMIT), reading=reading))
    print(f"   pool 2 minus pool 1: {shift:+.3f}; the takeover's own attempt "
          f"{'MATTERS' if abs(shift) > OWN_ATTEMPT_LIMIT else 'does not matter'} (limit {OWN_ATTEMPT_LIMIT})")
    print(f"   reading of pool 3: {reading}")

    # ---- D. Added after A, B and C were seen.
    diff = per_takeover["4"] - per_takeover["3"]
    diff = diff[~np.isnan(diff)]
    low, high = bootstrap_ci(diff, seed=0)
    reading4 = equal_weight_reading(*result["4"][1:])
    add("D_equal_weight", "pool 4 minus pool 3", dict(mean=diff.mean(), low=low, high=high, n=len(diff)))
    add("D_equal_weight", "", dict(reading=reading4))
    print(f"D. paired difference, pool 4 minus pool 3: {diff.mean():+.3f} [{low:+.3f}, {high:+.3f}], n = {len(diff)}")
    print(f"   reading of pool 4: {reading4}")
    save()
    print("figure: analysis/22_paper_figure_4_plot.py")


if __name__ == "__main__":
    main()
