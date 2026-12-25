"""Step 17: does the robot also move more slowly just before a takeover on
another robot and three other tasks?

Outcome: not testable with this data and method. After Part A no task was
left: battery (30) and bottle cap (27) have fewer than 40 takeovers, and
Hanoi failed the blank check (0.463 [0.443, 0.485]). Part B was never run.

Data: Cocoyawn32/Challenge-phase1-dataset (CC BY-NC 4.0), same pinned commit
as step 16 (robot_data_quality.rss), success-and-hil-data only. 60 Hz.

Already seen before these rules were set: step 13's result (right gripper
speed percentile 0.336 [0.295, 0.378] before placing takeovers), its joint
speed version 0.5-1.0 s before the onset (0.377), and step 16's counts and
times. No RSS movement data had been read.

SETUP
- Only the FIRST takeover of each episode, so the policy was in control from
  the start: inference, then teleop, with or without pre_teleop between them
  (step 16's definition), and it must be the first time the policy loses
  control. t = first frame that is not inference. align before pre_teleop is
  not a takeover; such an episode can still be a comparison until its policy
  control ends.
- Gripper events: each gripper going above or below its threshold = midpoint
  of the 5th and 95th percentile of that gripper over all policy frames of
  the task; 0.2 s debounce. If the two percentiles are less than 0.1 apart
  the gripper is unused and gives no events.
- An event counts at t only if the new level has lasted 0.2 s before t, so
  no frame at or after t is used.
- Same moment = same full history of gripper events since the episode began
  (starting levels, which gripper, which direction, in order) and the same
  time since the last event.
- Dropped: takeovers before the first event, and takeovers whose window
  starts before the last event (or in the first 0.1 s of the episode, where
  speed is undefined).
- Comparison group: every other episode with the same history, with no new
  gripper event and still under policy control at t + 0.5 s. At least 10.
- Speed: length of the velocity vector of all 12 arm joints together (rad/s,
  no grippers), backward difference over 0.1 s, averaged over the window.
- Window: [t - 0.5 s, t) for bottle cap and Hanoi. For the battery task it
  is [t - 1.25 s, t - 0.75 s), because that task has no pre_teleop label, so
  the arm may already be moving to the person's position while still
  labelled inference.

PART A: CAN WE MATCH THE SAME MOMENT? No speed of any RSS episode that has
human control is computed (Speeds raises an error if it is asked for).
1. Start pose: a task passes if at least 90% of its episodes start with
   every arm joint within 0.2 rad of the task's median start pose. If not,
   the start may be cut off and the history cannot be trusted.
2. Reported: thresholds, gripper events per episode, how many takeovers are
   dropped and why, how many are left, the group sizes.
3. Known-answer check, on Dream Machines' rollouts with the same code and
   the window [t - 0.5 s, t): for first takeovers in the placing phase (the
   last event is the left gripper opening, and the right is still closed),
   the 95% interval of the mean speed percentile must be entirely below 0.5.
   The overlap with step 13's placing takeovers is reported.
4. Blank check, on RSS episodes without any teleop frame, compared only with
   each other: 10 random policy moments per episode (fixed seed), averaged
   per episode. The 95% interval must contain 0.5.
   - Same treatment: at a blank moment, gripper events come only from frames
     before that moment, exactly as for a real takeover.
   - Moments are drawn from those with a full window and at least 10
     comparisons. They may fall just before a gripper event. The comparisons
     may not (no new event until t + 0.5 s), so this rule of ours could make
     a takeover look slow for no real reason; the check can catch that.
   - Enough episodes: at least 20 must contribute, or the task does not
     pass. The width of each interval is reported: a very wide interval that
     contains 0.5 is weak evidence.
   - Known weakness: episodes ranked among each other average about 0.5
     almost by construction, so this check is easy to pass.
A task goes on only if it passes 1 and 4 and has at least 40 takeovers left.
If 3 fails, everything stops: the method cannot find a result we know.
Nothing is tuned to make a check pass.

PART B: DECLARED, NEVER RUN (no task was left after Part A).
One test per task that passed. Mid-rank speed percentile per takeover, mean,
95% bootstrap interval, two-sided Wilcoxon against 0.5. These are tests 15
to 17 at most; level 0.05 / 17 = 0.0029 for all, even if fewer tasks are
left.
- HOLDS: p below the level AND mean 0.42 or lower.
- DOES NOT HOLD: the whole 95% interval is above 0.42.
- Otherwise INCONCLUSIVE.
Every task is reported separately and never pooled.
Checks, intervals only, no tests; they do not change the verdicts:
- the window ending 0.5 s earlier
- comparison episodes without any takeover
- median speeds in rad/s
- how many takeovers have an almost still arm: mean speed below 0.05 rad/s
  over the last 0.2 s of the window
- comparison episodes only need to be in the same stretch and under policy
  control at t, not at t + 0.5 s. If the result changes a lot, part of it
  comes from our own rule, and we say so.

ADDED AFTER PART A WAS SEEN. Intervals only, no new tests; no task can come
back. Hanoi's blank check came out slightly slow, and step 13 used a similar
rule (comparisons still running at t + 0.5 s). How much does the rule add?
A. Dream Machines, the published step 13 result, with step 13's own
   definitions (analysis/15): all 194 placing takeovers, its phase clock and
   its three measures. First reproduce speed 0.336, distance 0.715 and height
   0.486; stop if they differ. Then the same with these comparison groups:
   1. as published: phase still running AND policy in control at t + 0.5 s
   2. phase running at t only; policy in control at t + 0.5 s
   3. phase running at t + 0.5 s; policy in control at t only
   4. both at t only
   Reported: mean, 95% interval, median group size, and how many comparison
   rollouts each part of the rule removes per takeover (median), counted
   from group 4.
   Reading, fixed before running, with group 4, for speed and distance
   separately:
   - the interval excludes 0.5 on the same side as before and the mean is at
     least 0.08 from 0.5: the step 13 finding stands
   - the interval excludes 0.5 but the mean is closer than 0.08: it stands,
     but weaker, and README must say so
   - the interval contains 0.5: the finding depends on our rule, and README
     must be corrected (also if it changes side)
   In every case the published number stays, as the one declared in advance,
   with the group 4 number next to it.
   Noted before running: with policy control needed only at t, the group also
   holds rollouts whose own takeover is less than 0.5 s away. If slowing
   before takeovers is real, they pull groups 3 and 4 towards 0.5.
B. Hanoi's blank check, with no new gripper event needed only up to t and
   policy control needed only at t. Same moments as in Part A, so only the
   rule changes. Without the rule this check gives about 0.5 almost
   automatically, so it shows how much our rule adds, not that the method is
   then correct.

Outcome of A and B: the step 13 finding stands for speed and distance. The
rule explains about a third of Hanoi's shift (0.013 of 0.037). Possible
causes of the rest, read from the code and NOT tested:
a. The 10 moments are averaged per episode first, so episodes with few
   usable moments count more per moment. With equal weights the t-only check
   would be 0.5 by construction, but only if b were fixed as well.
b. A blank episode's gripper event counts once it has lasted 0.2 s before
   the moment; the comparisons' events come from their whole first policy
   stretch. A new event in the last 0.2 s is therefore missed on one side
   only.
Seen after Part A, nothing changed: battery's left gripper starts at one of
two levels, the lower one just below the threshold, so small movements could
create false events and split the comparison groups (start values in the CSV).

LIMITS: joint speed is not gripper speed in mm/s; the success folder is a
filtered set; people decide when to take over, so this does not show it was
needed; with about 40 takeovers only a large effect can be seen, so a small
real effect may come out inconclusive.

Writes results/rss_before_takeover.csv (section, task, metric, group, value).
"""

import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from robot_data_quality.data import load
from robot_data_quality.datasets import DEMOS, ROLLOUTS
from robot_data_quality.handover import (LEFT_GRIP, PHASES, RIGHT_GRIP, FirstPhase, first_phase, gripper_phases,
                                         thresholds)
from robot_data_quality.kinematics import Chain, urdf_path
from robot_data_quality.moments import (Matcher, Moment, Speeds, find_moment, gripper_threshold, gripper_track,
                                        speed_percentile, start_pose_share)
from robot_data_quality.placing import (backward_speed, comparison_group, leave_one_out_slots, midrank_percentile,
                                        slot_row_column, window_measures)
from robot_data_quality.rss import (FPS, MODE, REPO_ID, REVISION, STATE, SUCCESS, TASKS, commander_takeovers, download,
                                    label_runs, read_motion)
from robot_data_quality.stats import bootstrap_ci, finding_after_change
from robot_data_quality.takeovers import episode_bounds

RESULTS = Path(__file__).resolve().parents[1] / "results"
JOINTS = [c for c in range(14) if c not in (LEFT_GRIP, RIGHT_GRIP)]
MIN_HOLD_S, LAG_S, WINDOW_S, AHEAD_S = 0.2, 0.1, 0.5, 0.5
LEAD_S = {"insert-mouse-battery": 0.75}  # the window ends this long before t; 0 for the others
MIN_GROUP, NEEDED = 10, 40
POSE_LIMIT, POSE_SHARE = 0.2, 0.9
BLANK_MOMENTS, BLANK_EPISODES, SEED = 10, 20, 0
STEP13 = dict(speed=(0.336, "below"), horizontal_distance=(0.715, "above"), height=(0.486, None))  # published
MEASURES = ("horizontal_distance", "height", "speed")  # order of window_measures
EMPTIED = 1  # tray rounds as in analysis/13 and 15
rows: list[dict] = []


def add(section: str, task: str, metric: str, value, group: str = "") -> None:
    rows.append(dict(section=section, task=task, metric=metric, group=group, value=value))


def save() -> None:
    pd.DataFrame(rows).to_csv(RESULTS / "rss_before_takeover.csv", index=False)
    print(f"\nwrote {RESULTS / 'rss_before_takeover.csv'}")


class Clock:
    """The rule's durations in frames."""

    def __init__(self, fps: float, lead_s: float = 0.0):
        self.hold, self.lag, self.window, self.ahead = (
            int(round(s * fps)) for s in (MIN_HOLD_S, LAG_S, WINDOW_S, AHEAD_S))
        self.reach = self.window + int(round(lead_s * fps))  # from the window's first frame to t


def match_takeovers(tracks, takeovers: list[int], matcher: Matcher, clock: Clock) -> tuple[list, Counter]:
    """[(moment, t, comparison group)] of the takeovers that are left, and why the others were dropped."""
    left, dropped = [], Counter(before_first_event=0, window_crosses_event=0, group_below_10=0)
    for i in takeovers:
        t = tracks[i].policy
        m = find_moment(tracks, i, t, clock.hold, clock.reach, clock.lag)
        if not isinstance(m, Moment):
            dropped[m] += 1
            continue
        group = matcher.group(m, clock.ahead, clock.reach, clock.lag)
        if len(group[0]) < MIN_GROUP:
            dropped["group_below_10"] += 1
            continue
        left.append((m, t, group))
    return left, dropped


def report_matching(section: str, task: str, n: int, left: list, dropped: Counter) -> None:
    sizes = [len(g[0]) for _, _, g in left]
    print(f"   first takeovers {n}; dropped: {dict(dropped)}; LEFT {len(left)}"
          + (f"; comparison group median {np.median(sizes):.0f}, range {min(sizes)}-{max(sizes)}" if sizes else ""))
    add(section, task, "first_takeovers", n)
    for k, v in dropped.items():
        add(section, task, "dropped", v, k)
    add(section, task, "takeovers_left", len(left))
    if sizes:
        for name, v in (("median", np.median(sizes)), ("min", min(sizes)), ("max", max(sizes))):
            add(section, task, "group_size", float(v), name)
        since = Counter(m.n_events for m, _, _ in left)
        print(f"   events before the takeovers left: {dict(sorted(since.items()))}")
        for k, v in sorted(since.items()):
            add(section, task, "left_by_events_before", v, str(k))


def report_thresholds(section: str, task: str, policy_left, policy_right) -> list:
    out = []
    for arm, signal in (("left", policy_left), ("right", policy_right)):
        threshold, low, high = gripper_threshold(signal)
        out.append(threshold)
        print(f"   {arm} gripper: 5th-95th percentile {low:.3f}-{high:.3f}, threshold "
              + ("none (unused)" if threshold is None else f"{threshold:.3f}"))
        for k, v in (("p5", low), ("p95", high), ("threshold", "none" if threshold is None else threshold)):
            add(section, task, k, v, arm)
    return out


def interval(section: str, task: str, values) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=float)
    low, high = bootstrap_ci(values, seed=SEED)
    for k, v in (("mean", values.mean()), ("low", low), ("high", high), ("width", high - low), ("n", len(values))):
        add(section, task, k, v)
    return values.mean(), low, high


def load_task(root: Path, task: str) -> list[dict]:
    out = []
    for path in sorted((root / task / SUCCESS).glob("data/*/*.parquet")):
        e = read_motion(path)
        mode, state = e[MODE], e[STATE]
        run = label_runs(mode)[0]
        policy = run.end if run.label == "inference" else 0
        found = commander_takeovers(mode)
        out.append(dict(state=state, policy=policy, inference=mode == "inference", teleop=bool((mode == "teleop").any()),
                        first=bool(found) and found[0].policy_start == 0 and found[0].onset == policy,
                        any=bool(found)))
    return out


def prepare(task: str, eps: list[dict]) -> dict:
    """Parts 1 and 2 for one task: start pose, thresholds, events, matching. No speed."""
    clock = Clock(FPS, LEAD_S.get(task, 0.0))
    print(f"\n{task}: {len(eps)} episodes; window [t - {clock.reach / FPS:.2f} s, "
          f"t - {(clock.reach - clock.window) / FPS:.2f} s)")
    share, worst = start_pose_share([e["state"][0, JOINTS] for e in eps], POSE_LIMIT)
    print(f"1. start pose: {share:.1%} of episodes within {POSE_LIMIT} rad of the median pose in every joint; largest "
          f"joint difference per episode: median {np.median(worst):.3f}, 90th percentile "
          f"{np.quantile(worst, 0.9):.3f}, max {worst.max():.3f} rad -> {'pass' if share >= POSE_SHARE else 'FAIL'}")
    for k, v in (("share_within_0.2_rad", share), ("largest_difference_median", np.median(worst)),
                 ("largest_difference_p90", np.quantile(worst, 0.9)), ("largest_difference_max", worst.max())):
        add("1_start_pose", task, k, v)

    print("2. matching")
    policy_frames = np.concatenate([e["state"][e["inference"]][:, [LEFT_GRIP, RIGHT_GRIP]] for e in eps])
    limits = report_thresholds("2_matching", task, policy_frames[:, 0], policy_frames[:, 1])
    tracks = [gripper_track(e["state"][:, LEFT_GRIP], e["state"][:, RIGHT_GRIP], limits, e["policy"], clock.hold)
              for e in eps]
    for name, sel in (("all", eps), ("without_teleop", [e for e in eps if not e["teleop"]])):
        n = [len(t.events) for t, e in zip(tracks, eps) if any(e is x for x in sel)]
        print(f"   gripper events in the first policy stretch, {name} ({len(n)} episodes): median {np.median(n):.0f}, "
              f"range {min(n)}-{max(n)}")
        for k, v in (("median", np.median(n)), ("min", min(n)), ("max", max(n))):
            add("2_matching", task, f"events_per_episode_{name}", float(v), k)
    print(f"   starting levels (left, right above threshold): {dict(Counter(t.first for t in tracks))}")
    for arm, column in enumerate((LEFT_GRIP, RIGHT_GRIP)):  # added after Part A was seen
        start = np.array([e["state"][0, column] for e in eps])
        for above in (False, True):
            chosen = start[[t.first[arm] == above for t in tracks]]
            group = f"{('left', 'right')[arm]} {'above' if above else 'below'} threshold"
            add("2_matching", task, "start_episodes", len(chosen), group)
            if len(chosen):
                add("2_matching", task, "start_value_median", float(np.median(chosen)), group)
    takeovers = [i for i, e in enumerate(eps) if e["first"]]
    later = sum(e["any"] and not e["first"] for e in eps)
    print(f"   episodes with a takeover {sum(e['any'] for e in eps)}, of which {later} had lost policy control before it")
    add("2_matching", task, "takeover_not_first_loss_of_control", later)
    left, dropped = match_takeovers(tracks, takeovers, Matcher(tracks, range(len(tracks))), clock)
    report_matching("2_matching", task, len(takeovers), left, dropped)
    return dict(clock=clock, tracks=tracks, pose_ok=share >= POSE_SHARE, left=len(left))


def known_answer() -> bool:
    """Part 3 on Dream Machines' rollouts. High gripper values mean closed there."""
    info, frames, commit = load(ROLLOUTS.repo_id, extra_columns=("intervention",), revision=ROLLOUTS.revision)
    fps, clock = info["fps"], Clock(info["fps"])
    print(f"\n3. KNOWN-ANSWER CHECK: {ROLLOUTS.repo_id} @ {commit}, window [t - {WINDOW_S} s, t)")
    state = np.stack(frames["observation.state"].to_numpy())
    human = frames["intervention"].to_numpy(dtype=bool)
    episode = frames["episode_index"].to_numpy()
    limits = report_thresholds("3_known_answer", "", state[~human, LEFT_GRIP], state[~human, RIGHT_GRIP])
    tracks, speeds, ids, takeovers = [], [], [], []
    for a, b in episode_bounds(episode):
        h = np.flatnonzero(human[a:b])
        policy = int(h[0]) if len(h) else b - a
        tracks.append(gripper_track(state[a:b, LEFT_GRIP], state[a:b, RIGHT_GRIP], limits, policy, clock.hold))
        speeds.append(backward_speed(state[a:b, JOINTS], clock.lag, fps))
        ids.append(int(episode[a]))
        last = tracks[-1].events[-1] if tracks[-1].events else None
        right = tracks[-1].first[1] ^ (sum(e.arm == 1 for e in tracks[-1].events) % 2 == 1)
        if len(h) and last is not None and last.arm == 0 and not last.above and right:
            takeovers.append(len(tracks) - 1)
    stage = pd.read_csv(RESULTS / "timeline.csv")
    step13 = set(stage[(stage["takeover"] == 1) & (stage["stage"] == "place")]["episode_index"])
    here = {ids[i] for i in takeovers}
    print(f"   first takeovers in the placing phase: {len(here)}; step 13's placing takeovers that are the rollout's "
          f"first: {len(step13)}; in both: {len(here & step13)}")
    add("3_known_answer", "", "step13_first_placing_takeovers", len(step13))
    add("3_known_answer", "", "in_both", len(here & step13))
    left, dropped = match_takeovers(tracks, takeovers, Matcher(tracks, range(len(tracks))), clock)
    report_matching("3_known_answer", "", len(takeovers), left, dropped)
    store = Speeds(speeds)
    pct = [speed_percentile(store, m, t, g, clock.reach, clock.window) for m, t, g in left]
    mean, low, high = interval("3_known_answer", "", pct)
    ok = high < 0.5
    print(f"   mean speed percentile {mean:.3f} [{low:.3f}, {high:.3f}], n = {len(pct)}; must be entirely below 0.5 "
          f"-> {'pass' if ok else 'FAIL'}")
    add("3_known_answer", "", "passed", int(ok))
    return ok


def blank_check(task: str, eps: list[dict], prep: dict) -> bool:
    """Part 4: random policy moments of episodes without teleop, ranked among each other."""
    clock, tracks = prep["clock"], prep["tracks"]
    pool = [i for i, e in enumerate(eps) if not e["teleop"]]
    blocked = [i for i, e in enumerate(eps) if e["teleop"]]
    speeds = Speeds([None if e["teleop"] else backward_speed(e["state"][:, JOINTS], clock.lag, FPS) for e in eps], blocked)
    matcher = Matcher(tracks, pool)
    rng = np.random.default_rng(SEED)
    means, means_at_t, moments, before_event = [], [], 0, 0
    for i in pool:
        usable = []
        for t in range(1, tracks[i].policy + 1):
            m = find_moment(tracks, i, t, clock.hold, clock.reach, clock.lag)
            if isinstance(m, Moment):
                group = matcher.group(m, clock.ahead, clock.reach, clock.lag)
                if len(group[0]) >= MIN_GROUP:
                    usable.append((m, t, group))
        if not usable:
            continue
        picks = rng.choice(len(usable), size=min(BLANK_MOMENTS, len(usable)), replace=False)
        chosen = [usable[p] for p in picks]
        means.append(np.mean([speed_percentile(speeds, m, t, g, clock.reach, clock.window) for m, t, g in chosen]))
        # Added after Part A: the same moments, comparisons needed at t only.
        at_t = [(m, t, matcher.group(m, 0, clock.reach, clock.lag)) for m, t, _ in chosen]
        means_at_t.append(np.mean([speed_percentile(speeds, m, t, g, clock.reach, clock.window) for m, t, g in at_t]))
        moments += len(chosen)
        before_event += sum(any(t - clock.hold < e.frame <= t + clock.ahead for e in tracks[i].events)
                            for _, t, _ in chosen)
    prep["blank"] = np.array(means), np.array(means_at_t)
    add("4_blank", task, "episodes_without_teleop", len(pool))
    add("4_blank", task, "moments", moments)
    add("4_blank", task, "moments_near_own_next_event", before_event)
    print(f"4. blank check, {task}: {len(means)} of {len(pool)} episodes contribute, {moments} moments "
          f"({before_event} with an event of their own that is not yet known or comes within {AHEAD_S} s)")
    if not means:
        add("4_blank", task, "n", 0)
        print("   no usable moment -> FAIL")
        return False
    mean, low, high = interval("4_blank", task, means)
    ok = low <= 0.5 <= high and len(means) >= BLANK_EPISODES
    print(f"   mean speed percentile {mean:.3f} [{low:.3f}, {high:.3f}], width {high - low:.3f}; must contain 0.5 with "
          f"at least {BLANK_EPISODES} episodes -> {'pass' if ok else 'FAIL'}")
    add("4_blank", task, "passed", int(ok))
    return ok


def step13_rule() -> None:
    """Added after Part A, check A: step 13's result with four comparison groups."""
    info, frames, _ = load(ROLLOUTS.repo_id, extra_columns=("intervention",), revision=ROLLOUTS.revision)
    _, demos, _ = load(DEMOS.repo_id, revision=DEMOS.revision)
    fps, clock = info["fps"], Clock(info["fps"])
    left_t, right_t = thresholds(np.stack(demos["observation.state"].to_numpy()))
    state = np.stack(frames["observation.state"].to_numpy())
    human = frames["intervention"].to_numpy(dtype=bool)
    episode = frames["episode_index"].to_numpy()
    xyz = Chain.from_file(urdf_path()).positions(state[:, 7:13])  # right tool0
    speed = np.full(len(episode), np.nan)
    phases, first_row, release = [], [], []
    for a, b in episode_bounds(episode):
        phase, _ = gripper_phases(state[a:b, LEFT_GRIP], state[a:b, RIGHT_GRIP], left_t, right_t, clock.hold)
        p = first_phase(phase, human[a:b], "right_alone")
        speed[a:b] = backward_speed(xyz[a:b], clock.lag, fps)
        end = p.start + p.length if p else 0
        released = p is not None and end < b - a and phase[end] == PHASES.index("after_release")
        release.append(xyz[a + end - 1] if released else np.full(3, np.nan))
        phases.append(p or FirstPhase(0, 0, 0.0, np.nan, False))
        first_row.append(a + phases[-1].start)
    counts = pd.read_csv(RESULTS / "tray_counts.csv", index_col="episode_index")["parts"]
    tray_round = ((counts <= EMPTIED) & (counts.shift(1, fill_value=EMPTIED + 1) > EMPTIED)).cumsum()
    tray_round = tray_round.reindex(np.unique(episode))
    row, column = slot_row_column(tray_round.groupby(tray_round).cumcount())
    slots = leave_one_out_slots(np.array(release), row, column, tray_round)
    length, policy = (np.array([getattr(p, k) for p in phases], dtype=float) for k in ("length", "policy"))
    takeovers = [(i, int(p.onset)) for i, p in enumerate(phases) if p.onset >= clock.window]

    def measures(j: int, k: int) -> np.ndarray:
        return window_measures(xyz, speed, slots[j], first_row[j] + k, clock.window)

    print(f"\nADDED AFTER PART A WAS SEEN (intervals only, no new tests)\nA. step 13's result, {len(takeovers)} placing "
          "takeovers: mean percentile [95% interval]")
    names = {"1 as published": (clock.ahead, clock.ahead), "2 phase at t only": (0, clock.ahead),
             "3 policy at t only": (clock.ahead, 0), "4 both at t only": (0, 0)}
    sizes, result = {}, {}
    for name, (phase_ahead, policy_ahead) in names.items():
        groups = [comparison_group(i, k, length, policy, phase_ahead, policy_ahead) for i, k in takeovers]
        sizes[name] = np.array([len(g) for g in groups])
        pct = []
        for (i, k), g in zip(takeovers, groups):
            if len(g) >= MIN_GROUP:
                own, ref = measures(i, k), np.array([measures(j, k) for j in g])
                pct.append([midrank_percentile(own[c], ref[:, c]) for c in range(3)])
        pct = np.array(pct)
        for c, m in enumerate(MEASURES):
            result[name, m] = (pct[:, c].mean(), *bootstrap_ci(pct[:, c], seed=SEED))
            for k, v in zip(("mean", "low", "high"), result[name, m]):
                add("A_step13_rule", "", f"{m}_{k}", v, name)
        add("A_step13_rule", "", "n", len(pct), name)
        add("A_step13_rule", "", "group_size_median", float(np.median(sizes[name])), name)
        print(f"   {name:19s} n = {len(pct)}, group median {np.median(sizes[name]):5.1f}  " + "  ".join(
            "{} {:.3f} [{:.3f}, {:.3f}]".format(m, *result[name, m]) for m in STEP13))
        if name.startswith("1"):
            saved = pd.read_csv(RESULTS / "before_takeover.csv").query("section == 'main' and metric == 'mean'")
            saved = saved.set_index("group")["value"].astype(float)
            same = len(pct) == 194 and all(round(result[name, m][0], 3) == v and np.isclose(result[name, m][0], saved[m])
                                           for m, (v, _) in STEP13.items())
            if not same:
                print("STOP: step 13 is not reproduced")
                add("A_step13_rule", "", "reproduced", 0)
                save()
                sys.exit(1)
            print("   reproduced: same as published and as results/before_takeover.csv")
            add("A_step13_rule", "", "reproduced", 1)
    both = sizes["4 both at t only"]
    for part, name in (("phase at t + 0.5 s", "3 policy at t only"), ("policy at t + 0.5 s", "2 phase at t only"),
                       ("both together", "1 as published")):
        removed = both - sizes[name]
        print(f"   needing {part}: removes a median of {np.median(removed):.1f} comparison rollouts per takeover "
              f"(range {removed.min()}-{removed.max()})")
        add("A_step13_rule", "", "removed_median", float(np.median(removed)), part)
    for m, (_, side) in STEP13.items():
        if side:
            reading = finding_after_change(*result["4 both at t only", m], side)
            print(f"   reading for {m} (group 4): {reading}")
            add("A_step13_rule", "", "reading", reading, m)


def hanoi_blank_rule(prep: dict) -> None:
    """Added after Part A, check B: the blank check without the t + 0.5 s rule, same moments."""
    task = TASKS[2]
    with_rule, at_t = prep["blank"]
    print(f"B. {task} blank check, {len(at_t)} episodes, same moments:")
    for name, x in (("rule at t + 0.5 s (Part A)", with_rule), ("rule at t only", at_t),
                    ("difference (Part A minus t only)", with_rule - at_t)):
        low, high = bootstrap_ci(x, seed=SEED)
        print(f"   {name:33s} {x.mean():+.3f} [{low:+.3f}, {high:+.3f}]")
        for k, v in (("mean", x.mean()), ("low", low), ("high", high)):
            add("B_blank_rule", task, k, v, name)
    print("   without the rule this check gives about 0.5 almost automatically: it shows how much the rule adds, "
          "not that the method is then correct")


def main() -> None:
    root = download()
    print(f"{REPO_ID} @ {REVISION} (CC BY-NC 4.0), {SUCCESS} only\nPART A")
    data = {task: load_task(root, task) for task in TASKS}
    prep = {task: prepare(task, eps) for task, eps in data.items()}
    if not known_answer():
        print("STOP: the method cannot find a result we know. Nothing else is run.")
        add("verdict", "", "known_answer", "STOP")
        save()
        sys.exit(1)
    print()
    print_lines = []
    for task, eps in data.items():
        blank_ok, p = blank_check(task, eps, prep[task]), prep[task]
        go = p["pose_ok"] and blank_ok and p["left"] >= NEEDED
        add("verdict", task, "goes_on", int(go))
        print_lines.append(f"   {task:24s} start pose {'pass' if p['pose_ok'] else 'FAIL'}; blank check "
                           f"{'pass' if blank_ok else 'FAIL'}; takeovers left {p['left']} (needs {NEEDED}) -> "
                           f"{'GOES ON' if go else 'DROPS OUT'}")
    print("\nPART A RESULT\n" + "\n".join(print_lines))
    print("   closed: Part B was declared but never run")
    step13_rule()
    hanoi_blank_rule(prep[TASKS[2]])
    save()


if __name__ == "__main__":
    main()
