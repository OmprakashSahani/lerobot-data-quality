"""Just before a placing takeover, are the robot's states less covered by the
demos than those of other attempts at the same moment?

Why again: steps 3, 4 and 12 compared single "ordinary" frames, a method
that figure 4 (analysis/21) showed to be sensitive. Intervals only, no test
(the project stays at 14). Nothing here was computed before these rules
were committed.

SETUP
- Step 13's 194 placing takeovers, phase clock (t = time since the first
  right_alone phase began) and comparison group: every other attempt still in
  that phase and under policy control at t + 0.5 s, at least 10 attempts.
- One mean per attempt over [t - 0.5 s, t), all 50 Hz frames.
- Coverage as in analysis/03, on the 14 standardised state values, demo
  frames at 10 Hz: distance to the nearest demo state, and support (number of
  different demos with a state within 0.45).
- Each takeover's mid-rank percentile in its group. Distance above 0.5 and
  support below 0.5 mean less covered.
- Reported: mean percentile, 95% bootstrap interval over takeovers, n, and in
  own units the median over takeovers of their value and of their group's median.

0. REPRODUCE FIRST, stop if anything differs: 194 takeovers with median group
   96, and analysis/03's mean percentiles 0.481 (distance), 0.503 (support).

READING, fixed before running, applied in this order to the main comparison:
1. Both intervals inside [0.42, 0.58]: no difference that matters. Claim holds.
2. The measures disagree (one interval entirely on the "less covered" side of
   0.5, the other entirely on the "better covered" side): mixed. README must
   report both and must not say that coverage is ruled out.
3. Distance entirely above 0.5, or support entirely below 0.5: less covered.
   README's coverage claim must be corrected.
4. Distance entirely below 0.5, or support entirely above 0.5: better covered.
   The claim holds, and we say so.
5. Otherwise: inconclusive. No clear difference found, but a moderate one
   cannot be ruled out, and README must say exactly that.

CHECKS, they do not change the reading:
a. Group needed only at t (phase and policy control at t, not t + 0.5 s).
b. Same tray round only, at least 5 attempts in the group (as in step 13).
c. Window ending 0.5 s earlier, [t - 1.0 s, t - 0.5 s), same groups;
   takeovers whose window would start before the phase are dropped.
d. Same task stage: every window frame ranked among all policy-controlled
   10 Hz frames of the other attempts in its stage bin (20 bins, at least 50
   frames), every attempt weighted equally (pool 4 of analysis/21), averaged
   per takeover. If a takeover is less covered at the same moment but not at
   the same stage, being at another point of the path is a likely
   explanation. But the stage comes from the same nearest-demo lookup as the
   distance (step 4's caveat), so this check cannot decide alone.
e. Coverage of all attempts over time since placing began: per 0.25 s from 0
   to 5 s, policy-controlled frames, median and quartiles over attempts.

ADDED AFTER THE MAIN RESULT AND a-e WERE SEEN. Descriptive, no test. Outcome
so far: reading 1, "no difference that matters"; c and d lean slightly
towards less covered in support; e shows that coverage gets thinner during
placing for all attempts, which the same-moment comparison cannot see.
f. IS PLACING THE THINLY COVERED PART OF THE TASK? Phases from the grippers
   alone, as in step 12 (analysis/14), 10 Hz. Placing (right_alone) is split
   into the first 1.0 s after each such stretch began and the rest. Per
   phase, policy-controlled frames only:
   - distance and support: one mean per attempt, then median and quartiles
     over attempts, and the number of attempts
   - takeovers per policy minute, with step 12's method and intervals
     (its published rates and intervals are reproduced first)
   - the same two measures for the demos, each demo compared only with the
     OTHER demos (distance: leave one demo out; support: minus the demo
     itself, which is always within the radius)
   READING, fixed before running f:
   1. "Placing is the least covered part" only if, after its first 1.0 s,
      placing has both the lowest median support and the highest median
      distance of all phases under policy control. Otherwise say which phase is.
   2. If the demos also have few other demos nearby in that phase, the
      thinness comes from the demos being spread out there. If the demos have
      clearly more (at least twice the median support), the policy goes where
      the demos do not.
   3. Whatever it shows, it is a pattern over a few phases. It cannot show
      that thin coverage causes takeovers, because placing is also the most
      precise part.

   ADDED AFTER f WAS SEEN: the same row for placing as a whole, compared with
   the other unsplit phases, reported whatever it shows. The 1.0 s split was
   chosen after check e had shown that coverage thins during placing. If whole
   placing is not the least covered part on both measures, README's Claim must
   say that the result is about placing after its first second.
   Two corrections to how f may be read:
   - Point 2: policy frames stop at the takeover, usually about 2.3 s into
     placing, while the demos continue to the slot. The two cover different
     parts of placing, so their medians cannot be compared as "the demos are
     more spread out than the policy". What stays: the demos also have few
     other demos nearby there, so the thinness is not simply the policy
     leaving the demos.
   - Point 3: that placing is the most precise part was not measured. Placing
     differs from the other parts in other ways too, such as the precision it
     probably needs.

LIMITS: only 194 of the 285 takeovers; joint and gripper positions only, not
images; the robot is also slower and further from its slot, so a difference
could come from being at another point of the path, not from poor demos;
takeovers share comparison attempts, so their percentiles are not fully
independent.

Writes results/coverage_same_moment.csv (section, group, metric, value).
"""

from pathlib import Path

import numpy as np
import pandas as pd

from robot_data_quality.coverage import DemoIndex
from robot_data_quality.data import load
from robot_data_quality.datasets import DEMOS, ROLLOUTS
from robot_data_quality.handover import LEFT_GRIP, PHASES, RIGHT_GRIP, first_phase, gripper_phases, thresholds
from robot_data_quality.placing import comparison_group, midrank_percentile
from robot_data_quality.reference import StagePool, coverage_reading, least_covered, thinness_reading
from robot_data_quality.stats import bootstrap_ci
from robot_data_quality.takeovers import episode_bounds, label_frames, stage_matched_percentile, takeover_onsets

RESULTS = Path(__file__).resolve().parents[1] / "results"
MEASURES = ("distance", "support")
STEP, RADIUS, N_BINS, MIN_POOL = 5, 0.45, 20, 50  # as in analysis/03 and 21
MIN_HOLD_S, WINDOW_S, AHEAD_S = 0.2, 0.5, 0.5  # as in analysis/15
MIN_GROUP, MIN_GROUP_ROUND, EMPTIED = 10, 5, 1
BIN_S, END_S = 0.25, 5.0
FIRST_S = 1.0  # check f: placing is split here
PLACING_FIRST, PLACING_REST, PLACING_WHOLE = "placing, first 1.0 s", "placing, after 1.0 s", "placing, whole"
CHUNK = 5000  # frames per support query, keeps memory small
rows: list[dict] = []


def add(section: str, group: str, values: dict) -> None:
    rows.extend(dict(section=section, group=group, metric=k, value=v) for k, v in values.items())


def summary(percentiles: np.ndarray) -> dict:
    low, high = bootstrap_ci(percentiles, seed=0)
    return dict(mean=percentiles.mean(), low=low, high=high, n=len(percentiles))


def split_phases(state, episode, left_t: float, right_t: float, fps: float) -> np.ndarray:
    """Phase name of every frame (step 12), with placing (right_alone) split
    at FIRST_S after each right_alone stretch began."""
    names = np.empty(len(state), dtype=object)
    for a, b in episode_bounds(episode):
        phase, _ = gripper_phases(state[a:b, LEFT_GRIP], state[a:b, RIGHT_GRIP], left_t, right_t,
                                  int(round(MIN_HOLD_S * fps)))
        change = np.r_[0, np.flatnonzero(np.diff(phase)) + 1]
        since = np.arange(b - a) - np.repeat(change, np.diff(np.r_[change, b - a]))
        name = np.array(PHASES, dtype=object)[phase]
        placing = name == "right_alone"
        name[placing] = np.where(since[placing] < FIRST_S * fps, PLACING_FIRST, PLACING_REST)
        names[a:b] = name
    return names


def per_phase(phase, episode, values: dict) -> dict[str, dict]:
    """Per phase: number of episodes, and quartiles over episodes of each episode's mean."""
    frames = pd.DataFrame(dict(phase=phase, episode=episode, **values))
    out = {}
    for name, f in frames.groupby("phase"):
        q = f.groupby("episode")[list(values)].mean().quantile([0.25, 0.5, 0.75])
        out[name] = dict(episodes=f["episode"].nunique(), **{
            f"{m}_{s}": q.loc[level, m] for m in values for s, level in (("q1", 0.25), ("median", 0.5), ("q3", 0.75))})
    return out


def main() -> None:
    info, rollouts, commit_r = load(ROLLOUTS.repo_id, extra_columns=("intervention",), revision=ROLLOUTS.revision)
    _, demos, commit_d = load(DEMOS.repo_id, revision=DEMOS.revision)
    fps = info["fps"]
    print(f"demos    {DEMOS.repo_id} @ {commit_d}\nrollouts {ROLLOUTS.repo_id} @ {commit_r}")
    demo_state = np.stack(demos["observation.state"].to_numpy())
    left_t, right_t = thresholds(demo_state)
    at10 = (demos["frame_index"] % STEP == 0).to_numpy()
    index = DemoIndex(demo_state[at10], demos["episode_index"][at10], demos["frame_index"][at10])
    state = np.stack(rollouts["observation.state"].to_numpy())
    human = rollouts["intervention"].to_numpy(dtype=bool)
    episode = rollouts["episode_index"].to_numpy()
    is10 = rollouts["frame_index"].to_numpy() % STEP == 0

    # ---- First placing phase of every attempt.
    n_win, ahead = int(round(WINDOW_S * fps)), int(round(AHEAD_S * fps))
    per, placing = [], np.zeros(len(state), dtype=bool)
    since = np.full(len(state), -1)
    for a, b in episode_bounds(episode):
        phase, _ = gripper_phases(state[a:b, LEFT_GRIP], state[a:b, RIGHT_GRIP], left_t, right_t,
                                  int(round(MIN_HOLD_S * fps)))
        p = first_phase(phase, human[a:b], "right_alone")
        if p is None:
            per.append(dict(episode=int(episode[a]), start=-1, length=np.nan, policy=np.nan, onset=np.nan))
            continue
        per.append(dict(episode=int(episode[a]), start=a + p.start, length=p.length, policy=p.policy, onset=p.onset))
        rows_ = np.arange(a + p.start, a + p.start + p.length)
        since[rows_] = np.arange(p.length)
        placing[rows_] = ~human[rows_]
    per = pd.DataFrame(per).set_index("episode")
    length, policy, start = per["length"].to_numpy(), per["policy"].to_numpy(), per["start"].to_numpy()
    takeovers = [(i, int(k)) for i, k in enumerate(per["onset"]) if not np.isnan(k)]
    counts = pd.read_csv(RESULTS / "tray_counts.csv", index_col="episode_index")["parts"]
    new_round = (counts <= EMPTIED) & (counts.shift(1, fill_value=EMPTIED + 1) > EMPTIED)
    tray_round = (new_round.cumsum() - 1).reindex(per.index).to_numpy()

    # ---- Coverage of every frame needed below.
    labels = label_frames(rollouts, fps)
    old = (is10 & labels.isin(["pre_takeover", "ordinary"])).to_numpy()  # analysis/03's frames
    needed = np.flatnonzero(placing | old | (is10 & ~human))
    cover = {m: np.full(len(state), np.nan) for m in MEASURES}
    cover["distance"][needed], nearest = index.nearest(state[needed])
    stage = np.full(len(state), -1)
    stage[needed] = np.minimum((index.progress[nearest] * N_BINS).astype(int), N_BINS - 1)
    for part in np.array_split(needed, len(needed) // CHUNK + 1):
        cover["support"][part] = index.support(state[part], RADIUS)

    # ---- 0. Reproduce.
    groups = [comparison_group(i, k, length, policy, ahead) for i, k in takeovers]
    group_median = float(np.median([len(g) for g in groups]))
    print(f"\n0. {len(takeovers)} placing takeovers, median group {group_median:.0f}")
    add("0_reproduce", "", dict(takeovers=len(takeovers), group_size_median=group_median))
    published = pd.read_csv(RESULTS / "robustness.csv").query("variant == 'baseline'").set_index("measure")["mean_pct"]
    same = len(takeovers) == 194 and group_median == 96
    for m in MEASURES:
        value = stage_matched_percentile(pd.Series(cover[m][old]), pd.Series(stage[old]), labels[old].reset_index(drop=True),
                                         pd.Series(episode[old])).mean()
        same &= bool(np.isclose(value, published[m], atol=1e-6))
        print(f"   analysis/03 {m}: {value:.3f} (published {published[m]:.3f})")
        add("0_reproduce", m, dict(analysis_03_mean=value))
    if not same:
        raise SystemExit("STOP: not reproduced")

    # ---- Main comparison and checks a-c.
    def compare(name: str, title: str, chosen: list[np.ndarray], min_group: int = MIN_GROUP, lead: int = 0) -> dict:
        """Percentiles over the window that ends `lead` frames before t, among each takeover's group."""
        percentiles, own_values, group_values, sizes = [], [], [], []
        small = early = 0
        for (i, k), group in zip(takeovers, chosen):
            if k - lead - n_win < 0:
                early += 1
            elif len(group) < min_group:
                small += 1
            else:
                window = np.arange(k - lead - n_win, k - lead)
                values = {m: cover[m][start[np.r_[i, group]][:, None] + window].mean(axis=1) for m in MEASURES}
                percentiles.append([midrank_percentile(v[0], v[1:]) for v in values.values()])
                own_values.append([v[0] for v in values.values()])
                group_values.append([np.median(v[1:]) for v in values.values()])
                sizes.append(len(group))
        if np.isnan(own_values).any() or np.isnan(group_values).any():
            raise SystemExit("STOP: a window contains a frame without coverage")
        print(f"\n{title}\n   {len(sizes)} takeovers, median group {np.median(sizes):.0f}; dropped: {small} with a group "
              f"below {min_group}, {early} with a window starting before the phase")
        add(name, "", dict(group_size_median=float(np.median(sizes)), dropped_small_group=small, dropped_window_early=early))
        intervals = {}
        for c, m in enumerate(MEASURES):
            s = summary(np.array(percentiles)[:, c])
            own, other = np.median(np.array(own_values)[:, c]), np.median(np.array(group_values)[:, c])
            add(name, m, dict(**s, takeover_median=own, group_median_of_medians=other))
            print(f"   {m:8s} {s['mean']:.3f} [{s['low']:.3f}, {s['high']:.3f}]  n = {s['n']}; "
                  f"median {own:.3f} before a takeover, {other:.3f} in the group")
            intervals[m] = (s["low"], s["high"])
        return intervals

    main_result = compare("main", "MAIN. same moment, [t - 0.5 s, t)", groups)
    reading = coverage_reading(main_result["distance"], main_result["support"])
    add("main", "", dict(reading=reading))
    print(f"   READING: {reading}")
    compare("a_group_at_t", "a. group needed only at t", [comparison_group(i, k, length, policy, 0) for i, k in takeovers])
    compare("b_same_round", "b. same tray round only",
            [g[tray_round[g] == tray_round[i]] for (i, _), g in zip(takeovers, groups)], MIN_GROUP_ROUND)
    compare("c_window_earlier", "c. window ending 0.5 s earlier, [t - 1.0 s, t - 0.5 s)", groups, lead=n_win)

    # ---- d. Same stage, every attempt weighted equally.
    print("\nd. same task stage, all policy frames, every attempt weighted equally")
    pool_rows = np.flatnonzero(is10 & ~human)
    for m in MEASURES:
        pool = StagePool(cover[m][pool_rows], stage[pool_rows], episode[pool_rows], MIN_POOL)
        ranked = []
        for i, k in takeovers:
            w = np.arange(start[i] + k - n_win, start[i] + k)
            ranked.append(pool.rank(cover[m][w], stage[w], per.index[i], equal_episodes=True))
        kept = [r for r in ranked if not np.isnan(r.percentile)]
        s = summary(np.array([r.percentile for r in kept]))
        extra = dict(dropped=len(ranked) - len(kept), takeovers_with_some_frames_unranked=sum(r.unranked > 0 for r in kept),
                     pool_attempts_median=float(np.median([r.attempts for r in kept])))
        add("d_same_stage", m, dict(**s, **extra))
        print(f"   {m:8s} {s['mean']:.3f} [{s['low']:.3f}, {s['high']:.3f}]  n = {s['n']}, dropped {extra['dropped']}, "
              f"{extra['takeovers_with_some_frames_unranked']} with some frames unranked; median "
              f"{extra['pool_attempts_median']:.0f} other attempts per stage")

    # ---- e. Coverage over time since placing began.
    print("\ne. all attempts over time since placing began: median [quartiles] over attempts\n"
          "   seconds    attempts  distance              support")
    chosen = placing & (since < END_S * fps)
    frames = pd.DataFrame(dict(episode=episode[chosen], bin=np.floor(since[chosen] / fps / BIN_S).astype(int),
                               **{m: cover[m][chosen] for m in MEASURES}))
    for b, f in frames.groupby("bin"):
        q = f.groupby("episode")[list(MEASURES)].mean().quantile([0.25, 0.5, 0.75])
        add("e_time_bin", f"{b * BIN_S:.2f}", dict(attempts=f["episode"].nunique(), **{
            f"{m}_{name}": q.loc[level, m] for m in MEASURES for name, level in (("q1", 0.25), ("median", 0.5), ("q3", 0.75))}))
        d, s = q["distance"].to_numpy(), q["support"].to_numpy()
        print(f"   {b * BIN_S:.2f}-{(b + 1) * BIN_S:.2f}  {f['episode'].nunique():6d}    {d[1]:.3f} [{d[0]:.3f}, {d[2]:.3f}]  "
              f"{s[1]:5.1f} [{s[0]:.1f}, {s[2]:.1f}]")

    # ---- f. Added after a-e were seen: coverage and takeover rate per phase.
    phase = split_phases(state, episode, left_t, right_t, fps)
    onsets = takeover_onsets(rollouts)
    n_ep = episode.max() + 1
    rng = np.random.default_rng(0)  # one generator, phases in step 12's order, so its intervals come out the same

    def rate(names: tuple[str, ...]) -> dict | None:
        """Takeovers per policy minute as in analysis/14, None without policy time."""
        minutes = np.bincount(episode[pool_rows][np.isin(phase[pool_rows], names)], minlength=n_ep) / (fps / STEP * 60)
        count = np.bincount(episode[onsets][np.isin(phase[onsets], names)], minlength=n_ep)
        if not minutes.sum():
            return None
        boot = []
        for _ in range(2000):
            i = rng.integers(0, n_ep, n_ep)
            boot.append(count[i].sum() / minutes[i].sum() if minutes[i].sum() else np.nan)
        low, high = np.nanpercentile(boot, [2.5, 97.5])
        return dict(takeovers=int(count.sum()), policy_minutes=minutes.sum(), rate=count.sum() / minutes.sum(),
                    rate_low=low, rate_high=high)

    rates = {name: rate((PLACING_FIRST, PLACING_REST) if name == "right_alone" else (name,)) for name in PHASES}
    step12 = pd.read_csv(RESULTS / "stage_check.csv").query("section == 'phase_rate_ci'").set_index("group")
    for name, line in step12.iterrows():
        r = rates[name]
        if not np.allclose([r["rate"], r["rate_low"], r["rate_high"]], line[["value", "ci_low", "ci_high"]].astype(float),
                           rtol=1e-4, atol=1e-5):
            raise SystemExit(f"STOP: step 12's rate for {name} is not reproduced")
    rates.update({name: rate((name,)) for name in (PLACING_FIRST, PLACING_REST)})
    rates[PLACING_WHOLE] = rates["right_alone"]
    whole = lambda names: np.where(np.isin(names, (PLACING_FIRST, PLACING_REST)), PLACING_WHOLE, names)
    policy_values = {m: cover[m][pool_rows] for m in MEASURES}
    under_policy = per_phase(phase[pool_rows], episode[pool_rows], policy_values)
    demo_episode = demos["episode_index"].to_numpy()
    others = np.concatenate([index.support(part, RADIUS) for part in np.array_split(demo_state[at10], 8)]) - 1
    demo_phase = split_phases(demo_state, demo_episode, left_t, right_t, fps)[at10]
    demo_values = dict(distance=index.leave_one_episode_out(), support=others)
    in_demos = per_phase(demo_phase, demo_episode[at10], demo_values)
    unsplit = per_phase(whole(phase[pool_rows]), episode[pool_rows], policy_values)
    shown = {**under_policy, PLACING_WHOLE: unsplit[PLACING_WHOLE]}
    shown_demos = {**in_demos, PLACING_WHOLE: per_phase(whole(demo_phase), demo_episode[at10], demo_values)[PLACING_WHOLE]}
    print("\nf. (added later) per phase, policy-controlled frames, 10 Hz: median [quartiles] over attempts; step 12's "
          "rates reproduced\n   phase                 attempts support           distance              takeovers, "
          "minutes, per minute     | demos: n  support           distance")
    for name in ("before_pick", "left_holding", "both_holding", PLACING_FIRST, PLACING_REST, "after_release", PLACING_WHOLE):
        p, d, r = shown[name], shown_demos[name], rates[name]
        add("f_phase_policy", name, dict(**p, **r))
        add("f_phase_demos", name, d)
        cells = [f"{x['support_median']:5.1f} [{x['support_q1']:.1f}, {x['support_q3']:.1f}]".ljust(18)
                 + f"{x['distance_median']:.3f} [{x['distance_q1']:.3f}, {x['distance_q3']:.3f}]" for x in (p, d)]
        print(f"   {name:21s} {p['episodes']:5d}  {cells[0]}  {r['takeovers']:3d}, {r['policy_minutes']:5.2f}, {r['rate']:5.1f} "
              f"[{r['rate_low']:.1f}, {r['rate_high']:.1f}]".ljust(105) + f"| {d['episodes']:3d}  {cells[1]}")
    left_out = sorted((set(under_policy) | set(in_demos)) - {PLACING_FIRST, PLACING_REST, *PHASES[:3], "after_release"})
    print(f"   phases not shown: {left_out or 'none'}")
    lowest, furthest = least_covered({k: v["support_median"] for k, v in under_policy.items()},
                                     {k: v["distance_median"] for k, v in under_policy.items()})
    is_placing = lowest == furthest == [PLACING_REST]
    print(f"   1. lowest median support: {', '.join(lowest)}; highest median distance: {', '.join(furthest)} -> placing after "
          f"its first 1.0 s is {'' if is_placing else 'NOT '}the least covered part")
    add("f_reading", "", dict(lowest_support=" / ".join(lowest), highest_distance=" / ".join(furthest),
                              placing_least_covered=int(is_placing)))
    for name in dict.fromkeys(lowest + furthest):
        why = thinness_reading(under_policy[name]["support_median"], in_demos[name]["support_median"])
        add("f_reading", name, dict(thinness=why))
        print(f"   2. {name}: median support {under_policy[name]['support_median']:.2f} under the policy, "
              f"{in_demos[name]['support_median']:.2f} in the demos -> {why}")
    lowest, furthest = least_covered({k: v["support_median"] for k, v in unsplit.items()},
                                     {k: v["distance_median"] for k, v in unsplit.items()})
    add("f_reading", PLACING_WHOLE, dict(lowest_support=" / ".join(lowest), highest_distance=" / ".join(furthest),
                                         placing_least_covered=int(lowest == furthest == [PLACING_WHOLE])))
    print(f"   whole placing against the other unsplit phases: lowest median support: {', '.join(lowest)}; "
          f"highest median distance: {', '.join(furthest)}")

    add("setup", "", dict(radius=RADIUS))  # what counts as nearby; read by the paper figure
    pd.DataFrame(rows).to_csv(RESULTS / "coverage_same_moment.csv", index=False)
    print(f"\nwrote {RESULTS / 'coverage_same_moment.csv'}")


if __name__ == "__main__":
    main()
