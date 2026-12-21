"""Is the takeover stage the handover?

1. Demos: left (state index 6) and right (index 13) gripper against task
   progress (frame_index / (episode length - 1)): median and 25-75% band.
   0 = open, high = closed; each gripper has one holding level in the demos.
2. Demos: per demo, the handover = right gripper closes while the left is
   closed, then the left opens. Progress at both events and the gap in seconds.
3. Rollouts: frames in the last second before a takeover vs ordinary frames at
   the same task stage (as in analysis/03): share with both grippers at the
   holding level (mid-handover), with neither closed, and with an early left
   release command (left still closed, left action commands open, right not
   closed). Plus an event-locked view: gripper state and action from -5 s to
   the takeover onset, against matched ordinary moments at the same stage.
   Handover gap (right closes -> left opens) per event, in demos and rollouts.
   Right-gripper holding level before takeovers vs matched moments, and in
   human- vs policy-controlled frames; 10 random takeovers to watch.

Stage caveat: the task stage of a rollout frame comes from its nearest demo
frame. A failed handover (e.g. the left opening too early) can look like a
post-handover state, so it may be assigned to a later stage by that lookup.

Writes results/handover.csv and results/handover.png.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from robot_data_quality.coverage import DemoIndex  # noqa: E402
from robot_data_quality.data import load  # noqa: E402
from robot_data_quality.datasets import DEMOS, ROLLOUTS  # noqa: E402
from robot_data_quality.handover import debounce, handover_events  # noqa: E402
from robot_data_quality.takeovers import label_frames, takeover_onsets  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"
LEFT, RIGHT = 6, 13  # gripper index in observation.state and action
GRID = np.linspace(0, 1, 201)  # task progress, every 0.5%
MIN_HOLD_S = 0.2  # a closed/open change must last this long (debounce)
CLOSED_EMPTY = 0.93  # above every holding level seen (demos ~0.90 L / ~0.82 R,
#                      rollouts ~0.90 L / ~0.87 R): closed with nothing in the hand
ACTION_OPEN = 0.5  # commanded gripper: ~0 = open, ~1 = close
STEP, N_BINS, MIN_ORDINARY = 5, 20, 50  # as in analysis/03
WINDOW_S = 5.0
K_MATCH = 5  # matched ordinary moments per takeover
HOLD_S = 2.0  # window before onset for the right holding level
N_EXAMPLES = 10  # random takeovers listed for the visualizer
N_BOOT, SEED = 2000, 0

# Reference palette (dataviz skill). Blue/orange = ordinary/takeover, as in
# results/takeovers_vs_coverage.png; the demo panel uses neutral inks instead.
ORDINARY, TAKEOVER = "#257de0", "#f47230"
TEXT, TEXT_2, GRID_INK, BAND = "#191919", "#666666", "#e5e5e5", "#f2f2f2"
SIDE_INK = {"left": TEXT, "right": "#8c8c8c"}


def stack(df: pd.DataFrame, column: str, index: int) -> np.ndarray:
    return np.stack(df[column].to_numpy())[:, index]


def style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(TEXT_2)
        ax.spines[side].set_linewidth(0.6)
    ax.tick_params(colors=TEXT_2, labelcolor=TEXT, labelsize=6.5, width=0.6)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------- part 1 + 2
def demo_part(demos: pd.DataFrame, fps: float, rows: list[dict]) -> dict:
    """Gripper curves and handover events in the demos."""
    left_all, right_all = stack(demos, "observation.state", LEFT), stack(demos, "observation.state", RIGHT)
    hold = {"left": np.median(left_all[left_all > 0.7]), "right": np.median(right_all[right_all > 0.7])}
    threshold = {side: level / 2 for side, level in hold.items()}
    min_frames = int(round(MIN_HOLD_S * fps))

    curves = {"left": [], "right": []}
    events = []
    for ep, g in demos.groupby("episode_index"):
        frame = g["frame_index"].to_numpy()
        progress = frame / frame.max()
        left, right = stack(g, "observation.state", LEFT), stack(g, "observation.state", RIGHT)
        curves["left"].append(np.interp(GRID, progress, left))
        curves["right"].append(np.interp(GRID, progress, right))
        found = handover_events(left, right, threshold["left"], threshold["right"], min_frames)
        if found is not None:
            rc, lo = found
            events.append((ep, progress[rc], progress[lo], (frame[lo] - frame[rc]) / fps))
    events = pd.DataFrame(events, columns=["episode", "right_close", "left_open", "gap_s"])
    n_demos = demos["episode_index"].nunique()

    print(f"holding level (median of state > 0.7): left {hold['left']:.3f}, right {hold['right']:.3f}")
    print(f"closed threshold (half of it):        left {threshold['left']:.3f}, "
          f"right {threshold['right']:.3f}; debounce {MIN_HOLD_S} s")
    print(f"handover found in {len(events)} / {n_demos} demos")
    for side in ("left", "right"):
        rows.append(dict(section="demos", metric="holding_level", group=side, value=hold[side]))
        rows.append(dict(section="demos", metric="closed_threshold", group=side, value=threshold[side]))
    rows.append(dict(section="demos", metric="handover_found", group="demos",
                     value=len(events), n=n_demos))
    for column, unit in [("right_close", "progress"), ("left_open", "progress"), ("gap_s", "s")]:
        p10, p50, p90 = np.percentile(events[column], [10, 50, 90])
        print(f"  {column:11s} median {p50:.3f}  10-90% [{p10:.3f}, {p90:.3f}] ({unit})")
        rows.append(dict(section="demos", metric=column, group="median", value=p50,
                         ci_low=p10, ci_high=p90, n=len(events), note="ci = 10th-90th pct"))
    return dict(curves={k: np.array(v) for k, v in curves.items()}, events=events,
                hold=hold, threshold=threshold, n_demos=n_demos)


# -------------------------------------------------------------------- part 3
def frame_flags(df: pd.DataFrame, threshold: dict) -> pd.DataFrame:
    left, right = stack(df, "observation.state", LEFT), stack(df, "observation.state", RIGHT)
    left_cmd = stack(df, "action", LEFT)
    left_closed, right_closed = left > threshold["left"], right > threshold["right"]
    return pd.DataFrame({
        "mid_handover": left_closed & (left <= CLOSED_EMPTY) & right_closed & (right <= CLOSED_EMPTY),
        "neither_closed": ~left_closed & ~right_closed,
        "early_left_release": left_closed & (left_cmd < ACTION_OPEN) & ~right_closed,
        "closed_empty": (left > CLOSED_EMPTY) | (right > CLOSED_EMPTY),
    }, index=df.index)


def stage_matched_shares(kept: pd.DataFrame, flag: str) -> tuple[float, float, np.ndarray]:
    """Share of pre_takeover frames with `flag`, and of ordinary frames reweighted
    to the pre_takeover stage mix; plus bootstrap (over rollouts) differences."""
    ok_bins = kept.loc[kept["label"] == "ordinary", "stage_bin"].value_counts()
    ok_bins = ok_bins[ok_bins >= MIN_ORDINARY].index
    k = kept[kept["stage_bin"].isin(ok_bins)]
    rollouts = np.sort(k["episode_index"].unique())
    shape = (len(rollouts), N_BINS)

    def counts(label: str) -> tuple[np.ndarray, np.ndarray]:
        sub = k[k["label"] == label]
        r = np.searchsorted(rollouts, sub["episode_index"])
        n, hit = np.zeros(shape), np.zeros(shape)
        np.add.at(n, (r, sub["stage_bin"]), 1)
        np.add.at(hit, (r, sub["stage_bin"]), sub[flag].to_numpy())
        return n, hit

    pre_n, pre_hit = counts("pre_takeover")
    ord_n, ord_hit = counts("ordinary")

    def shares(weights: np.ndarray) -> tuple[float, float]:
        pn, ph = weights @ pre_n, weights @ pre_hit
        on, oh = weights @ ord_n, weights @ ord_hit
        pre_share = ph.sum() / pn.sum()
        mix = pn / pn.sum()
        with np.errstate(invalid="ignore", divide="ignore"):
            ord_bin = np.where(on > 0, oh / on, np.nan)
        used = (mix > 0) & ~np.isnan(ord_bin)
        ord_share = np.sum(mix[used] * ord_bin[used]) / mix[used].sum()
        return pre_share, ord_share

    pre_share, ord_share = shares(np.ones(len(rollouts)))
    rng = np.random.default_rng(SEED)
    diffs = []
    for _ in range(N_BOOT):
        w = np.bincount(rng.integers(0, len(rollouts), len(rollouts)), minlength=len(rollouts))
        p, o = shares(w.astype(float))
        diffs.append(p - o)
    return pre_share, ord_share, np.array(diffs)


def windows(rollouts: pd.DataFrame, anchors: np.ndarray, n: int) -> dict[str, np.ndarray]:
    """Gripper state/action in the n frames before each anchor row position.

    Frames from another episode or under human control are NaN.
    """
    offsets = np.arange(-n, 0)
    pos = anchors[:, None] + offsets[None, :]
    valid = pos >= 0
    pos = np.clip(pos, 0, None)
    ep = rollouts["episode_index"].to_numpy()
    human = rollouts["intervention"].to_numpy(dtype=bool)
    valid &= (ep[pos] == ep[anchors][:, None]) & ~human[pos]
    out = {}
    for column, short in [("observation.state", "state"), ("action", "action")]:
        values = np.stack(rollouts[column].to_numpy())
        for side, index in [("left", LEFT), ("right", RIGHT)]:
            w = values[pos, index].astype(float)
            w[~valid] = np.nan
            out[f"{side}_{short}"] = w
    return out


def rollout_part(rollouts: pd.DataFrame, demos: pd.DataFrame, fps: float,
                 threshold: dict, rows: list[dict]) -> dict:
    rollouts = rollouts.copy()
    rollouts["label"] = label_frames(rollouts, fps)
    rollouts = pd.concat([rollouts, frame_flags(rollouts, threshold)], axis=1)

    # Holding level = median state over frames above 0.7, as for the demos.
    # Same level under human and policy control -> a calibration difference
    # between datasets, not a different grip by the policy.
    human = rollouts["intervention"].to_numpy(dtype=bool)
    for who, sub in [("policy", rollouts[~human]), ("human", rollouts[human])]:
        for side, index in [("left", LEFT), ("right", RIGHT)]:
            v = stack(sub, "observation.state", index)
            level = np.median(v[v > 0.7])
            print(f"rollouts, {who:6s} frames: {side:5s} holding level {level:.3f}, "
                  f"share above {CLOSED_EMPTY} (closed-empty): {np.mean(v > CLOSED_EMPTY):.2%}")
            rows.append(dict(section="rollouts", metric=f"holding_level_{who}_frames", group=side,
                             value=level))
            rows.append(dict(section="rollouts", metric=f"closed_empty_share_{who}_frames", group=side,
                             value=np.mean(v > CLOSED_EMPTY)))

    demos10 = demos[demos["frame_index"] % STEP == 0]
    index = DemoIndex(np.stack(demos10["observation.state"].to_numpy()),
                      demos10["episode_index"], demos10["frame_index"])
    is_kept = (rollouts["frame_index"] % STEP == 0) & rollouts["label"].isin(["pre_takeover", "ordinary"])
    kept = rollouts[is_kept].copy()
    progress = index.task_progress(np.stack(kept["observation.state"].to_numpy()))
    kept["stage_bin"] = np.minimum((progress * N_BINS).astype(int), N_BINS - 1)
    kept["row"] = np.flatnonzero(is_kept.to_numpy())

    print("\nstage-matched shares (ordinary reweighted to the pre_takeover stage mix):")
    for flag in ["mid_handover", "neither_closed", "early_left_release", "closed_empty"]:
        pre_share, ord_share, diffs = stage_matched_shares(kept, flag)
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        print(f"  {flag:19s} pre_takeover {pre_share:6.1%}  ordinary {ord_share:6.1%}  "
              f"difference {pre_share - ord_share:+6.1%}  95% CI [{lo:+.1%}, {hi:+.1%}]")
        rows.append(dict(section="rollouts", metric=flag, group="pre_takeover", value=pre_share))
        rows.append(dict(section="rollouts", metric=flag, group="ordinary_stage_matched", value=ord_share))
        rows.append(dict(section="rollouts", metric=flag, group="difference", value=pre_share - ord_share,
                         ci_low=lo, ci_high=hi, note="bootstrap over rollouts"))

    per_bin = kept.groupby(["stage_bin", "label"])["mid_handover"].mean().unstack()
    per_bin = per_bin.reindex(range(N_BINS))

    # Event-locked: anchor each takeover at its onset; matched ordinary moments
    # are ordinary frames in the same stage bin as the takeover's last kept
    # pre_takeover frame.
    onsets = takeover_onsets(rollouts)
    pre_kept = kept[kept["label"] == "pre_takeover"]
    ordinary_kept = kept[kept["label"] == "ordinary"]
    rng = np.random.default_rng(SEED)
    take_anchor, match_anchor, skipped = [], [], 0
    for onset in onsets:
        ep = rollouts["episode_index"].iat[onset]
        before = pre_kept[(pre_kept["episode_index"] == ep) & (pre_kept["row"] < onset)]
        if before.empty:
            skipped += 1
            continue
        stage = before["stage_bin"].iat[-1]
        pool = ordinary_kept.loc[ordinary_kept["stage_bin"] == stage, "row"].to_numpy()
        if len(pool) == 0:
            skipped += 1
            continue
        take_anchor.append(onset)
        match_anchor.extend(rng.choice(pool, size=K_MATCH, replace=len(pool) < K_MATCH))
    n = int(round(WINDOW_S * fps))
    take = windows(rollouts, np.array(take_anchor), n)
    match = windows(rollouts, np.array(match_anchor), n)
    print(f"\nevent-locked: {len(take_anchor)} takeovers (skipped {skipped}), "
          f"{len(match_anchor)} matched ordinary moments")

    # Ten random takeovers to watch in the LeRobot dataset visualizer.
    pick = np.sort(np.random.default_rng(SEED).choice(len(onsets), size=N_EXAMPLES, replace=False))
    print(f"\n{N_EXAMPLES} random takeover onsets (episode, time from episode start):")
    for onset in onsets[pick]:
        ep = int(rollouts["episode_index"].iat[onset])
        t_s = rollouts["frame_index"].iat[onset] / fps
        print(f"  episode {ep:3d}   t = {t_s:6.2f} s")
        rows.append(dict(section="examples", metric="takeover_onset_s", group=f"episode {ep}",
                         value=t_s))

    # Right holding level in the HOLD_S before onset, per event, vs matched moments.
    last = int(round(HOLD_S * fps))

    def holding_level(w: np.ndarray) -> np.ndarray:
        w = np.where(w > 0.7, w, np.nan)  # only frames at the holding level
        with np.errstate(all="ignore"):
            return np.array([np.nanmedian(r) if np.any(~np.isnan(r)) else np.nan for r in w])

    take_level = holding_level(take["right_state"][:, -last:])
    match_level = holding_level(match["right_state"][:, -last:]).reshape(len(take_anchor), K_MATCH)
    event_rollout = rollouts["episode_index"].to_numpy()[np.array(take_anchor)]
    groups = [np.flatnonzero(event_rollout == r) for r in np.unique(event_rollout)]
    rng = np.random.default_rng(SEED)
    diffs = []
    for _ in range(N_BOOT):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        diffs.append(np.nanmedian(take_level[idx]) - np.nanmedian(match_level[idx]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    t_med, m_med = np.nanmedian(take_level), np.nanmedian(match_level)
    print(f"\nright holding level over the {HOLD_S:.0f} s before onset (frames > 0.7):")
    print(f"  takeovers {t_med:.4f} (n {np.sum(~np.isnan(take_level))})   matched ordinary "
          f"{m_med:.4f} (n {np.sum(~np.isnan(match_level))})   difference {t_med - m_med:+.4f}  "
          f"95% CI [{lo:+.4f}, {hi:+.4f}] (bootstrap over rollouts)")
    rows.append(dict(section="right_holding_before_onset", metric="median_level", group="takeover",
                     value=t_med, n=int(np.sum(~np.isnan(take_level)))))
    rows.append(dict(section="right_holding_before_onset", metric="median_level",
                     group="matched_ordinary", value=m_med, n=int(np.sum(~np.isnan(match_level)))))
    rows.append(dict(section="right_holding_before_onset", metric="median_level", group="difference",
                     value=t_med - m_med, ci_low=lo, ci_high=hi, note="bootstrap over rollouts"))
    rows.append(dict(section="event_locked", metric="takeovers_used", group="takeover",
                     value=len(take_anchor), n=len(onsets)))
    for key in take:
        for t_s in (-1.0, -0.5, -0.1):
            col = n + int(round(t_s * fps))
            for group, w in [("takeover", take[key]), ("matched_ordinary", match[key])]:
                v = w[:, col]
                med = np.nanmedian(v)
                q25, q75 = np.nanpercentile(v, [25, 75])
                rows.append(dict(section="event_locked", metric=f"{key}_at_{t_s:+.1f}s", group=group,
                                 value=med, ci_low=q25, ci_high=q75, n=int(np.sum(~np.isnan(v))),
                                 note="median, ci = 25-75%"))
    t_last = n - 1
    for group, w in [("takeover", take), ("matched_ordinary", match)]:
        cmd_open = w["left_action"][:, t_last] < ACTION_OPEN
        held = w["left_state"][:, t_last] > threshold["left"]
        right_open = w["right_state"][:, t_last] <= threshold["right"]
        share = np.nanmean(np.where(np.isnan(w["left_action"][:, t_last]), np.nan,
                                    cmd_open & held & right_open))
        print(f"  {group:16s} at the last policy frame: early left release command in {share:.1%}")
        rows.append(dict(section="event_locked", metric="early_left_release_last_frame",
                         group=group, value=share))

    # Handover timing per event: right-close to left-open gap, in seconds.
    min_frames = int(round(MIN_HOLD_S * fps))

    def gaps(left_windows: np.ndarray, right_windows: np.ndarray) -> np.ndarray:
        out = []
        for left, right in zip(left_windows, right_windows):
            ok = ~(np.isnan(left) | np.isnan(right))
            found = handover_events(left[ok], right[ok], threshold["left"], threshold["right"],
                                    min_frames) if ok.sum() > 1 else None
            if found is not None:
                out.append((found[1] - found[0]) / fps)
        return np.array(out)

    policy_gaps = []
    for _, g in rollouts.groupby("episode_index"):
        left, right = stack(g, "observation.state", LEFT), stack(g, "observation.state", RIGHT)
        found = handover_events(left, right, threshold["left"], threshold["right"], min_frames)
        if found is not None and not g["intervention"].to_numpy()[found[0]:found[1] + 1].any():
            policy_gaps.append((found[1] - found[0]) / fps)
    gap_sets = {
        "all_rollouts_policy_handovers": np.array(policy_gaps),
        "takeover_windows": gaps(take["left_state"], take["right_state"]),
        "matched_ordinary_windows": gaps(match["left_state"], match["right_state"]),
    }
    print("\nhandover gap, right closes -> left opens (s):")
    for group, g in gap_sets.items():
        p10, p50, p90 = np.percentile(g, [10, 50, 90])
        print(f"  {group:30s} n {len(g):4d}  median {p50:.2f}  10-90% [{p10:.2f}, {p90:.2f}]")
        rows.append(dict(section="handover_gap", metric="gap_s", group=group, value=p50,
                         ci_low=p10, ci_high=p90, n=len(g), note="ci = 10th-90th pct"))
    return dict(per_bin=per_bin, take=take, match=match, n=n)


# -------------------------------------------------------------------- figure
def band(ax, x, w, color, label, ls="-"):
    q25, q50, q75 = np.nanpercentile(w, [25, 50, 75], axis=0)
    ax.fill_between(x, q25, q75, color=color, alpha=0.2, lw=0)
    ax.plot(x, q50, color=color, lw=1.4, ls=ls, label=label)


def figure(demo: dict, roll: dict, fps: float) -> None:
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, axes = plt.subplots(3, 2, figsize=(7.2, 7.6))
    for ax in axes.flat:
        style(ax)

    ax = axes[0, 0]
    ax.axvspan(50, 75, color=BAND, lw=0, zorder=0)
    for side in ("left", "right"):
        band(ax, GRID * 100, demo["curves"][side], SIDE_INK[side], f"{side.capitalize()} gripper")
    ev = demo["events"]
    for column, ink, y in [("right_close", SIDE_INK["right"], 1.0), ("left_open", SIDE_INK["left"], 1.07)]:
        p10, p50, p90 = np.percentile(ev[column] * 100, [10, 50, 90])
        ax.hlines(y, p10, p90, color=ink, lw=1.2)
        ax.plot(p50, y, "|", color=ink, ms=6, mew=1.4)
        ax.text(p90 + 1, y, column.replace("_", " "), fontsize=6, va="center", color=TEXT)
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.03, 1.15)
    ax.set_xticks(range(0, 101, 25), [f"{x}%" for x in range(0, 101, 25)])
    ax.set_xlabel("Task progress (demos; shaded = takeover stage)", fontsize=6.5, color=TEXT)
    ax.set_ylabel("Gripper state (0 = open)", fontsize=6.5, color=TEXT)
    ax.set_title(f"a. Demos: handover at {np.median(ev['right_close']) * 100:.0f}-"
                 f"{np.median(ev['left_open']) * 100:.0f}% of the task", fontsize=7.5,
                 color=TEXT, loc="left")
    ax.text(27, 0.93, "left", fontsize=6.5, color=SIDE_INK["left"], va="bottom")
    ax.text(77, 0.85, "right", fontsize=6.5, color=SIDE_INK["right"], va="bottom")

    ax = axes[0, 1]
    per_bin = roll["per_bin"]
    x = np.arange(N_BINS) * 5 + 2.5
    ax.bar(x - 1.15, per_bin["ordinary"] * 100, 2.1, color=ORDINARY, label="Ordinary")
    ax.bar(x + 1.15, per_bin["pre_takeover"] * 100, 2.1, color=TAKEOVER, label="Last 1 s before takeover")
    ax.set_xlim(0, 100)
    ax.set_xticks(range(0, 101, 25), [f"{x}%" for x in range(0, 101, 25)])
    ax.set_xlabel("Task stage (nearest demo frame)", fontsize=6.5, color=TEXT)
    ax.set_ylabel("Both grippers holding (%)", fontsize=6.5, color=TEXT)
    ax.yaxis.grid(True, color=GRID_INK, lw=0.6)
    ax.set_title("b. Rollouts: mid-handover frames per stage", fontsize=7.5, color=TEXT, loc="left")
    ax.legend(fontsize=6, frameon=False, loc="upper right", labelcolor=TEXT)

    t = (np.arange(-roll["n"], 0) + 1) / fps
    panels = [(axes[1, 0], "left_state", "c. Left gripper state"),
              (axes[1, 1], "left_action", "d. Left gripper action (command)"),
              (axes[2, 0], "right_state", "e. Right gripper state"),
              (axes[2, 1], "right_action", "f. Right gripper action (command)")]
    for ax, key, title in panels:
        band(ax, t, roll["match"][key], ORDINARY, "Matched ordinary moments")
        band(ax, t, roll["take"][key], TAKEOVER, "Before a takeover")
        ax.set_xlim(-WINDOW_S, 0)
        ax.set_ylim(-0.05, 1.08)
        ax.yaxis.grid(True, color=GRID_INK, lw=0.6)
        ax.set_title(title, fontsize=7.5, color=TEXT, loc="left")
        ax.set_xlabel("Seconds to takeover onset (t = 0)", fontsize=6.5, color=TEXT)
    axes[1, 0].legend(fontsize=6, frameon=False, loc="upper right", labelcolor=TEXT)

    fig.tight_layout(h_pad=1.2, w_pad=1.5)
    out = RESULTS / "handover.png"
    fig.savefig(out, dpi=200, facecolor="white")
    print(f"\nwrote {out} ({out.stat().st_size / 1024:.0f} KB)")


def main() -> None:
    info_d, demos, commit_d = load(DEMOS.repo_id, revision=DEMOS.revision)
    info_r, rollouts, commit_r = load(ROLLOUTS.repo_id, extra_columns=("intervention", "control_phase"),
                                      revision=ROLLOUTS.revision)
    print(f"demos    {DEMOS.repo_id} @ {commit_d}")
    print(f"rollouts {ROLLOUTS.repo_id} @ {commit_r}\n")
    rows: list[dict] = []
    demo = demo_part(demos, info_d["fps"], rows)
    print()
    roll = rollout_part(rollouts, demos, info_r["fps"], demo["threshold"], rows)

    RESULTS.mkdir(exist_ok=True)
    table = pd.DataFrame(rows, columns=["section", "metric", "group", "value", "ci_low", "ci_high",
                                        "n", "note"])
    table.to_csv(RESULTS / "handover.csv", index=False, float_format="%.6g")
    print(f"wrote {RESULTS / 'handover.csv'}")
    figure(demo, roll, info_r["fps"])


if __name__ == "__main__":
    main()
