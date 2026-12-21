"""Do dataset-level properties line up with the blog's success rates?

Descriptive only: eight datasets, some nested inside others, and confounded
by hours, teleop device (= operator), scene, training recipe and evaluation
size. No tests, no p-values (the project's test count stays at 10).

For each training dataset behind a published success rate (BLOG_ROWS in
src/robot_data_quality/datasets.py), measures declared before running:

1. Hours of data: frames / fps.
2. Coverage of the states the policy visits: the share of policy-controlled
   rollout frames (10 Hz; arm joints 0-5 and 7-12, grippers left out because
   their calibration differs between datasets) that have a dataset frame
   within radius r. One scale for all datasets: the 1h HQ demos'
   standardisation; r = their median leave-one-episode-out distance in that
   12-joint space (the rule behind the 0.45 of analysis/02-03, which was over
   all 14 dimensions). Size-matched: random whole episodes up to the frame
   count of 1h HQ, 10 seeds; mean and min-max over seeds.
   Circular for two rows: the rollouts come from the policy trained on 1h HQ,
   and 1h HQ + interventions contains frames of those same rollouts.
3. Handover consistency (detection of analysis/06): each dataset's gripper
   thresholds at half its own holding level (median of state > 0.7, left and
   right), since calibration may differ. On the same size-matched samples:
   share of episodes with a handover found, median and 10-90% range of the
   gap right closes -> left opens, in seconds; mean over seeds.
   Checked after running: in 4h lightbox the right plateau sits at 0.70-0.75,
   so "state > 0.7" cuts into it; with "> 0.5" instead the gaps of 4h
   lightbox and 10h Gello move by at most 0.06 s and every handover is still
   found, so the declared rule is kept.

Success rates with 95% Wilson intervals from the blog's successes / trials.
Writes results/datasets.csv and results/datasets.png.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

from robot_data_quality.coverage import DemoIndex  # noqa: E402
from robot_data_quality.data import load, load_arrays  # noqa: E402
from robot_data_quality.datasets import BLOG_ROWS, DEMOS, HQ_INTERVENTIONS, ROLLOUTS  # noqa: E402
from robot_data_quality.handover import handover_events  # noqa: E402
from robot_data_quality.stats import wilson_interval  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"
ARM = [*range(0, 6), *range(7, 13)]
LEFT, RIGHT = 6, 13
STEP = 5  # 10 Hz for coverage, as in analysis/03
MIN_HOLD_S = 0.2  # debounce, as in analysis/06
SEEDS = range(10)
CIRCULAR = {DEMOS.repo_id, HQ_INTERVENTIONS.repo_id}
SHORT = {"21h": "21h", "10h mixed": "10h mixed", "10h VR": "10h VR", "10h Gello": "10h Gello",
         "4h five scenes": "4h five scenes", "4h lightbox": "4h lightbox", "1h HQ": "1h HQ",
         "1h HQ + interventions": "1h HQ + interv."}
TEXT, TEXT_2, GRID_INK = "#191919", "#666666", "#e5e5e5"
# Label offsets (points) where labels would collide; default (5, 3), left-aligned.
OFFSETS = {
    ("hours", "10h mixed"): (6, 4), ("hours", "10h VR"): (6, -9),
    ("coverage", "10h mixed"): (-6, 3), ("coverage", "4h five scenes"): (6, 5),
    ("coverage", "10h VR"): (6, -9), ("coverage", "21h"): (-6, 3),
    ("gap", "10h VR"): (-6, 5), ("gap", "10h mixed"): (6, 5), ("gap", "4h five scenes"): (6, -9),
    ("gap", "1h HQ"): (-6, -9), ("gap", "10h Gello"): (6, 4),
}


def episode_slices(episode: np.ndarray) -> list[tuple[int, int]]:
    starts = np.flatnonzero(np.r_[True, episode[1:] != episode[:-1]])
    return list(zip(starts, np.r_[starts[1:], len(episode)]))


def size_matched(slices, target: int, rng) -> list[tuple[int, int]]:
    """Random whole episodes until their frames reach `target` (all of them if fewer)."""
    order = rng.permutation(len(slices))
    lengths = np.array([slices[i][1] - slices[i][0] for i in order])
    k = min(int(np.searchsorted(np.cumsum(lengths), target)) + 1, len(slices))
    return [slices[i] for i in order[:k]]


def measure(row, z_ref, scale, radius, target) -> dict:
    info, episode, frame, state, commit = load_arrays(row.dataset.repo_id, revision=row.dataset.revision)
    fps = info["fps"]
    hold = {side: np.median(state[:, i][state[:, i] > 0.7]) for side, i in (("left", LEFT), ("right", RIGHT))}
    threshold = {side: level / 2 for side, level in hold.items()}
    min_frames = int(round(MIN_HOLD_S * fps))
    slices = episode_slices(episode)
    mean, std = scale

    per_seed = []
    for seed in SEEDS:
        sample = size_matched(slices, target, np.random.default_rng(seed))
        rows = np.concatenate([np.arange(a, b) for a, b in sample])
        rows10 = rows[frame[rows] % STEP == 0]
        tree = cKDTree((state[rows10][:, ARM] - mean) / std)
        dist, _ = tree.query(z_ref, k=1, distance_upper_bound=radius, workers=-1)
        gaps = []
        for a, b in sample:
            found = handover_events(state[a:b, LEFT], state[a:b, RIGHT],
                                    threshold["left"], threshold["right"], min_frames)
            if found is not None:
                gaps.append((frame[a + found[1]] - frame[a + found[0]]) / fps)
        p10, p50, p90 = np.percentile(gaps, [10, 50, 90]) if gaps else (np.nan,) * 3
        per_seed.append(dict(coverage=np.isfinite(dist).mean(), found=len(gaps) / len(sample),
                             gap_p10=p10, gap_median=p50, gap_p90=p90,
                             episodes=len(sample), frames=len(rows)))
    seeds = pd.DataFrame(per_seed)
    return dict(commit=commit, fps=fps, hours=len(frame) / fps / 3600, total_episodes=len(slices),
                hold=hold, threshold=threshold, seeds=seeds)


def main() -> None:
    _, rollouts, commit_r = load(ROLLOUTS.repo_id, extra_columns=("intervention",), revision=ROLLOUTS.revision)
    policy10 = rollouts[~rollouts["intervention"].astype(bool) & (rollouts["frame_index"] % STEP == 0)]
    ref = np.stack(policy10["observation.state"].to_numpy())[:, ARM]

    _, hq_episode, hq_frame, hq_state, _ = load_arrays(DEMOS.repo_id, revision=DEMOS.revision)
    keep = hq_frame % STEP == 0
    index = DemoIndex(hq_state[keep][:, ARM], hq_episode[keep], hq_frame[keep])
    radius = float(np.median(index.leave_one_episode_out()))
    target = len(hq_frame)
    z_ref = index.standardise(ref)
    print(f"rollouts {ROLLOUTS.repo_id} @ {commit_r}: {len(ref)} policy frames at 10 Hz (reference states)")
    print(f"scale: 1h HQ standardisation, 12 arm joints; radius = median leave-one-episode-out "
          f"distance = {radius:.3f}; size-matched to {target} frames ({target / 50 / 3600:.2f} h at 50 fps), "
          f"{len(SEEDS)} seeds\n")

    out, table = [], []
    for row in BLOG_ROWS:
        m = measure(row, z_ref, (index.mean, index.std), radius, target)
        s = m["seeds"]
        low, high = wilson_interval(row.successes, row.trials)
        circular = row.dataset.repo_id in CIRCULAR
        g = row.label
        print(f"{g:22s} @ {m['commit'][:12]}  holding level left {m['hold']['left']:.3f}, "
              f"right {m['hold']['right']:.3f}; handover found in {s['found'].mean():.1%} of sampled episodes")
        table.append(dict(label=g, success=row.successes / row.trials, s_low=low, s_high=high,
                          hours=m["hours"], coverage=s["coverage"].mean(), cov_min=s["coverage"].min(),
                          cov_max=s["coverage"].max(), circular=circular, found=s["found"].mean(),
                          gap=s["gap_median"].mean(), gap_p10=s["gap_p10"].mean(),
                          gap_p90=s["gap_p90"].mean(), device=row.device, scenes=row.scenes, trials=row.trials))
        note_c = "circular: rollouts come from the policy trained on 1h HQ" if circular else ""
        out += [
            dict(section="success", metric="success_rate", group=g, value=row.successes / row.trials,
                 ci_low=low, ci_high=high, n=row.trials, note="blog; ci = 95% Wilson"),
            dict(section="size", metric="hours", group=g, value=m["hours"], n=m["total_episodes"],
                 note=f"n = episodes; commit {m['commit']}"),
            dict(section="size", metric="sample_episodes", group=g, value=s["episodes"].mean(),
                 ci_low=s["episodes"].min(), ci_high=s["episodes"].max(), note="size-matched, min-max over seeds"),
            dict(section="coverage", metric="share_rollout_frames_within_radius", group=g,
                 value=s["coverage"].mean(), ci_low=s["coverage"].min(), ci_high=s["coverage"].max(),
                 n=len(ref), note=("min-max over seeds; " + note_c).strip("; ")),
            dict(section="handover", metric="holding_level", group=f"{g} | left", value=m["hold"]["left"]),
            dict(section="handover", metric="holding_level", group=f"{g} | right", value=m["hold"]["right"]),
            dict(section="handover", metric="found_share", group=g, value=s["found"].mean(),
                 ci_low=s["found"].min(), ci_high=s["found"].max(), note="min-max over seeds"),
            dict(section="handover", metric="gap_s", group=g, value=s["gap_median"].mean(),
                 ci_low=s["gap_p10"].mean(), ci_high=s["gap_p90"].mean(),
                 note="median; ci = 10th-90th pct; mean over seeds"),
        ]

    t = pd.DataFrame(table)
    out.append(dict(section="setup", metric="coverage_radius", group="1h HQ, 12 arm joints", value=radius))
    print(f"\n{'blog row':22s} {'success [Wilson 95%]':>22s} {'hours':>6s} {'coverage':>16s} "
          f"{'handover found':>14s} {'gap s, median [10-90%]':>24s}")
    for r in t.itertuples():
        mark = " *" if r.circular else "  "
        print(f"{r.label:22s} {r.success:6.1%} [{r.s_low:4.0%}, {r.s_high:4.0%}]  {r.hours:6.2f} "
              f"{r.coverage:7.1%} ({r.cov_min:.0%}-{r.cov_max:.0%}){mark} {r.found:13.1%} "
              f"{r.gap:9.2f} [{r.gap_p10:.2f}, {r.gap_p90:.2f}]")
    print("* circular: the rollouts come from the policy trained on 1h HQ")

    RESULTS.mkdir(exist_ok=True)
    pd.DataFrame(out, columns=["section", "metric", "group", "value", "ci_low", "ci_high", "n", "note"]
                 ).to_csv(RESULTS / "datasets.csv", index=False, float_format="%.6g")
    figure(t, RESULTS / "datasets.png")
    print(f"\nwrote {RESULTS / 'datasets.csv'} and {RESULTS / 'datasets.png'}")


def figure(t: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6), sharey=True, constrained_layout=True)
    panels = [
        ("hours", None, None, "Hours of data (log scale)"),
        ("coverage", "cov_min", "cov_max", "Coverage of policy states (share, size-matched)"),
        ("gap", "gap_p10", "gap_p90", "Handover gap, median and 10-90% (s)"),
    ]
    yerr = [100 * (t["success"] - t["s_low"]), 100 * (t["s_high"] - t["success"])]
    for ax, (x, lo, hi, title) in zip(axes, panels):
        xerr = None if lo is None else [t[x] - t[lo], t[hi] - t[x]]
        for circ in (False, True):
            m = t["circular"] == circ if x == "coverage" else np.ones(len(t), bool) if not circ else np.zeros(len(t), bool)
            if not m.any():
                continue
            ax.errorbar(t[x][m], 100 * t["success"][m],
                        xerr=None if xerr is None else [xerr[0][m], xerr[1][m]],
                        yerr=[yerr[0][m], yerr[1][m]], fmt="o", ms=5, color=TEXT, ecolor="#b3b3b3",
                        elinewidth=1, capsize=0, mfc="white" if circ else TEXT, mew=1.2)
        for r in t.itertuples():
            dx, dy = OFFSETS.get((x, r.label), (5, 3))
            ax.annotate(SHORT[r.label], (getattr(r, x), 100 * r.success), xytext=(dx, dy),
                        textcoords="offset points", fontsize=6.5, color=TEXT,
                        ha="right" if dx < 0 else "left", va="center" if dy < 0 else "bottom",
                        bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.85))
        if x == "hours":
            ax.set_xscale("log")
            ax.set_xticks([1, 2, 4, 10, 20], ["1", "2", "4", "10", "20"])
        ax.set_title(title, fontsize=8, color=TEXT, loc="left")
        ax.grid(color=GRID_INK, linewidth=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(TEXT_2)
            ax.spines[side].set_linewidth(0.6)
        ax.tick_params(colors=TEXT_2, labelcolor=TEXT, labelsize=7, width=0.6)
    axes[0].set_ylabel("Success rate, blog (%) with 95% Wilson interval", fontsize=7.5, color=TEXT)
    axes[0].set_ylim(0, 100)
    axes[1].text(0.02, 0.02, "open marker: circular (rollouts come from\nthe policy trained on 1h HQ)",
                 transform=axes[1].transAxes, fontsize=6.5, color=TEXT_2)
    fig.savefig(path, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
