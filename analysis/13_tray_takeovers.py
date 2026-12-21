"""Do placing-stage takeovers depend on how full the destination tray is?

Fill level: parts in the destination tray at the start of each rollout,
counted on its first top-camera frame (analysis/12_tray_fill.py,
results/tray_counts.csv).

Placing-stage takeover: a takeover whose onset stage is >= 0.5, i.e. after
the handover. Onset stage = task progress (0-1, position in its demo of the
nearest demo state; demos at 10 Hz, standardised, as in analysis/03) of the
last frame before the onset (the onset frame itself if the takeover starts
the episode). Early, pick-stage takeovers are not about the tray slot.

Main test (declared before running): Mann-Whitney U, two-sided, of the fill
level of rollouts WITH at least one placing-stage takeover against rollouts
WITHOUT one (no takeover, or only earlier ones). Bonferroni level 0.05 / 11
(eleven tests in this project). Effect size: AUC = the probability that a
random rollout with a placing-stage takeover has a fuller tray than a random
one without (ties count half); 0.5 = no relation.

Declared caveats:
- Fill level = position in the 40-episode tray round (rank correlation 0.994,
  analysis/12), so slot difficulty cannot be separated from within-round time
  effects (operator attention, wear, lighting).
- The source box's 40-part tray empties in step, so position also sets which
  part is picked; a placing-stage takeover could start with the grasp.
- Rollouts rated below 3 were dropped by the export (analysis/11).
- Tray rounds and box placement (the blog: evaluation orientation for the
  first round only) are confounds.
- Only some rollouts have no placing-stage takeover, which limits power.

Supporting numbers (intervals only, no tests):
1. Position in the tray round (0-39) instead of the camera count: AUC with a
   bootstrap interval (resampling rollouts within each group).
2. Placing-stage takeover share by tray row the part goes into, with Wilson
   intervals. Row boundaries from the first frames, written here before any
   share was computed. Position p = parts placed before this rollout; the
   part goes into slot p. Hand counts (analysis/12): at p = 19 (episode 139)
   the front row holds 15 (one past the image edge) and row 2 holds 4; at
   p = 30 (episode 110) rows 1 and 2 hold 15 + 15 and row 3 is empty; at
   p = 31 (episode 231) row 3 holds 1. So row 1 = p 0-14, row 2 = p 15-29,
   row 3 = p 30-39.
3. Placing-stage takeover share by tray round (0-5), Wilson intervals.
4. Position in the recording session: AUC with a bootstrap interval.

Writes results/tray_takeovers.csv.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from robot_data_quality.coverage import DemoIndex
from robot_data_quality.data import load, rollout_sessions
from robot_data_quality.datasets import DEMOS, ROLLOUTS
from robot_data_quality.stats import wilson_interval
from robot_data_quality.takeovers import takeover_onsets

RESULTS = Path(__file__).resolve().parents[1] / "results"
STEP = 5  # demos at 10 Hz, as in analysis/03
PLACING_STAGE = 0.5
ROWS = {1: range(0, 15), 2: range(15, 30), 3: range(30, 40)}  # position in round -> tray row
EMPTIED = 1  # a drop to at most this many parts = new tray round (analysis/12)
N_TESTS = 11
ALPHA = 0.05 / N_TESTS
N_BOOT, SEED = 2000, 0


def auc(x_with, x_without) -> float:
    return mannwhitneyu(x_with, x_without).statistic / (len(x_with) * len(x_without))


def auc_interval(x_with, x_without, rng) -> tuple[float, float]:
    x_with, x_without = np.asarray(x_with), np.asarray(x_without)
    boot = [auc(rng.choice(x_with, len(x_with)), rng.choice(x_without, len(x_without)))
            for _ in range(N_BOOT)]
    return tuple(np.percentile(boot, [2.5, 97.5]))


def main() -> None:
    _, demos, commit_d = load(DEMOS.repo_id, revision=DEMOS.revision)
    _, rollouts, commit_r = load(ROLLOUTS.repo_id, extra_columns=("intervention",), revision=ROLLOUTS.revision)
    print(f"demos    {DEMOS.repo_id} @ {commit_d}")
    print(f"rollouts {ROLLOUTS.repo_id} @ {commit_r}")
    demos10 = demos[demos["frame_index"] % STEP == 0]
    index = DemoIndex(np.stack(demos10["observation.state"].to_numpy()),
                      demos10["episode_index"], demos10["frame_index"])

    # Onset stage of every takeover.
    onsets = takeover_onsets(rollouts)
    episode = rollouts["episode_index"].to_numpy()
    before = np.where((onsets > 0) & (episode[np.maximum(onsets - 1, 0)] == episode[onsets]), onsets - 1, onsets)
    stage = index.task_progress(np.stack(rollouts["observation.state"].to_numpy()[before]))
    takeovers = pd.DataFrame({"episode": episode[onsets], "stage": stage})
    placing = takeovers[takeovers["stage"] >= PLACING_STAGE].groupby("episode").size()

    # Per rollout: fill level, position in round, round, row, session position.
    df = pd.read_csv(RESULTS / "tray_counts.csv", index_col="episode_index")
    new_round = (df["parts"] <= EMPTIED) & (df["parts"].shift(1, fill_value=EMPTIED + 1) > EMPTIED)
    df["round"] = new_round.cumsum() - 1
    df["position"] = df.groupby("round").cumcount()
    df["row"] = df["position"].map({p: r for r, ps in ROWS.items() for p in ps})
    sessions, _ = rollout_sessions(ROLLOUTS.repo_id, ROLLOUTS.revision)
    df["session_position"] = sessions.groupby("session", sort=False).cumcount()
    df["any_takeover"] = df.index.isin(takeovers["episode"])
    df["placing"] = df.index.isin(placing.index)
    with_p, without_p = df[df["placing"]], df[~df["placing"]]

    print(f"\ntakeovers: {len(takeovers)}, at the placing stage (onset stage >= {PLACING_STAGE}): "
          f"{int((takeovers['stage'] >= PLACING_STAGE).sum())}")
    print(f"rollouts with a placing-stage takeover: {len(with_p)}; without: {len(without_p)} "
          f"({int((~df['any_takeover']).sum())} with no takeover, "
          f"{int((df['any_takeover'] & ~df['placing']).sum())} with only earlier takeovers)")
    print(f"tray rounds: {df['round'].nunique()} of sizes {df.groupby('round').size().tolist()}")

    # Main test.
    test = mannwhitneyu(with_p["parts"], without_p["parts"], alternative="two-sided")
    rng = np.random.default_rng(SEED)
    main_auc = auc(with_p["parts"], without_p["parts"])
    main_lo, main_hi = auc_interval(with_p["parts"], without_p["parts"], rng)
    print(f"\nMAIN  fill level (camera count), rollouts with vs without a placing-stage takeover")
    print(f"      median parts {with_p['parts'].median():.0f} vs {without_p['parts'].median():.0f}; "
          f"AUC {main_auc:.3f} [{main_lo:.3f}, {main_hi:.3f}]")
    print(f"      Mann-Whitney U = {test.statistic:.0f}, p = {test.pvalue:.2g}   "
          f"(Bonferroni level 0.05/{N_TESTS} = {ALPHA:.4f}; n = {len(with_p)} vs {len(without_p)})")
    rows = [
        dict(section="groups", metric="rollouts", group="with placing-stage takeover", value=len(with_p)),
        dict(section="groups", metric="rollouts", group="without placing-stage takeover", value=len(without_p)),
        dict(section="groups", metric="rollouts", group="no takeover", value=int((~df["any_takeover"]).sum())),
        dict(section="groups", metric="takeovers", group="placing stage",
             value=int((takeovers["stage"] >= PLACING_STAGE).sum()), n=len(takeovers)),
        dict(section="main", metric="median_parts", group="with placing-stage takeover",
             value=with_p["parts"].median(), n=len(with_p)),
        dict(section="main", metric="median_parts", group="without placing-stage takeover",
             value=without_p["parts"].median(), n=len(without_p)),
        dict(section="main", metric="auc", group="camera count", value=main_auc, ci_low=main_lo,
             ci_high=main_hi, note="bootstrap within groups"),
        dict(section="main", metric="mann_whitney_p", group="camera count", value=test.pvalue,
             note=f"U = {test.statistic:.0f}; Bonferroni alpha = 0.05/{N_TESTS} = {ALPHA:.4f}"),
    ]

    # Supporting 1 and 4: position in round, position in session.
    print("\nsupporting (intervals only)")
    for column, label in [("position", "position in tray round"), ("session_position", "position in session")]:
        value = auc(with_p[column], without_p[column])
        lo, hi = auc_interval(with_p[column], without_p[column], rng)
        print(f"  AUC, {label:24s} {value:.3f} [{lo:.3f}, {hi:.3f}]")
        rows.append(dict(section="supporting", metric="auc", group=label, value=value, ci_low=lo, ci_high=hi,
                         note="bootstrap within groups"))

    # Supporting 2 and 3: share by row and by round.
    for column, label in [("row", "tray row"), ("round", "tray round")]:
        print(f"  placing-stage takeover share by {label}:")
        for key, g in df.groupby(column):
            k, n = int(g["placing"].sum()), len(g)
            lo, hi = wilson_interval(k, n)
            print(f"    {label} {key}: {k / n:5.1%} [{lo:.0%}, {hi:.0%}]  ({k}/{n})")
            rows.append(dict(section=f"share_by_{column}", metric="placing_takeover_share",
                             group=f"{label} {key}", value=k / n, ci_low=lo, ci_high=hi, n=n,
                             note="95% Wilson"))

    RESULTS.mkdir(exist_ok=True)
    pd.DataFrame(rows, columns=["section", "metric", "group", "value", "ci_low", "ci_high", "n", "note"]
                 ).to_csv(RESULTS / "tray_takeovers.csv", index=False, float_format="%.6g")
    print(f"\nwrote {RESULTS / 'tray_takeovers.csv'}")


if __name__ == "__main__":
    main()
