"""Step 14: when a person was in control, attempt by attempt (descriptive, no test).

For each of the 240 rollouts: the five stages of the job from the grippers
alone (as in analysis/14_stage_check.py), every interval under human control
(`intervention`), and who was in control when the part was put down. Stages
are stretched to common widths (their median durations), so that attempts of
different lengths can be drawn on one axis, 0 to 1000.

Boundaries per rollout: first left close, first frame with both closed, first
right-alone frame, first release after it. A takeover's stage is the gripper
phase at its first frame.

Put down = the first release after the right gripper held the part alone.
Gripper signals cannot tell a drop from a placement.

Also printed: rollouts where the robot put the part down first and the right
gripper then released again under human control; and, for result 10, the frames with neither gripper closed after a
grasp that did not reach the right-alone phase (open_mid_task), and who was
in control in them.

Timing only: no joint positions and no images are written.
Writes results/timeline.csv (one row per takeover) and
results/timeline_summary.csv, with the ratings that the public export kept
(from the dataset's meta/info.json) as its last two rows.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from robot_data_quality.data import load, rollout_sessions
from robot_data_quality.datasets import DEMOS, ROLLOUTS
from robot_data_quality.handover import PHASES, boundaries, gripper_phases
from robot_data_quality.takeovers import intervals

RESULTS = Path(__file__).resolve().parents[1] / "results"
LEFT, RIGHT = 6, 13
MIN_HOLD_S = 0.2
STAGE = dict(before_pick="pick", left_holding="carry", both_holding="pass", right_alone="place", after_release="after")
EXPECTED = dict(pick=20, carry=59, **{"pass": 3}, place=194, after=9)  # analysis/14


def main() -> None:
    info, rollouts, commit = load(ROLLOUTS.repo_id, extra_columns=("intervention",), revision=ROLLOUTS.revision)
    _, demos, _ = load(DEMOS.repo_id, revision=DEMOS.revision)
    fps = info["fps"]
    print(f"rollouts {ROLLOUTS.repo_id} @ {commit}")
    demo = np.stack(demos["observation.state"].to_numpy())
    left_t, right_t = (np.median(v[v > 0.7]) / 2 for v in (demo[:, LEFT], demo[:, RIGHT]))
    state = np.stack(rollouts["observation.state"].to_numpy())
    human = rollouts["intervention"].to_numpy(dtype=bool)
    episode = rollouts["episode_index"].to_numpy()

    edges, rows, down, open_mid, again = [], [], [], [], []
    for e in np.unique(episode):
        m = np.flatnonzero(episode == e)
        phase, _ = gripper_phases(state[m, LEFT], state[m, RIGHT], left_t, right_t, int(round(MIN_HOLD_S * fps)))
        open_mid.append(human[m][phase == PHASES.index("open_mid_task")])
        b = boundaries(phase)
        if (np.diff(b) <= 0).any():
            print(f"STOP: stages out of order in rollout {e}")
            sys.exit(1)
        edges.append(b)
        down.append("person" if human[m][b[4]] else "robot")
        later = [a for a, _ in intervals(phase == PHASES.index("after_release")) if a > b[4]]
        if down[-1] == "robot" and any(human[m][a] for a in later):
            again.append(int(e))
        for k, (a, c) in enumerate(intervals(human[m]), 1):
            rows.append(dict(episode_index=e, takeover=k, stage=STAGE[PHASES[phase[a]]], start_s=a / fps,
                             duration_s=(c - a) / fps, start=a, end=c, until_down=bool(a < b[4] < c)))
    edges = np.array(edges)
    t = pd.DataFrame(rows)
    counts = t["stage"].value_counts().to_dict()
    if counts != EXPECTED:
        print(f"STOP: stage counts differ from analysis/14: {counts}")
        sys.exit(1)

    median_s = np.median(np.diff(edges, axis=1), axis=0) / fps
    axis = np.r_[0, np.cumsum(median_s)] / median_s.sum() * 1000
    for col in ("start", "end"):
        t[col] = [round(float(np.interp(f, edges[e], axis)), 1) for e, f in zip(t["episode_index"], t[col])]
    t.to_csv(RESULTS / "timeline.csv", index=False)

    placing = t[t["stage"] == "place"]
    out = [("stages", "median_s", n, v) for n, v in zip(STAGE.values(), median_s)]
    out += [("stages", "axis_end", n, v) for n, v in zip(STAGE.values(), axis[1:])]
    out += [("takeovers", "count", n, counts[n]) for n in STAGE.values()]
    out += [("rollouts", "part_put_down_by", who, down.count(who)) for who in ("person", "robot")]
    out += [("rollouts", "without_takeover", "", len(edges) - t["episode_index"].nunique()),
            ("placing", "person_in_control_until_down", "", int(placing["until_down"].sum()))]
    _, options = rollout_sessions(ROLLOUTS.repo_id, ROLLOUTS.revision)  # which ratings the public export kept
    if options["include_unrated"]:
        print("STOP: the export also kept unrated rollouts")
        sys.exit(1)
    ratings = sorted(int(q) for q in options["include_qualities"].split(","))
    out += [("export", "rating_lowest_kept", "", ratings[0]), ("export", "rating_highest_kept", "", ratings[-1])]
    s = pd.DataFrame(out, columns=["section", "metric", "group", "value"])
    s["value"] = s["value"].astype(float).round(4)
    s.to_csv(RESULTS / "timeline_summary.csv", index=False)
    print(s.to_string(index=False))
    print(f"put down first by the robot, then released again under human control: {len(again)} rollouts {again}")
    in_open = np.concatenate(open_mid)
    print(f"open mid-task: {sum(len(o) > 0 for o in open_mid)} rollouts, {len(in_open)} frames, "
          f"{int(in_open.sum())} of them under human control")


if __name__ == "__main__":
    main()
