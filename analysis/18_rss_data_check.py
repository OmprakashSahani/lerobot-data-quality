"""Step 16: can the RSS 2026 challenge data answer our next question? A check
of labels and timing only; no statistical test (the project stays at 14).

The question we hope to ask later, not here: does a robot slow down before a
REAL failure, or only before a person takes over?

Data: Cocoyawn32/Challenge-phase1-dataset (CC BY-NC 4.0), pinned in
robot_data_quality.rss, 60 Hz, three tasks, only success-and-hil-data and
failure-data. Never read: observation.state, action, the per-episode
statistics of both, and videos. rss.read_episode() refuses other columns.

Known before these rules were run: file counts and sizes, column names and
types, the dataset card (mode meanings; `restore` is post-task cleanup; the
arm can jump by up to about 0.2 rad per joint from the last inference to the
first teleop frame; only insert-mouse-battery failures have `reward`), and
that 151 of 164 insert-mouse-battery success episodes have lengths that are
multiples of 1000 frames. No values of any column had been looked at.

Reported for each task:
1. Success episodes with a takeover (inference, then teleop, with or without
   pre_teleop between them), and with none.
2. Takeovers: count, time since the episode and since the current subtask
   began, how many have at least 1.0 s of policy control before; how long
   pre_teleop lasts. Onset = first frame that is no longer inference. "1.0 s
   of policy control before" = 60 unbroken inference frames. Takeovers in
   failure episodes are reported separately.
3. Failures: count, lengths, how many under 5 s, modes; how many end under
   policy control.
4. Is the moment of failure marked? It counts as marked only by a subtask
   label that names a failure, or by a reward that falls before the last
   frame. "The last frame" alone is a guess, and is called one.
5. Subtask labels, and whether successes and failures use the same ones:
   every label in the failures must also appear in the successes (failures
   may stop early and lack late subtasks).
6. Same policy? From mcap_path: days and version-like parts in successes and
   failures. Only dates, version parts and the masked shape of a path are
   printed; every other word is hidden.
7. Round lengths: lengths that are multiples of 1000, timestamp jumps, first
   and last labels. If timestamps equal frame number / 60, "no jumps" proves
   nothing, because they were computed.
8. Separate attempts? With mcap_path as a code: how many recordings are
   behind each folder's episodes, how many episodes share a recording with
   another one, and whether a recording appears in both folders. Takeover and
   failure counts per recording too.
9. Success episodes that START under human control, and the time in
   `restore`. Neither counts as policy control.
8 and 9 are for information. They do not change the rules below, but it is
said clearly if either makes a task look weaker than its counts suggest.

A task is USABLE only if all are true (fixed before running):
- at least 40 takeovers, in success-and-hil-data, with 1.0 s or more of
  policy control before them
- at least 40 failures of 5 s or longer
- successes and failures share the same subtask labels (reading in 5)
- nothing shows that they come from different policy versions; if it cannot
  be told, the task is UNCLEAR, not usable
- the moment of failure can be placed without looking at movement (in 4: at
  least 40 failures of 5 s or longer carry a mark)

Outcome: no task is usable, so the data cannot answer this question. Nothing
marks when a failure happens, and the policy version is not given. The
subtask rule passed only on paper: every frame is labelled "TODO".

Added after the first run, for information, no rule changed: how many
failures were last under human control, i.e. teleop is the last mode once
restore, align and record are left out.

Writes results/rss_data_check.csv: counts and times only, no paths or names.
"""

import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from robot_data_quality.rss import (FAILURE, FPS, MODE, NO_LABEL, REPO_ID, REVISION, SUCCESS, TASKS,
                                    commander_takeovers, download, label_runs, mask_path, path_dates,
                                    path_versions, read_episode, run_start, verdict)

RESULTS = Path(__file__).resolve().parents[1] / "results"
MIN_POLICY_S, MIN_FAILURE_S, NEEDED, ROUND = 1.0, 5.0, 40, 1000
FAILURE_WORDS = re.compile(r"fail|drop|error|mistake|unsuccess", re.IGNORECASE)
rows: list[dict] = []


def add(task: str, folder: str, section: str, metric: str, value, group: str = "") -> None:
    rows.append(dict(task=task, folder=folder, section=section, metric=metric, group=group, value=value))


def quartiles(x) -> str:
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return "none"
    q = np.quantile(x, [0, 0.25, 0.5, 0.75, 1])
    return f"median {q[2]:.2f} s, quartiles {q[1]:.2f}-{q[3]:.2f}, range {q[0]:.2f}-{q[4]:.2f}"


def add_quartiles(task: str, folder: str, section: str, metric: str, x) -> None:
    if len(x):
        for name, q in (("min", 0), ("q1", 0.25), ("median", 0.5), ("q3", 0.75), ("max", 1)):
            add(task, folder, section, metric, float(np.quantile(x, q)), name)


def summarise_episode(path: Path) -> dict:
    """Everything this check needs from one episode."""
    e = read_episode(path)
    mode, subtask, t, n = e[MODE], e["subtask"], e["timestamp"].astype(float), len(e["frame_index"])
    takeovers = [dict(since_episode=o.onset / FPS, since_subtask=(o.onset - run_start(subtask, o.onset - 1)) / FPS,
                      policy_before=(o.onset - o.policy_start) / FPS, pre_teleop=(o.teleop - o.onset) / FPS,
                      subtask=subtask[o.onset - 1]) for o in commander_takeovers(mode)]
    runs = label_runs(mode)
    control = [r.label for r in runs if r.label not in ("restore", "align", "record")]
    out = dict(last_control=control[-1] if control else "", episode=int(e["episode_index"][0]), n=n, seconds=n / FPS, takeovers=takeovers,
               modes=Counter(mode.tolist()), first_mode=runs[0].label, last_mode=runs[-1].label,
               transitions=Counter(f"{a.label} > {b.label}" for a, b in zip(runs, runs[1:])),
               subtasks=Counter(subtask.tolist()), first_subtask=subtask[0], last_subtask=subtask[-1],
               recordings=sorted(set(e["mcap_path"].tolist())),
               frames_ok=bool((e["frame_index"] == np.arange(n)).all()),
               t_first=t[0], t_computed=bool(np.abs(t - np.arange(n) / FPS).max() < 0.002),
               t_jumps=int((np.abs(np.diff(t) - 1 / FPS) > 0.5 / FPS).sum()),
               failure_label=any(FAILURE_WORDS.search(s) for s in set(subtask.tolist())))
    if "reward" in e:
        r = np.nan_to_num(e["reward"].astype(float), nan=0.0)
        falls = np.flatnonzero(np.diff(r) < 0) + 1
        changes = np.flatnonzero(np.diff(r) != 0) + 1
        out.update(reward_values=Counter(np.round(r, 3).tolist()), reward_changes=len(changes),
                   reward_falls_inside=bool((falls < n - 1).any()), reward_last=float(r[-1]))
    return out


def check_task(root: Path, task: str) -> None:
    data = {}
    for folder in (SUCCESS, FAILURE):
        files = sorted((root / task / folder).glob("data/*/*.parquet"))
        data[folder] = [summarise_episode(p) for p in files]
    s, f = data[SUCCESS], data[FAILURE]
    print(f"\n{'=' * 100}\n{task}: {len(s)} success episodes, {len(f)} failure episodes")

    # ---- 1. Takeovers per success episode.
    with_t = [e for e in s if e["takeovers"]]
    alone = [e for e in s if "teleop" not in e["modes"]]
    other = len(s) - len(with_t) - len(alone)
    print(f"1. successes: {len(with_t)} with a takeover; {len(s) - len(with_t)} with none "
          f"({len(alone)} never under teleop, {other} with teleop but no takeover from inference)")
    for metric, v in (("episodes", len(s)), ("with_takeover", len(with_t)), ("without_takeover", len(s) - len(with_t)),
                      ("never_teleop", len(alone)), ("teleop_but_no_takeover", other)):
        add(task, SUCCESS, "1_episodes", metric, v)

    # ---- 2. Takeovers.
    enough = {}
    for folder in (SUCCESS, FAILURE):
        tk = [x for e in data[folder] for x in e["takeovers"]]
        enough[folder] = sum(x["policy_before"] >= MIN_POLICY_S for x in tk)
        print(f"2. takeovers in {folder}: {len(tk)}; with >= {MIN_POLICY_S} s of policy control before: {enough[folder]}")
        add(task, folder, "2_takeovers", "count", len(tk))
        add(task, folder, "2_takeovers", "with_1s_policy_before", enough[folder])
        if not tk:
            continue
        for key, text in (("since_episode", "since the episode began"), ("since_subtask", "since the subtask began"),
                          ("policy_before", "of unbroken policy control before")):
            x = [d[key] for d in tk]
            print(f"     {text}: {quartiles(x)}")
            add_quartiles(task, folder, "2_takeovers", f"{key}_s", x)
        pre = [d["pre_teleop"] for d in tk if d["pre_teleop"] > 0]
        print(f"     pre_teleop before {len(pre)} of them: {quartiles(pre)}")
        add(task, folder, "2_takeovers", "with_pre_teleop", len(pre))
        add_quartiles(task, folder, "2_takeovers", "pre_teleop_s", pre)
        by = Counter(d["subtask"] for d in tk)
        print(f"     by subtask: {dict(by.most_common())}")
        for k, v in by.items():
            add(task, folder, "2_takeovers", "by_subtask", v, k)
    for folder in (SUCCESS, FAILURE):
        tr = sum((e["transitions"] for e in data[folder]), Counter())
        print(f"   mode changes in {folder}: {dict(tr.most_common()) or 'none'}")
        for k, v in tr.items():
            add(task, folder, "2_takeovers", "mode_change", v, k)

    # ---- 3. Failures.
    sec = np.array([e["seconds"] for e in f])
    long_f = [e for e in f if e["seconds"] >= MIN_FAILURE_S]
    modes = sum((e["modes"] for e in f), Counter())
    ends = Counter(e["last_mode"] for e in f)
    print(f"3. failures: {len(f)}; length {quartiles(sec)}; under {MIN_FAILURE_S:.0f} s: {len(f) - len(long_f)}")
    print(f"     modes by frames: { {k: f'{v / sum(modes.values()):.1%}' for k, v in modes.most_common()} }; "
          f"last mode: {dict(ends)}")
    add(task, FAILURE, "3_failures", "count", len(f))
    add(task, FAILURE, "3_failures", "under_5s", len(f) - len(long_f))
    add(task, FAILURE, "3_failures", "at_least_5s", len(long_f))
    add(task, FAILURE, "3_failures", "at_least_5s_ending_in_inference",
        sum(e["last_mode"] == "inference" for e in long_f))
    human_last = sum(e["last_control"] == "teleop" for e in f)
    print(f"     last under human control before the end or reset: {human_last} of {len(f)} (added after the first run)")
    add(task, FAILURE, "3_failures", "last_under_human_control", human_last)
    add_quartiles(task, FAILURE, "3_failures", "length_s", sec)
    for k, v in ends.items():
        add(task, FAILURE, "3_failures", "last_mode", v, k)

    # ---- 4. Moment of failure.
    marked = [e for e in long_f if e["failure_label"] or e.get("reward_falls_inside", False)]
    print(f"4. failures of {MIN_FAILURE_S:.0f} s or longer with a mark: {len(marked)} "
          f"(failure-like subtask label: {sum(e['failure_label'] for e in long_f)}, "
          f"reward falls before the last frame: {sum(e.get('reward_falls_inside', False) for e in long_f)})")
    if any("reward_values" in e for e in f):
        values = sum((e["reward_values"] for e in f), Counter())
        print(f"     reward values by frames: {dict(values.most_common(10))}; episodes where it changes: "
              f"{sum(e['reward_changes'] > 0 for e in f)}; value on the last frame: "
              f"{dict(Counter(e['reward_last'] for e in f).most_common(5))}")
        add(task, FAILURE, "4_moment", "episodes_where_reward_changes", sum(e["reward_changes"] > 0 for e in f))
        for k, v in values.items():
            add(task, FAILURE, "4_moment", "reward_value_frames", v, str(k))
    else:
        print("     no reward column")
    if len(marked) < NEEDED:
        print("     the last frame, or the frame where the policy was stopped, would only be a GUESS")
    add(task, FAILURE, "4_moment", "marked_failures", len(marked))

    # ---- 5. Subtask labels.
    labels = {}
    for folder in (SUCCESS, FAILURE):
        c = sum((e["subtasks"] for e in data[folder]), Counter())
        in_eps = Counter(k for e in data[folder] for k in e["subtasks"])
        labels[folder] = set(c) - {NO_LABEL}
        print(f"5. subtasks in {folder} (episodes, share of frames):")
        for k, v in c.most_common():
            print(f"     {k!r}: {in_eps[k]}, {v / sum(c.values()):.1%}")
            add(task, folder, "5_subtasks", "episodes_with_label", in_eps[k], k)
            add(task, folder, "5_subtasks", "share_of_frames", v / sum(c.values()), k)
    only_f, only_s = labels[FAILURE] - labels[SUCCESS], labels[SUCCESS] - labels[FAILURE]
    print(f"   only in failures: {sorted(only_f) or 'none'}; only in successes: {sorted(only_s) or 'none'}")
    add(task, "", "5_subtasks", "labels_only_in_failures", len(only_f))
    add(task, "", "5_subtasks", "labels_only_in_successes", len(only_s))

    # ---- 6. Policy version and days, from the recording paths (never printed).
    paths = {k: {p for e in v for p in e["recordings"]} for k, v in data.items()}
    days = {k: set().union(*(path_dates(p) for p in v)) for k, v in paths.items()}
    versions = {k: set().union(*(path_versions(p) for p in v)) for k, v in paths.items()}
    for folder in (SUCCESS, FAILURE):
        shape = Counter(mask_path(p) for p in paths[folder])
        d = sorted(days[folder])
        print(f"6. {folder}: {len(d)} days{f' ({d[0]} to {d[-1]})' if d else ''}; "
              f"version-like parts: {sorted(versions[folder]) or 'none'}")
        for k, v in shape.most_common(4):
            print(f"     {v} recordings shaped {k}")
        add(task, folder, "6_policy", "days", len(d))
        add(task, folder, "6_policy", "version_like_parts", len(versions[folder]))
    shared_days = days[SUCCESS] & days[FAILURE]
    print(f"   days in both folders: {len(shared_days)}")
    add(task, "", "6_policy", "days_in_both", len(shared_days))
    split = {k: [p.strip("/").split("/") for p in v] for k, v in paths.items()}
    for level in range(max((len(p) for v in split.values() for p in v), default=0)):
        a, b = ({p[level] for p in split[k] if len(p) > level} for k in (SUCCESS, FAILURE))
        print(f"     path level {level + 1}: {len(a)} values in successes, {len(b)} in failures, {len(a & b)} in both")
        for metric, v in (("values_in_successes", len(a)), ("values_in_failures", len(b)), ("values_in_both", len(a & b))):
            add(task, "", "6_policy", metric, v, f"path level {level + 1}")
    if not versions[SUCCESS] or not versions[FAILURE]:
        policy = "unclear"
    else:
        policy = "same" if versions[SUCCESS] == versions[FAILURE] else "different"
    print(f"   policy version: {policy}")

    # ---- 7. Round lengths, timestamps, start and end.
    for folder in (SUCCESS, FAILURE):
        eps = data[folder]
        rnd = [e for e in eps if e["n"] % ROUND == 0]
        print(f"7. {folder}: {len(rnd)} of {len(eps)} lengths are multiples of {ROUND} "
              f"{dict(sorted(Counter(e['n'] for e in rnd).items()))}")
        print(f"     frame numbers unbroken: {sum(e['frames_ok'] for e in eps)}; timestamps equal frame / {FPS}: "
              f"{sum(e['t_computed'] for e in eps)}; episodes with a timestamp jump: {sum(e['t_jumps'] > 0 for e in eps)}; "
              f"starting at 0: {sum(abs(e['t_first']) < 0.5 / FPS for e in eps)}")
        for key in ("first_subtask", "last_subtask", "first_mode", "last_mode"):
            c = Counter(e[key] for e in eps)
            print(f"     {key.replace('_', ' ')}: {dict(c.most_common(6))}")
            for k, v in c.items():
                add(task, folder, "7_lengths", key, v, k)
        if rnd and len(rnd) < len(eps):
            print(f"     last subtask, round lengths only: {dict(Counter(e['last_subtask'] for e in rnd).most_common(6))}")
        for metric, v in (("multiples_of_1000", len(rnd)), ("timestamps_computed", sum(e["t_computed"] for e in eps)),
                          ("episodes_with_timestamp_jump", sum(e["t_jumps"] > 0 for e in eps)),
                          ("frame_numbers_unbroken", sum(e["frames_ok"] for e in eps))):
            add(task, folder, "7_lengths", metric, v)

    # ---- 8. Recordings behind the episodes.
    weaker = []
    for folder in (SUCCESS, FAILURE):
        eps = data[folder]
        uses = Counter(p for e in eps for p in e["recordings"])
        sharing = sum(any(uses[p] > 1 for p in e["recordings"]) for e in eps)
        several = sum(len(e["recordings"]) > 1 for e in eps)
        names = len({p.rsplit("/", 1)[-1] for p in uses})
        print(f"8. {folder}: {len(uses)} recordings behind {len(eps)} episodes ({names} different file names); "
              f"{sharing} episodes share a recording; {several} episodes use more than one")
        for metric, v in (("recordings", len(uses)), ("different_file_names", names),
                          ("episodes_sharing_a_recording", sharing), ("episodes_with_several_recordings", several)):
            add(task, folder, "8_recordings", metric, v)
    both = paths[SUCCESS] & paths[FAILURE]
    rec_t = {p for e in s if any(x["policy_before"] >= MIN_POLICY_S for x in e["takeovers"]) for p in e["recordings"]}
    rec_f = {p for e in long_f for p in e["recordings"]}
    eps_t = sum(any(x["policy_before"] >= MIN_POLICY_S for x in e["takeovers"]) for e in s)
    print(f"   recordings in both folders: {len(both)}; takeovers with 1 s before come from {eps_t} episodes and "
          f"{len(rec_t)} recordings; failures of 5 s or longer from {len(rec_f)} recordings")
    add(task, "", "8_recordings", "in_both_folders", len(both))
    add(task, SUCCESS, "8_recordings", "episodes_with_such_a_takeover", eps_t)
    add(task, SUCCESS, "8_recordings", "recordings_with_such_a_takeover", len(rec_t))
    add(task, FAILURE, "8_recordings", "recordings_with_failure_of_5s", len(rec_f))
    if len(rec_t) < NEEDED <= enough[SUCCESS]:
        weaker.append(f"its takeovers come from only {len(rec_t)} recordings")
    if len(rec_f) < NEEDED <= len(long_f):
        weaker.append(f"its failures come from only {len(rec_f)} recordings")
    if both:
        weaker.append(f"{len(both)} recordings are in both folders")

    # ---- 9. Starts under human control, and time per mode.
    human_start = sum(e["first_mode"] == "teleop" for e in s)
    not_policy = sum(e["first_mode"] != "inference" for e in s)
    print(f"9. success episodes starting in teleop: {human_start}; in any mode other than inference: {not_policy}")
    add(task, SUCCESS, "9_control", "episodes_starting_in_teleop", human_start)
    add(task, SUCCESS, "9_control", "episodes_not_starting_in_inference", not_policy)
    for folder in (SUCCESS, FAILURE):
        c = sum((e["modes"] for e in data[folder]), Counter())
        total = sum(c.values())
        print(f"     {folder}: " + ", ".join(f"{k} {v / FPS / 60:.1f} min ({v / total:.1%})" for k, v in c.most_common())
              + ("" if "restore" in c else "; restore 0"))
        for k in sorted(set(c) | {"restore"}):
            add(task, folder, "9_control", "minutes", c[k] / FPS / 60, k)
    if human_start:
        weaker.append(f"{human_start} of {len(s)} success episodes start under human control")

    # ---- Verdict by the fixed rules.
    checks = {f"at least {NEEDED} takeovers with 1.0 s of policy control before": enough[SUCCESS] >= NEEDED,
              f"at least {NEEDED} failures of 5 s or longer": len(long_f) >= NEEDED,
              "same subtask labels": bool(labels[FAILURE]) and not only_f,
              "moment of failure marked": len(marked) >= NEEDED}
    result = verdict(checks, policy)
    print("VERDICT")
    for k, ok in checks.items():
        print(f"     {'yes' if ok else 'NO '}  {k}")
        add(task, "", "verdict", k, int(ok))
    print(f"     policy version: {policy}\n     -> {result}")
    print("     weaker than its counts suggest: " + ("; ".join(weaker) if weaker else "nothing found in 8 and 9"))
    add(task, "", "verdict", "policy_version", policy)
    add(task, "", "verdict", "result", result)


def main() -> None:
    root = download()
    print(f"{REPO_ID} @ {REVISION} (CC BY-NC 4.0); labels and timing only, no state, action or video")
    for task in TASKS:
        check_task(root, task)
    pd.DataFrame(rows).to_csv(RESULTS / "rss_data_check.csv", index=False)
    print(f"\nwrote {RESULTS / 'rss_data_check.csv'}")


if __name__ == "__main__":
    main()
