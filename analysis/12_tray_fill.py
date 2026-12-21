"""How full is the destination tray at the start of each rollout? Counts and validation only.

Reads the first top-camera frame of each rollout episode (videos stay in the
Hugging Face cache and are never committed) and counts the actuators already
in the destination tray with robot_data_quality.tray (thresholding and peak
counting, no learned model). The source box on the left is excluded by the
tray mask.

Validation, before any test (step 11 stops here if either is poor):
a. Hand counts: parts counted by eye (Claude, on enlarged first frames) on
   11 episodes spread over trays and fill levels, against the algorithm.
   Hand counts include a part cut off at the right image edge; 70 and 231
   are uncertain by +-1.
b. Consistency: within a recording session, consecutive exported episodes
   should differ by +1 (one part placed per episode) and drop when the tray
   is emptied. Share of pairs with exactly +1, and every exception, with the
   original segments missing between the two episodes (rollouts dropped by
   the export may still have placed a part).

Writes results/tray_counts.csv (one row per episode) and results/tray_fill.csv.
"""

from pathlib import Path

import av
import numpy as np
import pandas as pd
from huggingface_hub import snapshot_download

from robot_data_quality.data import rollout_sessions
from robot_data_quality.datasets import ROLLOUTS
from robot_data_quality.tray import count_parts

RESULTS = Path(__file__).resolve().parents[1] / "results"
CAMERA = "observation.images.top"
HAND_COUNTS = {5: 5, 14: 14, 27: 26, 47: 7, 70: 28, 95: 12, 110: 23, 139: 18, 175: 14, 199: 35, 231: 26}
EMPTIED = 1  # a drop to at most this many parts = tray emptied


def first_frames():
    """(episode_index, first top-camera frame) for every rollout episode."""
    root = Path(snapshot_download(ROLLOUTS.repo_id, repo_type="dataset", revision=ROLLOUTS.revision,
                                  allow_patterns=["meta/info.json", "meta/episodes/*/*.parquet",
                                                  f"videos/{CAMERA}/*/*.mp4"]))
    info = pd.read_json(root / "meta" / "info.json", typ="series")
    episodes = pd.concat(pd.read_parquet(p) for p in sorted((root / "meta" / "episodes").rglob("*.parquet")))
    columns = ["episode_index"] + [f"videos/{CAMERA}/{c}" for c in ("chunk_index", "file_index", "from_timestamp")]
    for episode, chunk, file, start in episodes[columns].itertuples(index=False):
        if start != 0:
            raise ValueError("expected one video file per episode, starting at 0 s")
        path = root / info["video_path"].format(video_key=CAMERA, chunk_index=chunk, file_index=file)
        with av.open(str(path)) as container:
            frame = next(container.decode(video=0)).to_ndarray(format="rgb24")
        yield int(episode), frame


def main() -> None:
    counts = pd.Series({ep: count_parts(frame) for ep, frame in first_frames()}, name="parts")
    sessions, _ = rollout_sessions(ROLLOUTS.repo_id, ROLLOUTS.revision)
    df = sessions.join(counts)
    print(f"rollouts {ROLLOUTS.repo_id} @ {ROLLOUTS.revision}: counted {len(df)} first frames "
          f"({CAMERA}); parts per episode {df['parts'].min()}-{df['parts'].max()}")
    rows = []

    # a. hand counts
    print("\na. hand counts vs algorithm")
    diffs = []
    for ep, hand in HAND_COUNTS.items():
        algo = int(df.at[ep, "parts"])
        diffs.append(algo - hand)
        print(f"  episode {ep:3d}: hand {hand:2d}  algorithm {algo:2d}  difference {algo - hand:+d}")
        rows.append(dict(section="hand_count", metric="parts", group=f"episode {ep}", value=algo,
                         ci_low=hand, note="value = algorithm, ci_low = hand count"))
    diffs = np.array(diffs)
    print(f"  exact {np.mean(diffs == 0):.0%}, within 1: {np.mean(np.abs(diffs) <= 1):.0%}, "
          f"within 2: {np.mean(np.abs(diffs) <= 2):.0%}, mean difference {diffs.mean():+.2f}")
    rows += [dict(section="hand_count", metric="share_exact", group="11 episodes", value=np.mean(diffs == 0)),
             dict(section="hand_count", metric="share_within_1", group="11 episodes",
                  value=np.mean(np.abs(diffs) <= 1)),
             dict(section="hand_count", metric="mean_difference", group="11 episodes", value=diffs.mean())]

    # b. consistency within sessions
    pairs = []
    for session, g in df.groupby("session", sort=False):
        for (e0, r0), (e1, r1) in zip(g.iloc[:-1].iterrows(), g.iloc[1:].iterrows()):
            pairs.append(dict(session=session, episode=e1, prev=r0["parts"], parts=r1["parts"],
                              diff=r1["parts"] - r0["parts"], skipped=r1["segment"] - r0["segment"] - 1))
    pairs = pd.DataFrame(pairs)
    reset = (pairs["parts"] <= EMPTIED) & (pairs["prev"] > EMPTIED)
    plus_one = pairs["diff"] == 1
    print(f"\nb. consistency: {len(pairs)} consecutive pairs within sessions; exactly +1: "
          f"{plus_one.mean():.1%}; tray emptied: {reset.sum()}; "
          f"exactly +1 among the others: {plus_one[~reset].mean():.1%}")
    print("   exceptions (not +1, not a reset):")
    for p in pairs[~plus_one & ~reset].itertuples():
        print(f"   episode {p.episode:3d} ({p.session}): {p.prev:2d} -> {p.parts:2d} ({p.diff:+d})"
              + (f", {p.skipped} segment(s) missing between" if p.skipped else ""))
    print("   resets:", ", ".join(f"episode {p.episode} ({p.prev} -> {p.parts})" for p in pairs[reset].itertuples()))
    rows += [dict(section="consistency", metric="share_plus_one", group="all pairs", value=plus_one.mean(),
                  n=len(pairs)),
             dict(section="consistency", metric="share_plus_one", group="excluding resets",
                  value=plus_one[~reset].mean(), n=int((~reset).sum())),
             dict(section="consistency", metric="resets", group="all pairs", value=int(reset.sum()))]

    RESULTS.mkdir(exist_ok=True)
    df.to_csv(RESULTS / "tray_counts.csv")
    pd.DataFrame(rows, columns=["section", "metric", "group", "value", "ci_low", "ci_high", "n", "note"]
                 ).to_csv(RESULTS / "tray_fill.csv", index=False, float_format="%.6g")
    print(f"\nwrote {RESULTS / 'tray_counts.csv'} and {RESULTS / 'tray_fill.csv'}")


if __name__ == "__main__":
    main()
