"""Build the demo coverage index (1h_HQ at 10 Hz) and print the scale of 'far'."""

import time

import numpy as np

from robot_data_quality.coverage import DemoIndex
from robot_data_quality.data import load
from robot_data_quality.datasets import DEMOS

REPO_ID = DEMOS.repo_id
STEP = 5  # 50 Hz -> 10 Hz


def main() -> None:
    info, df, commit = load(REPO_ID, revision=DEMOS.revision)
    demos = df[df["frame_index"] % STEP == 0]
    states = np.stack(demos["observation.state"].to_numpy())

    t0 = time.perf_counter()
    index = DemoIndex(states, demos["episode_index"], demos["frame_index"])
    loo = index.leave_one_episode_out()
    elapsed = time.perf_counter() - t0

    print(f"== {REPO_ID} @ {commit}")
    print(f"   {len(states)} states from {demos['episode_index'].nunique()} demos "
          f"at {info['fps'] // STEP} Hz, {states.shape[1]} dims")
    print("   leave-one-episode-out distance (standardised units):")
    print(f"     median {np.median(loo):.3f}   90th pct {np.percentile(loo, 90):.3f}")
    print(f"   (built and computed in {elapsed:.1f} s)")


if __name__ == "__main__":
    main()
