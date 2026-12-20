"""Find where a person takes over control during a DAgger rollout.

The data is human-gated DAgger (HG-DAgger): the person intervenes only when
the policy is about to make a mistake, so a takeover marks a predicted
failure, not the failure itself.
"""

import numpy as np
import pandas as pd


def takeover_onsets(frames: pd.DataFrame) -> np.ndarray:
    """Row positions of the first frame of each run of intervention == True.

    `frames` needs columns episode_index, frame_index and intervention, sorted
    by episode then frame (as returned by data.load). A run never continues
    across an episode boundary, and a run may start on an episode's first frame.
    """
    order = frames[["episode_index", "frame_index"]].to_numpy()
    is_sorted = np.all(
        (order[1:, 0] > order[:-1, 0])
        | ((order[1:, 0] == order[:-1, 0]) & (order[1:, 1] > order[:-1, 1]))
    )
    if not is_sorted:
        raise ValueError("frames must be sorted by episode_index, then frame_index")

    active = frames["intervention"].astype(bool)
    previous = active.groupby(frames["episode_index"]).shift(1, fill_value=False)
    return np.flatnonzero((active & ~previous).to_numpy())
