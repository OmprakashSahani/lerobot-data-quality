"""How well do the demonstrations cover a given robot state?

States are standardised per dimension (demo mean and std), then compared by
Euclidean distance with a KD-tree.
Standardising weights every joint equally, which is an assumption: a shoulder
step moves the gripper further than a wrist step. A gripper-position view via
the URDF is a planned check.
"""

import numpy as np
from scipy.spatial import cKDTree


class DemoIndex:
    """Nearest-neighbour index over demonstration states."""

    def __init__(self, states, episode_ids, frame_indices):
        states = np.asarray(states, dtype=float)
        self.episode_ids = np.asarray(episode_ids)
        self.frame_indices = np.asarray(frame_indices)
        if states.ndim != 2:
            raise ValueError("states must be a 2-D array (n_states, n_dims)")
        if not (len(states) == len(self.episode_ids) == len(self.frame_indices)):
            raise ValueError("states, episode_ids and frame_indices must have equal length")

        self.mean = states.mean(axis=0)
        std = states.std(axis=0)
        self.std = np.where(std > 0, std, 1.0)  # a constant dimension adds no distance
        self.z = self.standardise(states)
        self.tree = cKDTree(self.z)

        # Position of each demo frame within its episode, 0 (start) to 1 (last frame).
        _, inverse = np.unique(self.episode_ids, return_inverse=True)
        last = np.zeros(inverse.max() + 1)
        np.maximum.at(last, inverse, self.frame_indices)
        last = last[inverse]
        self.progress = np.divide(
            self.frame_indices, last, out=np.zeros(len(last)), where=last > 0
        )

    def standardise(self, states) -> np.ndarray:
        return (np.atleast_2d(np.asarray(states, dtype=float)) - self.mean) / self.std

    def nearest(self, states) -> tuple[np.ndarray, np.ndarray]:
        """Distance to the nearest demo state, and that demo state's row index."""
        distance, index = self.tree.query(self.standardise(states), k=1, workers=-1)
        return distance, index

    def leave_one_episode_out(self) -> np.ndarray:
        """For each demo state, distance to the nearest state of any other demo."""
        episodes = np.unique(self.episode_ids)
        if len(episodes) < 2:
            raise ValueError("need at least two demonstrations")
        out = np.empty(len(self.z))
        for ep in episodes:
            own = self.episode_ids == ep
            others = cKDTree(self.z[~own])
            out[own], _ = others.query(self.z[own], k=1, workers=-1)
        return out

    def support(self, states, radius: float) -> np.ndarray:
        """Number of distinct demonstrations with a state within `radius`."""
        neighbours = self.tree.query_ball_point(self.standardise(states), r=radius, workers=-1)
        return np.array([len(np.unique(self.episode_ids[idx])) for idx in neighbours])

    def task_progress(self, states) -> np.ndarray:
        """0 to 1: relative position in its episode of the nearest demo frame."""
        _, index = self.nearest(states)
        return self.progress[index]
