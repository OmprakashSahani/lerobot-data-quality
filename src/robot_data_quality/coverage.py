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
        self._demo_trees = None  # one KD-tree per demo, see _nearest_per_demo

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

    def task_progress(self, states, n_demos: int = 1) -> np.ndarray:
        """0 to 1: how far through the task this state looks.

        With n_demos=1, the relative position in its episode of the nearest
        demo frame. With n_demos > 1, the median of that position over the
        nearest frame of each of the n_demos closest DIFFERENT demonstrations.
        """
        if n_demos == 1:
            _, index = self.nearest(states)
            return self.progress[index]

        distance, index = self._nearest_per_demo(states)
        if n_demos > distance.shape[1]:
            raise ValueError(f"n_demos={n_demos} but only {distance.shape[1]} demonstrations")
        closest = np.argpartition(distance, n_demos - 1, axis=1)[:, :n_demos]
        rows = np.take_along_axis(index, closest, axis=1)
        return np.median(self.progress[rows], axis=1)

    def _nearest_per_demo(self, states) -> tuple[np.ndarray, np.ndarray]:
        """(n_states, n_demos) distances to, and row indices of, the nearest frame in each demo."""
        if self._demo_trees is None:  # built on first use, then reused
            groups = [np.flatnonzero(self.episode_ids == ep) for ep in np.unique(self.episode_ids)]
            self._demo_trees = [(rows, cKDTree(self.z[rows])) for rows in groups]
        z = self.standardise(states)
        distance = np.empty((len(z), len(self._demo_trees)))
        index = np.empty((len(z), len(self._demo_trees)), dtype=int)
        for j, (rows, tree) in enumerate(self._demo_trees):
            distance[:, j], local = tree.query(z, k=1, workers=-1)
            index[:, j] = rows[local]
        return distance, index
