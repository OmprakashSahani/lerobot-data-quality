"""How fast the robot moves, from joint positions."""

import numpy as np


def joint_speed(states, episode_ids, scale, fps: float, lag_frames: int) -> np.ndarray:
    """Speed per frame: ||z(t) - z(t - lag)|| / (lag / fps), with z = states / scale.

    A backward difference over `lag_frames` frames (uses only the past).
    `states` is (n_frames, n_joints), rows sorted by episode then frame, with
    no gaps in frame_index. `scale` is the per-joint standard deviation, so the
    speed is in standard deviations per second. Frames whose lagged frame lies
    in another episode (the first `lag_frames` of each episode) are NaN.
    """
    z = np.asarray(states, dtype=float) / np.asarray(scale, dtype=float)
    episode_ids = np.asarray(episode_ids)
    if z.ndim != 2 or len(z) != len(episode_ids):
        raise ValueError("states must be (n_frames, n_joints) with one episode id per frame")
    if lag_frames < 1:
        raise ValueError("lag_frames must be at least 1")

    speed = np.full(len(z), np.nan)
    if len(z) <= lag_frames:
        return speed
    step = np.linalg.norm(z[lag_frames:] - z[:-lag_frames], axis=1) / (lag_frames / fps)
    same_episode = episode_ids[lag_frames:] == episode_ids[:-lag_frames]
    speed[lag_frames:] = np.where(same_episode, step, np.nan)
    return speed
