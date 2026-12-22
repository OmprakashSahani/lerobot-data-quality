"""Forward kinematics for one TRLC-DK1 follower arm, from its URDF.

Forward kinematics turns joint angles into a 3D position: start at the base,
then for each joint along the chain apply its fixed offset and rotation (from
the URDF) and the joint's own rotation by its angle.

URDF: robot-learning-co/trlc-dk1, urdf/follower/TRLC-DK1-Follower.urdf
(Apache-2.0), pinned to one commit and downloaded into a local cache, never
committed. Positions are in metres, in the arm's own base frame.
"""

import os
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

URDF_REPO = "robot-learning-co/trlc-dk1"
URDF_COMMIT = "12f5368aefd0381461f2c7ffbb5611b4e8c90de9"
URDF_FILE = "urdf/follower/TRLC-DK1-Follower.urdf"
TIP = "tool0"  # fixed joint gripper_tool0, 0.158 m beyond link6-7


def cached_urdf_path() -> Path:
    """Where the pinned URDF is cached (it may not exist yet)."""
    root = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return root / "robot_data_quality" / "trlc-dk1" / URDF_COMMIT / Path(URDF_FILE).name


def urdf_path() -> Path:
    """The pinned URDF, downloaded into the cache on first use."""
    path = cached_urdf_path()
    if not path.exists():
        url = f"https://raw.githubusercontent.com/{URDF_REPO}/{URDF_COMMIT}/{URDF_FILE}"
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=60) as response:
            data = response.read()
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(data)
        tmp.replace(path)
    return path


def _floats(text: str | None, default: str) -> np.ndarray:
    return np.array([float(v) for v in (text or default).split()])


def _rpy_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """URDF convention: R = Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
    cr, sr, cp, sp, cy, sy = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ])


def _axis_rotations(axis: np.ndarray, angles: np.ndarray) -> np.ndarray:
    """Rotation matrices (n, 3, 3) about a unit `axis` by `angles` (Rodrigues)."""
    x, y, z = axis / np.linalg.norm(axis)
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    s, c = np.sin(angles)[:, None, None], np.cos(angles)[:, None, None]
    return np.eye(3) + s * k + (1 - c) * (k @ k)


class Chain:
    """The joints from the URDF root link to one tip link."""

    def __init__(self, urdf_text: str, tip: str = TIP):
        joints = {j.find("child").get("link"): j for j in ET.fromstring(urdf_text).findall("joint")}
        chain, link = [], tip
        while link in joints:
            chain.append(joints[link])
            link = joints[link].find("parent").get("link")
        if not chain:
            raise ValueError(f"no joint leads to link {tip!r}")
        self.root = link
        self.steps = []  # (name, type, offset xyz, offset rotation, axis)
        for j in reversed(chain):
            origin = j.find("origin")
            xyz = _floats(origin.get("xyz") if origin is not None else None, "0 0 0")
            rpy = _floats(origin.get("rpy") if origin is not None else None, "0 0 0")
            axis_el = j.find("axis")
            axis = _floats(axis_el.get("xyz") if axis_el is not None else None, "1 0 0")
            if j.get("type") not in ("revolute", "continuous", "fixed"):
                raise ValueError(f"joint {j.get('name')!r}: type {j.get('type')!r} not supported")
            self.steps.append((j.get("name"), j.get("type"), xyz, _rpy_matrix(*rpy), axis))
        self.joint_names = [name for name, kind, *_ in self.steps if kind != "fixed"]

    @classmethod
    def from_file(cls, path: str | Path, tip: str = TIP) -> "Chain":
        return cls(Path(path).read_text(), tip)

    def positions(self, angles) -> np.ndarray:
        """Tip position (n, 3) for joint angles (n, n_joints) in chain order, radians."""
        angles = np.atleast_2d(np.asarray(angles, dtype=float))
        if angles.shape[1] != len(self.joint_names):
            raise ValueError(f"expected {len(self.joint_names)} joint angles, got {angles.shape[1]}")
        n = len(angles)
        rotation = np.broadcast_to(np.eye(3), (n, 3, 3)).copy()
        position = np.zeros((n, 3))
        k = 0
        for _, kind, xyz, offset_rotation, axis in self.steps:
            position = position + rotation @ xyz
            rotation = rotation @ offset_rotation
            if kind != "fixed":
                rotation = rotation @ _axis_rotations(axis, angles[:, k])
                k += 1
        return position
