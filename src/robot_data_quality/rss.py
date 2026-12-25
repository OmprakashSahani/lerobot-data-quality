"""Labels and timing of the RSS 2026 post-training challenge data (phase 1).

Source: the official dataset, Posttraining-RFM-RSS2026/Challenge-phase1-dataset
(https://huggingface.co/datasets/Posttraining-RFM-RSS2026/Challenge-phase1-dataset),
commit 71c595336c336b50afb08ebb17c206d8625b5606, CC BY-NC 4.0, LeRobot v2.1,
60 Hz. We used a copy of it, REPO_ID at commit REVISION below. The 1,013 files
we used have the same checksums in both (checked on 2026-12-25).

The tables also hold the robot's state and action. read_episode() refuses every
column that is not in ALLOWED, so step 16 never read them. read_motion()
(step 17) also reads the state, never the action. The per-episode
statistics file (episodes_stats.jsonl) describes state and action too, so it
is not even downloaded.
"""

import re
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import snapshot_download

REPO_ID = "Cocoyawn32/Challenge-phase1-dataset"
REVISION = "556506262139557297a0ba6af8a745816ad5502b"
FPS = 60
TASKS = ("insert-mouse-battery", "seal-water-bottle-cap", "tower-of-hanoi-game")
SUCCESS, FAILURE = "success-and-hil-data", "failure-data"
MODE = "observation.commander_state"
STATE = "observation.state"
ALLOWED = ("episode_index", "frame_index", "timestamp", MODE, "subtask", "mcap_path", "reward")
NO_LABEL = "(none)"


def download() -> Path:
    """Tables and small meta files of the success and failure folders; no videos."""
    patterns = [f"*/{folder}/{name}" for folder in (SUCCESS, FAILURE)
                for name in ("data/*", "meta/info.json", "meta/episodes.jsonl", "meta/tasks.jsonl")]
    return Path(snapshot_download(REPO_ID, repo_type="dataset", revision=REVISION,
                                  allow_patterns=["README.md", *patterns]))


def read_episode(path: str | Path, columns: Sequence[str] = ALLOWED) -> dict[str, np.ndarray]:
    """The requested columns of one episode file, sorted by frame. Missing
    text becomes NO_LABEL. Raises ValueError for a column not in ALLOWED."""
    refused = [c for c in columns if c not in ALLOWED]
    if refused:
        raise ValueError(f"columns not allowed in this check: {refused}")
    present = set(pq.read_schema(path).names)
    table = pq.read_table(path, columns=[c for c in columns if c in present])
    out = {}
    for name in table.column_names:
        values = table[name].to_numpy()
        if values.dtype == object:
            values = np.array([NO_LABEL if v is None or v == "" else str(v) for v in values], dtype=object)
        out[name] = values
    if "frame_index" in out:
        order = np.argsort(out["frame_index"], kind="stable")
        out = {k: v[order] for k, v in out.items()}
    return out


def read_motion(path: str | Path) -> dict[str, np.ndarray]:
    """episode_index, frame_index, mode and state (frames, 14) of one episode,
    sorted by frame. State: 6 joints and a gripper, left arm then right."""
    out = read_episode(path, ("episode_index", "frame_index", MODE))
    table = pq.read_table(path, columns=["frame_index", STATE])
    state = table[STATE].combine_chunks().flatten().to_numpy().astype(float).reshape(len(table), -1)
    out[STATE] = state[np.argsort(table["frame_index"].to_numpy(), kind="stable")]
    return out


class Run(NamedTuple):
    """An unbroken stretch [start, end) of one label."""

    label: str
    start: int
    end: int


def label_runs(labels) -> list[Run]:
    labels = np.asarray(labels, dtype=object)
    if len(labels) == 0:
        return []
    edges = np.r_[0, np.flatnonzero(labels[1:] != labels[:-1]) + 1, len(labels)]
    return [Run(labels[a], int(a), int(b)) for a, b in zip(edges[:-1], edges[1:])]


class Takeover(NamedTuple):
    policy_start: int  # first frame of the unbroken inference run before it
    onset: int  # first frame that is no longer inference (pre_teleop if there is one)
    teleop: int  # first teleop frame


def commander_takeovers(mode) -> list[Takeover]:
    """inference, then teleop, with or without one pre_teleop run between them."""
    runs, out = label_runs(mode), []
    for i, run in enumerate(runs):
        if run.label != "inference":
            continue
        after = [r.label for r in runs[i + 1:i + 3]]
        if after[:1] == ["teleop"]:
            out.append(Takeover(run.start, run.end, run.end))
        elif after == ["pre_teleop", "teleop"]:
            out.append(Takeover(run.start, run.end, runs[i + 2].start))
    return out


def run_start(labels, i: int) -> int:
    """First frame of the unbroken run that contains frame i."""
    return next(r.start for r in label_runs(labels) if r.start <= i < r.end)


_DATE = re.compile(r"(?<!\d)(20\d\d)[-_/]?(0[1-9]|1[0-2])[-_/]?(0[1-9]|[12]\d|3[01])(?!\d)")
_VERSION = re.compile(r"(?<![a-z0-9])(?:(v)(\d+(?:\.\d+)*)"
                      r"|(ckpt|checkpoint|steps?|epoch|iter|version|ver)[-_=]?(\d+k?))(?![a-z0-9])")


def path_dates(path: str) -> set[str]:
    """Calendar days written in a recording path, as YYYY-MM-DD."""
    return {"-".join(m.groups()) for m in _DATE.finditer(path)}


def path_versions(path: str) -> set[str]:
    """Version-like parts of a path, e.g. v2, ckpt30000, step40k."""
    return {"".join(g for g in m.groups() if g) for m in _VERSION.finditer(path.lower())}


# Words that are safe to print. Every other word in a path is replaced by a code.
SAFE_WORDS = frozenset(
    "mcap data dataset raw expert success successes failure failures fail failed hil dagger teleop inference "
    "rollout rollouts eval policy baseline model checkpoint ckpt step steps epoch version pi0 pi05 act yam arx "
    "insert mouse battery seal water bottle cap tower of hanoi game and episode recording record".split())


def mask_path(path: str) -> str:
    """Shape of a path without names: safe words kept, dates and numbers
    replaced by <date> and <num>, every other word by <word>."""
    dated = _DATE.sub("\0", path)
    parts = re.split(r"([/_\-.\s=:]+)", dated)
    out = []
    for i, part in enumerate(parts):
        if i % 2 or part == "":
            out.append(part)
        elif part == "\0":
            out.append("<date>")
        elif part.isdigit():
            out.append("<num>")
        elif part.lower() in SAFE_WORDS:
            out.append(part.lower())
        else:
            out.append("<word>")
    return "".join(out)


def verdict(checks: dict[str, bool], policy: str) -> str:
    """USABLE only if every check is true and policy is "same". A failed check
    or policy "different" gives NOT USABLE; otherwise policy "unclear" gives
    UNCLEAR."""
    if policy not in ("same", "different", "unclear"):
        raise ValueError(policy)
    if not all(checks.values()) or policy == "different":
        return "NOT USABLE"
    return "USABLE" if policy == "same" else "UNCLEAR"
