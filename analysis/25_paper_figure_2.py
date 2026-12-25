"""Paper figure 2: in most attempts a person takes over during placing, and
keeps control until the part is down.

Reads only results/timeline.csv and results/timeline_summary.csv
(analysis/16, step 14). No new analysis and no new test: every number in the
figure and in the caption comes from these files.

One row per attempt, all of the same height, on the stretched 0 to 1000 axis:
light grey = policy in control, black = person in control. Three groups:
attempts with a takeover during placing (sorted by the start of the placing
takeover; earlier takeovers still show), attempts with other takeovers only
(sorted by the first one), attempts without a takeover (by episode number).

The script stops if
- the groups are not 194, 18 and 28 attempts, or the last two do not add up to
  the parts put down by the policy
- the takeovers per stage differ between the two files
- a placing takeover ends before the part is down
- in the saved PNG, any stretch of any row does not have its colour. The PNG
  is 600 dpi and every row is exactly 6 pixels high, so no row can disappear
- the caption is too long, or text overlaps, is cut or is too small.

CAPTION
All {attempts:.0f} attempts, one per row. Top: {placing:.0f} with a takeover
during placing, sorted by when it starts. Middle: {other:.0f} with other
takeovers only. Bottom: {none:.0f} without a takeover. Every stage is
stretched to its median length, so widths are not seconds for a single
attempt. Numbers below count the takeovers starting in each stage. A person
was in control when the part was first put down in the top {person:.0f}
attempts, the policy in the other {policy:.0f}. Gripper signals cannot tell a
drop from a placement. The public data keeps only attempts rated {low:.0f} to
{high:.0f}, a filtered set.

Writes results/paper_figure_2.pdf and .png, and prints the caption.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

from robot_data_quality.figures import check_text

RESULTS = Path(__file__).resolve().parents[1] / "results"
MAX_CAPTION_WORDS = 100
GROUP_SIZES = (194, 18, 28)  # the script stops if the CSVs give anything else
STAGES = dict(pick="Reaching", carry="Carrying", place="Placing", after="After") | {"pass": "Handing\nover"}
DPI, ROW_PX, GAP_ROWS = 600, 6, 5
SIZE = (3.5, 3.3)  # inches
LEFT_PX, WIDTH_PX, BOTTOM_PX = 510, 1530, 264
POLICY, PERSON, STAGE_LINE = "0.85", "black", "0.55"


def read_values() -> tuple[pd.DataFrame, dict, list[list[int]], dict]:
    """(takeovers, {stage: end on the axis} in task order, attempts per group in row order, caption numbers)."""
    takeovers = pd.read_csv(RESULTS / "timeline.csv")
    csv = pd.read_csv(RESULTS / "timeline_summary.csv", keep_default_na=False)
    summary = {(r.section, r.metric, r.group): r.value for r in csv.itertuples()}
    ends = {g: v for (_, metric, g), v in summary.items() if metric == "axis_end"}
    person, policy = (int(summary["rollouts", "part_put_down_by", who]) for who in ("person", "robot"))

    placing = takeovers[takeovers["stage"] == "place"].sort_values(["start", "episode_index"])
    others = takeovers[~takeovers["episode_index"].isin(placing["episode_index"])]
    others = others.sort_values(["start", "episode_index"]).drop_duplicates("episode_index")
    without = sorted(set(range(person + policy)) - set(takeovers["episode_index"]))
    groups = [placing["episode_index"].tolist(), others["episode_index"].tolist(), without]
    sizes = tuple(len(g) for g in groups)
    counts = takeovers["stage"].value_counts()
    checks = {
        f"groups are {GROUP_SIZES}, not {sizes}": sizes == GROUP_SIZES,
        "every attempt is in one row": len({e for g in groups for e in g}) == sum(sizes) == person + policy,
        "attempts without a takeover": sizes[2] == summary["rollouts", "without_takeover", ""],
        "part put down by a person: the top group": person == sizes[0],
        "part put down by the policy: the other two": policy == sizes[1] + sizes[2],
        "takeovers per stage agree": all(counts[s] == summary["takeovers", "count", s] for s in ends),
        "person in control until the part is down": bool(placing["until_down"].all() and (placing["end"] > ends["place"]).all()),
    }
    wrong = [k for k, ok in checks.items() if not ok]
    if wrong:
        raise SystemExit(f"STOP: does not hold in the CSVs: {wrong}")
    numbers = dict(attempts=person + policy, placing=sizes[0], other=sizes[1], none=sizes[2], person=person, policy=policy,
                   low=summary["export", "rating_lowest_kept", ""], high=summary["export", "rating_highest_kept", ""])
    return takeovers, ends, groups, numbers


def first_rows(groups: list[list[int]]) -> list[int]:
    """Row where each group starts, with GAP_ROWS empty rows between the groups."""
    return [sum(len(g) + GAP_ROWS for g in groups[:i]) for i in range(len(groups))]


def draw(takeovers: pd.DataFrame, ends: dict, groups: list[list[int]]) -> plt.Figure:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "pdf.fonttype": 42})
    fig = plt.figure(figsize=SIZE)
    n_rows = first_rows(groups)[-1] + len(groups[-1])
    width, height = SIZE[0] * DPI, SIZE[1] * DPI
    ax = fig.add_axes((LEFT_PX / width, BOTTOM_PX / height, WIDTH_PX / width, n_rows * ROW_PX / height))
    ax.set(xlim=(0, max(ends.values())), ylim=(n_rows, 0), xticks=[], yticks=[])
    ax.spines[:].set_visible(False)
    by_attempt = dict(tuple(takeovers.groupby("episode_index")))
    labels = (f"{len(groups[0])} with a\ntakeover in\nplacing", f"{len(groups[1])} with other\ntakeovers only",
              f"{len(groups[2])} without\na takeover")
    for group, top, label in zip(groups, first_rows(groups), labels):
        ax.add_patch(Rectangle((0, top), max(ends.values()), len(group), fc=POLICY, lw=0, antialiased=False))
        for row, attempt in enumerate(group, top):
            for t in by_attempt.get(attempt, pd.DataFrame()).itertuples():
                ax.add_patch(Rectangle((t.start, row), t.end - t.start, 1, fc=PERSON, lw=0, antialiased=False, zorder=2))
        ax.text(-0.03, top + len(group) / 2, label, transform=ax.get_yaxis_transform(), ha="right", va="center", linespacing=1.05)
    edges = [0, *ends.values()]
    for x in edges[1:-1]:
        ax.axvline(x, color=STAGE_LINE, lw=0.6, zorder=3)
    at = ax.get_xaxis_transform()
    for stage, a, b in zip(ends, edges, edges[1:]):
        ax.text((a + b) / 2, 1.022, STAGES[stage], transform=at, ha="center", va="baseline", linespacing=1.0)
        ax.text((a + b) / 2, -0.015, f"{(takeovers['stage'] == stage).sum()}", transform=at, ha="center", va="top")
    ax.text(-0.03, -0.015, "takeovers", transform=ax.transAxes, ha="right", va="top")
    for x, color, text in ((0.0, PERSON, "person in control"), (0.5, POLICY, "policy in control")):
        ax.add_patch(Rectangle((x, -0.115), 0.035, 0.03, fc=color, lw=0, transform=ax.transAxes, clip_on=False))
        ax.text(x + 0.05, -0.1, text, transform=ax.transAxes, ha="left", va="center")
    return fig


def check_rows(takeovers: pd.DataFrame, ends: dict, groups: list[list[int]]) -> int:
    """Reads the saved PNG back: every row must be black where a person was in
    control and light grey elsewhere. Returns the number of rows checked."""
    image = plt.imread(RESULTS / "paper_figure_2.png")[..., :3].mean(axis=2)
    n_rows = first_rows(groups)[-1] + len(groups[-1])
    top_px = image.shape[0] - BOTTOM_PX - n_rows * ROW_PX
    x = (np.arange(WIDTH_PX) + 0.5) / WIDTH_PX * max(ends.values())
    margin = 4 * max(ends.values()) / WIDTH_PX  # 4 pixels around every edge and stage line
    checked = 0
    for group, first in zip(groups, first_rows(groups)):
        for row, attempt in enumerate(group, first):
            own = takeovers[takeovers["episode_index"] == attempt]
            clear = np.all([np.abs(x - e) > margin for e in [0, *ends.values(), *own["start"], *own["end"]]], axis=0)
            black = np.any([(x > s) & (x < e) for s, e in zip(own["start"], own["end"])] or [np.zeros(len(x), bool)], axis=0)
            pixels = image[top_px + row * ROW_PX:top_px + (row + 1) * ROW_PX, LEFT_PX:LEFT_PX + WIDTH_PX][:, clear]
            if not np.allclose(pixels, np.where(black[clear], 0.0, float(POLICY)), atol=0.01):
                raise SystemExit(f"STOP: the row of attempt {attempt} is not drawn as in the CSV")
            checked += 1
    return checked


def main() -> None:
    takeovers, ends, groups, numbers = read_values()
    text = " ".join(__doc__.split("CAPTION\n")[1].split("\n\n")[0].split()).format(**numbers)
    if len(text.split()) > MAX_CAPTION_WORDS:
        raise SystemExit(f"STOP: the caption has {len(text.split())} words")
    fig = draw(takeovers, ends, groups)
    check_text(fig)
    fig.savefig(RESULTS / "paper_figure_2.pdf", metadata={"CreationDate": None})
    fig.savefig(RESULTS / "paper_figure_2.png", dpi=DPI, facecolor="white")
    print(f"groups {[len(g) for g in groups]}, {len(takeovers)} takeovers; {check_rows(takeovers, ends, groups)} rows checked in the PNG")
    print(f"\nCaption ({len(text.split())} words):\n{text}\n\nwrote {RESULTS / 'paper_figure_2.pdf'} and .png")


if __name__ == "__main__":
    main()
