"""Paper figure 4: the same speed measure before the same placing takeovers,
against four sets of comparison frames, and how speed changes during placing.

Reads only results/paper_figure_4.csv (analysis/21) and
results/before_takeover.csv (step 13). No new analysis and no new test:
every plotted value and every n comes from these files. The script stops if
a value is missing, if the published 0.584 differs between the two files, if
a statement in the caption does not hold, or if text overlaps, is cut or is
too small.

Panel a, rows from top to bottom: "ordinary" frames of steps 7/8 (more than
3 s before the next takeover, at least 2 s after control returned, only
attempts with a takeover); all policy-controlled frames at the same stage;
the same with every attempt weighted equally; attempts at the same moment
(step 13's comparison group, one mean speed per attempt).

Panel b: per 0.25 s since placing began, policy-controlled frames only,
including attempts that are about to be taken over.

Unit of speed: each joint's speed divided by that joint's spread (standard
deviation) in the demonstrations, combined over the six right-arm joints as
the length of the vector, per second.

CAPTION
Arm speed before placing takeovers, compared in four ways. (a) Mean percentile
of right-arm joint speed, 0.5-1.0 s before the takeover; bars are 95%
bootstrap intervals, and 0.5 means no difference. Figure 3 uses gripper speed
in the last 0.5 s, so its main value differs. These are intervals only; no
test was run. The top row also leaves out attempts without any takeover. No
single cause explains the gap between the rows. (b) Arm speed under policy
control since placing began, relative to each joint's spread in the demos:
median over attempts (line), 25th to 75th percentile (band), and median
takeover time (dashed). Speed changes quickly during placing, but this does
not prove a cause of the gap. Fewer attempts remain at later times.

Writes results/paper_figure_4.pdf and .png, and prints the caption.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.transforms import blended_transform_factory

from robot_data_quality.figures import check_text

RESULTS = Path(__file__).resolve().parents[1] / "results"
MAX_CAPTION_WORDS = 125
MIN_ATTEMPTS = 10  # time bins with fewer attempts are not shown
X_RANGE = (0.2, 0.8)
SAME_MOMENT = "time_matched"  # step 13's name for its comparison group
ROWS = [  # group in the CSVs, label
    ("1 ordinary, as published", "Same stage, only frames\nfar from a takeover"),
    ("3 all policy frames, without own attempt", "Same stage, all frames"),
    ("4 as 3, every attempt weighted equally", "Same stage, every attempt\ncounted equally"),
    (SAME_MOMENT, "Same moment\n(as in figure 3)"),
]


def read_values() -> tuple[dict[str, dict], pd.DataFrame, float]:
    """({row: mean, low, high, n}, one line per time bin, median takeover time in s)."""
    def table(name: str, order: list[str]) -> dict:
        csv = pd.read_csv(RESULTS / name, keep_default_na=False)
        return dict(zip(csv[order].itertuples(index=False, name=None), csv["value"]))

    order = ["section", "group", "metric"]
    figure, step13 = table("paper_figure_4.csv", order), table("before_takeover.csv", order)
    section13, stats = "added_step7_speed_0.5_1.0s", ("mean", "low", "high", "n")
    values = {row: {k: float(step13[section13, row, k] if row == SAME_MOMENT else figure["C_pools", row, k])
                    for k in stats} for row, _ in ROWS}
    published = [float(step13[section13, "stage_matched", k]) for k in stats]
    if not np.allclose(published, list(values[ROWS[0][0]].values())):
        raise SystemExit("STOP: the published result differs between the two files")
    bins = pd.DataFrame([dict(start=float(g), metric=m, value=float(v)) for (s, g, m), v in figure.items()
                         if s == "A_time_bin"]).pivot(index="start", columns="metric", values="value")
    bins = bins[["attempts", "speed_median", "speed_q1", "speed_q3"]].sort_index()
    if bins.isna().any(axis=None) or not all(np.isfinite(list(v.values())).all() for v in values.values()):
        raise SystemExit("STOP: a value is missing")
    return values, bins, float(figure["B_rule", "", "split_s"])


def draw(values: dict[str, dict], bins: pd.DataFrame, takeover_s: float) -> plt.Figure:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "pdf.fonttype": 42})
    fig = plt.figure(figsize=(7.2, 2.9))
    a, b = fig.add_axes((0.262, 0.265, 0.255, 0.60)), fig.add_axes((0.625, 0.265, 0.36, 0.60))
    for ax in (a, b):
        ax.tick_params(labelsize=7, length=2.5, width=0.6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_linewidth(0.6)

    # a. Four comparisons.
    labels_at = blended_transform_factory(fig.transFigure, a.transData)
    for y, (row, label) in enumerate(ROWS):
        v, strong = values[row], row == SAME_MOMENT
        color = "black" if strong else "0.35"
        a.plot([v["low"], v["high"]], [y, y], color=color, lw=2.2 if strong else 1.3, solid_capstyle="butt", zorder=3)
        a.plot(v["mean"], y, "o", color=color, ms=5.2 if strong else 3.8, mew=0, zorder=4)
        a.text(0.03, y, f"{label} (n = {v['n']:.0f})", transform=labels_at, ha="left", va="center",
               fontweight="bold" if strong else "normal")
    a.axvline(0.5, color="0.55", lw=0.9, ls=(0, (4, 2)), zorder=1)
    a.set(xlim=X_RANGE, ylim=(len(ROWS) - 0.45, -0.55), xticks=[0.3, 0.5, 0.7], yticks=[])
    a.spines["left"].set_visible(False)
    top, below = a.get_xaxis_transform(), dict(ha="center", va="top")
    a.text(0.5, 1.02, "no difference", transform=top, ha="center", va="bottom", fontsize=7, color="0.3")
    a.text(0.35, -0.125, "\N{LEFTWARDS ARROW} slower", transform=top, **below)
    a.text(0.65, -0.125, "faster \N{RIGHTWARDS ARROW}", transform=top, **below)
    a.text(0.5, -0.27, "Mean speed percentile", transform=top, **below)

    # b. Speed since placing began.
    shown = bins[bins["attempts"] >= MIN_ATTEMPTS]
    width = float(np.diff(bins.index).min())
    middle = shown.index.to_numpy() + width / 2
    b.fill_between(middle, shown["speed_q1"], shown["speed_q3"], color="0.82", lw=0, zorder=1)
    b.plot(middle, shown["speed_median"], color="black", lw=1.4, zorder=3)
    b.axvline(takeover_s, color="0.35", lw=0.9, ls=(0, (4, 2)), zorder=2)
    end = shown.index.max() + width
    b.set(xlim=(0, end), ylim=(0, None), xticks=np.arange(0, end + 0.01), ylabel="Arm speed (relative units)")
    top = b.get_xaxis_transform()
    b.text(takeover_s, 1.02, f"median takeover, {takeover_s:.2f} s", transform=top, ha="center", va="bottom",
           fontsize=7, color="0.3")
    b.text(0.5, -0.125, "Time since placing began (s)", transform=b.transAxes, **below)
    b.text(-0.045, -0.27, "attempts", transform=b.transAxes, ha="right", va="top", fontsize=7, color="0.3")
    for i in [*range(0, len(shown), round(1 / width)), len(shown) - 1]:  # every second, and the last bin
        b.text(middle[i], -0.27, f"{shown['attempts'].iloc[i]:.0f}", transform=top, fontsize=7, color="0.3", **below)

    for ax, letter in ((a, "a"), (b, "b")):
        fig.text(0.005 if letter == "a" else 0.545, 0.93, letter, fontsize=9, fontweight="bold", va="center")
    return fig


def caption(values: dict[str, dict], bins: pd.DataFrame) -> str:
    """The caption from the docstring; stops if it is too long or a statement does not hold in the CSVs."""
    text = " ".join(__doc__.split("CAPTION\n")[1].split("\n\n")[0].split())
    means = [values[row]["mean"] for row, _ in ROWS]
    checks = {
        "opposite sides of 0.5": values[ROWS[0][0]]["low"] > 0.5 > values[SAME_MOMENT]["high"],
        "every step lowers the value": all(x > y for x, y in zip(means, means[1:])),
        "fewer attempts at later times": bins["attempts"].is_monotonic_decreasing,
        f"at most {MAX_CAPTION_WORDS} words, not {len(text.split())}": len(text.split()) <= MAX_CAPTION_WORDS,
    }
    wrong = [k for k, ok in checks.items() if not ok]
    if wrong:
        raise SystemExit(f"STOP: caption statements that do not hold: {wrong}")
    return text


def main() -> None:
    values, bins, takeover_s = read_values()
    for row, label in ROWS:
        print("   {:48s} {mean:.3f} [{low:.3f}, {high:.3f}]  n = {n:.0f}".format(label.replace("\n", " "), **values[row]))
    print(f"   {int((bins['attempts'] < MIN_ATTEMPTS).sum())} of {len(bins)} time bins hidden (fewer than {MIN_ATTEMPTS} attempts)")
    text = caption(values, bins)
    fig = draw(values, bins, takeover_s)
    check_text(fig)
    fig.savefig(RESULTS / "paper_figure_4.pdf", metadata={"CreationDate": None})
    fig.savefig(RESULTS / "paper_figure_4.png", dpi=300, facecolor="white")
    print(f"\nCaption ({len(text.split())} words):\n{text}\n\nwrote {RESULTS / 'paper_figure_4.pdf'} and .png")


if __name__ == "__main__":
    main()
