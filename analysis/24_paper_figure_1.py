"""Paper figure 1: people take over most in the part of the task where the
fewest demonstrations are nearby.

Reads only results/coverage_same_moment.csv (analysis/23, check f). No new
analysis and no new test: every plotted value, every count and every number
in the caption comes from this file. The script stops if a value is missing,
if a statement in the caption does not hold, or if text overlaps, is cut or
is too small.

Six parts of the task in task order, from the grippers alone (step 12), with
placing split one second after it began. Policy-controlled frames only.
Panel a: takeovers per minute of policy control, 95% bootstrap interval over
rollouts. Panels b and c: one mean per attempt, then the median and quartiles
over attempts. The two kinds of bars are drawn differently on purpose.
Panel c stays in the figure because the difference from carrying is small,
and readers should see that. Distances are in standardised units: each of the
14 joint and gripper positions divided by its spread in the demonstrations.

"Demos" in the panel names means demonstrations.

Not checked by the script: that the split was chosen after seeing that
coverage thins during placing. That is recorded in analysis/23.

CAPTION
Takeovers and demonstration coverage in each part of the task. (a) Takeovers
per minute of policy control; bars are 95% bootstrap intervals. (b)
Demonstrations nearby, out of {demos:.0f}: within {radius:.2f} in standardised
joint and gripper positions (log scale). (c) Distance to the nearest
demonstration. In b and c, dots are medians over attempts and bars run from
the 25th to the 75th percentile. Placing was split at one second after seeing
that coverage thins during placing. Without the split, placing has {rate:.1f}
takeovers per minute and {support:.1f} demonstrations nearby, still the most
and the fewest, but not the largest distance. This is a pattern over a few
parts of the task, not proof that thin coverage causes takeovers.

Writes results/paper_figure_1.pdf and .png, and prints the caption.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import NullLocator
from matplotlib.transforms import blended_transform_factory

from robot_data_quality.figures import (GREY, LEFT_ARROW, NOTE, RESULTS, RIGHT_ARROW, STRONG, WIDE, below,
                                        check_numbers, check_rows, clean_axes, dot_and_interval, panel_name, save,
                                        use_style)

MAX_CAPTION_WORDS = 120
LATE_PLACING, WHOLE = "placing, after 1.0 s", "placing, whole"
ROWS = [  # group in the CSV, label
    ("before_pick", "Reaching for the part"),
    ("left_holding", "Carrying it (left gripper)"),
    ("both_holding", "Handing over (both grippers)"),
    ("placing, first 1.0 s", "Placing, first second"),
    (LATE_PLACING, "Placing, after the first second"),
    ("after_release", "After the release"),
]
PANELS = {  # measure: (middle, low, high) in the CSV
    "rate": ("rate", "rate_low", "rate_high"),
    "support": ("support_median", "support_q1", "support_q3"),
    "distance": ("distance_median", "distance_q1", "distance_q3"),
}


def read_values() -> tuple[pd.DataFrame, float, float]:
    """(one line per part of the task, number of demos, radius that counts as nearby)."""
    csv = pd.read_csv(RESULTS / "coverage_same_moment.csv", keep_default_na=False)
    parts = csv[csv["section"] == "f_phase_policy"].pivot(index="group", columns="metric", values="value").astype(float)
    parts = parts.loc[[row for row, _ in ROWS] + [WHOLE], ["takeovers", *(c for p in PANELS.values() for c in p)]]
    demos = csv[(csv["section"] == "f_phase_demos") & (csv["metric"] == "episodes")]["value"].astype(float)
    radius = csv[(csv["section"] == "setup") & (csv["metric"] == "radius")]["value"].astype(float)
    if not np.isfinite(parts.to_numpy()).all() or demos.nunique() != 1 or len(radius) != 1:
        raise SystemExit("STOP: a value is missing or not unique")
    return parts, demos.iloc[0], radius.iloc[0]


def draw(parts: pd.DataFrame, demos: float) -> plt.Figure:
    use_style()
    fig, axes = plt.subplots(1, 3, figsize=(WIDE, 3.4), sharey=True)
    fig.subplots_adjust(left=0.335, right=0.985, top=0.915, bottom=0.295, wspace=0.19)
    for ax, (measure, columns) in zip(axes, PANELS.items()):
        clean_axes(ax)
        for y, (row, _) in enumerate(ROWS):
            middle, low, high = parts.loc[row, list(columns)]
            strong = row == LATE_PLACING
            if measure == "rate":  # 95% interval: thin and dark; a small dot, so that it does not hide a short interval
                dot_and_interval(ax, y, middle, low, high, strong, dot=2.2, line=1.0)
            else:  # quartiles: wide and light
                ax.plot([low, high], [y, y], color="0.68" if strong else "0.85", lw=8, solid_capstyle="butt", zorder=2)
                ax.plot(middle, y, "o", color=STRONG if strong else GREY, ms=5.2 if strong else 3.8, mew=0, zorder=4)
        ax.set(ylim=(len(ROWS) - 0.45, -0.55), yticks=[])
    a, b, c = axes
    a.set(xlim=(0, 32), xticks=[0, 10, 20, 30])
    b.set_xscale("log")
    b.set(xlim=(0.85, 45))
    b.set_xticks([1, 3, 10, 30], ["1", "3", "10", "30"])
    b.xaxis.set_minor_locator(NullLocator())
    c.set(xlim=(0.24, 0.44), xticks=[0.25, 0.30, 0.35, 0.40])

    names = ("Takeovers per minute", "Demos nearby", "Distance to demos")
    details = ("while the policy\nis in control", f"out of {demos:.0f} demos\n(log scale)",
               "to the nearest demo\n(standardised units)")
    notes = ("bars: 95% interval", "bars: middle half\nof attempts", "bars: middle half\nof attempts")
    directions = (None, ("fewer", "more"), ("nearer", "further"))
    for ax, letter, name, detail, note, direction in zip(axes, "abc", names, details, notes, directions):
        panel_name(ax, letter, name, points=7)
        if direction:
            below(ax, 0.22, f"{LEFT_ARROW} {direction[0]}", points=23)
            below(ax, 0.78, f"{direction[1]} {RIGHT_ARROW}", points=23)
        below(ax, 0.5, detail, points=36)
        below(ax, 0.5, note, points=58, color=NOTE)
    rows_at = blended_transform_factory(fig.transFigure, a.transData)
    a.annotate("takeovers", (0.312, 1), xycoords=blended_transform_factory(fig.transFigure, a.transAxes), xytext=(0, 7),
               textcoords="offset points", ha="right", va="baseline", color=NOTE)
    for y, (row, label) in enumerate(ROWS):
        weight = "bold" if row == LATE_PLACING else "normal"
        a.text(0.005, y, label, transform=rows_at, ha="left", va="center", fontweight=weight)
        a.text(0.312, y, f"{parts.loc[row, 'takeovers']:.0f}", transform=rows_at, ha="right", va="center", fontweight=weight)

    order = [row for row, _ in ROWS]
    for ax, columns in zip(axes, PANELS.values()):
        check_rows(ax, parts.loc[order, list(columns)].to_numpy())
    check_numbers(fig, [f"{n:.0f}" for n in parts.loc[order, "takeovers"]] + [f"out of {demos:.0f} demos"])
    return fig


def caption(parts: pd.DataFrame, demos: float, radius: float) -> str:
    """The caption from the docstring with its numbers from the CSV; stops if a statement does not hold."""
    whole = parts.loc[WHOLE]
    text = " ".join(__doc__.split("CAPTION\n")[1].split("\n\n")[0].split()).format(
        demos=demos, radius=radius, rate=whole["rate"], support=whole["support_median"])
    split = parts.drop(index=WHOLE)
    unsplit = parts.drop(index=[LATE_PLACING, "placing, first 1.0 s"])
    checks = {
        "after the first second: most takeovers per minute": split["rate"].idxmax() == LATE_PLACING,
        "after the first second: fewest demonstrations nearby": split["support_median"].idxmin() == LATE_PLACING,
        "after the first second: largest distance": split["distance_median"].idxmax() == LATE_PLACING,
        "whole placing: most takeovers per minute": unsplit["rate"].idxmax() == WHOLE,
        "whole placing: fewest demonstrations nearby": unsplit["support_median"].idxmin() == WHOLE,
        "whole placing: not the largest distance": unsplit["distance_median"].idxmax() != WHOLE,
        f"at most {MAX_CAPTION_WORDS} words, not {len(text.split())}": len(text.split()) <= MAX_CAPTION_WORDS,
    }
    wrong = [k for k, ok in checks.items() if not ok]
    if wrong:
        raise SystemExit(f"STOP: caption statements that do not hold: {wrong}")
    return text


def main() -> None:
    parts, demos, radius = read_values()
    for row, label in [*ROWS, (WHOLE, "Placing, whole (caption only)")]:
        v = parts.loc[row]
        print(f"   {label:32s} {v['takeovers']:3.0f} takeovers  " + "  ".join(
            "{} {:.3f} [{:.3f}, {:.3f}]".format(m, *v[list(c)]) for m, c in PANELS.items()))
    text = caption(parts, demos, radius)
    fig = draw(parts, demos)
    save(fig, "paper_figure_1")
    print(f"\nCaption ({len(text.split())} words):\n{text}\n\nwrote {RESULTS / 'paper_figure_1.pdf'} and .png")


if __name__ == "__main__":
    main()
