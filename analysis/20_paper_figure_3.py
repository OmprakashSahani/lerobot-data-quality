"""Paper figure 3: movement just before a placing takeover, against other
attempts at the same moment, under the main and eight other comparisons.

Reads only results/before_takeover.csv (step 13) and
results/rss_before_takeover.csv (step 17, the comparison rule at the
takeover moment only). No new analysis and no new test: every plotted and
printed value comes from these files. The script stops if a value is
missing, if n differs between the three measures of a row, if the main
result differs between the two files, or if a statement in the caption does
not hold.

Only the main result was tested (step 13, tests 12-14); all other rows are
95% bootstrap intervals only.

Row labels: "still running at the takeover" means still in the placing phase
and under policy control at the takeover moment; the main result also needs
both 0.5 s later. "The same round of 40" is one filling of the tray, 40
attempts in a row.

CAPTION
Robot movement just before placing takeovers, ranked among other attempts at
the same moment. Dots are mean percentiles over 0.5 s windows, bars are 95%
bootstrap intervals, and 0.5 means no difference; n is the number of
takeovers. Only the main result was tested; other rows show intervals only.
The robot was slower (a) and further (horizontally) from its slot (b). Speed
stays below 0.5 in every row; the distance effect is unclear in windows
ending 0.76 s or more before the takeover. Height (c) showed no clear
difference in the main comparison, and its direction changed between
comparisons. Speed and distance are not independent: slower robots tend to be
further away at the same moment.

Writes results/paper_figure_3.pdf and .png, and prints the caption.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.transforms import blended_transform_factory

from robot_data_quality.figures import (DASHES, LEFT_ARROW, REFERENCE, RESULTS, RIGHT_ARROW, WIDE, above, below,
                                        check_numbers, check_rows, clean_axes, dot_and_interval, panel_name, save,
                                        use_style)

FPS = 50  # recording rate of the rollouts; turns the CSV's frame counts into seconds
X_RANGE = (0.1, 0.9)
MEASURES = {  # CSV name: (panel name, below 0.5, above 0.5), as in the CSV's "direction" rows
    "speed": ("Speed", "slower", "faster"),
    "horizontal_distance": ("Distance to slot", "nearer", "further"),
    "height": ("Height above slot", "lower", "higher"),
}
AT_MOMENT = "4 both at t only"  # step 17's name for the row "still running at the takeover"
GROUPS = [  # heading, [(section in before_takeover.csv or AT_MOMENT, label)]
    ("Declared in advance", [
        ("main", "Main result"),
        ("no_earlier", "vs attempts without an earlier takeover"),
        ("column_within_3", "vs attempts placing within 3 tray columns")]),
    ("Added later: other comparisons", [
        (AT_MOMENT, "vs all attempts still running at the takeover"),
        ("added_same_round", "vs attempts in the same round of 40")]),
    ("Added later: earlier windows", [
        (f"added_lead_{frames}_frames", f"Window ends {frames / FPS:.2f} s before takeover")
        for frames in (13, 25, 38, 50)]),
]


def read_values() -> dict[str, dict]:
    """{row: {"n": n, measure: (mean, low, high)}} for every row of the figure."""
    step13 = pd.read_csv(RESULTS / "before_takeover.csv").set_index(["section", "metric", "group"])["value"]
    step17 = pd.read_csv(RESULTS / "rss_before_takeover.csv")
    step17 = step17[step17["section"] == "A_step13_rule"].set_index(["group", "metric"])["value"]

    def from_step17(name: str) -> dict:
        out = {m: tuple(float(step17[name, f"{m}_{k}"]) for k in ("mean", "low", "high")) for m in MEASURES}
        return out | {"n": int(float(step17[name, "n"]))}

    values = {}
    for _, group in GROUPS:
        for key, _ in group:
            if key == AT_MOMENT:
                values[key] = from_step17(key)
                continue
            n = {int(float(step13[key, "n", m])) for m in MEASURES}
            if len(n) != 1:
                raise SystemExit(f"STOP: n differs between the measures of {key}: {n}")
            values[key] = {m: tuple(float(step13[key, k, m]) for k in ("mean", "low", "high")) for m in MEASURES}
            values[key]["n"] = n.pop()
    if not all(np.isfinite(v[m]).all() for v in values.values() for m in MEASURES):
        raise SystemExit("STOP: a value is missing")
    published = from_step17("1 as published")
    if not all(np.allclose(published[m], values["main"][m]) for m in MEASURES):
        raise SystemExit("STOP: the main result differs between the two files")
    return values


def draw(values: dict[str, dict]) -> plt.Figure:
    use_style()
    fig, axes = plt.subplots(1, 3, figsize=(WIDE, 4.0), sharey=True)
    fig.subplots_adjust(left=0.372, right=0.985, top=0.885, bottom=0.155, wspace=0.12)
    y, labels, dividers = 0.0, [], []
    for g, (heading, group) in enumerate(GROUPS):
        if g:
            dividers.append(y - 0.05)
            y += 0.85
        labels.append((y, heading, "heading"))
        for key, text in group:
            y += 1
            strong = key == "main"
            labels.append((y, f"{text} (n = {values[key]['n']})", "strong" if strong else "row"))
            for ax, m in zip(axes, MEASURES):
                dot_and_interval(ax, y, *values[key][m], strong)
        y += 0.9
    for ax, letter, (name, lower, higher) in zip(axes, "abc", MEASURES.values()):
        clean_axes(ax)
        ax.set(xlim=X_RANGE, ylim=(y - 0.2, -0.6), xticks=[0.3, 0.5, 0.7], yticks=[])
        ax.axvline(0.5, color=REFERENCE, lw=0.9, ls=DASHES, zorder=1)
        for d in dividers:
            ax.axhline(d, color="0.8", lw=0.6, zorder=0)
        panel_name(ax, letter, name, points=17)
        above(ax, 0.5, "no difference")
        below(ax, 0.25, f"{LEFT_ARROW} {lower}", points=23)
        below(ax, 0.75, f"{higher} {RIGHT_ARROW}", points=23)
    rows_at = blended_transform_factory(fig.transFigure, axes[0].transData)
    for y_label, text, kind in labels:
        axes[0].text(0.005 if kind == "heading" else 0.018, y_label, text, transform=rows_at, ha="left", va="center",
                     fontweight="normal" if kind == "row" else "bold")
    below(axes[1], 0.5, "Mean percentile among other attempts at the same moment", points=38)

    order = [key for _, group in GROUPS for key, _ in group]
    for ax, m in zip(axes, MEASURES):
        check_rows(ax, [values[key][m] for key in order])
    check_numbers(fig, [f"n = {values[key]['n']}" for key in order])
    return fig


def caption(values: dict[str, dict]) -> str:
    """The caption from the docstring; stops if one of its statements does not hold in the CSVs."""
    text = " ".join(__doc__.split("CAPTION\n")[1].split("\n\n")[0].split())
    main, leads = values["main"], [key for key, _ in GROUPS[2][1]]
    includes = lambda v: v[1] <= 0.5 <= v[2]
    first_unclear = next(k for k in leads if includes(values[k]["horizontal_distance"]))
    later = leads[leads.index(first_unclear):]
    seconds = int(first_unclear.split("_")[2]) / FPS
    letter = dict(zip(MEASURES, "abc"))  # as drawn
    checks = {
        "letters match the panels": all(words in text for words in (
            f"slower ({letter['speed']})", f"from its slot ({letter['horizontal_distance']})", f"Height ({letter['height']})")),
        "speed below 0.5 in every row": all(v["speed"][2] < 0.5 for v in values.values()),
        "distance above 0.5 in every other row": all(v["horizontal_distance"][1] > 0.5
                                                     for k, v in values.items() if k not in later),
        "caption gives the first unclear window": f"windows ending {seconds:.2f} s or more" in text,
        "distance unclear from there on": all(includes(values[k]["horizontal_distance"]) for k in later),
        "height unclear in the main row": includes(main["height"]),
        "height changes direction": (any(v["height"][1] > 0.5 for v in values.values())
                                     and any(v["height"][2] < 0.5 for v in values.values())),
    }
    wrong = [k for k, ok in checks.items() if not ok]
    if wrong:
        raise SystemExit(f"STOP: caption statements that do not hold: {wrong}")
    return text


def main() -> None:
    values = read_values()
    for heading, group in GROUPS:
        print(heading)
        for key, text in group:
            v = values[key]
            print(f"   {text:46s} n = {v['n']}  " + "  ".join("{} {:.3f} [{:.3f}, {:.3f}]".format(m, *v[m]) for m in MEASURES))
    text = caption(values)
    fig = draw(values)
    save(fig, "paper_figure_3")
    print(f"\nCaption ({len(text.split())} words):\n{text}\n\nwrote {RESULTS / 'paper_figure_3.pdf'} and .png")


if __name__ == "__main__":
    main()
