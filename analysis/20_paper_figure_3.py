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
The robot was slower and further (horizontally) from its slot. Speed stays
below 0.5 in every row; the distance effect is unclear in windows ending
0.76 s or more before the takeover. Height showed no clear difference in the
main comparison, and its direction changed between comparisons. Speed and
distance are not independent: slower robots tend to be further away at the
same moment.

Writes results/paper_figure_3.pdf and .png, and prints the caption.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.transforms import blended_transform_factory

RESULTS = Path(__file__).resolve().parents[1] / "results"
FPS = 50  # recording rate of the rollouts; turns the CSV's frame counts into seconds
X_RANGE = (0.1, 0.9)
MIN_FONT = 7  # pt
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
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.7), sharey=True)
    fig.subplots_adjust(left=0.425, right=0.985, top=0.885, bottom=0.165, wspace=0.12)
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
                mean, low, high = values[key][m]
                color = "black" if strong else "0.35"
                ax.plot([low, high], [y, y], color=color, lw=2.2 if strong else 1.3, solid_capstyle="butt", zorder=3)
                ax.plot(mean, y, "o", color=color, ms=5.2 if strong else 3.6, mew=0, zorder=4)
        y += 0.9
    for ax, (name, below, above) in zip(axes, MEASURES.values()):
        ax.set(xlim=X_RANGE, ylim=(y - 0.2, -0.6), xticks=[0.3, 0.5, 0.7], yticks=[])
        ax.axvline(0.5, color="0.55", lw=0.9, ls=(0, (4, 2)), zorder=1)
        for d in dividers:
            ax.axhline(d, color="0.8", lw=0.6, zorder=0)
        ax.set_title(name, fontsize=8, fontweight="bold", pad=13)
        up = ax.get_xaxis_transform()
        ax.text(0.5, 1.015, "no difference", transform=up, ha="center", va="bottom", fontsize=7, color="0.3")
        ax.text(0.3, -0.085, f"\N{LEFTWARDS ARROW} {below}", transform=up, ha="center", va="top")
        ax.text(0.7, -0.085, f"{above} \N{RIGHTWARDS ARROW}", transform=up, ha="center", va="top")
        ax.tick_params(axis="x", labelsize=7, length=2.5, width=0.6)
        ax.spines[["top", "left", "right"]].set_visible(False)
        ax.spines["bottom"].set_linewidth(0.6)
    rows_at = blended_transform_factory(fig.transFigure, axes[0].transData)
    for y_label, text, kind in labels:
        axes[0].text(0.005 if kind == "heading" else 0.018, y_label, text, transform=rows_at, ha="left", va="center",
                     fontweight="normal" if kind == "row" else "bold")
    middle = (axes[0].get_position().x0 + axes[2].get_position().x1) / 2
    fig.text(middle, 0.02, "Mean percentile among other attempts at the same moment", ha="center", va="bottom")
    return fig


def check_text(fig: plt.Figure) -> None:
    """Stops if any text is too small, cut off, or overlaps other text or a neighbouring panel."""
    renderer = fig.canvas.get_renderer()
    fig.canvas.draw()
    texts = [t for t in fig.findobj(plt.Text) if t.get_visible() and t.get_text().strip()]
    boxes = [(t, t.get_window_extent(renderer)) for t in texts]
    problems = [f"below {MIN_FONT} pt: {t.get_text()!r}" for t in texts if t.get_fontsize() < MIN_FONT]
    problems += [f"cut off: {t.get_text()!r}" for t, b in boxes
                 if b.x0 < 0 or b.y0 < 0 or b.x1 > fig.bbox.x1 or b.y1 > fig.bbox.y1]
    problems += [f"overlap: {t.get_text()!r} and {u.get_text()!r}" for i, (t, b) in enumerate(boxes)
                 for u, c in boxes[i + 1:] if b.overlaps(c)]
    problems += [f"text inside a panel: {t.get_text()!r}" for t, b in boxes for ax in fig.axes if b.overlaps(ax.bbox)]
    if problems:
        raise SystemExit("STOP: " + "; ".join(problems))


def caption(values: dict[str, dict]) -> str:
    """The caption from the docstring; stops if one of its statements does not hold in the CSVs."""
    text = " ".join(__doc__.split("CAPTION\n")[1].split("\n\n")[0].split())
    main, leads = values["main"], [key for key, _ in GROUPS[2][1]]
    includes = lambda v: v[1] <= 0.5 <= v[2]
    first_unclear = next(k for k in leads if includes(values[k]["horizontal_distance"]))
    later = leads[leads.index(first_unclear):]
    seconds = int(first_unclear.split("_")[2]) / FPS
    checks = {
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
    check_text(fig)
    fig.savefig(RESULTS / "paper_figure_3.pdf", metadata={"CreationDate": None})
    fig.savefig(RESULTS / "paper_figure_3.png", dpi=300, facecolor="white")
    print(f"\nCaption ({len(text.split())} words):\n{text}\n\nwrote {RESULTS / 'paper_figure_3.pdf'} and .png")


if __name__ == "__main__":
    main()
