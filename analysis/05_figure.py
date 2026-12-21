"""The summary figure, read only from the CSVs that analysis/03 and 04 write.

Saves results/takeovers_vs_coverage.png and prints the robustness table as
markdown for the README.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"

# Reference palette (dataviz skill): categorical slots 1-2, text and grid inks.
ORDINARY = "#257de0"
PRE_TAKEOVER = "#f47230"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e5e5e5"
BAND = "#f2f2f2"
# Right panel: neutral inks + marker shape, so blue/orange keep one meaning per figure.
MEASURE_STYLE = {"distance": (TEXT, "o"), "support": ("#8c8c8c", "s")}
VARIANT_LABEL = {
    "baseline": "Baseline",
    "A": "A. stage from 10 demos",
    "B": "B. near-demo frames only",
    "C": "C. + clean rollouts",
}


def style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(TEXT_2)
        ax.spines[side].set_linewidth(0.6)
    ax.tick_params(colors=TEXT_2, labelcolor=TEXT, labelsize=7, width=0.6)
    ax.set_axisbelow(True)


def stage_panel(ax, shares: pd.DataFrame) -> None:
    centre = (shares["stage_start_pct"] + shares["stage_end_pct"]) / 2
    width = 2.1  # each bin is 5 wide: two bars plus a small gap
    ax.axvspan(50, 75, color=BAND, zorder=0, lw=0)
    ax.bar(centre - 1.15, shares["ordinary"] * 100, width, color=ORDINARY,
           label="Ordinary policy driving")
    ax.bar(centre + 1.15, shares["pre_takeover"] * 100, width, color=PRE_TAKEOVER,
           label="Last 1 s before a takeover")

    band = shares["stage_start_pct"].between(50, 70)  # bins 50-55 ... 70-75
    pre_in, ord_in = shares.loc[band, ["pre_takeover", "ordinary"]].sum() * 100
    ax.text(2, ax.get_ylim()[1] * 0.74,  # empty area under the legend, left of the band
            f"50-75% of task (shaded):\n{pre_in:.1f}% of pre-takeover\nvs {ord_in:.1f}% of ordinary frames",
            ha="left", va="top", fontsize=6.5, color=TEXT)

    ax.set_xlim(0, 100)
    ax.set_xticks(range(0, 101, 25), [f"{x}%" for x in range(0, 101, 25)])
    ax.set_xlabel("Task progress (nearest demo frame)", fontsize=7, color=TEXT)
    ax.set_ylabel("Share of frames (%)", fontsize=7, color=TEXT)
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax.set_title("Takeovers cluster at one stage of the task", fontsize=8.5,
                 color=TEXT, loc="left")
    ax.legend(fontsize=6.5, frameon=False, loc="upper left", labelcolor=TEXT)


def forest_panel(ax, robustness: pd.DataFrame) -> None:
    variants = list(VARIANT_LABEL)
    offset = {"distance": -0.16, "support": 0.16}
    for measure, rows in robustness.groupby("measure"):
        rows = rows.set_index("variant").loc[variants]
        y = [variants.index(v) + offset[measure] for v in rows.index]
        color, marker = MEASURE_STYLE[measure]
        ax.hlines(y, rows["ci_low"], rows["ci_high"], color=color, lw=1.5)
        ax.plot(rows["mean_pct"], y, marker, ms=4.5, color=color,
                mec="white", mew=0.8, label=f"Demo {measure}")
    ax.axvline(0.5, color=TEXT_2, lw=0.8, ls="--", zorder=0)
    ax.text(0.503, len(variants) - 0.5, "0.5 = no different", ha="left", va="center",
            fontsize=6.5, color=TEXT_2)
    for i, v in enumerate(variants):  # direct labels above each pair of intervals
        ax.text(0.383, i - 0.42, VARIANT_LABEL[v], ha="left", va="center",
                fontsize=6.5, color=TEXT)

    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_ylim(len(variants) - 0.3, -0.95)
    ax.set_xlim(0.38, 0.62)
    ax.set_xlabel("Mean stage-matched percentile (95% bootstrap CI)", fontsize=7, color=TEXT)
    ax.xaxis.grid(True, color=GRID, lw=0.6)
    ax.set_title("Within a stage, coverage makes little difference", fontsize=8.5,
                 color=TEXT, loc="left")
    ax.legend(fontsize=6.5, frameon=False, loc="upper right", labelcolor=TEXT,
              borderaxespad=0.2)


def markdown_table(robustness: pd.DataFrame) -> str:
    lines = [
        "| Variant | Measure | Rollouts | Mean percentile | 95% CI | Median | Wilcoxon p |",
        "|---|---|---:|---:|---|---:|---:|",
    ]
    for row in robustness.itertuples():
        lines.append(
            f"| {row.variation} | {row.measure} | {row.rollouts} | {row.mean_pct:.3f} "
            f"| [{row.ci_low:.3f}, {row.ci_high:.3f}] | {row.median_pct:.3f} "
            f"| {row.wilcoxon_p:.2g} |"
        )
    return "\n".join(lines)


def main() -> None:
    shares = pd.read_csv(RESULTS / "stage_shares.csv")
    robustness = pd.read_csv(RESULTS / "robustness.csv")

    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(7.2, 3), gridspec_kw={"width_ratios": [1, 1]}
    )
    for ax in (left, right):
        style(ax)
    stage_panel(left, shares)
    forest_panel(right, robustness)
    fig.tight_layout(w_pad=2.0)
    out = RESULTS / "takeovers_vs_coverage.png"
    fig.savefig(out, dpi=200, facecolor="white")
    print(f"wrote {out} ({out.stat().st_size / 1024:.0f} KB)\n")
    print(markdown_table(robustness))


if __name__ == "__main__":
    main()
