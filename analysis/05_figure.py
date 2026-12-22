"""The summary figure, read only from CSVs written by analysis/04 and 14.

Left: takeovers per policy minute by gripper phase (analysis/14). Right:
matched coverage percentiles for the robustness variants (analysis/04) and
variant D, matched on gripper phase and time since the phase began
(analysis/14, intervals only, no test). Saves
results/takeovers_vs_coverage.png and prints the robustness table as
markdown for the README.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"

# Reference palette (dataviz skill): categorical slot 2 for the takeover phase, text and grid inks.
PRE_TAKEOVER = "#f47230"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e5e5e5"
# Right panel: neutral inks + marker shape, so orange keeps one meaning per figure.
MEASURE_STYLE = {"distance": (TEXT, "o"), "support": ("#8c8c8c", "s")}
VARIANT_LABEL = {
    "baseline": "Baseline",
    "A": "A. stage from 10 demos",
    "B": "B. near-demo frames only",
    "C": "C. + clean rollouts",
    "D": "D. phase + time matched",
}
PHASE_LABEL = {
    "before_pick": "Before pick",
    "left_holding": "Left holds part",
    "both_holding": "Both hold (handover)",
    "right_alone": "Right holds alone",
    "after_release": "After release",
}


def style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(TEXT_2)
        ax.spines[side].set_linewidth(0.6)
    ax.tick_params(colors=TEXT_2, labelcolor=TEXT, labelsize=7, width=0.6)
    ax.set_axisbelow(True)


def phase_panel(ax, check: pd.DataFrame) -> None:
    rates = check[check["section"] == "phase_rate_ci"].set_index("group").loc[list(PHASE_LABEL)]
    time = check[check["section"] == "phase_time"].set_index("group")["value"]
    y = range(len(rates))
    for i, (phase, row) in enumerate(rates.iterrows()):
        color = PRE_TAKEOVER if phase == "right_alone" else TEXT
        ax.hlines(i, row["ci_low"], row["ci_high"], color=color, lw=1.5)
        ax.plot(row["value"], i, "o", ms=4.5, color=color, mec="white", mew=0.8)
        ax.text(row["ci_high"] + 0.6, i, f"{int(row['n'])} takeovers, {time[phase]:.0%} of policy time",
                ha="left", va="center", fontsize=6.3, color=TEXT_2)
    ax.set_yticks(list(y), [PHASE_LABEL[p] for p in rates.index], fontsize=7)
    ax.set_ylim(len(rates) - 0.5, -0.6)
    ax.set_xlim(0, 32)
    ax.set_xlabel("Takeovers per minute of policy driving (95% CI over rollouts)", fontsize=7, color=TEXT)
    ax.xaxis.grid(True, color=GRID, lw=0.6)
    ax.set_title("Takeovers cluster after the handover", fontsize=8.5, color=TEXT, loc="left")


def forest_panel(ax, robustness: pd.DataFrame) -> None:
    variants = list(VARIANT_LABEL)  # robustness must hold a row per variant and measure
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
    ax.set_xlabel("Mean matched percentile (95% bootstrap CI)", fontsize=7, color=TEXT)
    ax.xaxis.grid(True, color=GRID, lw=0.6)
    ax.set_title("Coverage at the same task point", fontsize=8.5,
                 color=TEXT, loc="left")
    ax.legend(fontsize=6.5, frameon=False, loc="upper right", labelcolor=TEXT,
              borderaxespad=0.2)


def markdown_table(robustness: pd.DataFrame) -> str:
    lines = [
        "| Variant | Measure | Rollouts | Mean percentile | 95% CI | Median | Wilcoxon p |",
        "|---|---|---:|---:|---|---:|---:|",
    ]
    for row in robustness.itertuples():
        median = "—" if pd.isna(row.median_pct) else f"{row.median_pct:.3f}"
        p = "— (intervals only, no test)" if pd.isna(row.wilcoxon_p) else f"{row.wilcoxon_p:.2g}"
        lines.append(
            f"| {row.variation} | {row.measure} | {row.rollouts} | {row.mean_pct:.3f} "
            f"| [{row.ci_low:.3f}, {row.ci_high:.3f}] | {median} | {p} |"
        )
    return "\n".join(lines)


def main() -> None:
    check = pd.read_csv(RESULTS / "stage_check.csv")
    robustness = pd.read_csv(RESULTS / "robustness.csv")
    d = check[check["section"] == "b_percentile"]
    robustness = pd.concat([robustness, pd.DataFrame({
        "variant": "D", "variation": VARIANT_LABEL["D"], "measure": d["metric"], "rollouts": d["n"].astype(int),
        "mean_pct": d["value"], "ci_low": d["ci_low"], "ci_high": d["ci_high"]})], ignore_index=True)

    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(7.6, 3.3), gridspec_kw={"width_ratios": [1.1, 1]}
    )
    for ax in (left, right):
        style(ax)
    phase_panel(left, check)
    forest_panel(right, robustness)
    fig.tight_layout(w_pad=2.0)
    out = RESULTS / "takeovers_vs_coverage.png"
    fig.savefig(out, dpi=200, facecolor="white")
    print(f"wrote {out} ({out.stat().st_size / 1024:.0f} KB)\n")
    print(markdown_table(robustness))


if __name__ == "__main__":
    main()
