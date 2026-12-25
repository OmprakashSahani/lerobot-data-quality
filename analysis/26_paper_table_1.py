"""Paper table 1: the eight training sets behind the blog's success rates.

Reads only results/datasets.csv (step 10) and the blog rows in
src/robot_data_quality/datasets.py. No new analysis: every number in the
table, caption and notes comes from these two sources. The script stops if a
value is missing, if the CSV and the blog rows disagree, or if a statement
in the caption or notes does not hold.

Names in the table, the blog row each one stands for, and its dataset
(DreamMachines/actuator_unboxing_... on the Hugging Face Hub):

1 h HQ + takeovers | 1h HQ + interventions | 1h_HQ_dagger_intv
21 h               | 21h                   | 20h_345_v2
10 h mixed         | 10h mixed             | 10h_diverse
4 h five scenes    | 4h five scenes        | 4h_diverse
10 h VR            | 10h VR                | 10h_vr
4 h one scene      | 4h lightbox           | 4h_lightbox
10 h leader arms   | 10h Gello             | 10h_leaderarms
1 h HQ             | 1h HQ                 | 1h_HQ

Marks: a dagger where the CSV calls the coverage circular; a double dagger
where a handover was found in fewer than 95% of the sampled episodes.
Rounding is half up.

Writes results/paper_table_1.tex (needs \\usepackage{booktabs}; made for a
3.5 inch column at 8 pt).
"""

import re
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import pandas as pd

from robot_data_quality.datasets import BLOG_ROWS, HQ_INTERVENTIONS_VARIED

RESULTS = Path(__file__).resolve().parents[1] / "results"
PREFIX = "DreamMachines/actuator_unboxing_"
TAKEOVERS, HQ = "1h HQ + interventions", "1h HQ"
MIN_FOUND = Decimal("0.95")
MAX_CAPTION_WORDS = 90

CAPTION = (
    "Training sets behind Dream Machines' published success rates (HQ: high quality). Success rates are their numbers; "
    "intervals (95\\% Wilson), coverage and handover times are ours. Coverage is the share of the 1~h HQ policy's states "
    "that lie close to a state in that training set. The 1~h HQ + takeovers rate is for the standard box position "
    "({varied}\\% with varied positions). The sets are partly nested and differ in several ways at once, so this table "
    "cannot show what predicts success.")
NOTES = (
    "$^\\dagger$ Circular: these states come from the policy trained on 1~h HQ, so high coverage is expected.",
    "$^\\ddagger$ A handover was found in only {found}\\% of these episodes; many are short takeover segments.",
    "Coverage and handover time use about {sample}~h of data sampled from each set. Coverage here uses the {joints} arm "
    "joints and a radius of {radius}, so it is not the measure of figure~1.")


def stop_unless(ok: bool, message: str) -> None:
    if not ok:
        raise SystemExit(f"STOP: {message}")


def rounded(value: Decimal, digits: int) -> str:
    return str(value.quantize(Decimal(1).scaleb(-digits), ROUND_HALF_UP))


def percent(value: Decimal, digits: int = 0) -> str:
    return rounded(100 * value, digits)


def plain_names() -> dict[str, tuple[str, str]]:
    """Blog row -> (name in the table, dataset), from the list in the docstring."""
    rows = [[cell.strip() for cell in line.split("|")] for line in __doc__.splitlines() if line.count("|") == 2]
    return {label: (name, PREFIX + dataset) for name, label, dataset in rows}


def read_rows() -> tuple[list[dict], str, Decimal]:
    """One dict per training set, highest success first, and the coverage joints and radius."""
    table = pd.read_csv(RESULTS / "datasets.csv", dtype=str, keep_default_na=False)
    table = table.set_index(["section", "metric", "group"]).sort_index()

    def cell(section: str, metric: str, group: str, column: str = "value") -> str:
        stop_unless((section, metric, group) in table.index and table.loc[(section, metric, group), column] != "",
                    f"{metric} of {group} is missing in datasets.csv")
        return table.loc[(section, metric, group), column]

    names = plain_names()
    stop_unless({r.label: r.dataset.repo_id for r in BLOG_ROWS} == {label: d for label, (_, d) in names.items()},
                "the names in the docstring do not match the blog rows")
    rows = []
    for blog in BLOG_ROWS:
        g = blog.label
        success = ("success", "success_rate", g)
        rate = Decimal(blog.successes) / blog.trials
        stop_unless(abs(rate - Decimal(cell(*success))) < Decimal("1e-6") and int(cell(*success, "n")) == blog.trials,
                    f"the blog row and datasets.csv disagree about {g}")
        coverage = ("coverage", "share_rollout_frames_within_radius", g)
        rows.append(dict(
            label=g, name=names[g][0], rate=rate, low=Decimal(cell(*success, "ci_low")), high=Decimal(cell(*success, "ci_high")),
            successes=blog.successes, trials=blog.trials, hours=Decimal(cell("size", "hours", g)),
            coverage=Decimal(cell(*coverage)), circular="circular" in cell(*coverage, "note"),
            handover=Decimal(cell("handover", "gap_s", g)), found=Decimal(cell("handover", "found_share", g))))
    (space, radius), = table.loc[("setup", "coverage_radius"), "value"].items()
    joints = space.removeprefix("1h HQ, ").removesuffix(" arm joints")
    stop_unless(joints.isdigit(), "the number of arm joints is missing in datasets.csv")
    return sorted(rows, key=lambda r: r["rate"], reverse=True), joints, Decimal(radius)


def latex_row(r: dict) -> str:
    cells = (re.sub(r"(\d) h\b", r"\1~h", r["name"]),
             rounded(r["hours"], 1),
             percent(r["coverage"], 1) + ("\\rlap{$^\\dagger$}" if r["circular"] else ""),
             rounded(r["handover"], 2) + ("\\rlap{$^\\ddagger$}" if r["found"] < MIN_FOUND else ""),
             f"{r['successes']}/{r['trials']}", percent(r["rate"], 1), f"[{percent(r['low'])}, {percent(r['high'])}]")
    return " & ".join(cells) + " \\\\"


def main() -> None:
    rows, joints, radius = read_rows()
    by_label = {r["label"]: r for r in rows}
    stop_unless({r["label"] for r in rows if r["circular"]} == {TAKEOVERS, HQ}, "the circular rows have changed")
    stop_unless([r["label"] for r in rows if r["found"] < MIN_FOUND] == [TAKEOVERS],
                "the double dagger's note fits only 1 h HQ + takeovers")

    varied = Decimal(HQ_INTERVENTIONS_VARIED[0]) / HQ_INTERVENTIONS_VARIED[1]
    caption = CAPTION.format(varied=percent(varied))
    words = len(caption.replace("~", " ").split())
    stop_unless(words <= MAX_CAPTION_WORDS, f"the caption has {words} words")
    notes = " ".join(NOTES).format(found=percent(by_label[TAKEOVERS]["found"]), sample=rounded(by_label[HQ]["hours"], 0),
                                   joints=joints, radius=rounded(radius, 2))
    lines = [
        "% Written by analysis/26_paper_table_1.py; do not edit. Needs \\usepackage{booktabs}.",
        "\\begin{table}[t]",
        "\\centering",
        "\\setlength{\\belowcaptionskip}{4pt}",
        f"\\caption{{{caption}}}",
        "\\label{tab:training-sets}",
        "\\fontsize{8}{9.5}\\selectfont",
        "\\setlength{\\tabcolsep}{2.5pt}",
        "\\begin{tabular}{@{}lrrrrr@{ }l@{}}",
        "\\toprule",
        " & & Coverage & Handover & Successes/ & \\multicolumn{2}{c@{}}{Success rate} \\\\",
        "Training set & Hours & (\\%) & (s) & attempts & \\multicolumn{2}{c@{}}{(\\%) [95\\% CI]} \\\\",
        "\\midrule",
        *map(latex_row, rows),
        "\\bottomrule",
        "\\end{tabular}",
        "",
        "\\vspace{3pt}",
        f"\\parbox{{\\columnwidth}}{{\\raggedright {notes}}}",
        "\\end{table}",
    ]
    (RESULTS / "paper_table_1.tex").write_text("\n".join(lines) + "\n")
    print("\n".join(map(latex_row, rows)))
    print(f"\nCaption ({words} words):\n{caption}\n\nNotes:\n{notes}\n\nwrote {RESULTS / 'paper_table_1.tex'}")


if __name__ == "__main__":
    main()
