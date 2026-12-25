"""Shared style and checks for the paper figures.

Font: Liberation Sans, a free font with the same letter widths as Arial. It
is loaded from the system's font files; without it the scripts stop.
"""

import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.text import Text

RESULTS = Path(__file__).resolve().parents[2] / "results"
FONT = "Liberation Sans"
WIDE, NARROW = 7.16, 3.5  # figure widths in inches: two columns, one column
TEXT_PT, NAME_PT = 8, 9  # all text; panel letters and names
LINE_PT = 9.5  # from line to line
MIN_FONT = 8  # pt
STRONG, GREY, NOTE, REFERENCE = "black", "0.35", "0.3", "0.55"  # main row, other rows, small notes, reference lines
DASHES = (0, (4, 2))
LEFT_ARROW, RIGHT_ARROW = "\N{LEFTWARDS ARROW}", "\N{RIGHTWARDS ARROW}"


# ---- Style.
def use_style(font: str = FONT) -> None:
    """Sets font and sizes for every figure; stops if the font is missing."""
    for weight in ("Regular", "Bold"):
        file = f"{font.replace(' ', '')}-{weight}.ttf"
        found = sorted(p for p in font_manager.findSystemFonts() if Path(p).name == file)
        if not found:
            raise SystemExit(f"STOP: the font {font} ({file}) is not installed. On Ubuntu: sudo apt install fonts-liberation")
        font_manager.fontManager.addfont(found[0])
    plt.rcParams.update({"font.family": font, "font.size": TEXT_PT, "xtick.labelsize": TEXT_PT, "ytick.labelsize": TEXT_PT,
                         "axes.labelsize": TEXT_PT, "pdf.fonttype": 42})  # 42 = embed as TrueType


def clean_axes(ax: Axes, left: bool = False) -> None:
    """Thin bottom axis, and the left one only if asked for."""
    ax.tick_params(length=2.5, width=0.6)
    ax.spines[["top", "right"] if left else ["top", "right", "left"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_linewidth(0.6)


def panel_name(ax: Axes, letter: str, name: str, points: float) -> None:
    """Letter and short bold name, `points` above the panel's left corner."""
    ax.annotate(f"{letter}  {name}", (0, 1), xycoords="axes fraction", xytext=(0, points), textcoords="offset points",
                ha="left", va="baseline", fontsize=NAME_PT, fontweight="bold")


def above(ax: Axes, x: float, text: str, points: float = 3, **style) -> None:
    """Text centred at data position x, `points` above the panel."""
    ax.annotate(text, (x, 1), xycoords=ax.get_xaxis_transform(), xytext=(0, points), textcoords="offset points",
                ha="center", va="baseline", **{"color": NOTE, **style})


def below(ax: Axes, x: float, text: str, points: float, **style) -> None:
    """Text at x = 0 (left) to 1 (right), first line `points` below the panel.
    Every line is placed on its own baseline, so that neighbours line up."""
    for i, line in enumerate(text.split("\n")):
        ax.annotate(line, (x, 0), xycoords="axes fraction", xytext=(0, -points - i * LINE_PT), textcoords="offset points",
                    **{"ha": "center", "va": "baseline", **style})


def dot_and_interval(ax: Axes, y: float, middle: float, low: float, high: float, strong: bool, dot: float = 3.8,
                     line: float = 1.3) -> None:
    color = STRONG if strong else GREY
    ax.plot([low, high], [y, y], color=color, lw=2.2 if strong else line, solid_capstyle="butt", zorder=3)
    ax.plot(middle, y, "o", color=color, ms=5.2 if strong else dot, mew=0, zorder=4)


def save(fig: Figure, stem: str, dpi: int = 300) -> None:
    """Checks the text, then writes results/<stem>.pdf and .png."""
    check_text(fig)
    fig.savefig(RESULTS / f"{stem}.pdf", metadata={"CreationDate": None})
    fig.savefig(RESULTS / f"{stem}.png", dpi=dpi, facecolor="white")


# ---- Checks.
def text_problems(fig: Figure) -> list[str]:
    """Text that is too small, cut off, or overlaps other text or a panel."""
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="Glyph")  # a letter that the font does not have
        fig.canvas.draw()
    texts = [t for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()]
    boxes = [(t.get_text(), t.get_window_extent()) for t in texts]
    problems = [f"below {MIN_FONT} pt: {t.get_text()!r}" for t in texts if t.get_fontsize() < MIN_FONT]
    problems += [f"cut off: {t!r}" for t, b in boxes
                 if b.x0 < 0 or b.y0 < 0 or b.x1 > fig.bbox.x1 or b.y1 > fig.bbox.y1]
    problems += [f"overlap: {t!r} and {u!r}" for i, (t, b) in enumerate(boxes) for u, c in boxes[i + 1:] if b.overlaps(c)]
    problems += [f"text inside a panel: {t!r}" for t, b in boxes for ax in fig.axes if b.overlaps(ax.bbox)]
    return problems


def check_text(fig: Figure) -> None:
    """Stops the script if text_problems() finds anything."""
    problems = text_problems(fig)
    if problems:
        raise SystemExit("STOP: " + "; ".join(problems))


def check_rows(ax: Axes, expected) -> None:
    """Reads the dots and bars back from a panel, top to bottom, and stops if
    they are not the expected (middle, low, high) of each row."""
    lines = [line for line in ax.lines if line.get_transform() == ax.transData]
    dots = {line.get_ydata()[0]: line.get_xdata()[0] for line in lines if len(line.get_xdata()) == 1}
    bars = {line.get_ydata()[0]: tuple(line.get_xdata()) for line in lines if len(line.get_xdata()) == 2}
    drawn = [(dots[y], *bars[y]) for y in sorted(dots)] if dots.keys() == bars.keys() else []
    if np.shape(drawn) != np.shape(expected) or not np.array_equal(drawn, expected):
        raise SystemExit("STOP: a panel does not show the values of the CSV")


def check_numbers(fig: Figure, expected: list[str]) -> None:
    """Stops if one of the expected texts, e.g. "n = 194", is not in the figure as often as it should be."""
    shown = [t.get_text().replace("\n", " ") for t in fig.findobj(Text)]
    missing = [e for e in set(expected) if sum(e in s for s in shown) < expected.count(e)]
    if missing:
        raise SystemExit(f"STOP: not shown in the figure: {missing}")
