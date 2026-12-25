"""Shared checks for the paper figures."""

from matplotlib.figure import Figure
from matplotlib.text import Text

MIN_FONT = 7  # pt


def text_problems(fig: Figure) -> list[str]:
    """Text that is too small, cut off, or overlaps other text or a panel."""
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
