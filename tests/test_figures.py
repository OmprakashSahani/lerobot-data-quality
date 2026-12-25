import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pytest

from robot_data_quality.figures import (check_numbers, check_rows, check_text, dot_and_interval, text_problems,
                                        use_style)


def _figure(*texts):
    fig, ax = plt.subplots(figsize=(4, 3))
    fig.subplots_adjust(left=0.5, bottom=0.3)
    ax.set(xticks=[], yticks=[])
    for x, y, text, size in texts:
        fig.text(x, y, text, fontsize=size)
    return fig


def test_text_problems():
    good = _figure((0.05, 0.5, "label", 8), (0.05, 0.7, "other", 8))
    assert text_problems(good) == []
    check_text(good)
    assert "below" in text_problems(_figure((0.05, 0.5, "small", 6)))[0]
    assert "cut off" in text_problems(_figure((0.9, 0.05, "far too long", 8)))[0]
    assert "overlap" in text_problems(_figure((0.05, 0.5, "one", 8), (0.06, 0.5, "two", 8)))[0]
    inside = _figure((0.6, 0.5, "in", 8))
    assert "inside a panel" in text_problems(inside)[0]
    with pytest.raises(SystemExit):
        check_text(inside)
    plt.close("all")


def test_text_below_8_pt_is_a_problem():
    assert "below 8 pt" in text_problems(_figure((0.05, 0.5, "small", 7.5)))[0]
    plt.close("all")


def test_a_missing_font_stops_the_script():
    with pytest.raises(SystemExit, match="No Such Font"):
        use_style("No Such Font")


def test_check_rows_and_numbers():
    fig, ax = plt.subplots()
    dot_and_interval(ax, 0, 0.5, 0.4, 0.6, strong=True)
    dot_and_interval(ax, 1, 0.3, 0.2, 0.4, strong=False)
    ax.axvline(0.5)  # reference lines are not rows
    ax.axhline(0.5)
    check_rows(ax, [(0.5, 0.4, 0.6), (0.3, 0.2, 0.4)])
    for wrong in ([(0.5, 0.4, 0.6)], [(0.5, 0.4, 0.6), (0.3, 0.2, 0.41)], [(0.3, 0.2, 0.4), (0.5, 0.4, 0.6)]):
        with pytest.raises(SystemExit):
            check_rows(ax, wrong)
    fig.text(0, 0, "Row (n = 194)")
    check_numbers(fig, ["n = 194"])
    for wrong in (["n = 188"], ["n = 194", "n = 194"]):
        with pytest.raises(SystemExit):
            check_numbers(fig, wrong)
    plt.close("all")
