import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pytest

from robot_data_quality.figures import check_text, text_problems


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
