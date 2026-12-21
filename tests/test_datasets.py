import re

from robot_data_quality.datasets import BLOG_ROWS, DEMOS, ROLLOUTS


def test_revisions_are_full_commit_hashes():
    for dataset in (DEMOS, ROLLOUTS, *(row.dataset for row in BLOG_ROWS)):
        assert re.fullmatch(r"[0-9a-f]{40}", dataset.revision), dataset


def test_blog_rows_are_consistent():
    assert len(BLOG_ROWS) == 8
    assert len({row.label for row in BLOG_ROWS}) == 8
    assert len({row.dataset.repo_id for row in BLOG_ROWS}) == 8
    for row in BLOG_ROWS:
        assert 0 <= row.successes <= row.trials, row
