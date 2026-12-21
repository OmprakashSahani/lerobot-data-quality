import re

from robot_data_quality.datasets import DEMOS, ROLLOUTS


def test_revisions_are_full_commit_hashes():
    for dataset in (DEMOS, ROLLOUTS):
        assert re.fullmatch(r"[0-9a-f]{40}", dataset.revision), dataset
