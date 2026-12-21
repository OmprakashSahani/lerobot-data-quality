"""The eight training datasets behind the blog's success rates: size and pin.

Reads only meta/info.json of each dataset at its pinned commit (no tables,
no videos) and prints one row per blog result: repo, commit, episodes,
frames, hours (frames / fps), device, scenes and the published success rate (one decimal: the blog rounds halves up, e.g. 50/80 = 62.5% shows as 63%).
The mapping and its notes are in src/robot_data_quality/datasets.py.
"""

import json

from huggingface_hub import hf_hub_download

from robot_data_quality.datasets import BLOG_ROWS


def main() -> None:
    print(f"{'blog row':22s} {"success":>14s}  {"repo":45s} {'commit':12s} "
          f"{'episodes':>8s} {'frames':>9s} {'hours':>6s}  {'device':11s} scenes")
    for row in BLOG_ROWS:
        path = hf_hub_download(row.dataset.repo_id, "meta/info.json", repo_type="dataset",
                               revision=row.dataset.revision)
        info = json.loads(open(path).read())
        hours = info["total_frames"] / info["fps"] / 3600
        success = f"{row.successes / row.trials:.1%} ({row.successes}/{row.trials})"
        print(f"{row.label:22s} {success:>14s}  {row.dataset.repo_id.split('/')[1]:45s} "
              f"{row.dataset.revision[:12]} {info['total_episodes']:8d} {info['total_frames']:9d} "
              f"{hours:6.2f}  {row.device:11s} {row.scenes}")


if __name__ == "__main__":
    main()
