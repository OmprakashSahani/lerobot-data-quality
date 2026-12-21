"""Recording sessions of the rollouts, from the export metadata (no videos).

meta/info.json -> dm_export_selection records how the rollout dataset was
exported: the source sessions (named by date and time), the original episode
number ("segment") of each exported episode, and the export options. Only
rollouts rated 3-5 were kept (include_qualities), so original segments are
missing inside sessions. Prints per session: episodes kept, segment range and
missing segments, counted from segment 0 (where every session's numbering
starts) to the last kept; any after the last kept cannot be seen, so this is
a lower bound.

Assumes exported episode i is the i-th entry of the episode list; segments
rise within each session in that order, which is consistent with it.
"""

from robot_data_quality.data import rollout_sessions
from robot_data_quality.datasets import ROLLOUTS


def main() -> None:
    df, options = rollout_sessions(ROLLOUTS.repo_id, ROLLOUTS.revision)
    print(f"export kept qualities {options['include_qualities']}, unrated included: "
          f"{options['include_unrated']}")
    print(f"{'session':16s} {'kept':>4s} {'segments':>9s} {'missing':>7s}")
    missing_total = 0
    for session, g in df.groupby("session", sort=False):
        missing = g["segment"].max() + 1 - len(g)  # segments 0..max, minus those kept
        missing_total += missing
        print(f"{session:16s} {len(g):4d} {g['segment'].min():4d}-{g['segment'].max():<4d} {missing:7d}")
    print(f"{len(df)} episodes in {df['session'].nunique()} sessions; at least {missing_total} "
          f"rollouts missing from inside sessions")


if __name__ == "__main__":
    main()
