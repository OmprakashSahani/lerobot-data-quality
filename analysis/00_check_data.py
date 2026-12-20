"""Sanity check: load both Dream Machines datasets and print their basic shape."""

from robot_data_quality.data import load

DATASETS = {
    "DreamMachines/actuator_unboxing_1h_HQ": (),
    "DreamMachines/actuator_unboxing_1h_HQ_dagger_rollouts": ("intervention", "control_phase"),
}


def main() -> None:
    for repo_id, extra in DATASETS.items():
        info, df, commit = load(repo_id, extra_columns=extra)
        n_episodes = df["episode_index"].nunique()
        n_frames = len(df)
        state_names = info["features"]["observation.state"]["names"]

        print(f"== {repo_id}")
        print(f"   commit    {commit}")
        print(f"   fps       {info['fps']}")
        print(f"   episodes  {n_episodes}  (info.json: {info['total_episodes']})")
        print(f"   frames    {n_frames}  (info.json: {info['total_frames']})")
        print(f"   columns   {list(df.columns)}")
        print(f"   {len(state_names)} state names:")
        for name in state_names:
            print(f"     {name}")

        assert n_episodes == info["total_episodes"], "episode count differs from info.json"
        assert n_frames == info["total_frames"], "frame count differs from info.json"


if __name__ == "__main__":
    main()
