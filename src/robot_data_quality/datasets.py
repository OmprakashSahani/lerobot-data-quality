"""The two Dream Machines datasets, pinned to the exact Hub commits analysed.

Loading by commit hash (not "main") means later changes on the Hub cannot
silently change the results.
"""

from typing import NamedTuple


class Dataset(NamedTuple):
    repo_id: str
    revision: str  # full 40-character commit hash on the Hugging Face Hub


DEMOS = Dataset(
    "DreamMachines/actuator_unboxing_1h_HQ",
    "967bba776124026c065a5128bf97a903392db5f0",
)
ROLLOUTS = Dataset(
    "DreamMachines/actuator_unboxing_1h_HQ_dagger_rollouts",
    "68172207da79991f37bc6dbab11becd9442304bc",
)
