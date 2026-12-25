"""The Dream Machines datasets, pinned to the exact Hub commits analysed.

Loading by commit hash (not "main") means later changes on the Hub cannot
silently change the results.

BLOG_ROWS maps each published success rate in Dream Machines, "Empirical
results fine-tuning pi0.5 on a real manufacturing task" (Sept 2026),
https://dream-machines.eu/blog/pi05-fine-tuning, to its training dataset,
as given in the blog's own dataset table. Successes / trials are read from
the blog's charts. Notes on the mapping:
- 21 h uses the v2 export (`actuator_unboxing_20h_345_v2`), the main training
  set; an earlier export of the same 7,271 episodes exists and is not used.
- `actuator_unboxing_10h_diverse` serves both "10h mixed" and the 10 h run of
  the data-quantity comparison; `actuator_unboxing_4h_diverse` serves both
  "4h five scenes" and the 4 h quantity run (the blog gives the same success
  rates), so each appears once here.
- "1h HQ + interventions" is 1h HQ plus the intervention segments of the 240
  rollouts in ROLLOUTS and the 28 rollouts without a takeover.
"""

from typing import NamedTuple


class Dataset(NamedTuple):
    repo_id: str
    revision: str  # full 40-character commit hash on the Hugging Face Hub


class BlogRow(NamedTuple):
    label: str
    dataset: Dataset
    successes: int
    trials: int
    device: str  # teleoperation device, as the blog states it
    scenes: str


DEMOS = Dataset(
    "DreamMachines/actuator_unboxing_1h_HQ",
    "967bba776124026c065a5128bf97a903392db5f0",
)
ROLLOUTS = Dataset(
    "DreamMachines/actuator_unboxing_1h_HQ_dagger_rollouts",
    "68172207da79991f37bc6dbab11becd9442304bc",
)
FULL_21H = Dataset(
    "DreamMachines/actuator_unboxing_20h_345_v2",
    "965a2ffdb6e64a779eb9b2016b4eed846286f279",
)
DIVERSE_10H = Dataset(
    "DreamMachines/actuator_unboxing_10h_diverse",
    "38ebfd73e164ee84bd6398a05e2f11219c6bed12",
)
VR_10H = Dataset(
    "DreamMachines/actuator_unboxing_10h_vr",
    "b2ca8e3dfe53ad8a9ac51a43f07a88791f3104b9",
)
GELLO_10H = Dataset(
    "DreamMachines/actuator_unboxing_10h_leaderarms",
    "fc74b339e7ebc6062393b33adbe1d1263c391fc5",
)
DIVERSE_4H = Dataset(
    "DreamMachines/actuator_unboxing_4h_diverse",
    "1bb32669dac556b3aa5597b18dcf4edc37eef1d0",
)
LIGHTBOX_4H = Dataset(
    "DreamMachines/actuator_unboxing_4h_lightbox",
    "52a3377392edb5b8d210bd1e539e29e82f232c7a",
)
HQ_INTERVENTIONS = Dataset(
    "DreamMachines/actuator_unboxing_1h_HQ_dagger_intv",
    "dd5e2f7aa60e3df8a5449ccf4bb60298e2216ae8",
)

BLOG_ROWS = (
    BlogRow("21h", FULL_21H, 91, 120, "VR + Gello", "5"),
    BlogRow("10h mixed", DIVERSE_10H, 51, 80, "VR + Gello", "5"),
    BlogRow("10h VR", VR_10H, 49, 80, "VR", "not stated"),
    BlogRow("10h Gello", GELLO_10H, 12, 40, "Gello", "not stated"),
    BlogRow("4h five scenes", DIVERSE_4H, 50, 80, "VR + Gello", "5"),
    BlogRow("4h lightbox", LIGHTBOX_4H, 13, 40, "not stated", "1 (lightbox)"),
    BlogRow("1h HQ", DEMOS, 11, 40, "not stated", "1 (lightbox)"),
    BlogRow("1h HQ + interventions", HQ_INTERVENTIONS, 35, 40, "not stated", "1 (lightbox)"),
)

# The same blog, section 2.9: the 1h HQ + interventions policy with diverse box
# positions. The 35/40 in BLOG_ROWS is for the standard box position.
HQ_INTERVENTIONS_VARIED = (19, 40)  # successes, trials
