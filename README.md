# lerobot-data-quality

**Question:** which measurable properties of a robot demonstration dataset
predict the real-robot success of a policy trained on it?

This first study asks a narrower version: in human-gated DAgger rollouts of a
bimanual unboxing task, are the moments just before a human takes over the
moments the demonstrations cover poorly? The repository also compares the
eight training sets behind Dream Machines' published success rates.

## Claim

Human takeovers concentrate in one phase of the task: 194 of 285 start
while the right gripper alone holds the part, after the handover. That
phase takes 19% of the policy's driving time and has 17.3 takeovers per
policy minute, 9.1 times the rate elsewhere (95% interval 7.3 to 11.7).
We find no sign that takeovers happen where the demonstrations are thin:
compared with ordinary driving at the same point of the task, the states
just before a takeover are about as well covered, or slightly better
covered, in four of five matching variants, and slightly worse covered in
one. All shifts are small.

Data: 198 demonstrations; 240 policy rollouts, 212 of them with at least one
human takeover (285 takeovers in total).

![Takeovers vs coverage](results/takeovers_vs_coverage.png)

Left: takeovers per minute of policy driving in each task phase, with the
phase taken from the grippers alone (`analysis/14_stage_check.py`,
`results/stage_check.csv`); dots are rates, bars 95% bootstrap intervals
over rollouts. A second, smaller group: 59 takeovers start while only the
left gripper holds the part (2.9 per policy minute, 35% of policy time).
Right: for each frame in the last second before a takeover, its percentile
among ordinary frames at the same point of the task, averaged per rollout;
dots are means over rollouts, bars 95% bootstrap intervals over rollouts.
Baseline and A-C match on the nearest-demo task stage
(`analysis/04_robustness.py`); D matches on gripper phase and time since the
phase began (`analysis/14_stage_check.py`). Distance = distance to the
nearest demonstration state; support = number of distinct demonstrations
within a radius.

Reading the right panel: for distance, below 0.5 means pre-takeover states
are closer to the demonstrations than ordinary driving at the same point;
for support, below 0.5 means fewer demonstrations nearby. Within each
variant the two measures agree: baseline and B sit near 0.5, A and D are
slightly better covered, C slightly worse. B removes only 0.1% of frames,
so it matches the baseline.

Why the claim changed: an earlier version compared 64.4% of pre-takeover
frames with 6.6% of ordinary frames 50-75% of the way through the task
(`analysis/03_takeovers_vs_coverage.py`). "Ordinary" leaves out the 3 s
before each onset, so it under-counts that stage; the fair figure is 19.2%
of all policy frames (`results/stage_check.csv`). Rates per minute of policy
driving avoid the problem, and the gripper phases avoid the nearest-demo
stage estimate.

## Robustness

From `results/robustness.csv`, written by `analysis/04_robustness.py`
(table printed by `analysis/05_figure.py`). Baseline: stage from the single
nearest demo frame. A: stage from the 10 closest different demos. B: only
frames nearer to the demos than the demos' own 90th-percentile
leave-one-out distance. C: clean-rollout frames added to the ordinary
reference pool. D (`analysis/14_stage_check.py`, `results/stage_check.csv`):
matched on gripper phase and time since the phase began (0.5 s bins, at
least 50 ordinary frames per bin; 35 of 2,850 pre-takeover frames left
out); intervals only, no test.

| Variant | Measure | Rollouts | Mean percentile | 95% CI | Median | Wilcoxon p |
|---|---|---:|---:|---|---:|---:|
| baseline (= 03) | distance | 212 | 0.481 | [0.450, 0.512] | 0.468 | 0.23 |
| baseline (= 03) | support | 212 | 0.503 | [0.473, 0.532] | 0.483 | 0.97 |
| A. stage from 10 demos | distance | 212 | 0.455 | [0.424, 0.486] | 0.445 | 0.0061 |
| A. stage from 10 demos | support | 212 | 0.545 | [0.514, 0.574] | 0.514 | 0.01 |
| B. distance < 0.649 | distance | 212 | 0.481 | [0.450, 0.512] | 0.468 | 0.24 |
| B. distance < 0.649 | support | 212 | 0.503 | [0.473, 0.532] | 0.483 | 0.97 |
| C. + clean rollouts | distance | 212 | 0.519 | [0.489, 0.549] | 0.510 | 0.22 |
| C. + clean rollouts | support | 212 | 0.460 | [0.431, 0.487] | 0.432 | 0.0047 |
| D. phase + time matched | distance | 212 | 0.459 | [0.431, 0.489] | — | — (intervals only, no test) |
| D. phase + time matched | support | 212 | 0.554 | [0.524, 0.582] | — | — (intervals only, no test) |

By the rule declared before running D (both intervals inside [0.42, 0.58]),
the coverage claim came out "weakened": the support interval's upper end is
0.582, against the 0.58 limit.

The 0.05/8 = 0.006 Bonferroni level applies to the 8 tests in this table.
Read the intervals, not individual p-values.
The project has run 11 tests in total so far: the 8 in this table and one
each in steps 8, 9 and 11, each reported against a Bonferroni level for the
tests run up to that point. The level for the 8 tests in this table was
applied after they were run; only steps 8, 9 and 11 declared theirs (0.05/9,
0.05/10 and 0.05/11) before running.

## What else we checked

- Handover: in the rollouts the right-close to left-open gap is 1.10 s (median, 237 rollouts), matching the demos' 1.06 s (198 demos); takeovers come after the handover, not during it (`analysis/06_handover.py`, `results/handover.csv`).
- Release: 2.5% of 285 takeovers follow a right-gripper release in the 2 s before, against 2.6% expected at the same stage in ordinary driving (difference -0.2%, 95% CI -1.2% to +0.8%; Wilcoxon p = 0.43, declared main test) (`analysis/08_release.py`, `results/release.csv`).
- Exploratory pattern, not a tested claim: the right arm moves faster than ordinary driving at the same stage from 2 s to 0.5 s before a takeover (speed percentile 0.589) and slower in the last 0.5 s (0.460) (`analysis/07_hesitation.py`, `analysis/08_release.py`, `results/release.csv`).
- Across the eight training sets behind the blog's success rates (descriptive, no test): none of hours, coverage of the policy's states or handover timing orders the eight success rates; e.g. 1h HQ + interventions (1.69 h) reaches 87.5% and 10h Gello (9.53 h) 30.0%. With 8 confounded points this is descriptive only (`analysis/10_dataset_measures.py`, `results/datasets.csv`).
- Tray fill (step 11, declared main test): the number of parts already in the destination tray, counted on the first top-camera frame, does not predict a placing-stage takeover (AUC 0.550 [0.462, 0.636], Mann-Whitney p = 0.32, level 0.0045; only 40 rollouts without one, so power is low). Exploratory, seen after the fact: the placing-stage takeover share ranges from 65.0% to 97.5% between the six tray rounds (`analysis/13_tray_takeovers.py`, `results/tray_takeovers.csv`).
- Open questions are in [RESEARCH.md](RESEARCH.md).

## Reproduce

Requires [uv](https://docs.astral.sh/uv/). `meta/info.json`, the parquet
tables and, for step 11, the rollouts' top-camera videos are
downloaded to the Hugging Face cache; nothing from the videos is committed.

```bash
uv sync
uv run python analysis/00_check_data.py         # dataset sanity check
uv run python analysis/01_explore_takeovers.py  # takeover counts and durations
uv run python analysis/02_check_coverage.py     # demo coverage scale
uv run python analysis/03_takeovers_vs_coverage.py  # writes results/stage_shares.csv
uv run python analysis/04_robustness.py         # writes results/robustness.csv
uv run python analysis/14_stage_check.py        # writes results/stage_check.csv, results/stage_check_camera_sample.csv
uv run python analysis/05_figure.py             # writes the figure, prints the table
uv run python analysis/06_handover.py           # writes results/handover.csv, results/handover.png
uv run python analysis/07_hesitation.py         # writes results/hesitation.csv
uv run python analysis/08_release.py            # writes results/release.csv
uv run python analysis/09_datasets.py           # sizes of the eight blog training sets
uv run python analysis/10_dataset_measures.py   # writes results/datasets.csv, results/datasets.png
uv run python analysis/11_rollout_sessions.py   # recording sessions of the rollouts (metadata)
uv run python analysis/12_tray_fill.py          # writes results/tray_counts.csv, results/tray_fill.csv
uv run python analysis/13_tray_takeovers.py     # writes results/tray_takeovers.csv
uv run pytest
```

## Data (pinned revisions)

All datasets are loaded by exact Hub commit
(`src/robot_data_quality/datasets.py`). The eight training sets behind the blog's
success rates are mapped by the blog's own dataset table (`BLOG_ROWS`;
sizes: `analysis/09_datasets.py`).

| Dataset | Commit | Role / blog row |
|---|---|---|
| [DreamMachines/actuator_unboxing_1h_HQ](https://huggingface.co/datasets/DreamMachines/actuator_unboxing_1h_HQ) | `967bba776124026c065a5128bf97a903392db5f0` | demonstrations; blog row "1h HQ" |
| [DreamMachines/actuator_unboxing_1h_HQ_dagger_rollouts](https://huggingface.co/datasets/DreamMachines/actuator_unboxing_1h_HQ_dagger_rollouts) | `68172207da79991f37bc6dbab11becd9442304bc` | HG-DAgger rollouts of the policy trained on 1h HQ |
| [DreamMachines/actuator_unboxing_20h_345_v2](https://huggingface.co/datasets/DreamMachines/actuator_unboxing_20h_345_v2) | `965a2ffdb6e64a779eb9b2016b4eed846286f279` | blog row "21h" |
| [DreamMachines/actuator_unboxing_10h_diverse](https://huggingface.co/datasets/DreamMachines/actuator_unboxing_10h_diverse) | `38ebfd73e164ee84bd6398a05e2f11219c6bed12` | blog row "10h mixed" (also the 10 h quantity run) |
| [DreamMachines/actuator_unboxing_10h_vr](https://huggingface.co/datasets/DreamMachines/actuator_unboxing_10h_vr) | `b2ca8e3dfe53ad8a9ac51a43f07a88791f3104b9` | blog row "10h VR" |
| [DreamMachines/actuator_unboxing_10h_leaderarms](https://huggingface.co/datasets/DreamMachines/actuator_unboxing_10h_leaderarms) | `fc74b339e7ebc6062393b33adbe1d1263c391fc5` | blog row "10h Gello" |
| [DreamMachines/actuator_unboxing_4h_diverse](https://huggingface.co/datasets/DreamMachines/actuator_unboxing_4h_diverse) | `1bb32669dac556b3aa5597b18dcf4edc37eef1d0` | blog row "4h five scenes" (also the 4 h quantity run) |
| [DreamMachines/actuator_unboxing_4h_lightbox](https://huggingface.co/datasets/DreamMachines/actuator_unboxing_4h_lightbox) | `52a3377392edb5b8d210bd1e539e29e82f232c7a` | blog row "4h lightbox" |
| [DreamMachines/actuator_unboxing_1h_HQ_dagger_intv](https://huggingface.co/datasets/DreamMachines/actuator_unboxing_1h_HQ_dagger_intv) | `dd5e2f7aa60e3df8a5449ccf4bb60298e2216ae8` | blog row "1h HQ + interventions" |

## Limits

- One task, one policy: the result may not carry over to other tasks or policies.
- Joint states for coverage: coverage is measured on the 14 standardised
  joint positions, which weights every joint equally; no gripper-position
  (URDF) view yet. Images are used only to count parts in the tray and for
  spot checks.
- Gripper phases cannot tell a drop from a placement: a part dropped while
  carrying counts as "after release".
- Steps 8, 9 and 11 still use the nearest-demo task stage, not the gripper
  phases.
- In the right-alone phase, most ordinary frames (654 of 889) come after an
  earlier takeover in the same rollout, so coverage there is compared
  mainly with driving that followed a human correction
  (`results/stage_check.csv`).
- Takeover rates vary strongly between tray rounds, which follow the
  recording sessions (placing-stage takeover share 65.0% to 97.5%,
  `results/tray_takeovers.csv`), so takeovers are a noisy measure of policy
  quality.
- Takeovers mark predicted failures: in HG-DAgger a person intervenes when
  the policy is about to fail, so a takeover is a judgement, not an observed failure.
- The bootstrap intervals resample rollouts only; they do not include the
  variation of the ordinary reference frames.
- The rollouts' right gripper holds at about 0.87 and the demos' at about
  0.82, a calibration difference between the datasets. Gripper thresholds
  are set at half the demo level to stay clear of it.
- Filtered rollouts: the rollout export kept only rollouts rated 3-5
  (`dm_export_selection` in `meta/info.json`), and at least 15 rollouts are
  missing from inside the 7 recording sessions (`analysis/11_rollout_sessions.py`),
  so all results are on a filtered set.

## Acknowledgement and license

Idea suggested by Dream Machines (Zurich); built independently on their
public dataset and robot URDF.

The data belongs to Dream Machines; this repository contains only code,
derived numbers and figures.

Code licensed under Apache-2.0 (see [LICENSE](LICENSE)).
