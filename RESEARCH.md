# Research notes

Every number below comes from the script named next to it, run at the
pinned dataset revisions.

## Question

Which measurable properties of a robot demonstration dataset predict the
real-robot success of a policy trained on it?

## Data

| Dataset | Commit | Content (`analysis/00_check_data.py`) |
|---|---|---|
| DreamMachines/actuator_unboxing_1h_HQ | `967bba776124026c065a5128bf97a903392db5f0` | 198 demonstrations, 174,308 frames, 50 fps |
| DreamMachines/actuator_unboxing_1h_HQ_dagger_rollouts | `68172207da79991f37bc6dbab11becd9442304bc` | 240 HG-DAgger rollouts, 256,537 frames, 50 fps, plus `intervention` and `control_phase` |

State and action: 14 joint positions (6 joints and a gripper per arm).
Only the tabular part is read, never the videos.

## Done

**1. Takeovers** (`analysis/01_explore_takeovers.py`)
- `control_phase` 0 coincides with `intervention` False (177,333 frames) and
  2 with True (79,204 frames).
- 212 of 240 rollouts have at least one takeover; 285 takeovers in total,
  1.19 per rollout on average, at most 3.
- Takeovers last a median 5.24 s (10th percentile 3.90 s, 90th 7.74 s).

**2. Scale of demo coverage** (`analysis/02_check_coverage.py`)
- 34,944 demo states at 10 Hz. Distance from a demo state to the nearest
  state of a different demo (standardised units): median 0.452,
  90th percentile 0.649.

**3. Takeovers vs coverage** (`analysis/03_takeovers_vs_coverage.py`)
- Frames: 2,850 in the last second before a takeover (pre_takeover) and
  16,710 ordinary policy frames, from 212 rollouts, at 10 Hz.
- Naive comparison: pre_takeover frames are farther from the demos in
  82.5% of rollouts (per-rollout median 0.376 vs 0.310).
- But stage confounds this: 64.4% of pre_takeover frames lie 50-75% through
  the task, against 6.6% of ordinary frames.
- Matched by stage, the mean percentile among ordinary frames is 0.481
  for distance (Wilcoxon p = 0.23) and 0.503 for support (p = 0.97).

**4. Robustness** (`analysis/04_robustness.py`)
- A. Stage from the 10 closest different demos: stage bins move by more
  than one bin for 4.2% of pre_takeover and 2.6% of ordinary frames.
  Distance 0.455 [0.424, 0.486], p = 0.0061; support 0.545 [0.514, 0.574],
  p = 0.01.
- B. Frames nearer than 0.649 only: 99.9% of frames are kept, so B is
  nearly the baseline (distance 0.481, support 0.503).
- C. Clean-rollout frames added to the reference pool (601 to 1,476
  ordinary frames in stage bins 11-14): distance 0.519 [0.489, 0.549],
  p = 0.22; support 0.460 [0.431, 0.487], p = 0.0047.
- Reading: all shifts from 0.5 are small, and A and C move support in
  opposite directions. Eight tests were run, so single p-values near 0.01
  are weak evidence. No robust sign that pre-takeover states are less
  covered than ordinary driving at the same stage.

**5. Speed before takeovers** (`analysis/07_hesitation.py`, `results/hesitation.csv`)
- Right-arm speed in the 2 s before a takeover, stage-matched percentile among
  ordinary driving: mean 0.557 [0.538, 0.576], median 0.570, 212 rollouts;
  Wilcoxon p = 1.2e-08 (Bonferroni level 0.05/9 = 0.0056). The arm moves
  slightly faster, not slower, before takeovers.

## Next steps

- Dataset-level comparison: relate properties of each training set to
  Dream Machines' published success rates for policies trained on it.
- Handover consistency: in this task the left arm hands the actuator to the
  right arm, and Dream Machines report that most policy failures happen
  there (often the left gripper releasing before the right has closed).
  Measure, per demonstration, the timing between the right gripper closing
  and the left gripper opening, and the arm speed during the handover;
  compare how consistent this is across demonstrations and across operators
  (VR vs leader arms), and whether rollouts that need a takeover deviate
  from the demonstrations' timing.
- Gripper-position view of coverage via the robot URDF, instead of equal
  weighting of joints.

## Open questions

- Neither gripper closed at mid-task stages (`analysis/06_handover.py`):
  among rollout frames at the same stages as the frames before takeovers,
  17.6% of pre-takeover and 16.5% of ordinary frames (stage-matched) have
  neither gripper closed, although after the handover the right gripper
  should be holding the part. Either the nearest-demo stage lookup misplaces
  these frames, or the part is sometimes not held. Not yet investigated.

## Related work

Data from: Dream Machines, "Empirical results fine-tuning pi0.5 on a real
manufacturing task" (Sept 2026), https://dream-machines.eu/blog/pi05-fine-tuning
- published success rates for the training sets used here.

Data quality and curation for imitation learning:
- Data Quality in Imitation Learning (arXiv:2306.02437, 2023): defines
  quality via action divergence and transition diversity. Our closest
  ancestor.
- Robot Data Curation with Mutual Information Estimators (arXiv:2502.08623,
  2025): scores demonstrations by their contribution to state-action
  mutual information.
- Quality over Quantity: Demonstration Curation via Influence Functions
  (arXiv:2603.09056, 2026).
- Auditing Demonstration Curation Metrics (arXiv:2606.05588, 2026):
  action-only scorers miss structural defects; tested on injected defects.
- Geometric Entropy: When Trajectory Diversity Helps and Hurts in
  Imitation Learning (arXiv:2606.20871, 2026).
- CuraEval: Evaluating Demonstration Curation on Mixed-Skill Robot Data
  (arXiv:2610.38221, 2026): simulated robomimic data; curated sets did not
  beat full data.
- Where Small Mistakes Matter: Quantifying State Criticality for Imitation
  Learning (arXiv:2610.17709, 2026): not all states matter equally;
  relevant to our stage finding.
- Hidden Variables Behind Real-Robot Data Quality (arXiv:2611.22388, 2026):
  collection-system design shapes learned behaviour; relevant to the
  VR vs leader-arm gap.
- What Your Policy Cannot See: Robot Data Curation via Observability
  Estimation (arXiv:2612.29411, 2026).

Status: summaries above come from the abstracts; read in full before
citing in a paper.
