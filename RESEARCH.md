# Research notes

Every number below comes from the script named next to it, run at the
pinned dataset revisions.

## Question

Which measurable properties of a robot demonstration dataset predict the
real-robot success of a policy trained on it?

Current main question: which signals in real robot data can be trusted to
say where a policy needs more data?

## Data

| Dataset | Commit | Content (`analysis/00_check_data.py`) |
|---|---|---|
| DreamMachines/actuator_unboxing_1h_HQ | `967bba776124026c065a5128bf97a903392db5f0` | 198 demonstrations, 174,308 frames, 50 fps |
| DreamMachines/actuator_unboxing_1h_HQ_dagger_rollouts | `68172207da79991f37bc6dbab11becd9442304bc` | 240 HG-DAgger rollouts, 256,537 frames, 50 fps, plus `intervention` and `control_phase` |

The eight training sets behind the blog's success rates are pinned in
`src/robot_data_quality/datasets.py` (sizes: `analysis/09_datasets.py`).

State and action: 14 joint positions (6 joints and a gripper per arm).
All analyses read the tables; step 11 also reads the first top-camera
frame of each rollout, and step 12 looks at 10 top and right-wrist frames
(videos stay in the Hugging Face cache and are never committed). Steps 13,
15 and 17 use the TRLC-DK1 follower URDF (robot-learning-co/trlc-dk1, Apache-2.0,
commit `12f5368aefd0381461f2c7ffbb5611b4e8c90de9`) for forward kinematics.

Steps 16 and 17: the official RSS 2026 challenge dataset,
Posttraining-RFM-RSS2026/Challenge-phase1-dataset
(https://huggingface.co/datasets/Posttraining-RFM-RSS2026/Challenge-phase1-dataset),
commit `71c595336c336b50afb08ebb17c206d8625b5606`, CC BY-NC 4.0, 60 Hz. We
used a copy of it, Cocoyawn32/Challenge-phase1-dataset
(https://huggingface.co/datasets/Cocoyawn32/Challenge-phase1-dataset), commit
`556506262139557297a0ba6af8a745816ad5502b`. The 1,013 files we used have the
same checksums in both (checked on 2026-12-25). Step 16
read labels and timing only; step 17 also read joint and gripper states of
the success folder. Citation in the README. We publish only derived numbers
(counts, times and summary values), not its data.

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
  the task, against 6.6% of ordinary frames. (Replaced in result 10:
  "ordinary" leaves out the 3 s before each onset, so it under-counts that
  stage; the fair figure is 19.2% of all policy frames.)
- Matched by stage, the mean percentile among ordinary frames is 0.481
  for distance (Wilcoxon p = 0.23) and 0.503 for support (p = 0.97). This
  compares states at the same point of the task; for coverage between the
  parts of the task see result 16 (step 18).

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
  are weak evidence. The Bonferroni level for them, 0.05/8 = 0.00625, was set
  after the tests were run. Two of them passed it, but they point in opposite
  directions: in A, pre-takeover states are closer to the demonstrations
  (distance, p = 0.0061); in C, fewer demonstrations are nearby (support,
  p = 0.0047). So we do not see a stable pattern. No robust sign that
  pre-takeover states are less covered than ordinary driving at the same
  point of the task. Between the parts of the task coverage does differ: see
  result 16 (step 18).

**5. Handover** (`analysis/06_handover.py`, `results/handover.csv`)
- Gripper state: 0 = open; holding level in the demos 0.896 (left) and
  0.824 (right). Closed = above half of it (0.448 left, 0.412 right).
- Demos: handover (right closes while left closed, then left opens) found in
  198 of 198. Right closes at 0.458 of the task (10-90%: 0.415-0.514), left
  opens at 0.521 (0.480-0.580); gap 1.06 s (0.86-1.33 s).
- Rollouts: the handover gap is the same, 1.10 s for policy handovers (237
  rollouts; 10-90%: 1.02-1.20 s). One second before a takeover, the left
  gripper is already open (median state 0.002) and the right is holding
  (0.866), as in matched ordinary moments (0.002 and 0.865).
- Stage-matched, both grippers holding (mid-handover): 1.1% of frames in the
  last second before a takeover vs 6.2% of ordinary frames (difference
  -5.1%, 95% CI -7.5% to -3.2%). Early left release command: 0.2% vs 0.1%.
  Takeovers come after the handover, not during it.
- Right holding level in the rollouts: 0.868 under policy and 0.869 under
  human control, vs 0.824 in the demos: a calibration difference between
  the datasets, not a different grip. In the 2 s before onset: 0.8687 vs
  0.8682 in matched ordinary moments (difference 95% CI -0.0001 to +0.0012).

**6. Speed before takeovers** (`analysis/07_hesitation.py`, `results/hesitation.csv`)
- Right-arm speed in the 2 s before a takeover, stage-matched percentile among
  ordinary driving: mean 0.557 [0.538, 0.576], median 0.570, 212 rollouts;
  Wilcoxon p = 1.2e-08 (Bonferroni level 0.05/9 = 0.0056). The arm moves
  slightly faster, not slower, before takeovers.

**7. Right-gripper release before takeovers** (`analysis/08_release.py`, `results/release.csv`)
- Release = right gripper closed for 0.2 s, then below 0.412 for 0.2 s, all
  within the 2 s before the moment. Episode 8 (onset 18.78 s) counts.
- 2.5% of 285 takeovers have a release, against 2.6% expected from ordinary
  moments at the same stage (difference -0.2%, 95% CI -1.2% to +0.8%);
  Wilcoxon over 212 rollouts p = 0.43 (Bonferroni level 0.05/10 = 0.005).
  Releasing the part is not what precedes takeovers; episode 8 is rare.
- Where the extra speed of result 6 sits: stage-matched speed percentile
  0.589 [0.570, 0.611] at 0.5-2 s before onset, but 0.460 [0.433, 0.486] in
  the last 0.5 s (0.421 [0.391, 0.449] in the last 0.25 s). The arm is faster
  until about 0.5 s before onset, then slower than ordinary driving.
  Not to be read as "the arm speeds up before a takeover": see result 11.
  With the same speed 0.5-1.0 s before the onset, the takeover's percentile
  is 0.584 [0.554, 0.613] against stage-matched ordinary frames but 0.377
  [0.334, 0.418] against rollouts at the same moment of the same phase
  (`results/before_takeover.csv`). Between these two lie 0.534
  [0.505, 0.564] against all policy frames at the same stage and 0.491
  [0.461, 0.522] with every attempt weighted equally
  (`results/paper_figure_4.csv`). The earlier reason given here, that
  "ordinary" leaves out the early, fast part of placing, was wrong and was
  corrected after this check; see result 11.
- Duration-based hover (longest stretch below the demo median speed) failed
  its episode 8 check (1.0 s, pass at 1.5 s), so it was not compared.

**8. Datasets against the blog's success rates** (`analysis/09_datasets.py`,
`analysis/10_dataset_measures.py`, `results/datasets.csv`, `results/datasets.png`)
- Descriptive only, no tests: eight datasets, partly nested, confounded by
  hours, device (= operator), scene, training recipe and evaluation size.
- Hours do not order success: 1h HQ + interventions (1.69 h) 87.5%, 21h
  (21.02 h) 75.8%, 10h Gello (9.53 h) 30.0%, 1h HQ (0.97 h) 27.5%.
- Coverage of the 1h HQ policy's states (size-matched to 0.97 h, radius
  0.431 over the 12 arm joints): the six non-circular datasets cover 2.7%
  (10h Gello) to 17.4% (10h VR); 4h lightbox covers 17.2% with 32.5%
  success, so coverage does not order them either. 1h HQ (84.5%) and
  1h HQ + interventions (86.6%) are circular: the rollouts come from the
  policy trained on 1h HQ.
- Handover gap (right closes -> left opens, median [10-90%]): 0.49-0.70 s
  in the subsets of the main collection, 1.07 s [0.43, 1.97] in 10h Gello,
  1.06 s [0.86, 1.33] in 1h HQ (as in result 5) and 1.08 s in 1h HQ +
  interventions (found in 44.2% of its episodes, many of which are
  intervention segments). The two slowest-handover datasets without
  interventions have the lowest success, but so does 4h lightbox, which has
  the fastest median gap (0.49 s).
- 10h Gello has both the lowest coverage (2.7%) and a slower handover
  (1.07 s) than the main-collection subsets (0.49-0.70 s), so the
  operator-2 / Gello data is distinguishable from joint data alone. This
  does not explain its success rate: 4h lightbox also scores low (32.5%)
  with the fastest handover (0.49 s).
- Gripper holding levels differ between datasets (right 0.738 in 4h
  lightbox to 0.868 in 10h VR), so each dataset uses its own thresholds.
- Conclusion: none of hours, coverage or handover timing orders the eight
  success rates. With 8 confounded points this is descriptive only.
- Left out: the blog also reports a ninth data result, the 21h policy
  trained for 5k more steps on 1h HQ, 36/40 (90%, section 2.8). It has two
  training stages on two datasets, so it is not one training set that can be
  compared with the other eight. The 87.5% (35/40) of 1h HQ + interventions
  is for the standard box position; with diverse box positions the blog
  reports 19/40 (48%), against 21/200 (11%) for 1h HQ alone (section 2.9).
  These are the blog's numbers, not ours
  (https://dream-machines.eu/blog/pi05-fine-tuning).
- The blog does not say clearly whether the 1h HQ + interventions policy
  continued from the 1h HQ policy; we kept it because all its training data
  is one published set. The dataset page describes the run as "Fine-tuning
  π0.5 on this set", which suggests it started from π0.5
  (https://huggingface.co/datasets/DreamMachines/actuator_unboxing_1h_HQ_dagger_intv).

**9. Tray fill and placing-stage takeovers** (`analysis/12_tray_fill.py`,
`analysis/13_tray_takeovers.py`, `results/tray_fill.csv`, `results/tray_takeovers.csv`)
- Fill level = parts in the destination tray on the first top-camera frame
  of each rollout, counted by thresholding and peak finding (no model).
  Validation: the 11 hand counts are within 2 (within 1 for 90.9%, never
  too many); 82.4% of consecutive pairs within a session differ by exactly
  +1; the misses are parts at the right image edge.
- Main test (declared, Bonferroni level 0.05/11 = 0.0045): tray fill
  shows no clear link to placing-stage takeovers (onset stage >= 0.5). Median 18 vs 16
  parts, AUC 0.550 [0.462, 0.636], Mann-Whitney p = 0.32, 200 vs 40
  rollouts. Low power: only 40 rollouts have no placing-stage takeover.
  Position in the 40-episode tray round gives AUC 0.561 [0.475, 0.645],
  position in the session 0.495 [0.405, 0.593].
- Exploratory, seen after the fact across 6 groups: placing-stage takeover
  share by tray row 81.1% (row 1), 78.9% (row 2), 93.3% (row 3); by tray
  round from 65.0% (round 5) to 97.5% (rounds 2 and 4). Possible reasons for
  the round differences, none chosen: box placement (partly answered under
  "Open questions", six tray rounds), session or day, and the operator's
  threshold for stepping in, since a takeover is a human judgement.

**10. The main claim without the nearest-demo stage** (`analysis/14_stage_check.py`,
`results/stage_check.csv`, figure by `analysis/05_figure.py`)
- Reference reproduced first: 19.2% of policy frames (10 Hz) lie 50-75%
  through the task; 15.5 takeovers per policy minute there vs 2.3 elsewhere
  (ratio 6.89, 95% CI 5.50-8.65). This replaces 64.4% vs 6.6% (result 3):
  "ordinary" leaves out the 3 s before each onset, so it under-counts that
  stage.
- Phases from the grippers alone (step 7 thresholds, 0.2 s debounce):
  194 of 285 takeovers start while the right gripper alone holds the part,
  after the handover. That phase takes 18.9% of policy time and has 17.3
  takeovers per policy minute [15.4, 19.2], 9.14 times the rate elsewhere
  [7.26, 11.65]; by the rule declared before running (at least twice the
  rest, interval above 1) the concentration claim holds. A second, smaller
  group: 59 takeovers with only the left gripper holding (2.9 per minute,
  34.8% of policy time). Both grippers holding (the handover): 3 takeovers,
  0.7 per minute. 87% of right-alone policy frames lie in the old 50-75%
  band. Open mid-task (neither closed after a grasp that did not end in
  right-alone) never occurs under policy control. It does occur in 28
  rollouts (1,479 frames), always under human control
  (`analysis/16_timeline.py`).
- Coverage matched on phase and time since the phase began (0.5 s bins;
  35 of 2,850 pre-takeover frames left out): distance 0.459 [0.431, 0.489],
  support 0.554 [0.524, 0.582]. Both point to slightly better coverage
  before takeovers at the same point of the task. By the declared rule (both
  intervals inside [0.42, 0.58]) the claim that coverage makes little
  difference there came out "weakened": the support interval's upper end is
  0.582, against the 0.58 limit. For coverage between the parts of the task
  see result 16 (step 18).
  In the right-alone phase, most ordinary frames (654 of 889) come after an
  earlier takeover in the same rollout, so coverage there is compared
  mainly with driving that followed a human correction.
- Neither gripper closed (open question from result 5, answered): the
  stage-matched 17.6% (pre-takeover) and 16.5% (ordinary) are before the
  pick (85% and 65%) or after release (15% and 35%); only 1 of 6,945 such
  frames lies 50-75% through the task. They are not mid-task frames without
  a part: the stage-matched share also weights the early stages, and 15.1%
  of pre-takeover frames are before the pick. In 10 frames (5 pre-takeover,
  5 ordinary, seed 0) the top and right-wrist cameras show the right
  gripper open and empty and the left arm at the source box.

**11. Movement before placing takeovers** (`analysis/15_before_takeover.py`,
`results/before_takeover.csv`)
- Only the first right-alone phase per rollout: 194 placing takeovers in
  194 rollouts, 46 rollouts without one. Takeover time after the phase
  begins: quartiles 1.86 / 2.28 / 2.815 s (IQR 0.96 s); the policy's own
  release in the 46: 4.585 / 4.81 / 5.08 s (IQR 0.50 s). Regular takeover
  timing is not evidence of habit: the policy's own pace is even more
  regular.
- Gripper point: tool0 of the URDF, by forward kinematics. Check: at the 198
  demo handovers, left minus right tool0 is (0.003, -0.652, -0.000) m with
  SD 2.7, 2.8 and 2.5 mm per axis.
- Target slot: 3 x 15 grid per tray round fitted to the release positions,
  leave-one-out; slot = position of the rollout in its round (the demo
  dataset card: the tray is filled in a fixed order). Horizontal residual
  median 5.1-5.4 mm per round (limits 8.3-8.4 mm), largest 32.5 mm; slot
  spacing 33 mm (columns) and 37-39 mm (rows). Changed after the first
  version of this gate failed and before any measure was computed: with the
  camera count as slot and the 3D residual, medians were 52.6-115.0 mm
  against limits of 2.0-4.9 mm, because the camera count is sometimes wrong
  (e.g. 13 for episodes 13-15), which shifts every later slot.
- Comparison group: every other rollout still in its first right-alone
  phase and under policy control at t + 0.5 s (median 96). Mean over
  [t - 0.5 s, t), frames strictly before the onset. Declared tests 12-14,
  Wilcoxon vs 0.5, level 0.05/14 = 0.0036, 194 takeovers: speed 0.336
  [0.295, 0.378], p = 7.5e-12; horizontal distance 0.715 [0.677, 0.751],
  p = 5.1e-18; height 0.486 [0.449, 0.525], p = 0.43. Above 0.5 = faster /
  further from the slot / higher. Verdict by the declared rule: "visible in
  the movement" (speed and distance).
- Checks: without comparison rollouts that had an earlier takeover, speed
  0.319 [0.279, 0.361], distance 0.700 [0.662, 0.736]; target columns within
  3 (186 takeovers), speed 0.388 [0.343, 0.434], distance 0.817
  [0.779, 0.851].
- Added after the main result was seen, intervals only: same tray round
  only (160 takeovers), speed 0.234 [0.192, 0.279], distance 0.590
  [0.536, 0.640], height 0.434 [0.386, 0.481], so part of the distance
  effect reflects differences between rounds; window ending 0.26 / 0.50 /
  0.76 / 1.00 s before the onset, speed 0.358 / 0.376 / 0.413 / 0.438,
  distance 0.625 / 0.552 / 0.497 / 0.483; in real units, speed 81.1 against
  87.5 mm/s, distance 22.5 against 14.2 mm, height 49.6 against 48.5 mm;
  the step 7 joint speed 0.5-1.0 s before the onset is 0.377 [0.334, 0.418]
  against the step 13 comparison group (188 takeovers) but 0.584
  [0.554, 0.613] against the step 7 stage-matched ordinary frames (194).
- Why result 7 and this result point opposite ways: the comparison group,
  not the speed measure, and no single cause
  (`analysis/21_paper_figure_4.py`, `results/paper_figure_4.csv`; intervals
  only). Same speed, 0.5-1.0 s before the onset: 0.584 [0.554, 0.613]
  against "ordinary" frames at the same stage; 0.534 [0.505, 0.564] against
  all policy frames at that stage; 0.491 [0.461, 0.522] with every other
  attempt weighted equally (paired difference -0.043 [-0.045, -0.040]);
  0.377 [0.334, 0.418] against attempts at the same moment.
- Reading fixed before the last check: at the same stage there is no clear
  difference, and matching by stage and counting single frames cannot be
  fully separated. The last step also changes how attempts are ranked (one
  mean speed each).
- Corrected: the earlier reason, that "ordinary" leaves out most of the
  early, fast part of placing, was wrong. It passed its own rule ("ordinary"
  keeps 11.8% of the frames before 2.28 s and 17.4% after, and the arm is
  faster before), but leaving frames out explains only part of the
  difference.
- Reading: just before a placing takeover the policy moves more slowly than
  other rollouts at the same moment of the same phase, and its gripper is
  slightly further from the slot. Speed and distance are not independent
  evidence (slower means further at the same moment). The differences are
  small in real units; this is not a working alarm. Steps 7 and 8 had
  looked at speed before, but showed slower movement only in the last 0.5 s
  (0.460) and faster movement before that (0.589). Limits: a takeover
  prevents the mistake, so need cannot be shown;
  takeovers share comparison rollouts; the arm may slow while control is
  handed over, though speed is already lower in a window ending 0.5 s
  earlier; the target height carries about 6 mm of noise (release heights
  vary by 10.7 mm SD).
- Added later, in step 17 (`analysis/19_rss_before_takeover.py`,
  `results/rss_before_takeover.csv`), intervals only: comparison rollouts
  needed in the phase and under policy control at t only, not at t + 0.5 s
  (median group 140 instead of 96). Speed 0.355 [0.315, 0.395], distance
  0.676 [0.638, 0.711], height 0.498 [0.461, 0.536]. By the reading fixed
  before that run, the finding stands for speed and distance, with somewhat
  smaller values; the published numbers stay the main ones. Nearly all of
  the change comes from adding back rollouts whose own takeover was less
  than 0.5 s away (a median of 37 per takeover).
- Step 11 note: the camera tray count is wrong for some rollouts, but
  position in the tray round gives the same conclusion (AUC 0.561
  [0.475, 0.645] against 0.550 [0.462, 0.636], result 9).

**12. Who put the part down** (`analysis/16_timeline.py`,
`results/timeline.csv`, `results/timeline_summary.csv`)
- Descriptive, no test; timing only. Five stages from the grippers alone, as
  in result 10. Put down = the first release after the right gripper held
  the part alone.
- A person was in control when the part was first put down in 194 of 240
  rollouts, and the policy in 46. In all 194 placing takeovers, the person
  kept control until then.
- In 7 of the 46, a person took over afterwards and the right gripper
  released a second time under human control, so 46 is not a count of
  placements that were left alone.
- Takeovers by the stage they start in: 20 pick, 59 carry, 3 pass, 194
  place, 9 after the release. 28 rollouts have no takeover. "Carry" only
  means that the left gripper alone was closed: most of these 59 start right
  after the grasp (result 13).
- Median stage durations: pick 2.80 s, carry 6.08 s, pass 1.10 s, place
  6.01 s, after 4.04 s, human-controlled time included.
- Limits: gripper signals cannot tell a drop from a placement, and the
  rollouts are a filtered set (only those rated 3-5 were exported).

**13. Carry takeovers: not testable with this data**
(`analysis/17_carry_takeovers.py`, `results/carry_takeovers.csv`)
- Question: does result 11 also hold for the left gripper, i.e. does it move
  more slowly just before a carry takeover than in other rollouts at the
  same moment? Rules committed before the run: only takeovers at least 1.0 s
  into the first left-holding phase, at least 10 comparison rollouts, and at
  least 40 takeovers left.
- All 59 carry takeovers reproduced, each in the first left-holding phase
  with the policy in control until the onset. Time since the left gripper
  closed: quartiles 0.34 / 0.60 / 1.02 s, range 0.06-5.02 s.
- 43 of the 59 start within 1.0 s of the left gripper closing. 16 were left
  and 40 were needed, so the test was not run and no speed, progress or
  distance before a takeover was computed. The declared tests 15 and 16 do
  not count; the project stays at 14.
- The target gate passed: in 159 of 240 rollouts the policy did the whole
  handover itself, and the left tool0 at the handover lies a median 10.3 mm
  from the median of the others (limit 97.0 mm, a quarter of the 388.1 mm
  from phase start to handover).
- Exploratory, seen after Part A (timing only, no test): in the first
  left-holding phase, 13.09 takeovers per minute of policy control
  [9.43, 17.15] in the first 1.0 s (43 takeovers, 3.28 min) and 1.00
  [0.55, 1.49] in the rest (16 takeovers, 16.00 min). The 1.0 s cut was
  fixed before the run, for a different purpose (the progress window).
- Timing alone does not show the cause.

**14. RSS 2026 challenge data: not usable for this question**
(`analysis/18_rss_data_check.py`, `results/rss_data_check.csv`)
- Question: does a robot slow down before a real failure, or only before a
  person takes over?
- A check of labels and timing. No movement data was read and no test was
  run; the project stays at 14. The rules for a usable task were committed
  before the run.
- Counts are sufficient (40 of each needed). Takeovers with 1.0 s of policy
  control before: 173 battery, 67 bottle cap, 160 Hanoi. Failures of 5 s or
  longer: 124, 88, 296. No recording is behind two episodes.
- Nothing marks when a failure happens, so all three tasks fail that rule.
  The battery failures have a reward, but it changes only on the last frame
  (-1, then -2000). The last frame, or the frame where the policy was
  stopped, would only be a guess; a person may have decided to stop it.
- The subtask label is "TODO" on every frame, so the "same subtask labels"
  rule passed only on paper.
- Successes and failures were recorded on almost completely different days
  (days in both: 0 battery, 1 bottle cap, 0 Hanoi), and the policy version
  is not given: unclear for all three tasks.
- In the bottle-cap task, 27 of 91 failures were last under human control
  before the end or reset (1 of 125 battery, 0 of 296 Hanoi), although the
  dataset card says failures have no such switches. Counted after the first
  run; no rule changed.
- 151 of 164 battery successes have lengths that are multiples of 1000
  frames. Timestamps equal frame number / 60 in every episode, so they
  cannot show whether a recording was cut.
- The dataset was made for a different purpose, post-training robot
  policies, and this check says nothing about its value for that.

**15. Speed before takeovers on RSS 2026 data: not testable with this data and method**
(`analysis/19_rss_before_takeover.py`, `results/rss_before_takeover.csv`)
- Question: does the robot also move more slowly just before a takeover on
  another robot and three other tasks? Part B, which would have answered it,
  was never run, so we do not know. Its declared tests do not count; the
  project stays at 14.
- Method: first takeover of each success episode; same moment = same history
  of gripper events and same time since the last one; speed of all 12 arm
  joints together. Rules committed before any RSS movement data was read.
- Known-answer check passed: with the same code, the Dream Machines rollouts
  give 0.329 [0.280, 0.380] for 128 first placing takeovers.
- Start poses passed: 99.4% (battery), 99.1% (bottle cap) and 100% (Hanoi)
  of episodes start within 0.2 rad of the median pose.
- Takeovers left, 40 needed: battery 30 of 128, bottle cap 27 of 48, Hanoi
  63 of 108. Dropped because fewer than 10 comparisons were found (48, 19,
  24), the window crossed a gripper event (43, 2, 21) or there was no event
  yet (7, 0, 0).
- Blank check on episodes without human control: battery 0.485
  [0.425, 0.547], bottle cap 0.481 [0.443, 0.517], both pass; Hanoi 0.463
  [0.443, 0.485], fails.
- Hanoi with comparisons needed at t only, same moments: 0.476
  [0.456, 0.498]. The t + 0.5 s rule adds -0.013 [-0.016, -0.010], about a
  third of the shift. Possible causes of the rest, read from the code and
  NOT tested:
  - a. The 10 moments are averaged per episode first, so episodes with few
    usable moments count more per moment. With every usable moment weighted
    equally, the t-only check would be 0.5 by construction, but only if b
    were fixed as well.
  - b. For the blank episode a gripper event counts only once it has lasted
    0.2 s before the moment; for the comparisons events come from their
    whole first policy stretch. A new event in the last 0.2 s is therefore
    missed on one side only.
- Seen afterwards, nothing changed: battery's left gripper starts at about
  0.743 in 82 of 164 episodes and at about 0.998 in the other 82, and the
  threshold is 0.750. Small movements could create false events and split
  the comparison groups.
- Limits: joint speed is not gripper speed in mm/s; the success folder is a
  filtered set; people decide when to take over, so need could not be shown;
  with about 40 takeovers only a large effect could have been seen.

**16. Coverage at the same moment, and per part of the task**
(`analysis/23_coverage_same_moment.py`, `results/coverage_same_moment.csv`;
step 18, intervals only, no test)
- Same moment, 194 placing takeovers: distance 0.489 [0.446, 0.531], support
  0.508 [0.466, 0.550]. By the rule fixed before running, no difference that
  matters. This does not show that placing is well covered.
- Support leans slightly towards less covered in two checks: window 0.5 s
  earlier 0.457 [0.418, 0.498], and same stage with attempts weighted equally
  0.443 [0.411, 0.475]. Distance shows no clear difference in either (0.537
  [0.495, 0.578] and 0.511 [0.472, 0.548]). The second uses the nearest-demo
  stage, so it cannot decide alone.
- Per part of the task (added after the results above were seen): placing
  after its first 1.0 s is the least covered part, with median support 1.8
  against 4.6 to 32.5 elsewhere, and distance 0.376 against 0.292 to 0.365.
  It has 188 of 285 takeovers, 26.0 per policy minute [22.6, 29.8].
- The 1.0 s split was chosen after seeing that coverage thins during placing.
  Placing as a whole has the lowest support (3.2) but not the highest
  distance (0.359, against 0.365 with only the left gripper holding).
- The demos themselves also have few other demos nearby in placing, so the
  thinness is not simply the policy leaving the demos. Their numbers cannot
  be compared directly with the policy's: policy frames stop at the takeover,
  usually about 2.3 s into placing, while the demos continue to the slot.
- Limit: a pattern over a few phases. It cannot show that thin coverage
  causes takeovers, because placing differs from the other parts in other
  ways too, such as the precision it probably needs.
- Replaces the earlier claim "no sign that takeovers happen where the
  demonstrations are thin", which holds only at the same point of the task,
  not between the parts of the task.

## Next steps

- Recordings mark when a person took over, but not why. Asking the person
  for a short reason could be tested.
- Gripper-position view of coverage via the robot URDF, instead of equal
  weighting of joints.

## Open questions

- The blog locates most failures at the handover. In its own figures
  (section 2.11, https://dream-machines.eu/blog/pi05-fine-tuning), of 40
  evaluations of a policy trained without the pretrained pi0.5 weights
  (PaliGemma backbone only), 7 failed to grasp the actuator and 29 of the
  remaining 33 failed during the handover (the blog's numbers, not ours).
  The blog also says that policy's "handover mode resembles the one of
  operator 2" (the blog's claim). In our measures, 10h Gello (operator 2)
  has the slowest handover of the main-collection subsets (1.07 s vs
  0.49-0.70 s, `results/datasets.csv`). Does slower, operator-2-style
  handover data make the handover harder for a policy to learn?
  Our takeovers come after the handover: at 1 s before onset the median
  takeover already has the left gripper open (state 0.002) and the right
  gripper holding the part (0.866) (`results/handover.csv`), with the part
  above the slot. Why the
  difference? Possible reasons: a different policy, evaluation failures vs
  predicted failures (HG-DAgger takeovers), or how "handover failure" is
  defined.
- What differed between the six tray rounds of the rollouts? The
  placing-stage takeover share ranges from 65.0% to 97.5% between rounds
  (`results/tray_takeovers.csv`). A question for Dream Machines.
  Partial answer, box position: their dataset page says the first tray was
  at the evaluation position and the other five had varied box positions and
  orientations
  (https://huggingface.co/datasets/DreamMachines/actuator_unboxing_1h_HQ_dagger_intv).
  Placing takeovers in the first right-alone phase were 31 of 40 in the
  first round, and 24, 39, 34, 40 and 26 of 40 in the others
  (`results/before_takeover.csv`). The first round is inside the range of
  the others, so box position alone does not clearly explain the
  differences. This assumes the rollouts are stored in recording order.
  Session or day and the operator's threshold for stepping in stay open.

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
