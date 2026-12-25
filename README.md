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

Most takeovers happen where the demonstrations are thinnest: in placing,
after its first second. That part has the fewest demonstrations nearby
(median 1.8 of 198, against 4.6 to 32.5 in the other parts of the task), the
largest distance to them, and 26.0 takeovers per policy minute (95% interval
22.6 to 29.8). The split at one second was chosen after seeing that coverage
thins during placing. Placing as a whole also has the fewest demonstrations
nearby (3.2), but not the largest distance. This is a pattern over a few
phases and cannot show that thin coverage causes takeovers, because placing
differs from the other parts in other ways too, such as the precision it
probably needs.

Within placing, we find no difference in coverage that matters between
attempts about to be taken over and other attempts at the same moment: mean
percentile 0.489 for distance to the demonstrations (0.446 to 0.531) and
0.508 for the number nearby (0.466 to 0.550). Matched by point of the task
instead, over all takeovers, the shifts are small and go both ways.

Just before a placing takeover the policy moves more slowly than other
rollouts at the same moment of the same phase, and its gripper is slightly
further from the slot. Over the last 0.5 s before the onset, the takeover's
percentile among rollouts still under policy control is 0.336 for speed
(95% interval 0.295 to 0.378) and 0.715 for horizontal distance to the slot
(0.677 to 0.751), 194 takeovers. This is measured against attempts at
the same moment. Against all frames at the same task stage, with every
attempt weighted equally, there is no clear difference in speed 0.5-1.0 s
before the takeover (0.491, 0.461 to 0.522). Within the same tray round,
speed stays low (0.234, 0.192 to 0.279) but the distance effect shrinks a
lot (0.590, 0.536 to 0.640), so part of it reflects differences between
rounds. Speed and
distance are not independent evidence: an arm that moves more slowly is, at
the same moment, further from its slot. The differences are small in real
units (median 81.1 against 87.5 mm/s, 22.5 against 14.2 mm), so this is not
a working alarm.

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
so it matches the baseline. All of these compare states at the same point of
the task. They do not say which parts of the task are well covered; step 18
does.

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
the claim that coverage makes little difference at the same point of the
task came out "weakened": the support interval's upper end is 0.582, against
the 0.58 limit. Coverage does differ between the parts of the task (step 18).

The 0.05/8 = 0.00625 Bonferroni level applies to the 8 tests in this table.
It was set after the tests were run. Two of them passed it, but they point in
opposite directions: in A, pre-takeover states are closer to the
demonstrations (distance, p = 0.0061); in C, fewer demonstrations are nearby
(support, p = 0.0047). So we do not see a stable pattern.
Read the intervals, not individual p-values.
The project has run 14 tests in total so far: the 8 in this table, one each
in steps 8, 9 and 11, and three in step 13, each reported against a
Bonferroni level for the tests run up to that point. The level for the 8
tests in this table was applied after they were run; six tests (steps 8, 9,
11 and the three in step 13) declared theirs (0.05/9, 0.05/10, 0.05/11 and
0.05/14) before running. Step 14 is descriptive, step 15 stopped before
its two declared tests, step 16 only checked labels and timing, and step 17
stopped before its declared tests, so none of them adds a test. Step 18 is
descriptive too.

## Movement before placing takeovers (step 13)

From `analysis/15_before_takeover.py`, `results/before_takeover.csv`. Only
the first right-alone phase of each rollout. For a placing takeover at time
t after that phase began, the comparison group is every other rollout still
in its first right-alone phase and under policy control at t + 0.5 s
(median 96 rollouts). Each measure is the mean over [t - 0.5 s, t), frames
strictly before the onset, for the right gripper's tool point (tool0 of the
DK1 follower URDF, forward kinematics). The target slot comes from a 3 x 15
grid fitted per tray round to the release positions, leaving out the rollout
being measured. Tests 12-14, two-sided Wilcoxon signed-rank against 0.5,
level 0.05/14 = 0.0036, declared before running; 194 takeovers.

| Measure | Mean percentile | 95% CI | Wilcoxon p | Above 0.5 means |
|---|---:|---|---:|---|
| speed (backward difference over 0.1 s) | 0.336 | [0.295, 0.378] | 7.5e-12 | faster than the comparison group |
| horizontal distance to the slot | 0.715 | [0.677, 0.751] | 5.1e-18 | further from the slot |
| height above the slot | 0.486 | [0.449, 0.525] | 0.43 | higher above the slot |

By the rule declared before running (p below the level and a mean at least
0.08 from 0.5), the verdict is "visible in the movement", for speed and
distance.

Added later, in step 17 (`analysis/19_rss_before_takeover.py`,
`results/rss_before_takeover.csv`; intervals only): the same 194 takeovers,
with comparison rollouts that only need to be in the phase and under policy
control at t, not at t + 0.5 s. The numbers above stay the main ones, as
declared in advance.

| Measure | As published (median group 96) | Needed at t only (median group 140) |
|---|---|---|
| speed | 0.336 [0.295, 0.378] | 0.355 [0.315, 0.395] |
| horizontal distance to the slot | 0.715 [0.677, 0.751] | 0.676 [0.638, 0.711] |
| height above the slot | 0.486 [0.449, 0.525] | 0.498 [0.461, 0.536] |

The finding stands, with somewhat smaller values for speed and distance.
Nearly all of the change comes from adding back rollouts whose own takeover
was less than 0.5 s away.

Checks, intervals only, no tests:
- Comparison group without rollouts that had an earlier takeover: speed
  0.319 [0.279, 0.361], distance 0.700 [0.662, 0.736].
- Comparison group limited to target columns within 3 of the takeover's
  (186 takeovers): speed 0.388 [0.343, 0.434], distance 0.817 [0.779, 0.851],
  so slot distance does not explain the distance effect.
- Added after the main result was seen:
  - same tray round only (minimum group 5; 160 takeovers): speed 0.234
    [0.192, 0.279], distance 0.590 [0.536, 0.640], height 0.434
    [0.386, 0.481];
  - window ending 0.26, 0.50, 0.76 and 1.00 s before the onset (191, 188,
    182 and 167 takeovers): speed 0.358, 0.376, 0.413, 0.438; distance
    0.625, 0.552, 0.497, 0.483;
  - real units, median over takeovers against the median of the comparison
    group medians: speed 81.1 against 87.5 mm/s, distance 22.5 against
    14.2 mm, height 49.6 against 48.5 mm;
  - the step 7 joint speed 0.5-1.0 s before the onset: 0.377 [0.334, 0.418]
    against the step 13 comparison group (188 takeovers), but 0.584
    [0.554, 0.613] against the step 7 stage-matched "ordinary" frames (194).

Why steps 7/8 and step 13 point opposite ways: the comparison group, not
the speed measure. No single cause explains it. For the same speed
0.5-1.0 s before the onset (`analysis/21_paper_figure_4.py`,
`results/paper_figure_4.csv`; intervals only):

| Compared with | Speed percentile |
|---|---|
| "ordinary" frames at the same task stage (steps 7/8) | 0.584 [0.554, 0.613] |
| all policy frames at the same stage | 0.534 [0.505, 0.564] |
| the same, every attempt weighted equally | 0.491 [0.461, 0.522] |
| attempts at the same moment (step 13) | 0.377 [0.334, 0.418] |

Leaving frames out and counting single frames, so that attempts with more
frames in a stage count more, both make the takeover look faster. Without
them there is no clear difference at the same stage. The slowing appears
only against attempts at the same moment. What stays unclear is how much of
that last step comes from matching by moment, because it also ranks one mean
speed per attempt.

Corrected: this section first said that "ordinary" leaves out most of the
early, fast part of placing, and that this explains the difference. That
reason was wrong. "Ordinary" leaves out most frames both before and after
2.28 s (88% and 83%), and leaving frames out explains only part of the
difference.

Step 13 stays the main result: it was declared in advance, compares attempts
at the same moment and counts each attempt once. The step 7/8 pattern should
not be read as "the arm speeds up before a takeover".

Regular takeover timing is not evidence of habit: takeovers come 1.86 /
2.28 / 2.815 s (quartiles) after the phase begins, IQR 0.96 s, but the
policy's own release in the 46 rollouts without a placing takeover is even
more regular, IQR 0.50 s.

Validity gates, run before the measures: forward kinematics gives a nearly
constant offset between the two tool points at the 198 demo handovers (SD
2.7, 2.8 and 2.5 mm per axis); the slot grid's leave-one-out horizontal
residual has a median of 5.1-5.4 mm per round against limits of 8.3-8.4 mm
(a quarter of the smaller slot spacing), largest 32.5 mm. The slot rule and
the gate were changed after the first version of the grid gate failed, and
before any of the three measures was computed. The first version took the
slot from the camera tray count and used the 3D residual: medians 52.6-115.0
mm against limits of 2.0-4.9 mm in all six rounds.

## Coverage at the same moment (step 18)

From `analysis/23_coverage_same_moment.py`,
`results/coverage_same_moment.csv`. Intervals only, no test. Step 13's 194
placing takeovers and comparison groups, with the coverage measures of
step 3. Less covered means distance above 0.5 or support below 0.5.

| Comparison | n | Distance | Support |
|---|---:|---|---|
| **same moment (main)** | 194 | 0.489 [0.446, 0.531] | 0.508 [0.466, 0.550] |
| a. group needed only at t | 194 | 0.493 [0.450, 0.535] | 0.504 [0.462, 0.545] |
| b. same tray round | 160 | 0.472 [0.418, 0.522] | 0.525 [0.473, 0.575] |
| c. window 0.5 s earlier | 188 | 0.537 [0.495, 0.578] | 0.457 [0.418, 0.498] |
| d. same stage, attempts weighted equally | 194 | 0.511 [0.472, 0.548] | 0.443 [0.411, 0.475] |

By the rule fixed before running (both main intervals inside [0.42, 0.58]),
there is no difference that matters. In c and d, support leans slightly
towards less covered, while distance shows no clear difference. Check d
cannot decide alone, because its stage comes from the same nearest-demo
lookup as the distance.

This does not show that placing is well covered: both sides of the
comparison are equally far into placing. Check f, added after these results
were seen, compares the parts of the task (phases from the grippers alone,
frames under policy control, median [quartiles] over attempts):

| Part of the task | Support | Distance | Takeovers | Per policy minute [95% CI] | Demos' own support |
|---|---|---|---:|---|---|
| before the pick | 32.5 [29.0, 35.7] | 0.302 [0.281, 0.325] | 20 | 1.8 [1.1, 2.6] | 25.7 [19.3, 29.9] |
| left gripper holding | 4.6 [3.3, 5.5] | 0.365 [0.337, 0.394] | 59 | 2.9 [2.2, 3.6] | 1.2 [0.5, 2.2] |
| both holding | 9.3 [6.2, 11.9] | 0.292 [0.260, 0.323] | 3 | 0.7 [0.0, 1.6] | 2.5 [0.9, 5.2] |
| placing, first 1.0 s | 5.0 [3.7, 6.4] | 0.336 [0.320, 0.354] | 6 | 1.5 [0.5, 2.8] | 1.7 [0.7, 3.0] |
| **placing, after 1.0 s** | 1.8 [1.1, 2.7] | 0.376 [0.343, 0.420] | 188 | 26.0 [22.6, 29.8] | 0.3 [0.1, 0.9] |
| placing, whole (no split) | 3.2 [2.3, 4.0] | 0.359 [0.339, 0.384] | 194 | 17.3 [15.4, 19.2] | 0.8 [0.5, 1.2] |
| after the release | 25.9 [20.9, 32.1] | 0.345 [0.307, 0.389] | 9 | 0.8 [0.3, 1.3] | 18.7 [10.4, 22.8] |

After its first second, placing has the lowest support and the highest
distance of all parts. The 1.0 s split was chosen after seeing that coverage
thins during placing. Without the split, placing still has the lowest
support, but the part with only the left gripper holding is slightly further
from the demonstrations (0.365 against 0.359).

The last column compares each demonstration with the other demonstrations
only. They also have few others nearby in placing, so the thinness is not
simply the policy leaving the demonstrations. The two support columns cannot
be compared directly there: policy frames stop at the takeover, usually
about 2.3 s into placing, while the demonstrations continue to the slot.

This is a pattern over a few phases. It cannot show that thin coverage
causes takeovers, because placing differs from the other parts in other ways
too, such as the precision it probably needs.

Limits: 194 of the 285 takeovers in the same-moment comparison; joint and
gripper positions only, not images; with one or two demonstrations nearby,
support has little room to show a difference; the robot is also slower and
further from its slot, so a difference could come from being at another point
of the path.

## Who put the part down (step 14)

From `analysis/16_timeline.py`, `results/timeline.csv` (one row per
takeover, timing only) and `results/timeline_summary.csv`. Descriptive, no
test. Put down = the first release after the right gripper held the part
alone.

A person was in control when the part was first put down in 194 of 240
rollouts, and the policy in 46. In all 194 placing takeovers, the person
kept control until then. In 7 of the 46, a person took over afterwards and
the right gripper released a second time under human control.

Takeovers by the stage they start in: 20 pick, 59 carry, 3 pass, 194 place,
9 after the release. "Carry" only means that the left gripper alone was
closed: most of these 59 start right after the grasp (step 15).

## Carry takeovers (step 15): not testable with this data

From `analysis/17_carry_takeovers.py`, `results/carry_takeovers.csv`. We
asked whether step 13's result also holds for the left gripper: does it move
more slowly just before a carry takeover than in other rollouts at the same
moment? The rules were committed before the run, and they needed at least 40
takeovers with 1.0 s or more of the phase before them.

All 59 carry takeovers were reproduced, but 43 of them start within 1.0 s of
the left gripper closing (median 0.60 s). That left 16, so the test was not
run and no movement before these takeovers was computed. The question is not
testable with this data.

Exploratory, seen after that count (timing only, no test): takeovers per
minute of policy control while the left gripper first holds the part.

| Part of the phase | Takeovers | Policy minutes | Per minute | 95% CI |
|---|---:|---:|---:|---|
| first 1.0 s | 43 | 3.28 | 13.09 | [9.43, 17.15] |
| rest of the phase | 16 | 16.00 | 1.00 | [0.55, 1.49] |

The 1.0 s cut was fixed before the run, but for a different purpose (the
window of a progress measure). Timing alone does not show the cause.

## A second dataset (step 16): not usable for this question

From `analysis/18_rss_data_check.py`, `results/rss_data_check.csv`. Does a
robot slow down before a real failure, or only before a person takes over?
To ask this we need recordings of real failures, so we checked the public
Phase 1 dataset of the RSS 2026 post-training challenge (three tasks). This
was a check of labels and timing: no movement data was read and no test was
run. The rules for a usable task were committed before the run.

| Task | Takeovers with 1.0 s of policy control before | Failures of 5 s or longer | Moment of failure marked |
|---|---:|---:|---|
| insert-mouse-battery | 173 | 124 | no |
| seal-water-bottle-cap | 67 | 88 | no |
| tower-of-hanoi-game | 160 | 296 | no |

There are enough takeovers and failures (we asked for 40 of each), but the
question cannot be answered here:

- Nothing marks when a failure happens. The last frame, or the frame where
  the policy was stopped, would only be a guess.
- The subtask label is "TODO" on every frame. Our "same subtask labels" rule
  therefore passed only on paper.
- Successes and failures were recorded on almost completely different days
  (one shared day, in one task), and the policy version is not given. A
  difference between them could come from the policy or the day.

In the bottle-cap task, 27 of 91 failures were last under human control
before the end or reset, although the dataset card says failures have no such
switches.

The dataset was made for a different purpose, post-training robot policies,
and this check says nothing about its value for that.

## Speed before takeovers on a second robot (step 17): not testable with this data and method

From `analysis/19_rss_before_takeover.py`, `results/rss_before_takeover.csv`.
Does the robot also move more slowly just before a takeover on another robot
and three other tasks? We used the successful episodes of the same RSS 2026
dataset. The plan was to compare joint speed at the same moment: the same
history of gripper events, and the same time since the last one. All rules were
committed before any movement data was read.

First we checked the method (part A). No task passed every check, so the
comparison itself (part B) was never run. **We do not know whether the robot
slows down before takeovers in this data.**

| Task | Takeovers left (40 needed) | Blank check: speed percentile, 95% CI | Result |
|---|---:|---|---|
| insert-mouse-battery | 30 | 0.485 [0.425, 0.547] | too few takeovers |
| seal-water-bottle-cap | 27 | 0.481 [0.443, 0.517] | too few takeovers |
| tower-of-hanoi-game | 63 | 0.463 [0.443, 0.485] | blank check failed |

- Known-answer check, passed: on the Dream Machines rollouts the same code
  finds the step 13 slowing, 0.329 [0.280, 0.380] (128 first takeovers).
- Blank check: random moments of episodes without human control should give
  about 0.5. Hanoi's came out slightly slow. Our rule that comparisons must
  last until t + 0.5 s explains about a third of that shift (0.013 of
  0.037). The rest is unexplained; [RESEARCH.md](RESEARCH.md) lists two
  possible causes, not tested.
- Seen afterwards: the battery task's left gripper starts at about 0.743 in
  82 of 164 episodes, just below our threshold of 0.750, and at about 0.998
  in the others. Small movements could create false gripper events there and
  split the comparison groups. Nothing was changed.

Limits: joint speed is not gripper speed in mm/s; the success folder is a
filtered set; people decide when to take over, so this could not show that a
takeover was needed; and with about 40 takeovers only a large effect could
have been seen.

## What else we checked

- Handover: in the rollouts the right-close to left-open gap is 1.10 s (median, 237 rollouts), matching the demos' 1.06 s (198 demos); takeovers come after the handover, not during it (`analysis/06_handover.py`, `results/handover.csv`).
- Release: 2.5% of 285 takeovers follow a right-gripper release in the 2 s before, against 2.6% expected at the same stage in ordinary driving (difference -0.2%, 95% CI -1.2% to +0.8%; Wilcoxon p = 0.43, declared main test) (`analysis/08_release.py`, `results/release.csv`).
- Exploratory pattern, not a tested claim: the right arm moves faster than ordinary driving at the same stage from 2 s to 0.5 s before a takeover (speed percentile 0.589) and slower in the last 0.5 s (0.460) (`analysis/07_hesitation.py`, `analysis/08_release.py`, `results/release.csv`). This should not be read as "the arm speeds up before a takeover". Step 13 finds it slower, and the difference comes from the comparison group, not the speed measure: with the same step 7 speed 0.5-1.0 s before the onset, the takeover's percentile is 0.584 [0.554, 0.613] against stage-matched ordinary frames but 0.377 [0.334, 0.418] against rollouts at the same moment of the same phase (`results/before_takeover.csv`). No single cause explains this: the percentile is 0.534 [0.505, 0.564] against all policy frames at the same stage, and 0.491 [0.461, 0.522] when every attempt is also weighted equally (`results/paper_figure_4.csv`). An earlier version gave the frames that "ordinary" leaves out as the reason; that was wrong and was corrected after this check (see step 13).
- Across the eight training sets behind the blog's success rates (descriptive, no test): none of hours, coverage of the policy's states or handover timing orders the eight success rates; e.g. 1h HQ + interventions (1.69 h) reaches 87.5% and 10h Gello (9.53 h) 30.0%. With 8 confounded points this is descriptive only (`analysis/10_dataset_measures.py`, `results/datasets.csv`). The blog also reports a ninth data result, which we left out: the 21h policy trained for 5k more steps on 1h HQ, 36/40 (90%, [section 2.8](https://dream-machines.eu/blog/pi05-fine-tuning)). It has two training stages on two datasets, so it is not one training set that can be compared with the other eight. The 87.5% (35/40) of 1h HQ + interventions is for the standard box position; with diverse box positions the blog reports 19/40 (48%), against 21/200 (11%) for 1h HQ alone ([section 2.9](https://dream-machines.eu/blog/pi05-fine-tuning#dagger)). These are the blog's numbers, not ours.
- Tray fill (step 11, declared main test): the number of parts already in the destination tray, counted on the first top-camera frame, shows no clear link to a placing-stage takeover (AUC 0.550 [0.462, 0.636], Mann-Whitney p = 0.32, level 0.0045; only 40 rollouts without one, so power is low). The camera tray count is wrong for some rollouts (e.g. 13 for episodes 13-15, found in step 13), but position in the tray round gives the same conclusion (AUC 0.561 [0.475, 0.645] against 0.550 [0.462, 0.636]). Exploratory, seen after the fact: the placing-stage takeover share ranges from 65.0% to 97.5% between the six tray rounds (`analysis/13_tray_takeovers.py`, `results/tray_takeovers.csv`).
- Open questions are in [RESEARCH.md](RESEARCH.md).

## Reproduce

Requires [uv](https://docs.astral.sh/uv/). `meta/info.json`, the parquet
tables and, for step 11, the rollouts' top-camera videos are
downloaded to the Hugging Face cache; nothing from the videos is committed.
Steps 13, 15 and 17 download the robot URDF at a pinned commit to
`~/.cache/robot_data_quality/`.
The paper figures need the free font package `fonts-liberation`.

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
uv run python analysis/15_before_takeover.py    # writes results/before_takeover.csv
uv run python analysis/16_timeline.py           # writes results/timeline.csv, results/timeline_summary.csv
uv run python analysis/17_carry_takeovers.py    # writes results/carry_takeovers.csv
uv run python analysis/18_rss_data_check.py     # writes results/rss_data_check.csv (downloads about 356 MB of tables)
uv run python analysis/19_rss_before_takeover.py  # writes results/rss_before_takeover.csv
uv run python analysis/20_paper_figure_3.py     # writes results/paper_figure_3.pdf and .png
uv run python analysis/21_paper_figure_4.py     # writes results/paper_figure_4.csv
uv run python analysis/22_paper_figure_4_plot.py  # writes results/paper_figure_4.pdf and .png
uv run python analysis/23_coverage_same_moment.py  # writes results/coverage_same_moment.csv
uv run python analysis/24_paper_figure_1.py     # writes results/paper_figure_1.pdf and .png
uv run python analysis/25_paper_figure_2.py     # writes results/paper_figure_2.pdf and .png
uv run python analysis/26_paper_table_1.py      # writes results/paper_table_1.tex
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

Step 16 (labels and timing) and step 17 (also joint and gripper states;
`src/robot_data_quality/rss.py`). Source: the official dataset,
[Posttraining-RFM-RSS2026/Challenge-phase1-dataset](https://huggingface.co/datasets/Posttraining-RFM-RSS2026/Challenge-phase1-dataset)
(commit `71c595336c336b50afb08ebb17c206d8625b5606`), CC BY-NC 4.0. We used a
copy of it,
[Cocoyawn32/Challenge-phase1-dataset](https://huggingface.co/datasets/Cocoyawn32/Challenge-phase1-dataset)
at commit `556506262139557297a0ba6af8a745816ad5502b`. The 1,013 files we used
have the same checksums in both (checked on 2026-12-25).

Robot model: `urdf/follower/TRLC-DK1-Follower.urdf` from
[robot-learning-co/trlc-dk1](https://github.com/robot-learning-co/trlc-dk1)
at commit `12f5368aefd0381461f2c7ffbb5611b4e8c90de9`
(`src/robot_data_quality/kinematics.py`).

## Limits

- One task, one policy: the result may not carry over to other tasks or policies.
- With eight partly nested training sets and 40 to 120 evaluation rollouts
  each (the blog's numbers), the comparison of training sets cannot show
  what predicts success.
- Joint states for coverage: coverage is measured on the 14 standardised
  joint positions, which weights every joint equally; no gripper-position
  (URDF) view of coverage yet (step 13 uses the URDF only for its movement
  measures, step 15 only for its handover point). Images are used only to count parts in the tray and for
  spot checks.
- Gripper phases cannot tell a drop from a placement: a part dropped while
  carrying counts as "after release", and as "put down" in step 14.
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
- Box position was not the same in all rollouts: the first tray was at the
  evaluation position, the other five had varied box positions and
  orientations ([dataset page](https://huggingface.co/datasets/DreamMachines/actuator_unboxing_1h_HQ_dagger_intv)).
  Step 13's same-round check covers differences between rounds: speed 0.234
  [0.192, 0.279], distance 0.590 [0.536, 0.640]
  (`results/before_takeover.csv`).
- Takeovers mark predicted failures: in HG-DAgger a person intervenes when
  the policy is about to fail, so a takeover is a judgement, not an observed failure.
  Dream Machines say they "intervened whenever the policy was about to make
  a mistake" (their words, [blog section 2.9](https://dream-machines.eu/blog/pi05-fine-tuning#dagger)).
- Step 13: a takeover prevents the mistake, so the data cannot show whether
  it was needed. Joint data cannot show a tilted part; cameras could.
- Step 13: takeovers share comparison rollouts, so their percentiles are not
  fully independent.
- Step 13: the arm may slow while control is handed to the person, although
  speed is already lower in a window ending 0.5 s earlier (0.376
  [0.333, 0.418]).
- Step 13: the target height carries about 6 mm of noise (leave-one-out
  height residual median 5.9 mm; release heights vary by 10.7 mm SD), so a
  small height difference could be missed.
- Step 13: steps 7 and 8 had already looked at speed before takeovers, but
  showed slower movement only in the last 0.5 s (0.460) and faster movement
  before that (0.589), against a different comparison group.
- The bootstrap intervals resample rollouts only; they do not include the
  variation of the ordinary reference frames.
- The rollouts' right gripper holds at about 0.87 and the demos' at about
  0.82, a calibration difference between the datasets. Gripper thresholds
  are set at half the demo level to stay clear of it.
- Filtered rollouts: the rollout export kept only rollouts rated 3-5
  (`dm_export_selection` in `meta/info.json`), and at least 15 rollouts are
  missing from inside the 7 recording sessions (`analysis/11_rollout_sessions.py`),
  so all results are on a filtered set, including the 194 and 46 of step 14.

## Acknowledgement and license

Idea suggested by Dream Machines (Zurich); built independently on their
public dataset and robot URDF.

Robot URDF: TRLC-DK1 follower, robot-learning-co/trlc-dk1 (Apache-2.0),
downloaded at run time and not included in this repository.

The unboxing data belongs to Dream Machines; this repository contains only
code, derived numbers and figures.

Steps 16 and 17 use the
[RSS 2026 challenge Phase 1 dataset](https://huggingface.co/datasets/Posttraining-RFM-RSS2026/Challenge-phase1-dataset)
under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), read
from a copy (see [Data](#data-pinned-revisions)). We
publish only derived numbers from it (counts, times and summary values), not
its data. Citation, as given on
the dataset card:

```bibtex
@misc{posttraining_robotics_2026,
  title        = {Post-Training for Robotics Foundation Models Dataset and Challenge},
  author       = {Zhang, Shiduo and Wang, Yue and Chang, Haonan and Zhao, Hang and
                  Liu, Yicheng and Guizilini, Vitor and Bobu, Andreea and Wagenmaker, Andrew and
                  Dixit, Anushri and Yu, Chao and Shah, Dhruv and Simchowitz, Max},
  year         = {2026},
  howpublished = {RSS 2026 Workshop \& Challenge},
  url          = {https://posttraining-for-robotics.github.io}
}
```

Code licensed under Apache-2.0 (see [LICENSE](LICENSE)).
