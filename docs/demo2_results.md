# Demo 2 results (Dec 2026)

Everything here comes from `python scripts/demo2.py <Mendeley keypoints> results/demo2`, run on the real
RTMPose-x keypoints of the 8 Mendeley Taegeuk reference performances (front + side camera each).

## 1. All eight Taegeuk forms, scored

The demonstrators perform correctly, so every point PoomScore takes off here is a false alarm. Stance ranges
are either the textbook values in `config/stances.yaml` or learned from the other seven forms (median +/- 2
robust SDs), so no form is scored with ranges learned from itself.

![Accuracy per form](figures/forms_accuracy.png)

| Form | Stops scored | Textbook ranges | Learned ranges (k=2) | Deductions left (learned) |
|---|---|---|---|---|
| Taegeuk 1 | 15 | 3.8 | 3.9 | 1 |
| Taegeuk 2 | 17 | 3.8 | 3.8 | 2 |
| Taegeuk 3 | 18 | 3.6 | 4.0 | 0 |
| Taegeuk 4 | 12 | 3.1 | 3.6 | 2 |
| Taegeuk 5 | 15 | 2.8 | 3.1 | 3 |
| Taegeuk 6 | 17 | 3.2 | 3.9 | 1 |
| Taegeuk 7 | 21 | 2.1 | 2.6 | 10 |
| Taegeuk 8 | 20 | 2.0 | 3.1 | 5 |

Learning the ranges halves the false alarms (48 -> 24 deductions over 135 stops). Taegeuk 7 keeps the most: its
false alarms are on beom-seogi and kkoa-seogi, stances that appear in at most one other form, so there is
little to learn their ranges from, and on moves 16-17, where the form file may itself be wrong (to check).

## 2. Does it catch mistakes? Error injection on real keypoints

`poomscore/validate.py` writes one known mistake into a copy of a real performance's keypoints (front foot slid
back 30% or 50%, or both feet turned 180 deg), scores the copy, and checks for a deduction at that move. 21-24
mistakes of each type per setting, spread over all eight forms.

![Catch rate vs false alarms](figures/validation_operating_points.png)

| Stance ranges | False alarms / 100 correct stops | 30% too short | 50% too short | Feet turned 180 deg |
|---|---|---|---|---|
| Textbook | 35.6 | 20/21 (95%) | 18/21 (86%) | 14/21 (67%) |
| Learned + own-stance check (20%) | 30.9 | 15/24 (62%) | 20/24 (83%) | 14/24 (58%) |
| Learned, k=2 | 17.8 | 6/24 (25%) | 17/24 (71%) | 14/24 (58%) |
| Learned, k=3 | 11.8 | 1/24 (4%) | 7/24 (29%) | 14/24 (58%) |

- **The trade-off is the result.** Narrow ranges catch most short stances but deduct about one correct stop in
  three; wide ranges rarely false-alarm but miss all but the largest errors. No single setting is good enough to
  replace a judge yet; the textbook setting works as a review tool (it flags nearly every short stance), the
  k=2 setting as a scorer.
- **Why:** on correct stops the measured stance length varies about 11% around the athlete's own typical value,
  but 10% of stops are measured 50%+ off. Those outliers are measurement problems (stance line measured 40+
  deg away from the move's direction), not the athlete.
- **Tried and rejected:** skipping stops whose stance line is far off its direction, or whose feet are far apart
  sideways. Both removed as many real catches as false alarms, because a shortened stance with a normal sideways
  gap also has a steeper line between the feet.
- **Direction (feet turned 180 deg) is caught 58-67% of the time** at every setting: it depends on the toe
  points, which are missing or unclear in about a third of stops.

## 3. Demo: three planted mistakes in Taegeuk 2

Short stance at move 2, feet reversed at move 4, very short stance at move 8, written into the real keypoints.

| Move | Planted | Found (learned ranges, k=2) |
|---|---|---|
| 2 | stance 30% too short | S01 -0.1 at 0:03.00 |
| 4 | feet turned 180 deg | D02 -0.3 at 0:05.23 |
| 8 | stance 50% too short | S01 -0.1 at 0:10.87 |

All three found at the right move and time; the only other deductions (moves 1 and 10) are the same two false
alarms the unedited performance gets.

![Taegeuk 2 with planted mistakes](figures/taegeuk_2_planted_floor.png)

Videos (`results/demo2/planted/taegeuk_2_planted_demo.mp4`, `results/demo2/taegeuk_8_demo.mp4`): front and side
skeletons, running Accuracy, a banner at each deduction with its timestamp, move, rule and measurement, and a
timeline of all deductions. Pass the Mendeley mp4 folder as the third argument to draw on the real video.

## Limits

- Planted mistakes move the feet only; a real short stance also changes the knees, hips and timing.
- The reference set is one demonstrator per form; the ranges learned from it are that person's style.
- Taegeuk 3-8 form files are drafts; some false alarms may be form-file errors rather than measurement errors.
