# Results: all eight Taegeuk forms (Mendeley reference performances)

*Nov 11 2026. Demo 2, Task 1 (extraction of the full Taegeuk 1-8 set) and Task 7 (stance and direction checks).*

## What was run

- **Data:** Zheng (2025) Mendeley Taegeuk dataset: one demonstrator per form, a frontal and a lateral camera,
  1920x1080 at 30 fps, 26-49 s per form. RTMPose-x (Halpe26) keypoints for all 16 videos, extracted on a
  Colab T4.
- **Forms:** `config/forms/taegeuk_1.yaml` ... `taegeuk_8.yaml`. Forms 3-8 are new drafts. Each move list
  comes from a published step-by-step description (sources in each file's header), and the turn directions
  the descriptions left unclear were checked stop by stop against the video. The checks: which foot is in
  front, from the two cameras' floor positions, and which way the toes point. Two places where the video
  decided: Taegeuk 6 move 12 faces W, and Taegeuk 8 moves 9-11 face the front while stepping back.
- **Scoring:** floor mode (front + side camera), the WT accuracy rules in `config/wt_accuracy_rules.yaml`.

## Results

| Form | Stops scored | Accuracy, textbook ranges | Accuracy, learned ranges (leave-one-form-out) |
|---|---|---|---|
| Taegeuk 1 | 15 / 16 | 3.8 | **4.0** |
| Taegeuk 2 | 17 / 18 | 3.8 | **4.0** |
| Taegeuk 3 | 18 / 20 | 3.6 | **4.0** |
| Taegeuk 4 | 12 / 17 | 3.1 | **3.8** |
| Taegeuk 5 | 15 / 20 | 2.8 | **3.5** |
| Taegeuk 6 | 17 / 19 | 3.2 | **4.0** |
| Taegeuk 7 | 21 / 22 | 2.1 | **2.7** |
| Taegeuk 8 | 20 / 23 | 2.0 | **3.8** |
| **All** | **135 / 155 (87%)** | 48 deductions | 16 deductions |

*Textbook ranges* = `config/stances.yaml`, written from teaching descriptions before looking at any data.
*Learned ranges*: for each form, every stance range is re-estimated from the **other seven forms only**
(median +/- 3 robust SDs; `python -m poomscore.calibrate --loo`), so no demonstrator is graded against its
own measurements. A stance type with fewer than 6 stops in the other forms keeps its textbook range.
Logs: `docs/figures/mendeley_taegeuk*_log.txt`; table: `docs/figures/mendeley_leave_one_form_out.csv`.

![Floor diagrams for all eight forms](figures/mendeley_all_floor.png)

## What the numbers say

1. **Learned ranges remove most false alarms.** With ranges from other forms, 6 of 8 demonstrators lose 0.2 or
   less, and deductions fall from 48 to 16 across 135 scored stops (36% to 12% of stops). Taegeuk 7 accounts
   for 9 of the 16. It is the only form with Moa-seogi and riding stances, and has 2 of the 3 scored cross
   stances and 6 of the 10 tiger stances, so those ranges can't be learned from the other forms yet (the
   other forms have fewer than 6 of each).
2. **The textbook numbers don't match how stances measure.** Front stances measure a median of 3.31 foot
   lengths against a textbook minimum of 3.3, so half of the demonstrators' front stances fail by definition.
   Either the textbook means heel-to-heel while PoomScore measures ankle to ankle, or the foot-length scale
   (0.5 x torso length) is off, or both. Learned ranges sidestep this. Checking it needs a tape measure on a
   real athlete (planned for Nikil's own recordings).
3. **Measurement noise sets the limit.** Across clean stops, stance length has a robust SD of
   0.38 (walking stance), 0.49 (front stance) and 0.36 (back stance) foot lengths. That's enough to tell a
   walking stance (median 2.05) from a front stance (3.31), the 0.3 *wrong stance* call. It's not enough
   to catch a front stance that is a little short, the 0.1 call: that needs roughly a 3x tighter
   measurement. Stance **width** is noisier (robust SD 0.5-1.1 foot lengths), which is why it isn't
   scored except in the riding stance, where the feet lie flat in one camera's view.
4. **Camera placement matters more than the pose model.** The Mendeley frontal camera is close to the far end
   of the pattern. When the athlete reaches the top line, the torso appears up to 2.3x its Junbi size, and up
   to 37% of frontal frames (Taegeuk 8) have a foot at the image edge. Stops whose ankles are out of frame
   are now reported as *not scored* instead of being measured from guessed keypoints (hollow squares in the
   diagrams). For our own recordings: put the front camera at least ~2x the pattern length away, or use a
   wider lens.

## Changes made to get here

| Change | Why |
|---|---|
| Stop finder: median-filtered foot speed, 0.13 s minimum, 2-frame gaps joined | Taegeuk 4-8 demonstrators stop for only 0.1-0.3 s, and single-frame keypoint jumps split stops. Taegeuk 1 now finds exactly its 18 stops (17 before). |
| New stance types: Dwit-gubi, Beom-seogi, Juchum-seogi, Moa-seogi, Oen-seogi, Kkoa-seogi | Needed by Taegeuk 3-8. Riding stance is scored on its width (feet lie across the facing direction); cross stance only on the knee. |
| Stops with ankles out of frame are not scored | Guessed keypoints produced impossible stances (e.g. 0.9 foot-length front stances). |
| Toe direction ignores a foot whose heel-to-toe length is impossible or cut off | One toe point 4 foot lengths from its heel produced a false *wrong direction*. |
| *Wrong direction* (0.3) needs both feet's toes **and** the foot order to agree | A stop caught half-way through a 270-degree turn shows only one of the two. |
| *Wrong stance type* (0.3) only when the stance falls fully inside another stance's ranges | Length + knee alone can't tell a short front stance from a back stance. |
| Slow movements (`slow_s` in the form file) | Taegeuk 6 move 10, 7 move 11, 8 moves 6 and 8 are held 4-6 s on purpose and are not *3-second stops*. |

All 21 tests pass, including a clean synthetic run of every form, and checks that a slow move isn't
counted as a stop and that a riding stance that's too narrow is caught.

## Known false alarms and open questions

- **Taegeuk 5 move 9** (D02, 0.3): a 0.2 s stop where the athlete is at 1.7x Junbi scale in the frontal
  camera; probably mid-turn. Kept as a known false alarm: more rules shaped around one reference video would be
  fitting the test set.
- **Front stances that measure 0.8-1.4 foot lengths** (Taegeuk 5 moves 16-17, 7 moves 16-17): at
  Taegeuk 5 moves 16-17 the skeleton really shows the feet close together in both views, so the stance may
  really be short there. A judge's view is needed.
- **Mendeley demonstrators are references, not certified-perfect performances.** A deduction here is not
  automatically a false alarm.
- **Form files 3-8 are drafts** until checked against the Kukkiwon Textbook.

## Next

1. Nikil's own recordings with logged, deliberate mistakes, judged blind by a certified instructor. That is
   the test of whether real mistakes are caught (this page only measures false alarms).
2. A tape-measure check of the foot-length scale (finding 2).
3. More Taegeuk 7-8 reference performances, to learn ranges for the stances that appear only there.
