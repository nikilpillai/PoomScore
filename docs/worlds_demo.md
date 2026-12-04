# Demo 2: PoomScore on official 2026 World Championships footage

**Footage:** Chuncheon 2026 World Taekwondo Poomsae Championships, Day 4 Court 2 (official World Taekwondo
YouTube stream), Female Under 30, Round of 64, form 2 = **Taegeuk 8** (read off the broadcast overlay).
Two athletes perform side by side; one broadcast camera behind them (looking toward the judges), 1080p, 30 fps.
All 7 judges' Accuracy and Presentation scores were read off the result screen; dropping the high and low judge
reproduces the official score exactly.

| Athlete | PoomScore Accuracy | Official (7 judges) | Judges' range | Off by | A judge vs the other 6 (mean) |
|---|---|---|---|---|---|
| Y. Adiles Delgado (CUB) | 3.0 | 3.40 | 3.2-3.6 | -0.40 | 0.067 |
| T.K. Liu (HKG) | 3.4 | 3.54 | 3.4-3.6 | -0.14 | 0.071 |

PoomScore is 0.27 off the panel on average; a single judge is about 0.07 off the other six. Liu's score is
inside the judges' range; Adiles' is below it. Every point PoomScore took is listed with its time, move and
rule in `results/worlds/*.txt`, and shown in the demo videos.

## What the first run got wrong, and the fixes (each checked on the 8 Mendeley forms: results unchanged)

1. **The wrong form.** Match 2 (Dobreva vs Cianci) was assumed to be Taegeuk 8 too; the arena scoreboard says
   Shipjin. Removed. Lesson: read each match's form off the scoreboard; it changes from match to match.
2. **Standing time before and after the form** was matched to moves (moves 1-3 "happened" before the start
   command). Fix: `perf_start` / `perf_end` in `scripts/clips.csv` (from the broadcast clock); only that window is scored.
3. **Move matching drifted** with one moving camera: the hips (the only facing cue) are unreliable, so the two
   slow uppercuts (moves 6 and 8) were matched to moves 2-3 or 7/9, and their long holds became -0.3 "stops".
   Fixes: a long stop is matched to a slow movement first; hip facing counts less with one camera; and a
   timing template from the Mendeley reference (`config/forms/timing/`) says where each move usually falls
   (the slow uppercuts at 18% and 34% of the form; the Worlds athletes did them at 17% and 34%). After the fix
   both athletes' slow uppercuts are matched at the same moments (~7 s and ~14 s), as expected for a pair
   performing in sync.
4. **Timing rule:** USATKD permits 4-9 s for slow movements, so the "stop over 3 s" rule now starts after 9 + 3 s.

## What is still weak (say this in the presentation)

- Most remaining deductions are stance-type calls (S02) from one camera: a stance pointing toward or away from the
  camera is foreshortened. 13-16 of 25 stops per athlete could not be measured at all from this view.
- Direction is not scored from one uncalibrated camera (only flagged for review).
- Two performances is a demonstration, not a validation: the next step is 20-40 Worlds performances, choosing
  settings on some and testing on the rest.
