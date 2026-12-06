# Competition footage (updated Dec 2026)

Two competition sources, two jobs:

| | World Championships, Chuncheon 2026 | USATKD National Championships 2026 |
|---|---|---|
| Video | every court streamed on the World Taekwondo YouTube channel, VODs kept (e.g. Day 3 Court 1: https://www.youtube.com/watch?v=p4Am-claHEU) | USATKD YouTube channel livestreams (per the events team) |
| Judge scores | per-judge Accuracy / Presentation on the broadcast result graphic, 7 judges, each form (checked Dec 2 2026, see below) | six scoring databases from USATKD (Nov 30 2026): 3,216 recognized form performances, 5 judges each |
| Use in PoomScore | **main test set**: PoomScore Accuracy vs the same panel, clip by clip | **human baseline**: how far one judge sits from the rest of the panel; bias checks |
| Forms | Taegeuk 4-8, Koryo, Keumgang, Taebaek and up | Taegeuk 1-8, Koryo (231 form performances incl. pairs/teams), Keumgang (274), and up |

Neither source has per-deduction judge records: USATKD confirmed the scoring system stores one Accuracy and one
Presentation number per judge per form. So PoomScore is compared at the score level (its 4.0 minus deductions
vs each judge's Accuracy), and its individual deductions are checked by eye on the video.

## Where the Worlds judge scores are

Not in the result books: the official WT result documents (Hong Kong 2024 format) give only the panel's Accuracy,
Presentation and total per game, and no form names. They are **on the broadcast**:

- During each performance, the arena scoreboard in shot shows the division, the form number and name
  (e.g. "2 - TAEBAEK") and the clock.
- About 20 s after the athletes finish, a full-width graphic ("Recognized - <division> RESULT") lists, for each
  athlete, the 7 judges' Accuracy (top row) and Presentation (bottom row) for that form, with the official scores.
  Checked on Day 3 Court 1 at 1:00:32 (Male Under 60, Round of 32, form 2, Biser HRISTOV, BUL): Accuracy 3.3 3.2
  3.6 3.4 3.8 3.6 3.5 -> 3.480 and Presentation 5.3 5.4 5.3 5.4 5.3 5.2 5.6 -> 5.340, which the drop-high-and-low
  average reproduces exactly. This is the example row in `scripts/clips.csv`.
- Shortly after, a smaller graphic gives each form's panel Accuracy and Presentation and the match winner.

Pause on the result graphic at full screen and 1080p to read the numbers. Elimination rounds put two athletes on
the mat at once; both athletes' rows are on the same graphic, so one match gives two clip rows per form.

## Getting a Worlds clip ready

1. **Pick performances.** Recognized individual, forms with a file in `config/forms/` (Taegeuk 1-8, Koryo,
   Keumgang). Koryo and Keumgang come up in almost every senior division, so they give the most clips.
2. **Fill a row of `scripts/clips.csv` per athlete per form**: url, start/end (`HH:MM:SS`), a short name, the
   form, division, round, an athlete id (`athlete`, e.g. `BUL_HRISTOV`; both forms of one athlete share it, so
   the model is never tested on someone it trained on), which athlete to follow (`athlete_side`: `left` /
   `right` as seen on screen), the mat calibration file for that court camera, and the 7 judges' scores from the
   result graphic (`acc_J1..7`, `pre_J1..7`). If only the panel score is known, fill `published_accuracy` /
   `published_presentation` and leave the judge columns empty.
3. **Download and trim**: `python scripts/get_clips.py scripts/clips.csv videos/competition` (needs yt-dlp and
   ffmpeg; if YouTube blocks Colab, run it on a laptop). Keep the stream's native frame rate.
4. **Calibrate the mat once per court camera** (`config/mats/README.md`): 4+ mat points -> homography. This is
   what lets one camera measure stances in every direction (see below).
5. **Run everything**: `python -m poomscore.worlds --clips scripts/clips.csv --videos videos/competition
   --keypoints keypoints/competition --out results/worlds` (or `notebooks/worlds_runner.ipynb` on Colab).
   Per clip: keypoints (following the athlete on the given side), rule-based score on the mat plane, floor
   diagram, features. Over all clips: `dataset.csv`, `vs_judges.csv` and the learned layer's cross-validated
   report in `model/report.json`. Forms without a file in `config/forms/` are skipped.

## One camera: what changes

The Mendeley set has a front and a side camera, and `floor.py` combines them to place both feet on the floor.
Competition video has one camera. Three modes, in order of preference:

- **Mat calibration (`--mat`)**: the mat is flat and of known size, so 4 known points give a homography from
  image to floor. Heels and toes touch the mat, so they map to their true floor positions from any camera angle.
  The athlete's foot length is measured from the same mapping (feet pointing across the image, where the heel's
  height above the mat barely matters). Direction is then read from the toes and the lead foot exactly as in
  two-camera mode. On synthetic performances, one calibrated camera finds the same planted errors as two cameras
  (`tests/test_black_belt_and_worlds.py`).
- **No calibration**: stance length is read only when the stance is side-on to the camera; others are reported as
  unmeasured. Direction from the hips is not trusted (correct blocks turn the hips 30-45 deg), so wrong-direction
  problems become `direction_unverified` review flags instead of deductions (`--score-direction` overrides).
- **Crane stance** (Keumgang) is measured from image heights (raised ankle vs standing knee), which any roughly
  level camera shows, so it needs no calibration.

## Use

Analysis only; clips are not redistributed (proposal Section 9). The Nationals databases stay out of git
(`.gitignore`: `data/`, `*.accdb`); `scripts/nationals_import.py` reads only the score tables, never the
competitor table with names.

## Adding one more Worlds match (step by step, Dec 2026)

1. **Find a match** in a court stream (World Taekwondo YouTube, "Day N Court M | Chuncheon 2026"). The form is shown
   on the broadcast overlay (top left, e.g. "Taegeuk-8Jang") and on the arena scoreboard ("2 - KORYO"). Use only
   forms with a file in `config/forms/` (Taegeuk 1-8, Koryo, Keumgang). Check every match: forms change.
2. **Note the times** (hh:mm:ss in the stream): `start` a few seconds before the clock shows 1:30, `end` a few seconds
   after both athletes return to junbi. Then `perf_start` / `perf_end` = seconds into that clip when the clock starts
   and when they finish.
3. **Read the judges:** the result screen after the form shows, per athlete, 7 Accuracy scores (first row) and 7
   Presentation scores (second row) and the two official averages. Check: dropping the high and low judge and
   averaging the rest gives the official number.
4. **Add two rows** to `scripts/clips.csv` (one per athlete, same url/start/end; `athlete_side` left or right as seen on
   screen, from the country code on the back; `camera_look` N when the judges' table is behind the athletes).
5. **Run:**
   ```bash
   cd ~/poomscore && source .venv/bin/activate && git pull
   python3 scripts/get_clips.py scripts/clips.csv videos/competition
   python -m poomscore.worlds --clips scripts/clips.csv --videos videos/competition --keypoints keypoints/competition --out results/worlds
   python scripts/worlds_demo_video.py <short_name>      # optional demo video, one per athlete
   ```
   Extraction takes ~35 min per match on a Mac (both athletes in one pass); clips already done are skipped.
   Outputs per athlete in `results/worlds/`: `<short_name>.txt` (deductions), `_stances.png` (stance cards),
   and `vs_judges.csv` / `summary.json` for all clips.
