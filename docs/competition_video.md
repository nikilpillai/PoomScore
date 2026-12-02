# Competition footage (updated Dec 2026)

Two competition sources, two jobs:

| | World Championships, Chuncheon 2026 | USATKD National Championships 2026 |
|---|---|---|
| Video | every court streamed on the World Taekwondo YouTube channel, VODs kept (e.g. Day 3 Court 1: https://www.youtube.com/watch?v=p4Am-claHEU) | USATKD YouTube channel livestreams (per the events team) |
| Judge scores | per-judge Accuracy / Presentation in the official result book | six scoring databases from USATKD (Nov 30 2026): 3,216 recognized form performances, 5 judges each |
| Use in PoomScore | **main test set**: PoomScore Accuracy vs the same panel, clip by clip | **human baseline**: how far one judge sits from the rest of the panel; bias checks |
| Forms | Taegeuk 4-8, Koryo, Keumgang, Taebaek and up | Taegeuk 1-8, Koryo (231 form performances incl. pairs/teams), Keumgang (274), and up |

Neither source has per-deduction judge records: USATKD confirmed the scoring system stores one Accuracy and one
Presentation number per judge per form. So PoomScore is compared at the score level (its 4.0 minus deductions
vs each judge's Accuracy), and its individual deductions are checked by eye on the video.

## Getting a Worlds clip ready

1. **Pick performances.** Recognized individual, forms with a file in `config/forms/` (Taegeuk 1-8, Koryo,
   Keumgang). Koryo and Keumgang come up in almost every senior division, so they give the most clips.
2. **Fill a row of `scripts/clips.csv`**: url, start/end (`HH:MM:SS`), a short name, the form, division, round,
   and which athlete to follow (`athlete_side`: `left` / `right` as seen on screen; two athletes perform side
   by side in elimination rounds), the mat calibration file for that court camera, and the judge columns
   `acc_J1..` / `pre_J1..` from the result book (leave unused seats empty).
3. **Download and trim**: `python scripts/get_clips.py scripts/clips.csv videos/competition` (needs yt-dlp and
   ffmpeg; if YouTube blocks Colab, run it on a laptop). Keep the stream's native frame rate.
4. **Calibrate the mat once per court camera** (`config/mats/README.md`): 4+ mat points -> homography. This is
   what lets one camera measure stances in every direction (see below).
5. **Keypoints**: `python -m poomscore.extract --video-dir videos/competition --out-dir keypoints/competition
   --athlete left` (run left and right clips as separate folders).
6. **Score**: `python -m poomscore.score --frontal keypoints/competition/<clip>__rtmpose_halpe26.npz
   --form koryo --mat config/mats/<court>.yaml --out results/worlds/<short_name>`
7. **Compare with the panel**: `python -m poomscore.judges --clips scripts/clips.csv --results results/worlds
   --out results/worlds_vs_judges.csv`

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
