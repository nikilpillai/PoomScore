# PoomScore

Rule-based **Accuracy** scoring of WT recognized poomsae from video. Every point taken off is tied to a
timestamp, a movement number, a WT rule ID, and the measurement behind it.

TJHSST Computer Systems Lab, 2026-27 · Nikil Pillai · Period 5 · Dr. Yilmaz

## Pipeline

```mermaid
flowchart LR
    V["Video<br/>frontal + lateral"] --> P["Pose model<br/>RTMPose-x Halpe26<br/>(feet: heel + toe)"]
    P --> N["Normalize<br/>torso, leg, foot length"]
    N --> H["Find holds<br/>both feet still"]
    H --> F["Feet on the floor<br/>front cam = East-West<br/>side cam = North-South"]
    F --> M["Measure each hold<br/>stance length · knee · toe direction"]
    M --> A["Align to the form<br/>config/forms/*.yaml"]
    A --> R["Rule checks<br/>config/wt_accuracy_rules.yaml"]
    R --> L["Deduction log<br/>JSON · CSV · table"]
    L --> D["Demo outputs<br/>floor diagram · overlay video"]
```

With a front and a side camera, each foot gets a position on the mat: the front camera's image x is its
East-West position and the side camera's image x its North-South position (signs worked out from the
Junbi pose and from how the two views move together). Direction comes from the **feet and toes**, not
the hips: blocks are done with the hips turned 30-45 deg, which made hip-based facing fail on real video.
Stance length is read from the camera that sees the stance flat on. Width is reported but not scored yet,
because perspective in the other camera leaks length into it. With only one camera, PoomScore falls back to
single-view measurement and flags what it couldn't see (`stance_partial`, `stance_unmeasured`).

## Run it

Same commands in Colab or locally (`pip install -e .[pose]`). On a GPU machine replace the CPU build:
`pip uninstall -y onnxruntime onnxruntime-gpu`, delete any leftover `site-packages/onnxruntime*` folder, then `pip install --force-reinstall --no-deps onnxruntime-gpu`
(the two share one folder, so uninstalling only one leaves a broken install). Colab: `notebooks/colab_runner.ipynb`.

```bash
# Task 1: keypoints for every Mendeley video (resumable)
python -m poomscore.extract --video-dir CSL_Poomsae/videos --out-dir CSL_Poomsae/pose_bakeoff/keypoints

# Tasks 3, 7: score every Frontal/Lateral pair that has a form config
python -m poomscore.score --kp-dir CSL_Poomsae/pose_bakeoff/keypoints --out results/

# stance tolerances from the reference performances (writes config/stances_calibrated.yaml for review)
python -m poomscore.calibrate --holds "results/*_holds.csv"

# Tasks 8, 9: floor diagram + overlay video with deduction banners
python -m poomscore.report --result results/taegeuk_1.json --kp <frontal npz> --video <frontal mp4> --out results/taegeuk_1

python -m pytest -q tests    # synthetic performances with planted errors
```

## Demo 2 checks (Nov 30)

| Rule | Pts | Check |
|---|---|---|
| S01 | 0.1 | stance length or front-knee angle outside the stance's range |
| S02 | 0.3 | measured stance matches a different stance type better |
| D02 | 0.3 | toes point >120 deg from the move's direction, or the stance runs across its line |
| T03 | 0.3 | stop of 3 s or longer mid-form |
| FS01 | 0.3 final | form longer than 90 s |

Review flags (shown, not scored): possible double step (F02 until validated), stop not found, extra stop,
lead foot behind. Small direction tilts (D01) move to Demo 3. Full rule list: `docs/wt_accuracy_rule_sheet.md`.

## Status and honest limits

- **Real video (Mendeley demonstrators, Nov 6):** first version scored them 0.7 and 1.3 / 4.0, all false
  alarms (hip-based facing, double-step counting across both feet, wrong foot-length scale). After
  switching to floor positions from both cameras: **Taegeuk 1 = 3.8, Taegeuk 2 = 3.9.** The three
  remaining deductions are borderline short stances (Ap-gubi 2.8-3.0 fl vs 3.3 minimum, one Ap-seogi 1.33
  vs 1.4); whether those are real is for a judge to say. Toes matched the form's direction on all 35
  stances, which also checks the floor calibration and both form files.
- **This is not validation yet.** A demonstrator scoring ~4.0 only shows few false alarms. Showing the
  system catches real mistakes needs videos with deliberate, logged errors marked by a certified judge.
  Synthetic tests (`tests/`) cover that for now: planted short stance, wrong stance, two kinds of wrong
  direction, 3.5 s stop and double step are all caught at the right moves.
- **Stance ranges are provisional** (`config/stances.yaml`): WT publishes no lengths. They are textbook-style
  values, not fitted to the demonstrators. Check against the Kukkiwon Textbook; `calibrate.py` can then set
  them from reference performances.
- **Form configs:** Taegeuk 1, plus a draft Taegeuk 2 (its directions matched the demonstrator's toes on
  every stance, but check it against the textbook). Taegeuk 3-8 need `config/forms/taegeuk_N.yaml`.
- Fluid demonstrators sometimes don't stop between moves (Taegeuk 1 move 17, Taegeuk 2 moves 9 and 14):
  those are flagged `missing_hold` and not scored.
- Assumes the athlete faces the front during Junbi to orient the cameras.

## Layout

```
poomscore/   extract.py  score.py  floor.py  geometry.py  segment.py  deductions.py  report.py  calibrate.py  synth.py
config/      wt_accuracy_rules.yaml  stances.yaml  forms/taegeuk_1.yaml  forms/taegeuk_2.yaml
docs/        wt_accuracy_rule_sheet.md  competition_video.md  figures/
scripts/     get_clips.py  clips.csv
notebooks/   colab_runner.ipynb
tests/
```

Data (videos, keypoints, results) stays in Drive and is git-ignored. Mendeley dataset: Zheng (2025),
doi:10.17632/bjy7vr4xkt.1. AI use: code drafted with Claude; design decisions, runs and evaluation are
logged in the lab journal.
