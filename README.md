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
    H --> M["Measure each hold<br/>facing · stance length/width · knee"]
    M --> F["Fuse cameras<br/>use the view that can see it"]
    F --> A["Align to the form<br/>config/forms/*.yaml"]
    A --> R["Rule checks<br/>config/wt_accuracy_rules.yaml"]
    R --> L["Deduction log<br/>JSON · CSV · table"]
    L --> D["Demo outputs<br/>floor diagram · overlay video"]
```

One camera can't see everything: stance **length** is only visible when the athlete is side-on to that
camera, **width** only when facing toward/away. Taegeuk 1's Ap-gubi moves all face the front or back, so a
frontal camera alone cannot check their length. PoomScore measures each quantity from whichever camera
can see it and flags anything no camera could see (`stance_partial`, `stance_unmeasured`) instead of
silently passing it.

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
| S01 | 0.1 | stance length / width / front-knee angle outside the stance's range |
| S02 | 0.3 | measured stance matches a different stance type better |
| D01 | 0.1 | body 25-60 deg off the form's direction |
| D02 | 0.3 | body >60 deg off (movement in the wrong direction) |
| F02 | 0.1 | foot placed twice going into a stance |
| T03 | 0.3 | stop of 3 s or longer mid-form |
| FS01 | 0.3 final | form longer than 90 s |

Full rule list with sources and later phases: `docs/wt_accuracy_rule_sheet.md`.

## Status and honest limits

- **Tested on synthetic data only so far.** `tests/` builds Taegeuk 1 performances with known planted
  errors (short Ap-gubi, wrong direction, 40 deg turn, double step, 3.5 s stop, slightly short stance):
  all six are found at the right moves and a clean performance scores 4.0 with no false alarms, including
  at 2x the measured keypoint jitter. Real-video numbers come from the Colab run.
- **Stance ranges are provisional** (`config/stances.yaml`): WT publishes no lengths. Check against the
  Kukkiwon Textbook, then calibrate on the Mendeley demonstrators.
- **Form configs:** Taegeuk 1 only. Taegeuk 2-8 need `config/forms/taegeuk_N.yaml` (same format) before
  they can be scored; extraction already covers all eight.
- Assumes the athlete faces the front during Junbi to work out which way each camera looks; override with
  `--frontal-look S --lateral-look W` if that's wrong.
- Pose models can swap left/right when the athlete faces away; `camera_disagree` flags catch the cases
  where the two views contradict each other.

## Layout

```
poomscore/   extract.py  score.py  geometry.py  segment.py  deductions.py  report.py  calibrate.py  synth.py
config/      wt_accuracy_rules.yaml  stances.yaml  forms/taegeuk_1.yaml
docs/        wt_accuracy_rule_sheet.md  competition_video.md  figures/
scripts/     get_clips.py  clips.csv
notebooks/   colab_runner.ipynb
tests/
```

Data (videos, keypoints, results) stays in Drive and is git-ignored. Mendeley dataset: Zheng (2025),
doi:10.17632/bjy7vr4xkt.1. AI use: code drafted with Claude; design decisions, runs and evaluation are
logged in the lab journal.
