# PoomScore

**Rule-based scoring of taekwondo poomsae from video. Every deduction comes with a timestamp, a movement number and the World Taekwondo rule it breaks.**

[![tests](https://github.com/nikilpillai/poomscore/actions/workflows/tests.yml/badge.svg)](https://github.com/nikilpillai/poomscore/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.10%2B-3776AB)
![license](https://img.shields.io/badge/license-MIT-green)
![status](https://img.shields.io/badge/status-research%20in%20progress-orange)

<p align="center">
  <img src="docs/figures/demo_taegeuk1.gif" width="720" alt="Pose skeleton of a Taegeuk 1 performance from front and side cameras. At 0:06 a banner reads: Move 5/6, S01 -0.1, front stance 2.79 foot lengths long, expected 3.3-4.8.">
</p>

In poomsae, taekwondo's judged forms, a panel scores **Accuracy** (4.0 points) by taking off 0.1 or 0.3 for each mistake while the athlete is still moving. Athletes get a number back, rarely a reason. PoomScore turns the written rules into measurements on body-pose keypoints, so each lost point can be replayed and checked.

Senior research project, Computer Systems Research Lab, Thomas Jefferson High School for Science and Technology (2026-27). To be presented at tjSTAR, May 2027.

## Results so far

**Pose model choice.** Three models were compared on 3,305 frames of Taegeuk 1-2, front and side views:

| Model | Heel + toe points | Leg points lost during kicks | Still-foot jitter (% torso) |
|---|---|---|---|
| MediaPipe Pose (heavy) | yes | 14.8% | 0.67 |
| **RTMPose-x, Halpe26** | **yes** | **2.2%** | **0.32** |
| YOLO26-x pose | no | 0.5% | 0.22 |

YOLO26 tracks kicks best but has no foot points, and stances are mostly feet, so RTMPose-x was chosen.

**Scoring reference performances: all eight Taegeuk forms.** Demonstrators from a public dataset should lose
almost nothing. Each form is scored with the textbook stance ranges, and with ranges learned from the *other
seven* forms only (leave-one-form-out, so no demonstrator is graded against its own measurements):

| | T1 | T2 | T3 | T4 | T5 | T6 | T7 | T8 |
|---|---|---|---|---|---|---|---|---|
| Stops scored | 15/16 | 17/18 | 18/20 | 12/17 | 15/20 | 17/19 | 21/22 | 20/23 |
| Textbook ranges | 3.8 | 3.8 | 3.6 | 3.1 | 2.8 | 3.2 | 2.1 | 2.0 |
| **Learned ranges** | **4.0** | **4.0** | **4.0** | **3.8** | **3.5** | **4.0** | **2.7** | **3.8** |

Learned ranges cut deductions on clean performances from 48 to 16 over 135 stops. Most of what's left is in
Taegeuk 7, whose tiger, cross, closed and riding stances barely appear in other forms, so their ranges can't be
learned yet. Stance length is measured to about ±0.4-0.5 foot lengths (robust SD), enough to tell a walking stance
from a front stance, not yet enough to catch a front stance that is slightly short. Full write-up:
[`docs/results_mendeley_taegeuk_1-8.md`](docs/results_mendeley_taegeuk_1-8.md).

<p align="center"><img src="docs/figures/mendeley_all_floor.png" width="860" alt="Floor diagrams of Taegeuk 1 to 8 with every stop marked: deductions as orange triangles or red crosses, stops whose feet were out of camera view as hollow squares."></p>

The first version judged direction from the hips, which turn 30-45° during correct blocks, and scored Taegeuk 1
at 0.7. PoomScore now places both feet on the floor with two cameras and reads direction from the toes.

**Catching mistakes.** On synthetic performances with planted errors, PoomScore finds a short stance, a wrong stance type, two kinds of wrong direction, a too-narrow riding stance and a stop of over 3 seconds at the right movements, and doesn't count a deliberate slow movement as a stop (`tests/`, 21 tests). The real test, recorded performances with deliberate mistakes marked blind by a certified judge, is next.

## How it works

```mermaid
flowchart LR
    V["Video<br/>front + side"] --> P["Pose model<br/>RTMPose-x"]
    P --> H["Find stances<br/>both feet still"]
    H --> F["Feet on the floor<br/>front cam: East-West<br/>side cam: North-South"]
    F --> M["Measure<br/>length · knee · toe direction"]
    M --> A["Align to the form's<br/>known sequence"]
    A --> R["Check WT rules"]
    R --> L["Deduction log<br/>JSON · CSV · video"]
```

- **Foot positions, not hip angles.** The front camera gives each foot's East-West position and the side camera its North-South position, so every stance gets real floor coordinates.
- **Body-relative units.** Distances are in the athlete's own foot lengths, so athletes of any size compare fairly.
- **Alignment.** Detected stances are matched to the form's movement list (`config/forms/`) with sequence alignment, so a skipped or extra stop doesn't shift every later move.
- **No judge labels.** Accuracy is computed from the written rules only, so the system can't learn judges' biases. That's what makes it usable as an independent check on human scores.

## What it checks

| Rule | Points | Check | Status |
|---|---|---|---|
| S01 | 0.1 | stance length (riding stance: width) or knee angle outside range; 9 stance types | scored |
| S02 | 0.3 | wrong stance type: measurement falls inside another stance's ranges | scored |
| D02 | 0.3 | wrong direction: both feet's toes and the foot order agree | scored |
| T03 | 0.3 | stop of 3 s or longer (slow movements excepted) | scored |
| FS01 | 0.3 | form over 90 s (final score) | scored |
| F02 | 0.1 | foot placed twice into a stance | review flag |
| H01, K01, B01, KH01, E01 | 0.1-0.3 | hands, kicks, balance, kihap, eyesight | planned |

Full rule sheet with sources: [`docs/wt_accuracy_rule_sheet.md`](docs/wt_accuracy_rule_sheet.md).

## Quick start

```bash
git clone https://github.com/nikilpillai/poomscore.git
cd poomscore
pip install -e ".[pose,dev]"
python -m pytest -q                       # synthetic tests, no video needed

# keypoints from video (GPU recommended; resumable)
python -m poomscore.extract --video-dir videos/ --out-dir keypoints/

# score every front/side pair that has a form file
python -m poomscore.score --kp-dir keypoints/ --out results/

# false-alarm check on reference performances: textbook vs leave-one-form-out learned ranges
python -m poomscore.calibrate --loo --kp-dir keypoints/ --out results/

# floor diagram + overlay video
python -m poomscore.report --result results/taegeuk_1.json --kp <front .npz> --video <front .mp4> --out results/taegeuk_1
```

Google Colab: [`notebooks/colab_runner.ipynb`](notebooks/colab_runner.ipynb). For GPU onnxruntime, remove both `onnxruntime` packages and any leftover folder before installing `onnxruntime-gpu`.

## Roadmap

- [x] Pose model comparison (Oct 2026)
- [x] WT accuracy rule sheet, keypoints for Taegeuk 1-8, stance and direction checks (Nov 2026)
- [x] Form files for Taegeuk 1-8 (drafts, checked against reference video), leave-one-form-out calibration (Nov 2026)
- [ ] Own recordings with deliberate, logged mistakes, judged blind by a certified instructor
- [ ] Check form files against the Kukkiwon Textbook; World Championships footage
- [ ] Hand techniques, kick height, balance, kihap (audio) (Feb 2027)
- [ ] Compare with official judging panels: judge-vs-judge and judge-vs-model agreement (Apr 2027)

## Limitations

- WT publishes no stance lengths or angle tolerances. The ranges in [`config/stances.yaml`](config/stances.yaml) are provisional, and every deduction cites the threshold it used.
- A reference performance scoring about 4.0 shows few false alarms, not that real mistakes are caught. That needs judged recordings (roadmap).
- Floor positions need two synchronized cameras. With one camera, stances seen end-on are flagged as unmeasured rather than passed.
- Camera distance matters: on the reference videos the athlete gets so close to the front camera that the feet leave the frame at the far end of the pattern. Those 8 stops are reported as not scored; another 12 of 155 stops were too brief to find (some under 0.15 s).
- Form files for Taegeuk 3-8 are drafts written from published move lists and checked against one reference performance each, not yet against the Kukkiwon Textbook.
- Accuracy is 4 of 10 points. Presentation has no written criteria and is out of scope for rule-based scoring.

## Repository layout

```
poomscore/   extract · score · floor · geometry · segment · deductions · report · calibrate · synth
config/      wt_accuracy_rules.yaml · stances.yaml · forms/ (Taegeuk 1-8)
docs/        rule sheet · results on Taegeuk 1-8 · competition footage notes · figures
notebooks/   Colab runner
scripts/     competition clip downloader
tests/       synthetic performances with planted errors
```

Videos, keypoints and results are not stored in the repository.

## Acknowledgments

- Advisor: Dr. Selma Yilmaz, TJHSST Computer Systems Research Lab.
- Reference performances: Zheng (2025), *Taekwondo poomsae video dataset*, Mendeley Data, [doi:10.17632/bjy7vr4xkt.1](https://doi.org/10.17632/bjy7vr4xkt.1).
- Pose estimation: [RTMPose](https://arxiv.org/abs/2303.07399) via [rtmlib](https://github.com/Tau-J/rtmlib).
- Rules: World Taekwondo, *Poomsae Competition Rules & Interpretation* (in force Sept 30, 2024).
- AI use: much of the code was drafted with Claude (Anthropic). I ran the experiments, checked every result against the video, and decided what to keep; prompts and decisions are logged in my lab journal.

## Author

**Nikil Pillai** · TJHSST '27 · 2nd-degree black belt, 9 years of poomsae · [LinkedIn](https://www.linkedin.com/in/nikil-pillai-ab0255372/)

If you use this work, please cite it using [`CITATION.cff`](CITATION.cff).
