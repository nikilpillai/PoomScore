# PoomScore

**Rule-based scoring of taekwondo poomsae from video. Every deduction comes with a timestamp, a movement number and the World Taekwondo rule it breaks.**

[![tests](https://github.com/<your-username>/poomscore/actions/workflows/tests.yml/badge.svg)](https://github.com/<your-username>/poomscore/actions/workflows/tests.yml)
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

**Scoring reference performances.** Demonstrators from a public dataset should lose almost nothing:

| | First version | Current |
|---|---|---|
| Taegeuk 1 | 0.7 / 4.0 | **3.8 / 4.0** |
| Taegeuk 2 | 1.3 / 4.0 | **3.9 / 4.0** |

The first version judged direction from the hips, which turn 30-45° during correct blocks, so almost every move was flagged. The current version places both feet on the floor using two cameras and reads direction from the toes. The remaining deductions are front stances measured just under the minimum length ([log](docs/figures/mendeley_taegeuk1_log.txt)).

<p align="center"><img src="docs/figures/mendeley_taegeuk1_floor.png" width="460" alt="Taegeuk 1 floor pattern with each stance marked; two stances carry a -0.1 stance deduction."></p>

**Catching mistakes.** On synthetic performances with planted errors, PoomScore finds a short stance, a wrong stance type, two kinds of wrong direction and a stop of over 3 seconds at the right movements (`tests/`). The real test, recorded performances with deliberate mistakes marked blind by a certified judge, is next.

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
| S01 | 0.1 | stance length or front-knee angle outside range | scored |
| S02 | 0.3 | wrong stance type | scored |
| D02 | 0.3 | movement in the wrong direction | scored |
| T03 | 0.3 | stop of 3 s or longer | scored |
| FS01 | 0.3 | form over 90 s (final score) | scored |
| F02 | 0.1 | foot placed twice into a stance | review flag |
| H01, K01, B01, KH01, E01 | 0.1-0.3 | hands, kicks, balance, kihap, eyesight | planned |

Full rule sheet with sources: [`docs/wt_accuracy_rule_sheet.md`](docs/wt_accuracy_rule_sheet.md).

## Quick start

```bash
git clone https://github.com/<your-username>/poomscore.git
cd poomscore
pip install -e ".[pose,dev]"
python -m pytest -q                       # synthetic tests, no video needed

# keypoints from video (GPU recommended; resumable)
python -m poomscore.extract --video-dir videos/ --out-dir keypoints/

# score every front/side pair that has a form file
python -m poomscore.score --kp-dir keypoints/ --out results/

# floor diagram + overlay video
python -m poomscore.report --result results/taegeuk_1.json --kp <front .npz> --video <front .mp4> --out results/taegeuk_1
```

Google Colab: [`notebooks/colab_runner.ipynb`](notebooks/colab_runner.ipynb). For GPU onnxruntime, remove both `onnxruntime` packages and any leftover folder before installing `onnxruntime-gpu`.

## Roadmap

- [x] Pose model comparison (Oct 2026)
- [x] WT accuracy rule sheet, keypoints for Taegeuk 1-8, stance and direction checks (Nov 2026)
- [ ] Own recordings with deliberate, logged mistakes, judged blind by a certified instructor
- [ ] Form files for Taegeuk 3-8; World Championships footage
- [ ] Hand techniques, kick height, balance, kihap (audio) (Feb 2027)
- [ ] Compare with official judging panels: judge-vs-judge and judge-vs-model agreement (Apr 2027)

## Limitations

- WT publishes no stance lengths or angle tolerances. The ranges in [`config/stances.yaml`](config/stances.yaml) are provisional, and every deduction cites the threshold it used.
- A reference performance scoring about 4.0 shows few false alarms, not that real mistakes are caught. That needs judged recordings (roadmap).
- Floor positions need two synchronized cameras. With one camera, stances seen end-on are flagged as unmeasured rather than passed.
- Accuracy is 4 of 10 points. Presentation has no written criteria and is out of scope for rule-based scoring.

## Repository layout

```
poomscore/   extract · score · floor · geometry · segment · deductions · report · calibrate · synth
config/      wt_accuracy_rules.yaml · stances.yaml · forms/
docs/        rule sheet · competition footage notes · figures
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

**Nikil Pillai** · TJHSST '27 · 2nd-degree black belt, 9 years of poomsae · [LinkedIn](https://www.linkedin.com/in/<your-linkedin>)

If you use this work, please cite it using [`CITATION.cff`](CITATION.cff).
