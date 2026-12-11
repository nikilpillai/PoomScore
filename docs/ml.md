# PoomNet: the learned layer

Plan: [PoomScore neural network plan](https://claude.ai/artifact/P6j4DQRYqPVGtzdmZLcWh5) (Dec 7 2026).

PoomNet is a spatio-temporal transformer over pose-keypoint sequences (`poomscore/nn/`). It reads a window of
skeletons and predicts, for every frame, whether the athlete is holding a stop, which stance it is, and the
stop's length, width and knee bend. The WT rules then turn those predictions into deductions, so every
deduction keeps a time, a move and a reason.

## Phase 1 (Dec 9): data, baselines, training loop

| File | What it does |
| --- | --- |
| `poomscore/nn/data.py` | Mendeley keypoints + hold tables to per-frame inputs and labels; leave-one-form-out splits |
| `poomscore/nn/augment.py` | Mirror, scale and rotation, noise, time-stretch, joint dropout |
| `poomscore/nn/net.py` | PoomNet: joint or body-part tokens, alternating spatial and temporal attention, 3 heads |
| `poomscore/nn/train.py` | Training loop, overlapping-window prediction, stop-level evaluation |
| `poomscore/nn/baselines.py` | Rules and gradient boosting on the same stops |
| `poomscore/nn/compare.py` | The comparison table |
| `notebooks/poomnet_colab.ipynb` | The full-size model on a Colab GPU |
| `tests/test_nn.py` | Shapes, mirroring, windows, loss, stop matching |

Labels come for free. The stance at each stop is the one the form's move list expects (the demonstrator
performs correctly); the measurements are PoomScore's two-camera fusion; the stops are PoomScore's detected
holds until they are checked by hand (`--checked-dir`). Because the stops are the rule detector's own
output, the stop-detection numbers say how well PoomNet learns that detector, not yet how right either is.

Run on a CPU (small model, body-part tokens, 15 fps):

    python -m poomscore.nn.train --kp-dir <npz dir> --holds-dir <holds csv dir> --view lateral --cpu --out results/nn
    python -m poomscore.nn.compare --dir results/nn

On a GPU, leave out `--cpu` for the full-size model (128-d, 6 layers, every joint a token, 30 fps).

## First results (Dec 9, CPU model, side camera, leave-one-form-out over 151 stops)

| Method | Input | Stance accuracy | Macro-F1 | Stop F1 |
| --- | --- | --- | --- | --- |
| Rules (today) | two cameras, measurements | 72.8% | 0.63 | (defines the stops) |
| Gradient boosting | two cameras, measurements | 80.8% | 0.68 | n/a |
| PoomNet v0 (joint speed relative to hips) | side camera, raw keypoints | 57.6% | 0.40 | 0.47 |
| PoomNet v0.1 (absolute joint speed) | side camera, raw keypoints | 58.3% | 0.41 | 0.62 |

PoomNet v0.1 has 213,708 parameters (64-d, 3 layers, body-part tokens, 15 fps, 40 epochs). It sees one camera,
while the rules and gradient boosting use both cameras' measurements, so it is not yet a like-for-like
comparison. One-camera length and knee-bend predictions are still worse than guessing the stance's average
(length error 0.57 vs 0.45 foot lengths; knee 15.3 vs 9.4 degrees); width is better (0.43 vs 0.60).
Tables: `docs/results/nn/`.
