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

## Full-size model on a Colab T4 GPU (Dec 16, all 8 forms, 151 stops)

| Method | Input | Stance accuracy | Macro-F1 | Stop F1 |
| --- | --- | --- | --- | --- |
| Rules (today) | two cameras, measurements | 72.8% | 0.63 | (defines the stops) |
| Gradient boosting | two cameras, measurements | 80.8% | 0.68 | n/a |
| PoomNet small (CPU, 0.23M params) | two cameras, raw keypoints | 70.9% | 0.48 | 0.74 |
| PoomNet full (GPU, 1.6M params) | side camera, raw keypoints | 62.9% | 0.51 | 0.63 |
| PoomNet full (GPU, 1.6M params) | two cameras, raw keypoints | 74.8% | 0.61 | 0.73 |

The full two-camera PoomNet beats the rules on stances (74.8% vs 72.8%) but not gradient boosting. Its accuracy
is uneven by form: 95% on Taegeuk 2 and 3, 39% on Taegeuk 7. Back stance is the weak class (3 of 18 right,
10 called walking stance). The front-camera run finished 5 of 8 forms (75.9% on those 87 stops, vs 87.4% for
two cameras on the same forms). Tables: `docs/results/nn/gpu/`, `docs/results/nn/comparison_all8.csv`.

## ST-GCN and the stance-geometry token (Dec 18)

| Method | Input | Forms | Stance accuracy | Back stance | Stop F1 | Start error |
| --- | --- | --- | --- | --- | --- | --- |
| Rules (today) | two cameras | 8 | 72.8% | 10/18 | (defines the stops) | |
| Gradient boosting | two cameras | 8 | 80.8% | 11/18 | | |
| PoomNet (transformer, GPU) | two cameras | 8 | 74.8% | 3/18 | 0.73 | 98 ms |
| PoomNet (transformer, GPU) | side camera | 8 | 62.9% | 2/18 | 0.63 | 120 ms |
| PoomNet (transformer, GPU) | front camera | 8 | 62.9% | 3/18 | 0.60 | 141 ms |
| ST-GCN (graph network, GPU) | two cameras | 8 | 79.5% | 7/18 | 0.89 | 47 ms |
| ST-GCN (graph network, GPU) | side camera | 8 | 78.1% | 6/18 | 0.82 | 47 ms |
| ST-GCN (graph network, GPU) | front camera | 7 of 8 | 73.6% | 1/14 | 0.85 | 49 ms |
| PoomNet small + geometry token (CPU) | two cameras | 7 of 8 | 76.0% | 6/14 | 0.61 | 122 ms |

ST-GCN, which builds the skeleton's bones into the network, beats the transformer everywhere and, from the
side camera alone, beats the two-camera rules. It also finds stops far more precisely (start error 47 ms vs
98 ms). On the same 7 forms, the geometry token lifts the small PoomNet from 72.1% to 76.0%.
