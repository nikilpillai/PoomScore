# How much do poomsae judges agree? USATKD National Championships 2026

Data: six scoring databases from the 2026 National Championships, provided by USA Taekwondo's events team and
Poomsae Referee Chair (Nov 30 2026). Imported with `scripts/nationals_import.py`, analysed with
`poomscore/judges.py`. The raw files stay out of git.

## What is in the data

- 3,355 scored form performances; **3,216 recognized-poomsae form performances** after removing Freestyle, Demo
  Team and Traditional (other scales) and 19 rows with corrupt cells (values like 70000, or blank zeros).
- 2,695 individual, 267 pair, 254 team. 1,055 individual competitors.
- Every panel has **5 judges** (referee seat + J1-J4). Each judge gives one Accuracy (out of 4.0) and one
  Presentation (out of 6.0) per form. No per-deduction marks: the system doesn't record them.
- Rings 1, 8, 9, 10, 11 and 12 only. Rings 2-7 are not in these files.
- Black-belt forms: Koryo 231 and Keumgang 274 form performances (166 and 212 individual).
- The official Accuracy (drop highest and lowest, average the other three) recomputed from the judge columns
  matches the database's own average to within 0.003 on every row.

## Results (recognized individual, 2,695 form performances)

![Histogram: distance of one judge from the mean of the other four, mean 0.157](figures/nationals2026_judge_spread.png)

| | Accuracy | Presentation |
|---|---|---|
| One judge vs the mean of the other four (mean absolute difference) | **0.157** | 0.160 |
| 90th percentile of that difference | 0.325 | 0.325 |
| One judge vs the official score | 0.121 | 0.124 |
| Highest minus lowest judge, average | 0.404 | 0.414 |
| Agreement of a single judge, ICC(2,1) | **0.685** | **0.840** |
| Agreement of the 5-judge panel, ICC(2,k) | 0.916 | 0.963 |

- **The yardstick for PoomScore: 0.157.** A single judge's Accuracy is on average 0.157 (about one and a half
  minor deductions) from the other four judges' average. A model whose Accuracy is about that far from the panel
  is judging like one more judge.
- **Accuracy agrees less than Presentation** (single-judge ICC 0.685 vs 0.840), even though Accuracy is the part
  meant to be counted mistake by mistake. Presentation also spreads performances further apart (SD 0.45 vs 0.30),
  which helps its ICC; the absolute distances between judges are about the same for both (0.157 vs 0.160).
- **Halo effect: 0.33.** After removing each performance's panel average, a judge who scores Accuracy above
  their colleagues tends to score Presentation above them too (correlation 0.33 across 13,475 judge scores).
  The two scores are meant to measure different things. This is the first concrete bias result for the audit.
- Seat offsets are small: the referee seat averages 0.03 below the official Accuracy, J1-J4 within 0.015.

By form (individual, forms with 40+ performances):

| Form | n | Mean official Accuracy | Judge vs others | ICC single judge, Accuracy | ICC single judge, Presentation |
|---|---|---|---|---|---|
| Taegeuk 2 | 181 | 2.81 | 0.191 | 0.63 | 0.55 |
| Taegeuk 3 | 119 | 2.94 | 0.177 | 0.64 | 0.65 |
| Taegeuk 1 | 136 | 2.97 | 0.164 | 0.61 | 0.56 |
| Taegeuk 4 | 311 | 3.13 | 0.164 | 0.68 | 0.81 |
| Keumgang | 212 | 3.15 | 0.174 | 0.63 | 0.73 |
| Taegeuk 5 | 325 | 3.15 | 0.169 | 0.66 | 0.72 |
| Taegeuk 6 | 219 | 3.19 | 0.150 | 0.69 | 0.80 |
| Pyongwon | 135 | 3.22 | 0.155 | 0.56 | 0.68 |
| Shipjin | 77 | 3.24 | 0.136 | 0.66 | 0.71 |
| Jitae | 75 | 3.25 | 0.131 | 0.64 | 0.71 |
| Koryo | 166 | 3.25 | 0.142 | 0.57 | 0.78 |
| Taebaek | 176 | 3.25 | 0.141 | 0.60 | 0.70 |
| Taegeuk 8 | 238 | 3.27 | 0.134 | 0.56 | 0.79 |
| Taegeuk 7 | 269 | 3.28 | 0.139 | 0.54 | 0.81 |

Taegeuk 1-3 score lowest, mostly because they are performed by younger and color-belt athletes. Keumgang has the
widest judge disagreement of the black-belt forms (0.174), Koryo one of the narrowest (0.142).

## What this does NOT show yet

- **Order effects.** Later performers score lower within a group (Spearman -0.16), but in the finals the order
  is set by the semi-final ranking (lowest first) and brackets are seeded by points, so order is confounded with
  skill. A real test needs seeding or prior-round scores as a control (Demo 3).
- **Individual judges.** The databases have empty judge-name fields, so judge-level bias (one strict or lenient
  judge across many rings) can't be measured; only seat-level.
- **Video.** These scores aren't matched to video yet. The World Championships clips are where PoomScore is
  compared with a panel performance by performance.
