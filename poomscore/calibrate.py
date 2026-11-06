"""Turn reference performances into stance tolerances (the plan from Presentation 1, slide 8).

The Mendeley demonstrators are treated as "correct". For each stance type, collect the per-hold
measurements PoomScore produced (results/*_holds.csv) and set the range to mean +/- k*sd, clipped to
never be tighter than the keypoint noise. Writes config/stances_calibrated.yaml for review; it does NOT
overwrite stances.yaml, because a human should compare the two (and cite the change in the journal).

    python -m poomscore.calibrate --holds results/*_holds.csv --k 2.5
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
import yaml

from .score import CFG, load_stances

FEATURES = ('length_fl', 'width_fl', 'knee_deg')
MIN_HALF_WIDTH = {'length_fl': 0.25, 'width_fl': 0.15, 'knee_deg': 8.0}


def calibrate(paths, k=2.5, min_n=6):
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    base = load_stances()
    out = {'foot_per_leg': base['foot_per_leg'], 'wrong_type_margin_fl': base['wrong_type_margin_fl'],
           'stances': {}, 'calibration': {'files': [os.path.basename(p) for p in paths], 'k_sd': k}}
    for st, spec in base['stances'].items():
        rows = df[df.expected_stance == st]
        new = dict(spec)
        for f in FEATURES:
            vals = rows[f].dropna().values
            if len(vals) >= min_n:
                m, s = float(np.mean(vals)), float(np.std(vals, ddof=1))
                half = max(k * s, MIN_HALF_WIDTH[f])
                new[f] = [round(m - half, 2), round(m + half, 2)]
                out['calibration'][f'{st}.{f}'] = {'n': int(len(vals)), 'mean': round(m, 3), 'sd': round(s, 3),
                                                   'old': spec.get(f)}
        out['stances'][st] = new
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--holds', nargs='+', required=True)
    ap.add_argument('--k', type=float, default=2.5)
    a = ap.parse_args()
    paths = sorted({p for pat in a.holds for p in glob.glob(pat)})
    res = calibrate(paths, a.k)
    path = os.path.join(CFG, 'stances_calibrated.yaml')
    with open(path, 'w') as f:
        yaml.safe_dump(res, f, sort_keys=False)
    for key, v in res['calibration'].items():
        if isinstance(v, dict):
            print(f"{key:<22} n={v['n']:<3} mean={v['mean']:<7} sd={v['sd']:<6} was {v['old']}")
    print('wrote', path)


if __name__ == '__main__':
    main()
