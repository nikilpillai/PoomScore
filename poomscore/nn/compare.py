"""Put the rules, gradient boosting and PoomNet side by side on the same leave-one-form-out stops.

    python -m poomscore.nn.compare --dir results/nn
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

from .data import CLASSES, MEAS


def stance_scores(true, pred):
    from sklearn.metrics import f1_score
    true, pred = pd.Series(true).astype(str), pd.Series(pred).astype(str)
    return {'accuracy': float((true.values == pred.values).mean()),
            'macro_f1': float(f1_score(true, pred, average='macro', labels=CLASSES, zero_division=0))}


def stop_scores(stops):
    tp, nt, npred = stops.tp.sum(), stops.n_true.sum(), stops.n_pred.sum()
    p, r = tp / max(npred, 1), tp / max(nt, 1)
    w = stops.tp / max(tp, 1)
    return {'stop_precision': float(p), 'stop_recall': float(r), 'stop_f1': float(2 * p * r / max(p + r, 1e-9)),
            'start_err_ms': float((stops.start_ms.fillna(0) * w).sum()), 'end_err_ms': float((stops.end_ms.fillna(0) * w).sum())}


def measurement_scores(holds):
    """Mean absolute error of PoomNet's one-camera measurement vs the two-camera answer, next to a naive guess
    (the average of the other forms' stops of the same true stance)."""
    out = {}
    for k in MEAS:
        err = (holds[f'{k}_pred'] - holds[f'{k}_true']).abs()
        naive = []
        for _, h in holds.iterrows():
            o = holds[(holds.form != h.form) & (holds.true == h.true)][f'{k}_true']
            naive.append(abs(o.mean() - h[f'{k}_true']) if len(o) else np.nan)
        out[f'{k}_mae'] = float(err.mean())
        out[f'{k}_naive_mae'] = float(np.nanmean(naive))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default='results/nn')
    a = ap.parse_args()
    rows = []
    base = pd.read_csv(os.path.join(a.dir, 'baselines_holds.csv'))
    rows.append({'method': 'Rules (today)', 'input': 'two cameras, 4 measurements', **stance_scores(base.true, base.rules)})
    rows.append({'method': 'Gradient boosting', 'input': 'two cameras, 4 measurements', **stance_scores(base.true, base.gbm)})
    for p in sorted(glob.glob(os.path.join(a.dir, 'poomnet_*_holds.csv'))):
        view = os.path.basename(p)[len('poomnet_'):-len('_holds.csv')]
        h = pd.read_csv(p)
        s = pd.read_csv(p.replace('_holds.csv', '_stops.csv'))
        rows.append({'method': 'PoomNet v0', 'input': f'{view} camera, raw keypoints', **stance_scores(h.true, h.pred),
                     **stop_scores(s), **measurement_scores(h)})
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(a.dir, 'comparison.csv'), index=False)
    print(t.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
