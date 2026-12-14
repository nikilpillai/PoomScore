"""Export Mendeley keypoints + PoomScore's detected stops for the stop/stance checking page (15 fps).

    python scripts/export_label_data.py <kp dir> <holds dir> <out dir>
Writes one <form>.json per form: {fps, frames, views: {frontal|lateral: {w, h, pts}}, holds: [...]}.
pts is a flat list per frame of 26 x,y pairs in pixels of a box fitted around the athlete (-1 = not seen).
"""
import glob, json, os, re, sys
import numpy as np
import pandas as pd

kp_dir, holds_dir, out = sys.argv[1:4]
STEP = 2
os.makedirs(out, exist_ok=True)
index = []
for hp in sorted(glob.glob(os.path.join(holds_dir, 'taegeuk_*_holds.csv'))):
    form = os.path.basename(hp)[:-len('_holds.csv')]
    n = form.split('_')[1]
    views, fps, T = {}, None, None
    for view, tag in (('frontal', 'Frontal'), ('lateral', 'Lateral')):
        p = glob.glob(os.path.join(kp_dir, f'*Taegeuk_{n}*_{tag}_*rtmpose_halpe26.npz'))
        z = np.load(p[0]); fps = float(z['fps']); nat = z['native'].astype(float)
        T = len(nat) if T is None else min(T, len(nat))
        views[view] = nat
    out_views = {}
    for view, nat in views.items():
        nat = nat[:T:STEP]
        ok = nat[..., 2] >= 0.3
        xy = nat[..., :2]
        lo = np.nanpercentile(xy[ok], 0.5, axis=0) - 20; hi = np.nanpercentile(xy[ok], 99.5, axis=0) + 20
        rel = np.round(xy - lo).astype(int)
        rel[~ok] = -1
        out_views[view] = {'w': int(hi[0] - lo[0]), 'h': int(hi[1] - lo[1]), 'pts': rel.reshape(len(rel), -1).tolist()}
    h = pd.read_csv(hp)
    holds = [{'id': int(i), 'move': str(r.moves), 'expected': str(r.expected_stance), 'rules': str(r.best_stance),
              'start': int(round(r.t_start * fps / STEP)), 'end': int(round(r.t_end * fps / STEP))} for i, r in h.iterrows()]
    nF = len(out_views['frontal']['pts'])
    json.dump({'form': form, 'fps': fps / STEP, 'frames': nF, 'views': out_views, 'holds': holds},
              open(os.path.join(out, f'{form}.json'), 'w'), separators=(',', ':'))
    index.append({'form': form, 'frames': nF, 'holds': len(holds)})
json.dump(index, open(os.path.join(out, 'index.json'), 'w'))
print(index)
