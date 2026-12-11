"""World Championships (or any judged competition) footage, end to end: one command per clip list.

    python -m poomscore.worlds --clips scripts/clips.csv --videos videos/competition \
        --keypoints keypoints/competition --out results/worlds [--overlay]

For each row of the clip list (one athlete, one form; see docs/competition_video.md for the columns):
  1. keypoints   RTMPose on videos/<short_name>.mp4, following the athlete on the side given (skipped if the
                 .npz already exists, so a Colab disconnect costs nothing)
  2. score       the rule-based Accuracy for that form, on the mat plane if the row names a mat calibration
  3. report      floor diagram (+ overlay video with --overlay) for checking each deduction by eye
  4. features    rule results + motion measures (features.py)
Then, over all clips:
  5. dataset.csv            one row per performance: clip info, judge scores, features
  6. vs_judges.csv          rule-based Accuracy against each panel (judges.py)
  7. model/report.json      the learned layer, cross-validated (model.py), once there are enough clips

Rows whose form has no file in config/forms/ (Taebaek and up for now) are skipped with a message; their judge
scores still count in the panel statistics.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from . import features as FT
from . import judges as JG
from . import model as MD
from . import score as SC

MODEL = 'rtmpose_halpe26'


def form_file(form):
    return os.path.join(SC.CFG, 'forms', f'{form}.yaml')


def _s(v):
    return '' if v is None or (isinstance(v, float) and np.isnan(v)) else str(v).strip()


def _trim(kp, start, end, out_dir):
    """Keep only the performance: from the start command (start, seconds into the clip) to the return to junbi
    (end). The clips include the athletes standing before and after; matching the form's moves to stops there
    shifts every move. Times in the log are then from the start of the performance. No start/end: unchanged."""
    s, e = (float(x) if pd.notna(x) and str(x).strip() != '' else None for x in (start, end))
    if s is None and e is None:
        return kp
    z = dict(np.load(kp, allow_pickle=True))
    fps = float(z['fps'])
    n = len(z['found'])
    a, b = int(round((s or 0) * fps)), min(n, int(round(e * fps)) if e else n)
    for k in ('common', 'native', 'found'):
        z[k] = z[k][a:b]
    z['trim_start_s'] = s or 0.0
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, os.path.basename(kp))
    np.savez_compressed(path, **z)
    return path


def run(clips_csv, videos, kp_dir, out, overlay=False, skip_extract=False):
    clips = pd.read_csv(clips_csv)
    os.makedirs(out, exist_ok=True)
    stances = SC.load_stances()
    runner, rows = None, []
    for _, c in clips.iterrows():
        name, form = _s(c.get('short_name')), _s(c.get('form')).lower().replace(' ', '_')
        if not name or not form:
            continue
        if not os.path.exists(form_file(form)):
            print(f'{name}: no config/forms/{form}.yaml yet, skipped'); continue
        kp = os.path.join(kp_dir, f'{name}__{MODEL}.npz')
        if not os.path.exists(kp):
            vid = os.path.join(videos, f'{name}.mp4')
            if skip_extract or not os.path.exists(vid):
                print(f'{name}: no keypoints and {"extraction skipped" if skip_extract else "no video " + vid}'); continue
            from . import extract as EX
            runner = runner or EX.RUNNERS[MODEL]()
            os.makedirs(kp_dir, exist_ok=True)
            side = _s(c.get('athlete_side')) or 'largest'
            outs = {side: kp}
            if side in ('left', 'right'):   # the other athlete of the same match: same footage, one pass
                other = 'right' if side == 'left' else 'left'
                mate = clips[(clips['url'] == c['url']) & (clips['start'] == c['start']) & (clips['end'] == c['end'])
                             & (clips['athlete_side'] == other)]
                if len(mate):
                    outs[other] = os.path.join(kp_dir, f"{_s(mate.iloc[0]['short_name'])}__{MODEL}.npz")
            EX.extract_multi(runner, vid, outs)
        mat = _s(c.get('mat'))
        if mat and not os.path.exists(mat):
            print(f'{name}: mat calibration {mat} not found, scoring without it'); mat = ''
        kp = _trim(kp, c.get('perf_start'), c.get('perf_end'), os.path.join(kp_dir, 'trimmed'))
        stem = os.path.join(out, name)
        tf = os.path.join(os.path.dirname(form_file(form)), 'timing', f'{form}.csv')
        timing = pd.read_csv(tf)['frac'].tolist() if os.path.exists(tf) else None
        log, holds = SC.run(kp, None, form, stem, frontal_look=_s(c.get('camera_look')) or None, mat=mat or None,
                            timing=timing)
        if overlay:
            from . import report as RP
            res = log.to_dict()
            RP.floor_diagram(SC.load_form(form), res, stem + '_floor.png')
            vid = os.path.join(videos, f'{name}.mp4')
            RP.overlay_video(kp, res, stem + '_overlay.mp4', vid if os.path.exists(vid) else None)
        from . import diagrams as DG
        DG.cards(log.to_dict(), stem + '_stances.png')   # expected vs measured, one panel per stance deduction
        f = FT.compute(kp, log.to_dict(), holds, SC.load_form(form), stances, MODEL)
        print(f'{name}: {form} | rule-based Accuracy {log.accuracy:.1f} | {len(log.deductions)} deductions, '
              f'{len(log.flags)} review flags')
        rows.append({**c.to_dict(), **f, 'mat_used': bool(mat)})
    if not rows:
        print('nothing scored'); return None
    ds = pd.DataFrame(rows)
    ds.to_csv(os.path.join(out, 'dataset.csv'), index=False)
    summary = {'performances_scored': len(ds)}
    M = JG.panel_matrix(ds, 'acc')
    if np.isfinite(M).any():
        cmp = JG.compare(ds['poomscore_accuracy'], M)
        pd.concat([ds[['short_name', 'form']], cmp], axis=1).to_csv(os.path.join(out, 'vs_judges.csv'), index=False)
        summary['rules_only_vs_panel_MAE'] = round(float(cmp['model_vs_panel_mean'].mean()), 3)
        summary['judge_vs_other_judges_MAE'] = (round(float(np.nanmean(cmp['judge_vs_others_mean'])), 3)
                                                if cmp['judge_vs_others_mean'].notna().any() else None)
        rep = {}
        for t in ('acc', 'pre'):
            r, m, per = MD.evaluate(ds, t)
            rep[r['target']] = r
            if m:
                os.makedirs(os.path.join(out, 'model'), exist_ok=True)
                with open(os.path.join(out, 'model', f'model_{t}.json'), 'w') as fh:
                    json.dump(m, fh, indent=1)
                per.to_csv(os.path.join(out, 'model', f'cv_predictions_{t}.csv'), index=False)
        os.makedirs(os.path.join(out, 'model'), exist_ok=True)
        with open(os.path.join(out, 'model', 'report.json'), 'w') as fh:
            json.dump(rep, fh, indent=1)
        summary['model'] = rep
    with open(os.path.join(out, 'summary.json'), 'w') as fh:
        json.dump(summary, fh, indent=1, default=float)
    print(json.dumps(summary, indent=1, default=float))
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--clips', required=True)
    ap.add_argument('--videos', default='videos/competition')
    ap.add_argument('--keypoints', default='keypoints/competition')
    ap.add_argument('--out', default='results/worlds')
    ap.add_argument('--overlay', action='store_true', help='also write overlay videos (slow)')
    ap.add_argument('--skip-extract', action='store_true', help='score only clips whose keypoints already exist')
    a = ap.parse_args()
    run(a.clips, a.videos, a.keypoints, a.out, a.overlay, a.skip_extract)


if __name__ == '__main__':
    main()
