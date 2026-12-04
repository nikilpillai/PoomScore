"""Everything shown at Demo 2 (35%), from the Mendeley keypoints, in one run.

    python scripts/demo2.py <Mendeley keypoint folder> results/demo2 [<folder with the Mendeley mp4s>]

Outputs (results/demo2/):
  <form>.json / .txt / _holds.csv / _floor.png   every Taegeuk form scored with stance ranges learned from the
                                                 other seven forms (k = 2 robust SDs, poomscore/calibrate.py)
  forms_summary.csv                              textbook vs learned ranges, per form
  planted/                                       Taegeuk 2 with three mistakes written into its real keypoints
                                                 (short stance, very short stance, feet reversed), scored the
                                                 same way, with floor diagram and demo video
  taegeuk_8_demo.mp4                             the real Taegeuk 8 performance, scored, as a demo video
  validation/                                    error-injection test at four range settings (validate.py)
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from poomscore import calibrate as CB, report as RP, score as S, validate as V  # noqa: E402

K = 2.0
PLANTED = {'form': 'taegeuk_2', 'mistakes': [(2, 'short'), (4, 'reversed'), (8, 'very_short')]}


def video_for(vid_dir, npz):
    if not vid_dir:
        return None
    stem = os.path.basename(npz).split('__rtmpose')[0].split('__')[-1]      # e.g. 8th_Frontal
    for root, _, files in os.walk(vid_dir):
        if f'{stem}.mp4' in files:
            return os.path.join(root, f'{stem}.mp4')
    return None


def main(kp_dir, out, vid_dir=None):
    os.makedirs(out, exist_ok=True)
    base = CB.load_stances()
    pairs = [(f, a, b) for f, a, b in S.pair_views(kp_dir) if f and b]
    rows, text = {}, {}
    for form, fr, la in pairs:
        log, r = S.run(fr, la, form, os.path.join(out, 'textbook', form), stances=base)
        rows[form], text[form] = pd.DataFrame(r), log
    summary, learned = [], {}
    for form, fr, la in pairs:
        others = pd.concat([rows[g] for g in rows if g != form], ignore_index=True)
        st = dict(base, stances=CB.ranges_from(others, base, K)[0])
        learned[form] = st
        log, r = S.run(fr, la, form, os.path.join(out, form), stances=st)
        res = log.to_dict()
        RP.floor_diagram(S.load_form(form), res, os.path.join(out, f'{form}_floor.png'))
        n = len([x for x in r if x['moves'] not in ('junbi', 'baro')])
        summary.append({'form': form, 'stops_scored': n, 'textbook_accuracy': text[form].accuracy,
                        'textbook_deductions': len(text[form].deductions), 'learned_accuracy': log.accuracy,
                        'learned_deductions': len(log.deductions), 'review_flags': len(log.flags),
                        'rules': ' '.join(f'{d.rule_id}@{d.timestamp}' for d in log.deductions)})
        if form == 'taegeuk_8':
            RP.demo_video(fr, la, res, os.path.join(out, 'taegeuk_8_demo.mp4'), video_for(vid_dir, fr),
                          video_for(vid_dir, la), title='Taegeuk 8, Mendeley reference performance')
    pd.DataFrame(summary).to_csv(os.path.join(out, 'forms_summary.csv'), index=False)
    print(pd.DataFrame(summary).drop(columns='rules').to_string(index=False))

    # planted mistakes in real keypoints
    form = PLANTED['form']
    fr, la = [(a, b) for f, a, b in pairs if f == form][0]
    F, L = np.load(fr)['common'].astype(float), np.load(la)['common'].astype(float)
    hr = {int(x['hold']): x for x in rows[form].to_dict('records')}
    leads = {h['hold']: h.get('lead') for h in S.load_form(form)['holds']}
    for hold, kind in PLANTED['mistakes']:
        F, L = V.inject(F, L, dict(hr[hold], expected_lead=leads[hold]), kind)
    pdir = os.path.join(out, 'planted'); os.makedirs(pdir, exist_ok=True)
    pf, pl = os.path.join(pdir, 'F__rtmpose_halpe26.npz'), os.path.join(pdir, 'L__rtmpose_halpe26.npz')
    V._save(fr, F, pf); V._save(la, L, pl)
    log, _ = S.run(pf, pl, form, os.path.join(pdir, form), stances=learned[form])
    res = log.to_dict()
    RP.floor_diagram(S.load_form(form), res, os.path.join(pdir, f'{form}_planted_floor.png'))
    RP.demo_video(pf, pl, res, os.path.join(pdir, f'{form}_planted_demo.mp4'),
                  title='Taegeuk 2: 3 mistakes planted in real keypoints')
    planted = [{'hold': h, 'moves': hr[h]['moves'], 'planted': k,
                'found': ' '.join(f'{d.rule_id} -{d.points} at {d.timestamp}' for d in log.deductions if d.hold == h) or 'missed'}
               for h, k in PLANTED['mistakes']]
    others = [f'{d.rule_id}@{d.timestamp} move {d.moves}' for d in log.deductions
              if d.hold not in {h for h, _ in PLANTED['mistakes']}]
    pd.DataFrame(planted).to_csv(os.path.join(pdir, 'planted_vs_found.csv'), index=False)
    print(pd.DataFrame(planted).to_string(index=False)); print('other deductions:', others)

    V.run(kp_dir, os.path.join(out, 'validation'))


if __name__ == '__main__':
    main(*sys.argv[1:4])
