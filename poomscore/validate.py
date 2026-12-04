"""Does PoomScore catch real-looking mistakes, and how often does it cry wolf? Error injection on REAL keypoints.

The Mendeley demonstrators perform every form correctly, so on their own they only measure false alarms. To
measure detection, known mistakes are written into copies of their real keypoint tracks, one mistake per copy,
and each copy is scored with stance ranges learned from the OTHER seven forms (leave-one-form-out):

  short       front foot slid back so the stance is 30% shorter   -> expect S01 (or S02) on that move
  very_short  front foot slid back so the stance is 50% shorter   -> expect S02 (or S01) on that move
  reversed    both feet turned 180 deg about the stance centre    -> expect D01 / D02 on that move

The foot points (ankle, heel, toe) and, by half the distance, the knee are moved in the camera that shows the
stance's length (front camera for East-West stances, side camera for North-South ones), with a 0.2 s ramp in
and out so the edit looks like a step rather than a jump. Everything else in the track is the real performance.
This is a controlled test of the scorer, not a substitute for judged mistakes on video: a real short stance
also changes the knee, hips and timing, which the edit does not.

Each setting of the stance ranges is one operating point: narrow ranges catch more and false-alarm more.

    python -m poomscore.validate --kp-dir <Mendeley keypoints> --out results/validation
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from . import calibrate as CB
from . import score as S
from .joints import J

# operating points: (stance ranges, stance mode, self tolerance). k = learned range, median +/- k robust SDs of
# the other forms; 'textbook' = config/stances.yaml as written; 'self' adds the athlete's-own-median check.
SETTINGS = {'textbook': (None, 'range', None), 'k=2': (2.0, 'range', None), 'k=3': (3.0, 'range', None),
            'k=3 + self 20%': (3.0, 'self', 0.20)}
PER_FORM = 3                          # stops edited per form and mistake type
RAMP = 6                              # frames (0.2 s at 30 fps)
FOOT = ['ankle', 'heel', 'toe']
EXPECT = {'short': {'S01', 'S02'}, 'very_short': {'S01', 'S02'}, 'reversed': {'D01', 'D02'}}


def _weights(n, i0, i1):
    w = np.zeros(n)
    w[i0:i1 + 1] = 1.0
    for r in range(1, RAMP + 1):
        if i0 - r >= 0:
            w[i0 - r] = 1 - r / (RAMP + 1)
        if i1 + r < n:
            w[i1 + r] = 1 - r / (RAMP + 1)
    return w


def inject(kp_f, kp_l, hold, kind):
    """Edited copies of the two (T, 16, 3) tracks with one mistake on one stop. Returns (kp_f, kp_l) or None."""
    kp_f, kp_l = kp_f.copy(), kp_l.copy()
    fps = 30.0
    i0, i1 = int(round(hold['t_start'] * fps)), int(round(hold['t_end'] * fps))
    facing, lead = hold['expected_facing'], hold.get('expected_lead')
    view = kp_f if facing in 'EW' else kp_l        # the camera that sees the stance's length across its image
    n = len(view)
    i1 = min(i1, n - 1)
    w = _weights(n, i0, i1)
    seg = view[i0:i1 + 1]
    ax = {s: np.nanmedian(seg[:, J[f'{s}_ankle'], 0]) for s in 'lr'}
    if not all(np.isfinite(list(ax.values()))):
        return None
    if kind in ('short', 'very_short'):
        if lead not in ('L', 'R'):
            return None
        f, b = lead.lower(), 'r' if lead == 'L' else 'l'
        dx = ax[f] - ax[b]
        frac = 0.3 if kind == 'short' else 0.5
        shift = -frac * dx                          # slide the front foot toward the back foot
        for p in FOOT:
            view[:, J[f'{f}_{p}'], 0] += w * shift
        view[:, J[f'{f}_knee'], 0] += w * shift * 0.5
    elif kind == 'reversed':
        for kp in (kp_f, kp_l):                      # turn both feet 180 deg about the stance centre, both views
            s = kp[i0:i1 + 1]
            cx = np.nanmedian((s[:, J['l_ankle'], 0] + s[:, J['r_ankle'], 0]) / 2)
            m = len(kp)
            ww = _weights(m, i0, min(i1, m - 1))
            for side in 'lr':
                for p in FOOT:
                    x = kp[:, J[f'{side}_{p}'], 0]
                    kp[:, J[f'{side}_{p}'], 0] = x + ww * (2 * cx - 2 * x)
    return kp_f, kp_l


def _save(src, kp, path):
    d = dict(np.load(src))
    d['common'] = kp.astype(np.float32)
    np.savez_compressed(path, **d)


def _hit(log, hold, kinds):
    return any(d.rule_id in kinds and d.hold == hold for d in log.deductions)


def run(kp_dir, out):
    os.makedirs(out, exist_ok=True)
    tmp = os.path.join(out, 'tmp'); os.makedirs(tmp, exist_ok=True)
    base = CB.load_stances()
    pairs = [(f, a, b) for f, a, b in S.pair_views(kp_dir) if f and b and
             os.path.exists(os.path.join(CB.CFG, 'forms', f'{f}.yaml'))]
    rows = {}
    for form, fr, la in pairs:
        _, r = S.run(fr, la, form, os.path.join(tmp, f'{form}_textbook'), stances=base)
        rows[form] = pd.DataFrame(r)
    settings = SETTINGS
    clean, trials = [], []
    for form, fr, la in pairs:
        F, L = np.load(fr)['common'].astype(float), np.load(la)['common'].astype(float)
        others = pd.concat([rows[g] for g in rows if g != form], ignore_index=True)
        form_def = S.load_form(form)
        leads = {h['hold']: h.get('lead') for h in form_def['holds']}
        for name, (k, mode, tol) in settings.items():
            S.STANCE_MODE, S.SELF_TOL = mode, tol or S.SELF_TOL
            st = base if k is None else dict(base, stances=CB.ranges_from(others, base, k)[0])
            log0, r0 = S.run(fr, la, form, os.path.join(tmp, 'clean'), stances=st)
            scored = [x for x in r0 if x['moves'] not in ('junbi', 'baro')]
            clean.append({'form': form, 'setting': name, 'stops': len(scored), 'false_alarms': len(log0.deductions),
                          'accuracy': log0.accuracy})
            flagged = {d.hold for d in log0.deductions}
            cand = [x for x in scored if x['expected_stance'] in ('ap_gubi', 'dwit_gubi')
                    and x['hold'] not in flagged and x['length_fl'] == x['length_fl']]
            pick = [cand[i] for i in np.linspace(0, len(cand) - 1, min(PER_FORM, len(cand))).round().astype(int)] if cand else []
            for h in pick:
                h = dict(h, expected_lead=leads.get(h['hold']))
                for kind in EXPECT:
                    ed = inject(F, L, h, kind)
                    if ed is None:
                        continue
                    pf, pl = os.path.join(tmp, 'F.npz'), os.path.join(tmp, 'L.npz')
                    _save(fr, ed[0], pf); _save(la, ed[1], pl)
                    log, _ = S.run(pf, pl, form, os.path.join(tmp, 'inj'), stances=st)
                    new = [d for d in log.deductions if d.hold != h['hold'] and d.hold not in flagged]
                    trials.append({'form': form, 'setting': name, 'hold': h['hold'], 'moves': h['moves'],
                                   'stance': h['expected_stance'], 'kind': kind,
                                   'detected': _hit(log, h['hold'], EXPECT[kind]),
                                   'any_deduction_on_move': any(d.hold == h['hold'] for d in log.deductions),
                                   'collateral': len(new),
                                   'rules_on_move': ' '.join(d.rule_id for d in log.deductions if d.hold == h['hold'])})
    S.STANCE_MODE = 'range'
    c, t = pd.DataFrame(clean), pd.DataFrame(trials)
    c.to_csv(os.path.join(out, 'clean_runs.csv'), index=False)
    t.to_csv(os.path.join(out, 'injected_trials.csv'), index=False)
    summ = []
    for name in settings:
        cc, tt = c[c.setting == name], t[t.setting == name]
        row = {'setting': name, 'stops': int(cc.stops.sum()), 'false_alarms': int(cc.false_alarms.sum()),
               'false_alarms_per_100_stops': round(100 * cc.false_alarms.sum() / max(1, cc.stops.sum()), 1),
               'mean_accuracy_clean': round(cc.accuracy.mean(), 2)}
        for kind in EXPECT:
            k = tt[tt.kind == kind]
            row[f'{kind}_detected'] = f'{int(k.detected.sum())}/{len(k)}'
            row[f'{kind}_recall'] = round(k.detected.mean(), 2) if len(k) else None
        summ.append(row)
    s = pd.DataFrame(summ)
    s.to_csv(os.path.join(out, 'summary.csv'), index=False)
    print(s.to_string(index=False))
    return s, c, t


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--kp-dir', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    run(a.kp_dir, a.out)


if __name__ == '__main__':
    main()
