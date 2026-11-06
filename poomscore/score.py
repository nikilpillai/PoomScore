"""Keypoints -> timestamped stance / direction / foot deductions (Tasks 3, 7, 9).

    python -m poomscore.score --frontal F.npz [--lateral L.npz] --form taegeuk_1 --out results/t1
    python -m poomscore.score --kp-dir <keypoints folder> --out results/      # every form, both views

Pipeline: load views -> find holds -> measure each hold (facing, stance) per camera -> fuse cameras ->
align holds to the form -> apply rules -> Log (JSON + CSV + readable table).
"""
import argparse
import csv
import glob
import os
import re
from dataclasses import dataclass

import numpy as np
import yaml

from . import geometry as G
from .deductions import Log, load_rules
from .joints import CONF_THR
from .segment import count_steps, Hold, STILL_FOOT_SPEED, track_speed
from .joints import J

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG = os.path.join(ROOT, 'config')

FACING_SMALL_DEG = 25   # D01 above this
FACING_BIG_DEG = 60     # D02 above this
STOP_S = 3.0            # T03
MAX_FORM_S = 90.0       # FS01
GAP = 1.2               # alignment gap penalty


# ---------------- views ----------------
@dataclass
class View:
    name: str
    kp: np.ndarray
    v: np.ndarray
    fps: float
    torso: float
    leg: float
    foot_px: float
    widths: dict
    look: str = None


def load_view(path, name, model='rtmpose_halpe26', foot_per_leg=0.30):
    d = np.load(path)
    kp = d['common'].astype(float)
    v = G.valid_mask(kp, CONF_THR.get(model, 0.3))
    torso, leg = G.torso_length(kp, v), G.leg_length(kp, v)
    return View(name, kp, v, float(d['fps']), torso, leg, foot_per_leg * leg, G.full_widths(kp, v))


def load_form(form):
    path = form if form.endswith('.yaml') else os.path.join(CFG, 'forms', f'{form}.yaml')
    with open(path) as f:
        return yaml.safe_load(f)


def load_stances(path=None):
    with open(path or os.path.join(CFG, 'stances.yaml')) as f:
        return yaml.safe_load(f)


# ---------------- holds across views ----------------
def detect_holds(views):
    """Feet count as still only if still in EVERY camera (depth motion is invisible to one camera)."""
    T = min(len(w.kp) for w in views)
    fps = views[0].fps
    speeds = []
    for w in views:
        for s in 'lr':
            speeds.append(track_speed(w.kp[:T, J[f'{s}_ankle'], :2], w.fps, w.torso))
    still = (np.stack(speeds, 1) < STILL_FOOT_SPEED).all(1)
    # reuse find_holds' run-length logic on the combined mask
    holds, t, min_len = [], 0, max(2, int(round(0.2 * fps)))
    while t < T:
        if still[t]:
            s = t
            while t < T and still[t]:
                t += 1
            if t - s >= min_len:
                holds.append(Hold(s, t - 1, fps))
        else:
            t += 1
    return holds


# ---------------- measuring one hold ----------------
def measure_hold(views, hold, lead):
    frames = hold.core()
    per_view = {}
    for w in views:
        a_s, b_s, q_s = [], [], []
        for t in frames:
            a, b, q = G.facing_components(w.kp[t], w.widths, w.v[t])
            if np.isfinite(a):
                a_s.append(a); b_s.append(b); q_s.append(q)
        if not a_s:
            continue
        f = G.facing_vector(float(np.median(a_s)), float(np.median(b_s)), w.look)
        knee_side = {'L': 'l', 'R': 'r'}.get(lead)
        ms = [G.stance_measurement(w.kp[t], w.v[t], f, w.look, w.foot_px, knee_side) for t in frames]
        agg = {}
        for k in ('length_fl', 'width_fl', 'knee_deg'):
            vals = [m[k] for m in ms if m[k] is not None]
            agg[k] = float(np.median(vals)) if len(vals) >= max(2, len(ms) // 3) else None
        per_view[w.name] = {'f': f, 'q': float(np.mean(q_s)), **agg,
                            'side_on': float(np.median([m['side_on'] for m in ms]))}
    return per_view


def fuse(per_view):
    if not per_view:
        return None
    fs = np.array([p['f'] * p['q'] for p in per_view.values() if np.all(np.isfinite(p['f']))])
    if not len(fs):
        return None
    f = fs.sum(0); f = f / (np.linalg.norm(f) + 1e-9)
    out = {'f': f, 'facing': G.nearest_compass(f), 'cameras': {}}
    for k in ('length_fl', 'width_fl', 'knee_deg'):
        cands = [(n, p[k]) for n, p in per_view.items() if p[k] is not None]
        if cands:   # knee and length: prefer the most side-on camera
            n, val = max(cands, key=lambda c: per_view[c[0]]['side_on'] if k != 'width_fl'
                         else -per_view[c[0]]['side_on'])
            out[k] = val; out['cameras'][k] = n
        else:
            out[k] = None
    views = list(per_view.values())
    out['view_disagree_deg'] = (G.angle_between(views[0]['f'], views[1]['f'])
                                if len(views) == 2 and all(np.all(np.isfinite(p['f'])) for p in views) else 0.0)
    return out


# ---------------- stance classification ----------------
KNEE_DEG_PER_FL = 30.0


def out_of_range(meas, spec):
    sq, n = 0.0, 0
    for k, scale in (('length_fl', 1.0), ('width_fl', 1.0), ('knee_deg', KNEE_DEG_PER_FL)):
        if meas.get(k) is None or k not in spec:
            continue
        lo, hi = spec[k]
        x = meas[k]
        gap = (lo - x if x < lo else x - hi if x > hi else 0.0) / scale
        sq += gap * gap; n += 1
    return (np.sqrt(sq) if n else None), n


def classify(meas, stances):
    scores = {}
    for name, spec in stances['stances'].items():
        dist, n = out_of_range(meas, spec)
        if dist is not None:
            scores[name] = dist
    if not scores:
        return None, {}
    return min(scores, key=scores.get), scores


# ---------------- alignment ----------------
def align(measured, expected):
    """Needleman-Wunsch: detected holds vs the form's holds. Returns list of (i or None, j or None)."""
    n, m = len(measured), len(expected)

    def cost(i, j):
        mh = measured[i]
        if mh is None:
            return GAP
        c = G.angle_between(mh['f'], G.vec(expected[j]['facing'])) / 90.0
        if mh.get('best') and mh['best'] != expected[j]['stance']:
            c += 0.4
        return c

    D = np.zeros((n + 1, m + 1)); P = np.zeros((n + 1, m + 1), int)
    D[1:, 0] = GAP * np.arange(1, n + 1); D[0, 1:] = GAP * np.arange(1, m + 1)
    P[1:, 0] = 1; P[0, 1:] = 2
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            opts = (D[i - 1, j - 1] + cost(i - 1, j - 1), D[i - 1, j] + GAP, D[i, j - 1] + GAP)
            P[i, j] = int(np.argmin(opts)); D[i, j] = min(opts)
    pairs, i, j = [], n, m
    while i > 0 or j > 0:
        p = P[i, j] if i > 0 and j > 0 else (1 if i > 0 else 2)
        if p == 0:
            pairs.append((i - 1, j - 1)); i -= 1; j -= 1
        elif p == 1:
            pairs.append((i - 1, None)); i -= 1
        else:
            pairs.append((None, j - 1)); j -= 1
    return pairs[::-1]


# ---------------- scoring ----------------
def score(views, form, rules=None, stances=None, video_name=''):
    rules = rules or load_rules(os.path.join(CFG, 'wt_accuracy_rules.yaml'))
    stances = stances or load_stances()
    form = load_form(form) if isinstance(form, str) else form
    log = Log(rules, video_name, form['form'])

    holds = detect_holds(views)
    if not holds:
        log.flag('no_holds', 0, 0, 'no frames where both feet were still; check keypoints')
        return log, []
    # camera directions: assume Junbi faces N on the first hold unless given
    for w in views:
        if w.look is None:
            w.look = G.infer_camera_look(w.kp, w.v, w.widths, holds[0].core())
    log.meta = {'cameras': {w.name: w.look for w in views}, 'holds_detected': len(holds),
                'holds_expected': len(form['holds']), 'fps': views[0].fps,
                'foot_px': {w.name: round(w.foot_px, 1) for w in views}}

    measured = []
    for h in holds:
        mv = fuse(measure_hold(views, h, None))
        if mv:
            mv['best'], mv['stance_scores'] = classify(mv, stances)
        measured.append(mv)
    pairs = align(measured, form['holds'])

    rows, prev_det = [], None
    for i, j in pairs:
        if j is None:
            h = holds[i]
            log.flag('extra_hold', h.t_start, h.start,
                     f'stop at {h.t_start:.2f}s ({h.duration:.2f}s) matches no movement: hesitation or extra step?')
            continue
        exp = form['holds'][j]
        if i is None:
            log.flag('missing_hold', 0, 0, f'no stance found for moves {exp["moves"]} ({exp["stance"]} facing {exp["facing"]})')
            continue
        h = holds[i]
        # re-measure with the expected lead foot so the knee angle is the FRONT knee
        mv = fuse(measure_hold(views, h, exp['lead'])) or measured[i]
        mv['best'], mv['stance_scores'] = classify(mv, stances)
        is_ready = exp['stance'] == 'naranhi'
        row = {'hold': j, 'moves': '/'.join(map(str, exp['moves'])), 't_start': round(h.t_start, 3),
               't_end': round(h.t_end, 3), 'frame': h.start, 'expected_stance': exp['stance'],
               'expected_facing': exp['facing'], 'facing': mv['facing'],
               'facing_err_deg': round(G.angle_between(mv['f'], G.vec(exp['facing'])), 1),
               'length_fl': mv['length_fl'], 'width_fl': mv['width_fl'], 'knee_deg': mv['knee_deg'],
               'best_stance': mv['best'], 'duration_s': round(h.duration, 2)}
        rows.append(row)
        cam_note = ', '.join(f'{k}:{v}' for k, v in mv['cameras'].items())

        # --- direction (D01 / D02) ---
        err = row['facing_err_deg']
        if err > FACING_BIG_DEG:
            log.add('D02', exp, h.t_start, h.t_end, h.start, {'facing': mv['facing'], 'error_deg': err},
                    {'facing': exp['facing']}, 'fused', 0.8,
                    f'faced {mv["facing"]} instead of {exp["facing"]} ({err:.0f} deg off)')
        elif err > FACING_SMALL_DEG:
            log.add('D01', exp, h.t_start, h.t_end, h.start, {'facing': mv['facing'], 'error_deg': err},
                    {'facing': exp['facing'], 'tolerance_deg': FACING_SMALL_DEG}, 'fused', 0.6,
                    f'body {err:.0f} deg off {exp["facing"]}')
        if mv['view_disagree_deg'] > 60:
            log.flag('camera_disagree', h.t_start, h.start,
                     f'cameras disagree on facing by {mv["view_disagree_deg"]:.0f} deg (left/right swap?)')

        # --- stance (S01 / S02) ---
        spec = stances['stances'].get(exp['stance'])
        if spec and not is_ready:
            d_exp, n_feat = out_of_range(mv, spec)
            missing = [k for k in ('length_fl', 'width_fl', 'knee_deg') if k in spec and mv[k] is None]
            if d_exp is not None and missing:
                log.flag('stance_partial', h.t_start, h.start,
                         f'moves {row["moves"]}: checked {n_feat} of 3 stance measures; '
                         f'{", ".join(missing)} not visible from these cameras')
            if d_exp is None:
                log.flag('stance_unmeasured', h.t_start, h.start,
                         f'moves {row["moves"]}: no camera could see this stance (add a side view)')
            elif d_exp > 0:
                meas = {k: round(mv[k], 2) for k in ('length_fl', 'width_fl', 'knee_deg') if mv[k] is not None}
                want = {k: spec[k] for k in meas}
                best = mv['best']
                d_best = mv['stance_scores'].get(best, d_exp)
                wrong_type = best != exp['stance'] and d_best < d_exp and d_exp >= stances['wrong_type_margin_fl']
                if wrong_type:
                    log.add('S02', exp, h.t_start, h.t_end, h.start, meas | {'looks_like': best}, want,
                            cam_note, 0.7, f'{exp["stance"]} expected, measured stance looks like {best}')
                else:
                    which = [k for k in meas if not (spec[k][0] <= meas[k] <= spec[k][1])]
                    log.add('S01', exp, h.t_start, h.t_end, h.start, meas, want, cam_note, 0.7,
                            f'{exp["stance"]} off on {", ".join(which)}')

        # --- stop >= 3 s (T03) ---
        if not is_ready and h.duration >= STOP_S:
            log.add('T03', exp, h.t_start, h.t_end, h.start, {'stop_s': round(h.duration, 2)},
                    {'max_s': STOP_S}, 'any', 0.9, f'held still {h.duration:.1f}s')

        # --- foot moved twice (F02) ---
        if prev_det is not None and not exp.get('kick') and not is_ready:
            a, b = holds[prev_det].end + 1, h.start
            steps = max(sum(count_steps(w.kp, a, b, w.fps, w.torso, w.foot_px).values()) for w in views)
            if steps > 1:
                log.add('F02', exp, holds[prev_det].t_end, h.t_start, a, {'steps': steps}, {'steps': 1},
                        'max over cameras', 0.6, f'{steps} separate foot movements into this stance')
        prev_det = i

    # --- final-score timing (FS01): Junbi end to Baro start ---
    js = [r for r in rows if r['expected_stance'] == 'naranhi']
    if len(js) >= 2:
        dur = js[-1]['t_start'] - js[0]['t_end']
        log.meta['form_duration_s'] = round(dur, 2)
        if dur > MAX_FORM_S:
            log.add('FS01', form['holds'][-1], js[-1]['t_start'], js[-1]['t_start'], js[-1]['frame'],
                    {'duration_s': round(dur, 1)}, {'max_s': MAX_FORM_S}, 'any', 0.9, final=True)
    return log, rows


def save_rows(rows, path):
    if not rows:
        return
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


# ---------------- batch over the Mendeley set ----------------
def pair_views(kp_dir, model='rtmpose_halpe26'):
    """Pair ..._Frontal_..npz with the matching ..._Lateral_..npz. Returns [(form, frontal, lateral|None)]."""
    out = []
    for fpath in sorted(glob.glob(os.path.join(kp_dir, f'*Frontal*__{model}.npz'))):
        lpath = fpath.replace('Frontal', 'Lateral')
        m = re.search(r'taegeuk[_\s-]*(\d)', os.path.basename(fpath).lower())
        out.append((f'taegeuk_{m.group(1)}' if m else None, fpath, lpath if os.path.exists(lpath) else None))
    return out


def run(frontal, lateral, form, out_stem, frontal_look=None, lateral_look=None):
    st = load_stances()
    views = [load_view(frontal, 'frontal', foot_per_leg=st['foot_per_leg'])]
    views[0].look = frontal_look
    if lateral:
        views.append(load_view(lateral, 'lateral', foot_per_leg=st['foot_per_leg']))
        views[1].look = lateral_look
    log, rows = score(views, form, stances=st, video_name=os.path.basename(frontal).split('__rtmpose')[0])
    os.makedirs(os.path.dirname(out_stem) or '.', exist_ok=True)
    log.save(out_stem)
    save_rows(rows, out_stem + '_holds.csv')
    with open(out_stem + '.txt', 'w') as f:
        f.write(log.table() + '\n')
    return log, rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--frontal'); ap.add_argument('--lateral')
    ap.add_argument('--form', default='taegeuk_1')
    ap.add_argument('--kp-dir', help='score every paired Frontal/Lateral npz in this folder')
    ap.add_argument('--frontal-look', help="direction the frontal camera looks (default: inferred, usually S)")
    ap.add_argument('--lateral-look', help='direction the lateral camera looks (default: inferred)')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    if a.kp_dir:
        for form, f, l in pair_views(a.kp_dir):
            if not form or not os.path.exists(os.path.join(CFG, 'forms', f'{form}.yaml')):
                print(f'skip {os.path.basename(f)}: no config/forms/{form}.yaml yet'); continue
            log, _ = run(f, l, form, os.path.join(a.out, form), a.frontal_look, a.lateral_look)
            print(log.table(), '\n')
    else:
        log, _ = run(a.frontal, a.lateral, a.form, a.out, a.frontal_look, a.lateral_look)
        print(log.table())


if __name__ == '__main__':
    main()
