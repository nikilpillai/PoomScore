"""Keypoints -> timestamped stance / direction / foot deductions (Tasks 3, 7, 9).

    python -m poomscore.score --frontal F.npz [--lateral L.npz] --form taegeuk_1 --out results/t1
    python -m poomscore.score --kp-dir <keypoints folder> --out results/      # every form, both views
    python -m poomscore.score --frontal clip.npz --form koryo --mat config/mats/court1.yaml --out r/clip   # one camera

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

from . import floor as FL
from . import geometry as G
from . import mat as MAT
from .deductions import Log, load_rules
from .joints import CONF_THR
from .segment import count_steps, Hold, STILL_FOOT_SPEED, track_speed
from .joints import J

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG = os.path.join(ROOT, 'config')

FACING_SMALL_DEG = 25   # D01 above this
FACING_BIG_DEG = 60     # D02 above this
STOP_S = 3.0            # T03
SLOW_WINDOW_S = (4.0, 9.0)   # USATKD 2026: 5- and 8-second movements may take 4-9 s (outside: lower Presentation)
SLOW_FAST_S = 2.5            # a designated slow movement held for less than this = done at speed (T01, -0.1)
MAX_FORM_S = 90.0       # FS01
GAP = 1.2               # alignment gap penalty
HOLD_STILL = 0.50       # torso lengths/s: real keypoint jitter needs more room than synthetic
HOLD_MIN_S = 0.13       # Taegeuk 4-8 demonstrators stop for as little as 0.1-0.3 s
HOLD_GAP_S = 0.07       # join still stretches split by a 1-2 frame glitch
HOLD_MEDIAN_S = 0.17    # median filter on each foot-speed track (removes single-frame keypoint jumps)
MIN_AXIS_FL = 0.8       # a stance shorter than this has no clear direction
VISIBLE_MIN = 0.5       # a hold is measured only if all foot points are in view in >= half its frames
HIDDEN_COST = 0.6       # alignment cost of matching a hold whose feet can't be seen (cheaper than 2 gaps)
# Stop length is a cue the aligner can trust on any camera: designated slow movements (slow_s) are the longest
# stops in a form. A long stop matched to a quick move, or a short one to a slow move, costs this much extra.
SLOW_LONG_S = 3.0       # a stop this long at a quick move is itself a deduction (T03): a slow move is likelier
SLOW_MISMATCH = 1.0
TIME_W = 4.0            # with a timing template: cost per unit of form fraction between a stop and its move's usual place
CRANE_GAP_TL = 0.3      # one ankle this far (torso lengths, ~15 cm) above the other for a whole stop = crane
CRANE_ABSENT_TL = 0.15  # crane expected but the ankles within this (~8 cm) of each other = both feet down
# One camera without a mat calibration estimates facing from the hips, which turn 30-45 deg in correct blocks
# (that is what scored the Mendeley demonstrators 0.7-1.3 in the first version). So by default a single
# uncalibrated camera reports direction problems for review instead of deducting them.
SINGLE_VIEW_DIRECTION = 'flag'   # or 'score'
SINGLE_VIEW_FACING_W = 0.35      # weight of hip-facing in the aligner's cost with one uncalibrated camera
# Stance checks on real video (validated by error injection on the Mendeley set, poomscore/validate.py):
# - optional reliability gate: a stance is scored only if the measured stance line agrees with the move's
#   direction (most false alarms on the reference performances were stops measured 40+ deg off their line).
# - 'self' mode also compares each stance with the athlete's OWN typical stance of that type in the same
#   performance (median of their reliable stops): judges see a stance as short for that body, and it cancels
#   camera-calibration and body-size error that a fixed range in foot lengths can't.
# Tested and OFF by default (Dec 2026, poomscore/validate.py): gating on the stance-line angle (35 deg) or the
# sideways gap (1.6-1.8 fl) removed as many correctly caught short stances as false alarms, because a shorter
# stance with a normal sideways gap also has a steeper line between the feet. Kept as options.
RELIABLE_AXIS_DEG = 180.0
RELIABLE_MAX_WIDTH_FL = 99.0
RELIABLE_MIN_S = 0.0      # stops in fast forms last 0.13-0.5 s: duration does not separate the bad measurements
STANCE_MODE = 'range'     # 'range': stances.yaml ranges only | 'self': ranges AND +/- SELF_TOL of own median
SELF_TOL = 0.2
SELF_MIN_N = 3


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
    size: tuple = (1080, 1920)   # (height, width) in pixels


def load_view(path, name, model='rtmpose_halpe26', foot_per_leg=0.30):
    d = np.load(path)
    kp = d['common'].astype(float)
    v = G.valid_mask(kp, CONF_THR.get(model, 0.3))
    torso, leg = G.torso_length(kp, v), G.leg_length(kp, v)
    # foot length from the torso: the 95th-percentile leg length is pulled up by bad frames on real video
    size = (int(d['height']), int(d['width'])) if 'height' in d else (1080, 1920)
    return View(name, kp, v, float(d['fps']), torso, leg, FL.FOOT_PER_TORSO * torso, G.full_widths(kp, v),
                size=size)


def load_form(form):
    path = form if form.endswith('.yaml') else os.path.join(CFG, 'forms', f'{form}.yaml')
    with open(path) as f:
        return yaml.safe_load(f)


def load_stances(path=None):
    with open(path or os.path.join(CFG, 'stances.yaml')) as f:
        return yaml.safe_load(f)


# ---------------- holds across views ----------------
def detect_holds(views, still_thr=HOLD_STILL, min_s=HOLD_MIN_S, gap_s=HOLD_GAP_S, median_s=HOLD_MEDIAN_S):
    """Feet count as still only if still in EVERY camera (depth motion is invisible to one camera).

    Taegeuk 4-8 demonstrators stop for only 0.1-0.3 s, and single-frame keypoint glitches (a foot
    'jumping' 1-2 torso lengths for one frame) split those stops. So each speed track is median-filtered
    over ~0.17 s, and still stretches separated by a gap of <= ~0.07 s are joined.
    """
    from scipy.ndimage import median_filter
    T = min(len(w.kp) for w in views)
    fps = views[0].fps
    speeds = []
    for w in views:
        for s in 'lr':
            speeds.append(track_speed(w.kp[:T, J[f'{s}_ankle'], :2], w.fps, w.torso))
    sp = np.stack(speeds, 1)
    med = max(1, int(round(median_s * fps)) | 1)
    if med > 1:
        sp = median_filter(sp, size=(med, 1), mode='nearest')
    still = (sp < still_thr).all(1)
    runs, t = [], 0
    while t < T:
        if still[t]:
            s = t
            while t < T and still[t]:
                t += 1
            runs.append([s, t - 1])
        else:
            t += 1
    merged, gap = [], int(round(gap_s * fps))
    for r in runs:
        if merged and r[0] - merged[-1][1] - 1 <= gap:
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    min_len = max(2, int(round(min_s * fps)))
    return [Hold(a, b, fps) for a, b in merged if b - a + 1 >= min_len]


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


SCORED = ('length_fl', 'knee_deg')   # width is measured but not yet trustworthy (see floor.py)


def scored_features(spec):
    return tuple(spec.get('scored', SCORED))


def spec_line(spec):
    return (spec or {}).get('line', 'along')


SCALE = {'length_fl': 1.0, 'width_fl': 1.0, 'knee_deg': KNEE_DEG_PER_FL, 'lift_tl': 0.3}


def out_of_range(meas, spec, features=None):
    features = scored_features(spec) if features is None else features
    if spec_line(spec) == 'across' and meas.get('axis_mode'):
        # first pass measured along the stance's own long axis: for a riding stance that axis is its width
        meas = dict(meas, length_fl=meas.get('width_fl'), width_fl=meas.get('length_fl'))
    sq, n = 0.0, 0
    for k in features:
        scale = SCALE.get(k, 1.0)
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
        if not {'length_fl', 'width_fl'} & set(scored_features(spec)):
            continue    # cross stance: only the knee is defined, so it would 'match' any short stance
        # the stance's main dimension + knee for every type (even where only the knee is scored), so the
        # distances compare across types: width for a riding stance, length for the rest
        feats = ('width_fl', 'knee_deg') if spec_line(spec) == 'across' else ('length_fl', 'knee_deg')
        dist, n = out_of_range(meas, spec, feats)
        if dist is not None:
            scores[name] = dist
    if not scores:
        return None, {}
    return min(scores, key=scores.get), scores


# ---------------- alignment ----------------
FEET_TOGETHER = ('naranhi', 'moa_seogi')                 # no move line: ready stance, closed stance
SHORT_STANCES = ('beom_seogi', 'oen_seogi', 'kkoa_seogi')  # feet close enough to pass for feet-together


def align(measured, expected, stances=None, durations=None, times=None, template=None):
    """Needleman-Wunsch: detected holds vs the form's holds. Returns list of (i or None, j or None).
    durations (seconds, one per detected hold) let slow movements anchor the match."""
    n, m = len(measured), len(expected)
    specs = (stances or load_stances())['stances']

    def timing(i, j):
        if durations is None:
            return 0.0
        ex, d = expected[j], durations[i]
        if any(str(x) in ('junbi', 'baro') for x in ex.get('moves', [])):
            return 0.0
        if ex.get('slow_s'):
            return SLOW_MISMATCH / 2 if d < SLOW_FAST_S else 0.0   # half: a slow move done fast still happened
        return SLOW_MISMATCH if d >= SLOW_LONG_S else 0.0

    def cost(i, j):
        c = base_cost(i, j)
        if times is not None and template is not None:
            c += TIME_W * abs(times[i] - template[j])
        if (durations is not None and expected[j].get('slow_s') and durations[i] >= SLOW_FAST_S
                and (measured[i] is None or measured[i].get('hidden'))):
            c = min(c, HIDDEN_COST / 2)   # a long stop we can't measure still marks the slow move
        return c + timing(i, j)

    def base_cost(i, j):
        mh = measured[i]
        if mh is None:
            return GAP
        if mh.get('hidden'):          # feet out of view: can stand in for any move, but tells us nothing
            return HIDDEN_COST
        ex = expected[j]
        spec = specs.get(ex['stance'], {})
        line = spec_line(spec)
        crane_ex, crane_mh = spec.get('kind') == 'crane', mh.get('best') == 'hakdari_seogi'
        if crane_ex or crane_mh:      # a foot held up for the whole stop is only ever a crane stance
            return 0.0 if crane_ex and crane_mh else 1.5
        if ex['stance'] in FEET_TOGETHER:
            return 0.0 if mh.get('best') in FEET_TOGETHER else 0.8
        if line == 'none':            # cross stance: the feet overlap, so only the toes say anything
            c = 0.3
        elif 'axis_err_deg' in mh:    # floor mode: compare the stance LINE with the move's line
            ref = G.vec(ex['facing'])
            if line == 'across':
                ref = np.array([-ref[1], ref[0]])
            ang = G.angle_between(mh['f'] if line == 'along' else mh['feet']['l'] - mh['feet']['r'], ref)
            c = min(ang, 180 - ang) / 90.0
        else:
            # one camera, no mat: facing comes from the hips, which turn 30-45 deg in correct blocks and are
            # off by more when the camera pans (see SINGLE_VIEW_DIRECTION), so it only weakly steers the match
            c = G.angle_between(mh['f'], G.vec(ex['facing']))
            c = (min(c, 180 - c) if ex.get('facing_check') is False else c) / 90.0 * SINGLE_VIEW_FACING_W
        if 'feet' in mh and ex.get('lead') in ('L', 'R') and line == 'along':
            # E and W lie on the same line; which foot is in front tells them apart
            ahead = float((mh['feet']['l'] - mh['feet']['r']) @ G.vec(ex['facing']))
            if (ahead > 0) != (ex['lead'] == 'L'):
                c += 0.3
        tv = mh.get('toe_vec')
        if (spec.get('toes', True) and ex.get('facing_check') is not False and tv is not None
                and np.all(np.isfinite(tv)) and np.linalg.norm(tv) > 0.3):
            if float(tv @ G.vec(ex['facing'])) < 0:     # toes point the opposite way
                c += 0.6
        if mh.get('best') and mh['best'] != ex['stance']:
            # feet together mid-form is a pause inside a turn, not this move's stance: prefer leaving both
            # unmatched (flagged for review) over scoring the pause as the move
            c += 2.0 if mh['best'] in FEET_TOGETHER and ex['stance'] not in SHORT_STANCES else 0.4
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
def crane_only(views):
    """Placeholder stance measures for a stop where only the crane-stance heights could be read."""
    return {'f': np.array([np.nan, np.nan]), 'facing': None, 'length_fl': None, 'width_fl': None,
            'knee_deg': None, 'axis_err_deg': 0.0, 'lead_ok': None, 'toe_vec': None, 'n_toes': 0,
            'cameras': {}, 'view_disagree_deg': 0.0}


def crane_measure(views, h):
    """Crane-stance measures for one hold, combined over cameras: heights from the first camera that sees both
    legs, the knee from whichever camera shows it most bent (a bend seen end-on looks straight)."""
    out = {'gap_tl': None, 'lift_tl': None, 'knee_deg': None, 'raised': None}
    knees = []
    for w in views:
        c = h.core()
        m = G.crane_measurement(w.kp, w.v, c, FL.hold_torso(w, c))
        if m['gap_tl'] is not None and out['gap_tl'] is None:
            out.update({k: m[k] for k in ('gap_tl', 'lift_tl', 'raised')})
        if m['knee_deg'] is not None:
            knees.append(m['knee_deg'])
    out['knee_deg'] = min(knees) if knees else None
    return out


def self_reference(rows, min_n=SELF_MIN_N):
    """Athlete's own median stance length per stance type, from reliably measured stops."""
    out = {}
    df = [r for r in rows if r['moves'] not in ('junbi', 'baro') and r.get('length_fl') is not None
          and r.get('duration_s', 0) >= RELIABLE_MIN_S and (r.get('facing_err_deg') or 0) <= RELIABLE_AXIS_DEG]
    for st in {r['expected_stance'] for r in df}:
        v = [r['length_fl'] for r in df if r['expected_stance'] == st]
        if len(v) >= min_n:
            out[st] = float(np.median(v))
    return out


def score(views, form, rules=None, stances=None, video_name='', mat=None, self_ref=None, timing=None):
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

    names = {w.name: w for w in views}
    floor_mode = 'frontal' in names and 'lateral' in names
    mat_mode = mat is not None and len(views) == 1
    geo_mode = floor_mode or mat_mode     # feet placed on the floor: direction comes from feet and toes
    if mat_mode:
        mat.foot_m, n_feet = MAT.foot_length_m(views[0], mat, holds)
        log.meta['mat'] = {'note': mat.note, 'foot_m': round(mat.foot_m, 3), 'foot_samples': n_feet,
                           'camera_look': mat.look}
        if mat.rms_m > 0.15:
            log.flag('mat_calibration', 0, 0, f'mat points fit poorly ({mat.note}); re-read the mat corners')
    cal = None
    if floor_mode:
        cal = FL.calibrate(names['frontal'], names['lateral'], holds)
        log.meta['floor_calibration'] = {'x_sign': cal.x_sign, 'y_sign': cal.y_sign, 'ok': cal.ok, 'note': cal.note}
        if not cal.ok:
            log.flag('floor_calibration', 0, 0, cal.note + '; North/South signs may be wrong')

    specs = stances['stances']

    def measure(h, exp=None):
        if mat_mode:
            line = spec_line(specs.get(exp['stance'])) if exp else 'along'
            return MAT.measure(views[0], mat, h, exp, line)
        if floor_mode:
            line = spec_line(specs.get(exp['stance'])) if exp else 'along'
            return FL.measure(names['frontal'], names['lateral'], cal, h, exp, line)
        mv = fuse(measure_hold(views, h, exp['lead'] if exp else None))
        if mv and exp and spec_line(specs.get(exp['stance'])) == 'none':
            # Naranhi / Moa: the gap between the feet runs across the body, which one camera sees as 'width'
            mv['length_fl'], mv['width_fl'] = mv['width_fl'], mv['length_fl']
            if 'width_fl' in mv['cameras']:
                mv['cameras']['length_fl'] = mv['cameras'].pop('width_fl')
        return mv

    def visible(h):
        """Share of the hold's frames with every foot point in view, worst camera."""
        return min(FL.foot_visible(w, h.core()) for w in views)

    has_crane = any(specs.get(x['stance'], {}).get('kind') == 'crane' for x in form['holds'])
    measured = []
    for h in holds:
        mv = measure(h)
        # only in forms that have a crane stance: elsewhere a raised foot at a stop is a kick's chamber
        cr = crane_measure(views, h) if has_crane else {'gap_tl': None}
        if mv is None and cr['gap_tl'] is not None and cr['gap_tl'] > CRANE_GAP_TL:
            mv = crane_only(views)
        if mv:
            mv['best'], mv['stance_scores'] = classify(mv, stances)
            mv['visible'] = visible(h)
            mv['hidden'] = mv['visible'] < VISIBLE_MIN
            if cr['gap_tl'] is not None and cr['gap_tl'] > CRANE_GAP_TL:
                mv['best'] = 'hakdari_seogi'
        measured.append(mv)
    times = None
    if timing is not None and holds:
        t0, t1 = holds[0].t_start, holds[-1].t_end
        times = [(h.t_start - t0) / max(t1 - t0, 1e-6) for h in holds]
    pairs = align(measured, form['holds'], stances, durations=[h.duration for h in holds], times=times,
                  template=timing)

    rows, prev_det = [], None
    for i, j in pairs:
        if j is None:
            h = holds[i]
            log.flag('extra_hold', h.t_start, h.start,
                     f'stop at {h.t_start:.2f}s ({h.duration:.2f}s) matches no movement: hesitation or extra step?')
            continue
        exp = form['holds'][j]
        if i is None:
            log.meta.setdefault('missing_holds', []).append(j)
            log.flag('missing_hold', 0, 0, f'no stance found for moves {exp["moves"]} ({exp["stance"]} facing {exp["facing"]})')
            continue
        h = holds[i]
        spec = specs.get(exp['stance'])
        line = spec_line(spec)
        is_ready = exp['moves'][0] in ('junbi', 'baro')
        if measured[i] is not None and measured[i].get('hidden') and not is_ready:
            log.meta.setdefault('hidden_holds', []).append(j)
            log.flag('feet_out_of_view', h.t_start, h.start,
                     f'moves {"/".join(map(str, exp["moves"]))}: ankles out of frame or unclear in '
                     f'{100 * (1 - measured[i]["visible"]):.0f}% of the stop; not scored')
            prev_det = i
            continue
        # re-measure knowing the expected move (which axis is the stance length, which foot leads)
        mv = measure(h, exp) or measured[i]
        mv['best'], mv['stance_scores'] = classify(mv, stances)
        is_crane = (spec or {}).get('kind') == 'crane'
        cr = crane_measure(views, h) if is_crane else {}
        mv['lift_tl'] = cr.get('lift_tl')
        if is_crane:
            mv['knee_deg'] = cr['knee_deg']
            mv['cameras'] = dict(mv.get('cameras', {}), lift_tl='image height', knee_deg='most bent view')
            if cr['gap_tl'] is not None and cr['gap_tl'] > CRANE_ABSENT_TL:
                mv['best'] = 'hakdari_seogi'
        row = {'hold': j, 'moves': '/'.join(map(str, exp['moves'])), 't_start': round(h.t_start, 3),
               't_end': round(h.t_end, 3), 'frame': h.start, 'expected_stance': exp['stance'],
               'expected_facing': exp['facing'], 'facing': mv['facing'],
               'facing_err_deg': round(mv['axis_err_deg'] if geo_mode else
                                       G.angle_between(mv['f'], G.vec(exp['facing'])), 1),
               'length_fl': mv['length_fl'], 'width_fl': mv['width_fl'], 'knee_deg': mv['knee_deg'],
               'lift_tl': mv['lift_tl'],
               'best_stance': mv['best'], 'duration_s': round(h.duration, 2)}
        rows.append(row)
        cam_note = ', '.join(f'{k}:{v}' for k, v in mv['cameras'].items())

        # --- direction (D01 / D02) ---
        err = row['facing_err_deg']
        wrong_dir = False
        if exp.get('facing_check') is False or is_crane:
            pass    # chest direction not confirmed for this move in the form file (or no move line): not scored
        elif geo_mode:
            # Wrong direction = toes pointing away from the move, or almost no stance along the move's line
            # and a long stance across it. Small tilts (D01) are not scored: perspective in the width view
            # tilts clean stances 20-35 deg.
            tv = mv.get('toe_vec')
            toe_err = (G.angle_between(tv, G.vec(exp['facing']))
                       if tv is not None and np.all(np.isfinite(tv)) and np.linalg.norm(tv) > 0.8 else None)
            row['toe_err_deg'] = round(toe_err, 1) if toe_err is not None else None
            # a 0.3 needs two independent signs to agree: both feet's toes point away from the move, AND (where
            # the form says which foot leads) that foot is behind. One glitchy toe point, or a stop caught
            # half-way through a 270-degree turn, shows only one of the two.
            order_agrees = mv.get('lead_ok') is False or line != 'along' or exp.get('lead') not in ('L', 'R')
            if (not is_ready and (spec or {}).get('toes', True) and toe_err is not None and toe_err > 120
                    and mv.get('n_toes', 2) == 2 and order_agrees):
                # toes of a correct move sit within ~45 deg of its direction (the back foot turns out 30;
                # in Dwit-gubi it turns 90, which still averages to ~45)
                wrong_dir = True
                log.add('D02', exp, h.t_start, h.t_end, h.start, {'toe_err_deg': round(toe_err, 1)},
                        {'facing': exp['facing']}, 'front+side feet', 0.8,
                        f'toes point {toe_err:.0f} deg away from {exp["facing"]}: turned the wrong way')
            elif not is_ready and line == 'along' and mv['length_fl'] < 0.6 and mv['width_fl'] > 1.4:
                wrong_dir = True
                log.add('D02', exp, h.t_start, h.t_end, h.start,
                        {'along_fl': round(mv['length_fl'], 2), 'across_fl': round(mv['width_fl'], 2)},
                        {'facing': exp['facing']}, 'front+side feet', 0.7,
                        f'stance runs across the {exp["facing"]} line instead of along it')
            if not is_ready and mv.get('lead_ok') is False:
                log.flag('lead_foot', h.t_start, h.start,
                         f'moves {row["moves"]}: {exp["lead"]} foot expected in front but is behind '
                         f'(turned the wrong way, or the pose model swapped left/right)')
        elif len(views) == 1 and SINGLE_VIEW_DIRECTION == 'flag':
            if not is_ready and err > FACING_SMALL_DEG:
                log.flag('direction_unverified', h.t_start, h.start,
                         f'moves {row["moves"]}: body looks {err:.0f} deg off {exp["facing"]} from the hips '
                         f'(one camera, no mat calibration: check by eye; D01/D02 not scored)')
        elif err > FACING_BIG_DEG:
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
        # a move done in the wrong direction is one mistake: don't also score its stance along the wrong line
        if is_crane and not wrong_dir:
            sup = (exp.get('lead') or '').lower()
            if cr['gap_tl'] is not None and cr['gap_tl'] <= CRANE_ABSENT_TL:
                log.add('HK01', exp, h.t_start, h.t_end, h.start, {'ankle_gap_tl': round(cr['gap_tl'], 2)},
                        {'ankle_gap_tl': f'> {CRANE_ABSENT_TL}'}, 'image height', 0.6,
                        'crane stance expected, both feet stayed down')
                wrong_dir = True     # one mistake per move: don't also score its height or knee
            elif cr['raised'] and sup in ('l', 'r') and cr['raised'] == sup:
                log.flag('crane_side', h.t_start, h.start,
                         f'moves {row["moves"]}: standing on the {"left" if sup == "r" else "right"} leg, '
                         f'form says {exp["lead"]} (wrong leg, or the pose model swapped left/right)')
        unreliable = (geo_mode and spec and spec_line(spec) == 'along' and not is_ready and not is_crane
                      and (h.duration < RELIABLE_MIN_S or row['facing_err_deg'] > RELIABLE_AXIS_DEG
                           or (mv.get('width_fl') or 0) > RELIABLE_MAX_WIDTH_FL))
        if unreliable and not wrong_dir:
            log.flag('stance_unreliable', h.t_start, h.start,
                     f'moves {row["moves"]}: stance not scored (stop {h.duration:.2f}s, stance line '
                     f'{row["facing_err_deg"]:.0f} deg off the move direction); check by eye')
        if spec and self_ref and exp['stance'] in self_ref and 'length_fl' in spec:
            med = self_ref[exp['stance']]
            lo, hi = max(spec['length_fl'][0], med * (1 - SELF_TOL)), min(spec['length_fl'][1], med * (1 + SELF_TOL))
            if lo < hi:     # the athlete's own typical stance is itself inside the allowed range
                spec = dict(spec, length_fl=[round(lo, 2), round(hi, 2)])
        if spec and not is_ready and not wrong_dir and not unreliable:
            feats = scored_features(spec)
            d_exp, n_feat = out_of_range(mv, spec)
            missing = [k for k in feats if k in spec and mv[k] is None]
            if d_exp is not None and missing:
                log.flag('stance_partial', h.t_start, h.start,
                         f'moves {row["moves"]}: checked {n_feat} of {len(feats)} stance measures; '
                         f'{", ".join(missing)} not visible from these cameras')
            if d_exp is None:
                log.flag('stance_unmeasured', h.t_start, h.start,
                         f'moves {row["moves"]}: no camera could see this stance (add a side view)')
            elif d_exp > 0:
                meas = {k: round(mv[k], 2) for k in feats if mv[k] is not None}
                want = {k: spec[k] for k in meas}
                best = mv['best']
                d_best = mv['stance_scores'].get(best, d_exp)
                # 0.3 only when the measurement sits fully INSIDE another stance's ranges and far outside the
                # expected one: length + knee alone can't tell a short Ap-gubi from a Dwit-gubi otherwise
                wrong_type = (best != exp['stance'] and d_best == 0 and d_exp >= stances['wrong_type_margin_fl']
                              and not is_crane)
                if wrong_type:
                    log.add('S02', exp, h.t_start, h.t_end, h.start, meas | {'looks_like': best}, want,
                            cam_note, 0.7, f'{exp["stance"]} expected, measured stance looks like {best}')
                else:
                    which = [k for k in meas if not (spec[k][0] <= meas[k] <= spec[k][1])]
                    unit = {'length_fl': ' foot lengths', 'width_fl': ' foot lengths', 'knee_deg': ' deg knee',
                            'lift_tl': ' torso lengths, raised ankle vs standing knee'}
                    detail = '; '.join(f'{k.split("_")[0]} {meas[k]:g}{unit.get(k, "")} '
                                       f'(range {spec[k][0]:g}-{spec[k][1]:g})' for k in which)
                    log.add('S01', exp, h.t_start, h.t_end, h.start, meas, want, cam_note, 0.7,
                            f'{exp["stance"]} {detail}')

        # --- designated slow movement done fast (T01) ---
        # The feet stay still for the whole slow movement, so the stop's length is its duration (plus any pause).
        # Review flag until checked on competition video: a stop cut short by a keypoint glitch looks the same.
        if exp.get('slow_s') and not is_ready:
            row['slow_s'] = round(h.duration, 2)
            if h.duration < SLOW_FAST_S:
                log.flag('slow_too_fast', h.t_start, h.start,
                         f'moves {row["moves"]}: {exp["slow_s"]}-second movement took {h.duration:.1f}s '
                         f'(T01 -0.1 if confirmed; 4-9 s expected)')
        # --- stop >= 3 s (T03) ---
        # slow movements hold the stance on purpose, and USATKD 2026 permits 4-9 s for both 5- and 8-second
        # movements (outside that only Presentation drops): only time past the window counts toward T03
        slow = float(exp.get('slow_s', 0))
        allowed = STOP_S + (max(slow, SLOW_WINDOW_S[1]) if slow else 0)
        if not is_ready and h.duration >= allowed:
            log.add('T03', exp, h.t_start, h.t_end, h.start, {'stop_s': round(h.duration, 2)},
                    {'max_s': allowed}, 'any', 0.9, f'held still {h.duration:.1f}s')

        # --- foot moved twice (F02) ---
        if prev_det is not None and not exp.get('kick') and not exp.get('jump') and not is_ready and not is_crane:
            a, b = holds[prev_det].end + 1, h.start
            # per foot: in a turn the pivot foot also moves, which is not a second step
            steps = max(max(count_steps(w.kp, a, b, w.fps, w.torso, w.foot_px).values()) for w in views)
            if steps > 1:   # review only until checked against deliberate double steps with a judge's marks
                log.flag('double_step', holds[prev_det].t_end, a,
                         f'moves {row["moves"]}: one foot may have been placed {steps} times (F02 -0.1 if confirmed)')
        prev_det = i

    # --- final-score timing (FS01): Junbi end to Baro start ---
    js = [r for r in rows if r['moves'] in ('junbi', 'baro')]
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
    fields = list(dict.fromkeys(k for r in rows for k in r))    # some rows carry extra keys (slow_s)
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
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


def run(frontal, lateral, form, out_stem, frontal_look=None, lateral_look=None, stances=None, mat=None,
        timing=None):
    """stances: a dict (as load_stances returns) or a path to a stances yaml; default config/stances.yaml.
    mat: a mat calibration (path to yaml, or mat.MatCal) for single-camera competition video."""
    st = stances if isinstance(stances, dict) else load_stances(stances)
    views = [load_view(frontal, 'frontal', foot_per_leg=st['foot_per_leg'])]
    views[0].look = frontal_look
    if lateral:
        views.append(load_view(lateral, 'lateral', foot_per_leg=st['foot_per_leg']))
        views[1].look = lateral_look
    if isinstance(mat, str):
        mat = MAT.load(mat)
    if mat is not None and mat.look and views[0].look is None:
        views[0].look = mat.look
    vname = os.path.basename(frontal).split('__rtmpose')[0]
    ref = None
    if STANCE_MODE == 'self':
        _, rows0 = score(views, form, stances=st, video_name=vname, mat=mat, timing=timing)
        ref = self_reference(rows0)
    log, rows = score(views, form, stances=st, video_name=vname, mat=mat, self_ref=ref, timing=timing)
    if ref:
        log.meta['self_reference_length_fl'] = {k: round(v, 2) for k, v in ref.items()}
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
    ap.add_argument('--stances', help='stance ranges yaml (default config/stances.yaml), e.g. '
                                     'config/stances_calibrated.yaml')
    ap.add_argument('--mat', help='mat calibration yaml for ONE competition camera (see poomscore/mat.py)')
    ap.add_argument('--score-direction', action='store_true',
                    help='single uncalibrated camera: deduct D01/D02 from hip direction instead of flagging')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    global SINGLE_VIEW_DIRECTION
    if a.score_direction:
        SINGLE_VIEW_DIRECTION = 'score'
    if a.kp_dir:
        for form, f, l in pair_views(a.kp_dir):
            if not form or not os.path.exists(os.path.join(CFG, 'forms', f'{form}.yaml')):
                print(f'skip {os.path.basename(f)}: no config/forms/{form}.yaml yet'); continue
            log, _ = run(f, l, form, os.path.join(a.out, form), a.frontal_look, a.lateral_look, a.stances)
            print(log.table(), '\n')
    else:
        log, _ = run(a.frontal, a.lateral, a.form, a.out, a.frontal_look, a.lateral_look, a.stances, a.mat)
        print(log.table())


if __name__ == '__main__':
    main()
