"""Per-performance measurements for the learned layer (model.py): what the rule-based scorer found, plus
motion measures for the Presentation criteria.

Accuracy side: the rule-based score, deductions by rule, review flags, and how much of the form could be measured.

Presentation side, one group per USATKD criterion (Referee Education slides, Nov 2026, slides 61-64):
  speed and power     how fast the hands and feet move at their peak, and how sharply (peak vs typical speed,
                      "good relaxation and acceleration")
  rhythm and tempo    length of the form, of each stop and of each transition, and how even they are; slow
                      movements inside the 4-9 s window
  expression of energy stance depth (front-knee angle in ap-gubi, riding-stance knee), kick height, how far the
                      hands travel ("volume of movement")
  balance             hip sway while a stance is held

Everything is in torso lengths (shoulder-to-hip), so camera distance and athlete size cancel. These are
measurements, not scores: model.py learns how they relate to the judges' scores, and on how many clips that
can be trusted.
"""
import json

import numpy as np
import pandas as pd

from . import geometry as G
from .joints import CONF_THR, J

SMOOTH_S = 0.10     # moving average before taking speeds (removes keypoint jitter)
MOVING = 0.5        # torso lengths/s: a hand or foot faster than this is moving


def _smooth(track, n):
    if n <= 1:
        return track
    k = np.ones(n) / n
    return np.stack([np.convolve(track[:, i], k, mode='same') for i in range(track.shape[1])], 1)


def _track(kp, v, name, fps, torso):
    x = kp[:, J[name], :2].astype(float).copy()
    x[~v[:, J[name]]] = np.nan
    x = np.stack([G.interp_nan(x[:, 0]), G.interp_nan(x[:, 1])], 1)
    return _smooth(x, max(1, int(round(SMOOTH_S * fps)))) / torso


def _speed(x, fps):
    return np.linalg.norm(np.diff(x, axis=0), axis=1) * fps


def kinematics(kp, fps, model='rtmpose_halpe26', t0=None, t1=None):
    """Motion measures over frames t0..t1 (seconds; default: the whole clip)."""
    v = G.valid_mask(kp, CONF_THR.get(model, 0.3))
    torso = G.torso_length(kp, v)
    a = 0 if t0 is None else max(0, int(t0 * fps))
    b = len(kp) if t1 is None else min(len(kp), int(t1 * fps) + 1)
    kp, v = kp[a:b], v[a:b]
    out = {}
    if len(kp) < 3 or not np.isfinite(torso) or torso <= 0:
        return out
    hands = [_speed(_track(kp, v, f'{s}_wrist', fps, torso), fps) for s in 'lr']
    feet = [_speed(_track(kp, v, f'{s}_ankle', fps, torso), fps) for s in 'lr']
    hand = np.nanmax(np.stack(hands), 0)
    foot = np.nanmax(np.stack(feet), 0)
    moving = hand[hand > MOVING]
    out['hand_speed_p95'] = float(np.nanpercentile(hand, 95))
    out['hand_speed_median_moving'] = float(np.nanmedian(moving)) if len(moving) else np.nan
    out['hand_snap_ratio'] = out['hand_speed_p95'] / out['hand_speed_median_moving'] if len(moving) else np.nan
    acc = np.abs(np.diff(hand)) * fps
    out['hand_accel_p95'] = float(np.nanpercentile(acc, 95)) if len(acc) else np.nan
    out['foot_speed_p99'] = float(np.nanpercentile(foot, 99))
    # kick height: ankle above the hip line (image y points down), per frame, best of the two feet
    hip_y = np.nanmean(kp[:, [J['l_hip'], J['r_hip']], 1], 1)
    lift = np.nanmax(np.stack([(hip_y - kp[:, J[f'{s}_ankle'], 1]) / torso for s in 'lr']), 0)
    out['kick_height_max_tl'] = float(np.nanpercentile(lift, 99.5))
    # volume of movement: how far the wrists travel, per second
    path = sum(np.nansum(h) for h in hands) / fps
    out['hand_path_per_s'] = float(path / (len(kp) / fps))
    return out


def stance_and_timing(rows, form, stances):
    """From the scorer's per-stop table (score.py rows / <stem>_holds.csv)."""
    out = {}
    df = pd.DataFrame(rows)
    if df.empty:
        return out
    mv = df[~df['moves'].astype(str).isin(['junbi', 'baro'])].copy()
    js = df[df['moves'].astype(str).isin(['junbi', 'baro'])]
    if len(js) >= 2:
        out['form_duration_s'] = float(js['t_start'].iloc[-1] - js['t_end'].iloc[0])
    out['stops_matched'] = int(len(mv))
    out['stops_expected'] = int(sum(1 for h in form['holds'] if isinstance(h['moves'][0], int)))
    out['share_measured'] = float(mv['length_fl'].notna().mean()) if len(mv) else np.nan
    if len(mv) >= 3:
        d = mv['duration_s'].to_numpy(float)
        out['stop_s_median'] = float(np.median(d))
        out['stop_s_cv'] = float(np.std(d) / (np.mean(d) + 1e-9))
        mv = mv.sort_values('t_start')
        gaps = (mv['t_start'].to_numpy()[1:] - mv['t_end'].to_numpy()[:-1])
        gaps = gaps[gaps > 0]
        if len(gaps) >= 2:
            out['transition_s_median'] = float(np.median(gaps))
            out['transition_s_cv'] = float(np.std(gaps) / (np.mean(gaps) + 1e-9))
    if 'slow_s' in mv:
        sl = mv['slow_s'].dropna().to_numpy(float)
        if len(sl):
            out['slow_moves'] = int(len(sl))
            out['slow_in_window_share'] = float(np.mean((sl >= 4.0) & (sl <= 9.0)))
    ap = mv[mv['expected_stance'] == 'ap_gubi']
    if ap['knee_deg'].notna().any():
        out['apgubi_knee_deg_median'] = float(ap['knee_deg'].median())
    if ap['length_fl'].notna().any():
        lo, hi = stances['stances']['ap_gubi']['length_fl']
        out['apgubi_length_z'] = float(((ap['length_fl'] - (lo + hi) / 2) / ((hi - lo) / 2)).median())
    ju = mv[mv['expected_stance'] == 'juchum_seogi']
    if ju['knee_deg'].notna().any():
        out['juchum_knee_deg_median'] = float(ju['knee_deg'].median())
    return out


def sway(kp, fps, rows, model='rtmpose_halpe26'):
    """Median hip-centre wobble (SD, torso lengths) while stances are held: balance."""
    v = G.valid_mask(kp, CONF_THR.get(model, 0.3))
    torso = G.torso_length(kp, v)
    hip = np.nanmean(kp[:, [J['l_hip'], J['r_hip']], :2], 1) / torso
    sds = []
    for r in rows:
        a, b = int(r['t_start'] * fps), int(r['t_end'] * fps) + 1
        seg = hip[a:b]
        seg = seg[np.isfinite(seg).all(1)]
        if len(seg) >= 5:
            sds.append(float(np.linalg.norm(seg.std(0))))
    return {'hold_sway_tl': float(np.median(sds))} if sds else {}


def accuracy_side(log_dict):
    out = {'poomscore_accuracy': log_dict['accuracy'],
           'deducted_total': log_dict.get('accuracy_deducted', 0.0)}
    for rid in ('S01', 'S02', 'D01', 'D02', 'T03', 'HK01'):
        out[f'n_{rid}'] = sum(1 for d in log_dict['deductions'] if d['rule_id'] == rid)
    kinds = [f['kind'] for f in log_dict['flags']]
    out['n_flags'] = len(kinds)
    for k in ('stance_partial', 'stance_unmeasured', 'feet_out_of_view', 'missing_hold', 'extra_hold',
              'direction_unverified', 'double_step', 'slow_too_fast'):
        out[f'flag_{k}'] = kinds.count(k)
    return out


def compute(kp_npz, log_dict, rows, form, stances, model='rtmpose_halpe26'):
    """All features for one scored performance."""
    d = np.load(kp_npz)
    kp, fps = d['common'].astype(float), float(d['fps'])
    df = pd.DataFrame(rows)
    t0 = t1 = None
    js = df[df['moves'].astype(str).isin(['junbi', 'baro'])] if len(df) else df
    if len(js) >= 2:      # motion between Junbi and Baro only: not walking on and off the mat
        t0, t1 = float(js['t_end'].iloc[0]), float(js['t_start'].iloc[-1])
    out = accuracy_side(log_dict)
    out.update(stance_and_timing(rows, form, stances))
    out.update(kinematics(kp, fps, model, t0, t1))
    out.update(sway(kp, fps, rows, model))
    return out


def load_scored(stem):
    """(log dict, rows) from score.run's outputs <stem>.json and <stem>_holds.csv."""
    with open(stem + '.json') as f:
        log = json.load(f)
    try:
        rows = pd.read_csv(stem + '_holds.csv').to_dict('records')
    except (FileNotFoundError, pd.errors.EmptyDataError):
        rows = []
    return log, rows
