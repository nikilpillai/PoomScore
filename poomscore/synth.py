"""Synthetic poomsae keypoints with known, planted errors.

Not a substitute for real video: it exists so every detector has a test with a right answer, and so the
pipeline can be checked end-to-end before the full Mendeley run finishes. Writes .npz files in the same
format as extract.py, for a frontal camera (looks S) and a lateral camera (looks W), synchronized.
"""
import numpy as np

from . import geometry as G
from .joints import J

FOOT = 0.26                 # m
THIGH, SHIN = 0.45, 0.42
HIP_W, SH_W = 0.30, 0.40
STANCE_M = {'naranhi': (0.0, 0.30), 'ap_seogi': (2.0 * FOOT, 0.05), 'ap_gubi': (4.0 * FOOT, 0.12)}
PX_PER_M, CX, CY = 300.0, 960.0, 950.0


def right_of(f):
    return np.array([f[1], -f[0]])


def place_feet(prev, hold, errors):
    """Keep the back foot planted, put the lead foot one stance-length ahead along the facing."""
    e = errors.get(hold['hold'], {})
    f = G.vec(e.get('facing', hold['facing']))
    if e.get('facing_deg'):
        a = np.radians(e['facing_deg']); c, s = np.cos(a), np.sin(a)
        f = np.array([c * f[0] - s * f[1], s * f[0] + c * f[1]])
    length, width = STANCE_M[hold['stance']]
    length = e.get('length_fl', length / FOOT) * FOOT
    rgt = right_of(f)
    if hold['stance'] == 'naranhi':
        c = (prev['l'] + prev['r']) / 2 if prev else np.zeros(2)
        return {'l': c - rgt * width / 2, 'r': c + rgt * width / 2, 'f': f, 'lead': None}
    lead = hold['lead'].lower()
    back = 'r' if lead == 'l' else 'l'
    side = -1 if lead == 'l' else 1          # left foot sits on the athlete's left
    fixed = prev[back]
    new = {back: fixed, lead: fixed + f * length + rgt * side * width, 'f': f, 'lead': lead}
    return new


def skeleton(feet, stance, lift=None):
    """World joints (16, 3) from foot positions. Crude but anatomically consistent."""
    f, lead = feet['f'], feet['lead']
    rgt = right_of(f)
    P = np.zeros((16, 3))
    foot_dir = {}
    for s in 'lr':
        if lead is None or s == lead:
            foot_dir[s] = f
        else:   # back foot turned out 30 degrees
            a = np.radians(30 if s == 'r' else -30)
            c, si = np.cos(a), np.sin(a)
            foot_dir[s] = np.array([c * f[0] + si * f[1], -si * f[0] + c * f[1]])
        heel = feet[s] - foot_dir[s] * FOOT * 0.25
        z = 0.0
        if lift and lift[0] == s:
            z = lift[1]
        P[J[f'{s}_heel']] = [*heel, 0.02 + z]
        P[J[f'{s}_toe']] = [*(heel + foot_dir[s] * FOOT), 0.0 + z]
        P[J[f'{s}_ankle']] = [*(heel + foot_dir[s] * FOOT * 0.25), 0.08 + z]
    if lead:
        back = 'r' if lead == 'l' else 'l'
        w_front = 0.6 if stance == 'ap_gubi' else 0.5   # Ap-gubi carries more weight forward
        hip_c = feet[back] + w_front * (feet[lead] - feet[back])
    else:
        hip_c = (feet['l'] + feet['r']) / 2
    # legs straight where the stance wants them straight: both legs (naranhi, ap_seogi), back leg (ap_gubi)
    reach = THIGH + SHIN - 0.015
    legs = [lead and ('r' if lead == 'l' else 'l')] if stance == 'ap_gubi' else ['l', 'r']
    hip_z = 0.08 + min(np.sqrt(max(reach ** 2 - np.linalg.norm(hip_c + rgt * (-1 if s == 'l' else 1) * HIP_W / 2
                                                                 - feet[s]) ** 2, 0.25)) for s in legs)
    for s, sg in (('l', -1), ('r', 1)):
        hip = np.array([*(hip_c + rgt * sg * HIP_W / 2), hip_z])
        P[J[f'{s}_hip']] = hip
        ank = P[J[f'{s}_ankle']]
        dvec = ank - hip; dist = np.linalg.norm(dvec)
        dist = min(dist, THIGH + SHIN - 1e-3)
        u = dvec / np.linalg.norm(dvec)
        # knee bends forward along the facing, in the plane of the leg
        cos_a = (THIGH ** 2 + dist ** 2 - SHIN ** 2) / (2 * THIGH * dist)
        ang = np.arccos(np.clip(cos_a, -1, 1))
        fwd = np.array([*f, 0.0]); fwd = fwd - u * np.dot(fwd, u); fwd /= (np.linalg.norm(fwd) + 1e-9)
        P[J[f'{s}_knee']] = hip + THIGH * (np.cos(ang) * u + np.sin(ang) * fwd)
        sh = np.array([*(hip_c + rgt * sg * SH_W / 2), hip_z + 0.52])
        P[J[f'{s}_shoulder']] = sh
        P[J[f'{s}_elbow']] = sh + [0, 0, -0.28]
        P[J[f'{s}_wrist']] = sh + [*(f * 0.25), -0.30]
    return P


def project(P, look, depth_gain=0.25):
    """Orthographic in x; in y the camera looks slightly down, so points nearer the camera sit lower."""
    r, d = G.image_right(look), G.vec(look)
    u = CX + PX_PER_M * (P[:, 0] * r[0] + P[:, 1] * r[1])
    toward = -(P[:, 0] * d[0] + P[:, 1] * d[1])
    v = CY - PX_PER_M * P[:, 2] + depth_gain * PX_PER_M * toward
    return np.stack([u, v, np.full(len(P), 0.95)], 1)


def make_performance(form, errors=None, fps=30.0, hold_s=0.6, move_s=0.5, stops=None, seed=0):
    """Return world joints (T,16,3), stance per frame, and ground-truth hold start frames.

    errors: {hold_index: {'length_fl': x, 'facing': 'N', 'facing_deg': 40}}
    stops:  {hold_index: seconds}  (overrides that hold's duration)
    """
    rng = np.random.default_rng(seed)
    errors, stops = errors or {}, stops or {}
    frames, truth, prev = [], [], None
    states = []
    for h in form['holds']:
        feet = place_feet(prev, h, errors)
        states.append((h, feet)); prev = feet
    for k, (h, feet) in enumerate(states):
        if k > 0:   # transition from previous hold
            ph, pf = states[k - 1]
            n = int(move_s * fps)
            moving = [s for s in 'lr' if np.linalg.norm(feet[s] - pf[s]) > 1e-6]
            # planted error: the foot touches down halfway, pauses, then steps again (foot moved twice)
            double = errors.get(h['hold'], {}).get('double_step')
            seq = [t / n for t in range(1, n + 1)]
            if double:
                half = [0.5 * t / (n // 2) for t in range(1, n // 2 + 1)]
                seq = half + [0.5] * int(0.2 * fps) + [0.5 + x for x in half]
            for a in seq:
                inter = {s: pf[s] + a * (feet[s] - pf[s]) for s in 'lr'}
                ang0, ang1 = np.arctan2(pf['f'][1], pf['f'][0]), np.arctan2(feet['f'][1], feet['f'][0])
                dang = (ang1 - ang0 + np.pi) % (2 * np.pi) - np.pi
                ang = ang0 + a * dang
                inter['f'] = np.array([np.cos(ang), np.sin(ang)])
                inter['lead'] = feet['lead'] if a > 0.5 else pf['lead']
                lift = None
                if moving:
                    peak = 0.9 if h.get('kick') else 0.10
                    phase = (2 * a) % 1.0 if double else a
                    lift = (moving[0], peak * np.sin(np.pi * phase))
                frames.append(skeleton(inter, h['stance'] if a > 0.5 else ph['stance'], lift))
        truth.append(len(frames))
        dur = stops.get(h['hold'], hold_s if 0 < k < len(states) - 1 else 1.0)
        for _ in range(int(dur * fps)):
            frames.append(skeleton(feet, h['stance']))
    world = np.stack(frames)
    return world, truth, states, rng


def write_npz(world, look, path, fps=30.0, noise_px=0.6, seed=0):
    rng = np.random.default_rng(seed)
    kp = np.stack([project(P, look) for P in world])
    kp[..., :2] += rng.normal(0, noise_px, kp[..., :2].shape)
    np.savez_compressed(path, common=kp.astype(np.float32), native=kp.astype(np.float32),
                        found=np.ones(len(kp), bool), fps=fps, width=1920, height=1080, runtime_fps=0.0)
    return path
