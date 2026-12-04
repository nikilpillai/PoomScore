"""Foot positions on the mat from two synchronized cameras (front + side).

Why: on real Mendeley video, body-facing from hip/shoulder width failed. Blocks are done with the hips half
turned, so a correct move can show the hips 30-45 degrees off its direction. Feet don't do that. The front
camera's image x gives each foot's East-West position and the side camera's image x its North-South position,
so two views give a 2D floor position for every foot, with no hip guesswork.

Scale: each camera's pixels are divided by the athlete's torso length *in that hold* (median over the hold),
which also cancels most of the perspective change as the athlete moves nearer/farther from a camera.

What is trustworthy: stance LENGTH. An East-West stance lies in the front camera's image plane, a North-South
stance in the side camera's, so each length is read from the camera that sees it flat on. Stance WIDTH is
read from the other camera, where the two feet sit at different distances from the lens; perspective then
leaks the length into the width (on Mendeley Taegeuk 1, widths of 1.0-1.3 foot lengths appeared on clean
walking stances). Width is reported but not scored until it is corrected for perspective.

Directions: the front camera's direction comes from the Junbi pose (facing the camera or not). The side
camera's sign comes from the data itself: moving toward the front camera makes the feet lower in its image,
and the side camera's x must move consistently with that.
"""
from dataclasses import dataclass

import numpy as np

from . import geometry as G
from .joints import J

FOOT_PER_TORSO = 0.50   # foot ~15% of height, shoulder-to-hip ~30% of height (adult anthropometry)


@dataclass
class FloorCal:
    x_sign: float   # floor East = x_sign * frontal image x
    y_sign: float   # floor North = y_sign * lateral image x
    ok: bool
    note: str = ''


def hold_torso(w, frames):
    k = w.kp[frames]
    sh = k[:, [J['l_shoulder'], J['r_shoulder']], :2].mean(1)
    hp = k[:, [J['l_hip'], J['r_hip']], :2].mean(1)
    d = np.linalg.norm(sh - hp, axis=1)
    d = d[np.isfinite(d)]
    return float(np.median(d)) if len(d) else w.torso


def feet_px(w, frames, part='ankle'):
    """Median image position of each ankle (or heel/toe) over the frames: {'l': (u, v), 'r': (u, v)}."""
    out = {}
    for s in 'lr':
        p = w.kp[frames, J[f'{s}_{part}'], :2]
        p = p[np.isfinite(p[:, 0])]
        out[s] = np.median(p, 0) if len(p) else np.array([np.nan, np.nan])
    return out


def calibrate(front, side, holds):
    """Work out the floor axis signs from the Junbi pose and how the two views move together."""
    first = holds[0].core()
    widths = G.full_widths(front.kp, front.v)
    a_s = []
    for t in first:
        a, _, _ = G.facing_components(front.kp[t], widths, front.v[t])
        if np.isfinite(a):
            a_s.append(a)
    a = float(np.median(a_s)) if a_s else -1.0
    # facing the front camera at Junbi (a < 0) => it looks South, image +x = West => East = -x
    x_sign = -1.0 if a < 0 else 1.0
    toward_front = -1.0 if a < 0 else 1.0   # +1 = image v grows when moving North? (camera in front = North)
    # North-South from the side camera: correlate its foot-center x with the front camera's foot-center v
    us, vs = [], []
    for h in holds:
        c = h.core()
        fs, ff = feet_px(side, c), feet_px(front, c)
        # raw pixels: absolute positions must not be divided by a size that changes with distance
        u = np.nanmean([fs['l'][0], fs['r'][0]])
        v = np.nanmean([ff['l'][1], ff['r'][1]])
        if np.isfinite(u) and np.isfinite(v):
            us.append(u); vs.append(v)
    if len(us) < 4 or np.std(us) < 1e-6 or np.std(vs) < 1e-6:
        return FloorCal(x_sign, 1.0, False, 'not enough movement to orient the side camera')
    r = float(np.corrcoef(us, vs)[0, 1])
    # front camera in front (looks S): moving North = closer = larger v. North = y_sign * side x.
    y_sign = float(np.sign(r)) * (1.0 if a < 0 else -1.0)
    return FloorCal(x_sign, y_sign, abs(r) > 0.3, f'side/front agreement r={r:.2f}')


def floor_feet(front, side, cal, frames, part='ankle'):
    """Floor positions (foot lengths) of each ankle over these frames: {'l': (E, N), 'r': (E, N)}."""
    ff, fs = feet_px(front, frames, part), feet_px(side, frames, part)
    tf, ts = hold_torso(front, frames), hold_torso(side, frames)
    return {s: np.array([cal.x_sign * ff[s][0] / tf, cal.y_sign * fs[s][0] / ts]) / FOOT_PER_TORSO for s in 'lr'}


def knee_min(w, frames):
    """Smallest knee angle of the two legs (the bent front knee in Ap-gubi). Label swaps don't matter."""
    best = []
    for s in 'lr':
        h, k, a = J[f'{s}_hip'], J[f'{s}_knee'], J[f'{s}_ankle']
        ang = [G.angle_between(w.kp[t, h, :2] - w.kp[t, k, :2], w.kp[t, a, :2] - w.kp[t, k, :2])
               for t in frames if w.v[t, h] and w.v[t, k] and w.v[t, a]]
        if len(ang) >= 2:
            best.append(float(np.median(ang)))
    return min(best) if best else None


def _in_frame(w, frames, parts, conf=0.3, margin=5):
    """(T,) bool: every listed foot point is confident and inside the image, in this view."""
    H, W = getattr(w, 'size', None) or (1080, 1920)
    pts = w.kp[frames][:, [J[p] for p in parts]]
    return ((pts[..., 2] >= conf) & (pts[..., 1] < H - margin) & (pts[..., 0] > margin)
            & (pts[..., 0] < W - margin)).all(1)


def foot_visible(w, frames, conf=0.3, margin=5):
    """Fraction of frames where both ankles are confident and inside the image.

    On Mendeley Taegeuk 4-8 the athlete gets so close to the frontal camera at the far end of the pattern
    that the feet leave the frame and the pose model guesses them. Ankles decide whether a stance can be
    measured (length, lead foot); heels and toes are checked separately, per foot, for the toe direction.
    """
    ok = _in_frame(w, frames, ('l_ankle', 'r_ankle'), conf, margin)
    return float(ok.mean()) if len(ok) else 0.0


FOOT_LEN_OK = (0.35, 1.8)   # heel-to-toe in foot lengths; outside this a toe or heel point is a glitch


def toe_vector(front, side, cal, frames):
    """Sum of the unit heel->toe directions of the feet seen whole (heel and toe in frame in both cameras,
    in most of the frames) and with a plausible heel-to-toe length."""
    heels, toes = floor_feet(front, side, cal, frames, 'heel'), floor_feet(front, side, cal, frames, 'toe')
    vec, n = np.zeros(2), 0
    for s in 'lr':
        seen = min(float(_in_frame(w, frames, (f'{s}_heel', f'{s}_toe')).mean()) for w in (front, side))
        d = toes[s] - heels[s]
        L = float(np.linalg.norm(d))
        if seen >= 0.5 and np.all(np.isfinite(d)) and FOOT_LEN_OK[0] <= L <= FOOT_LEN_OK[1]:
            vec += d / L; n += 1
    return (vec if n else np.array([np.nan, np.nan])), n


def measure(front, side, cal, hold, expected=None, line='along'):
    """Stance on the floor for one hold, from a synchronized front + side camera pair."""
    c = hold.core()
    feet = floor_feet(front, side, cal, c)
    d = feet['l'] - feet['r']
    if not np.all(np.isfinite(d)):
        return None
    # the camera that sees the body in profile shows the knees: side camera when facing N/S, front when E/W
    if expected is not None and line != 'none':
        fe = G.vec(expected['facing'])
    else:
        fe = np.array([1.0, 0.0]) if abs(d[0]) >= abs(d[1]) else np.array([0.0, 1.0])
    if expected is not None and line == 'none':
        fe = G.vec(expected['facing'])
    knee_view = side if abs(fe[1]) > abs(fe[0]) else front
    toe_vec, n_toes = toe_vector(front, side, cal, c)
    return measure_from_feet(feet, toe_vec, n_toes, knee_min(knee_view, c), knee_view.name, expected, line,
                             cams='front+side')


def measure_from_feet(feet, toe_vec, n_toes, knee_deg, knee_cam, expected=None, line='along', cams=''):
    """Stance measures from floor foot positions (foot lengths), shared by the two-camera and mat modes.

    The expected direction decides which axis is 'length'. Without one (first pass, before alignment),
    or for a stance with no move line (Naranhi, Moa, cross stance), the longer axis of the stance is used.
    line='across' (Juchum-seogi): the feet should lie across the facing direction.
    """
    d = feet['l'] - feet['r']       # right foot -> left foot
    if not np.all(np.isfinite(d)):
        return None
    axis_mode = expected is None or line == 'none'
    if not axis_mode:
        f = G.vec(expected['facing'])
    else:
        f = np.array([1.0, 0.0]) if abs(d[0]) >= abs(d[1]) else np.array([0.0, 1.0])
    perp = np.array([-f[1], f[0]])
    length, width = abs(float(d @ f)), abs(float(d @ perp))
    axis = d / (np.linalg.norm(d) + 1e-9)
    ref = perp if line == 'across' and not axis_mode else f
    axis_err = G.angle_between(axis, ref)
    axis_err = min(axis_err, 180 - axis_err)    # angle between LINES, 0-90
    lead_ok = None
    if expected is not None and expected.get('lead') in ('L', 'R') and line == 'along':
        ahead = float(d @ G.vec(expected['facing']))    # > 0: left foot is ahead
        lead_ok = (ahead > 0) == (expected['lead'] == 'L')
    # Toes point the way the athlete faces. Feet alone can't tell "left foot in front, facing E" from
    # "right foot in front, facing W"; the toes can.
    # facing estimate = the stance line, pointed the way the expected lead foot says
    sign = 1.0 if (expected is None or expected.get('lead') != 'R') else -1.0
    fvec = sign * axis
    if line == 'across' and not axis_mode:
        fvec = np.array([-axis[1], axis[0]])
        if np.all(np.isfinite(toe_vec)) and float(fvec @ toe_vec) < 0:
            fvec = -fvec
    return {'f': fvec, 'facing': G.nearest_compass(fvec), 'length_fl': length, 'width_fl': width,
            'knee_deg': knee_deg, 'axis_err_deg': axis_err, 'lead_ok': lead_ok,
            'toe_vec': toe_vec, 'n_toes': n_toes, 'axis_mode': axis_mode,
            'feet': feet, 'cameras': {'length_fl': cams, 'width_fl': cams, 'knee_deg': knee_cam},
            'view_disagree_deg': 0.0}
